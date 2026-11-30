//! PAI DLC training compiler. DSW remains a separate debug/build service.
use super::*;
use crate::state::RunState;

/// The longest job this adapter asks DLC to run.
pub const MAX_JOB_SECONDS: u64 = 86400;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Allocation {
    #[default]
    Guaranteed,
    AllowIdle,
    IdleOnly,
}
impl Allocation {
    /// What a new Run asks for when nobody chose. This is read only where a Run is
    /// authored, which then freezes it. `Default` stays `Guaranteed`, because a stored
    /// Run or preparation with no `scheduling` ran as, and keeps meaning, exactly that.
    /// A job with no GPU is left guaranteed: idle resources are about GPUs, and it has
    /// nothing to gain from being preempted.
    pub fn for_new_run(gpus: u32) -> Self {
        if gpus == 0 {
            Self::Guaranteed
        } else {
            Self::AllowIdle
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Guaranteed => "guaranteed",
            Self::AllowIdle => "allow_idle",
            Self::IdleOnly => "idle_only",
        }
    }
    pub fn oversold(self) -> &'static str {
        match self {
            Self::Guaranteed => "ForbiddenQuotaOverSold",
            Self::AllowIdle => "AcceptQuotaOverSold",
            Self::IdleOnly => "ForceQuotaOverSold",
        }
    }
}
pub fn quota_view(profile: &Profile, quota: &Value) -> Result<Value> {
    profile.validate()?;
    if quota["QuotaId"] != profile.quota_id
        || !quota["Workspaces"].as_array().is_some_and(|rows| {
            rows.iter()
                .any(|r| text(&r["WorkspaceId"]).is_ok_and(|id| id == profile.workspace_id))
        })
    {
        return Err(Error("quota workspace scope"));
    }
    fn count(value: &Value) -> Result<u64> {
        let raw = match value {
            Value::String(v) => v.clone(),
            Value::Number(n) => n.to_string(),
            _ => return Err(Error("quota count")),
        };
        if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
            return Err(Error("quota count"));
        }
        raw.parse().map_err(|_| Error("quota overflow"))
    }
    fn memory(value: &Value) -> Result<u64> {
        let value = value.as_str().ok_or(Error("quota memory"))?;
        for (unit, power) in [("Ki", 1), ("Mi", 2), ("Gi", 3), ("Ti", 4)] {
            if let Some(number) = value.strip_suffix(unit) {
                return count(&json!(number))?
                    .checked_mul(1024u64.pow(power))
                    .ok_or(Error("quota overflow"));
            }
        }
        Err(Error("quota memory unit"))
    }
    let total = &quota["QuotaDetails"]["ActualMinQuota"];
    let used = &quota["QuotaDetails"]["AllocatedQuota"];
    let mut resources = serde_json::Map::new();
    for (name, a, b) in [
        ("gpus", count(&total["GPU"])?, count(&used["GPU"])?),
        ("cpus", count(&total["CPU"])?, count(&used["CPU"])?),
        (
            "memory_bytes",
            memory(&total["Memory"])?,
            memory(&used["Memory"])?,
        ),
    ] {
        let free = a
            .checked_sub(b)
            .ok_or(Error("quota allocation exceeds total"))?;
        let mut entry = json!({"total":a,"allocated":b,"unallocated":free});
        if name == "gpus" {
            if let Ok(u) = count(&quota["QuotaDetails"]["UsedQuota"]["GPU"]) {
                entry["used_including_idle"] = json!(u);
            }
        }
        resources.insert(name.into(), entry);
    }
    let status = quota["Status"]
        .as_str()
        .filter(|v| v.len() <= 128 && !v.chars().any(char::is_control))
        .ok_or(Error("quota status"))?;
    Ok(
        json!({"source":"pai-quota","scope":"quota","quota_id":profile.quota_id,"resources":resources,"quota_state":status,"pending_queue_entries":null}),
    )
}

pub fn quota_queue_summary(workloads: &Value, free_gpus: u64) -> Value {
    let Some(rows) = workloads["Workloads"].as_array() else {
        return Value::Null;
    };
    let mut queued = 0u64;
    let mut min_fragment_gpus: Option<u64> = None;
    let mut min_queued_gpus: Option<u64> = None;
    let mut max_position: u64 = 0;

    for row in rows {
        let status = row["Status"].as_str().unwrap_or("");
        if !matches!(status, "Queuing" | "Enqueuing" | "Creating" | "Bidding") {
            continue;
        }
        queued += 1;
        let gpus = row["GPU"]
            .as_str()
            .and_then(|s| s.parse::<u64>().ok())
            .or_else(|| row["GPU"].as_u64())
            .or_else(|| {
                row["ResourceConfig"]["GPU"]
                    .as_str()
                    .and_then(|s| s.parse::<u64>().ok())
            });
        if let Some(pos) = row["Position"].as_u64() {
            max_position = max_position.max(pos);
        }
        let reason_blob = format!(
            "{} {} {} {}",
            row["ReasonCode"].as_str().unwrap_or(""),
            row["ReasonMessage"].as_str().unwrap_or(""),
            row["SubStatus"].as_str().unwrap_or(""),
            row["QueueInfo"].as_str().unwrap_or("")
        )
        .to_ascii_lowercase();
        if let Some(g) = gpus.filter(|g| *g > 0) {
            min_queued_gpus = Some(min_queued_gpus.map_or(g, |cur| cur.min(g)));
            if reason_blob.contains("fragment")
                || (free_gpus >= g && (queued > 0 || max_position > 0))
            {
                min_fragment_gpus = Some(min_fragment_gpus.map_or(g, |cur| cur.min(g)));
            }
        }
    }

    let hint = if queued == 0 {
        if free_gpus >= 8 {
            "0 queued; up to 8-GPU likely dispatchable immediately".to_owned()
        } else if free_gpus > 0 {
            format!("0 queued; {free_gpus} guaranteed GPU(s) free (plus allow_idle pool)")
        } else {
            "0 queued in quota; guaranteed pool full (allow_idle may still schedule)".to_owned()
        }
    } else if let Some(fg) = min_fragment_gpus {
        let safe = (fg / 2).max(1);
        format!(
            "{queued} queued (max pos {max_position}); >={fg}-GPU blocked by fragmentation — <= {safe}-GPU recommended"
        )
    } else if let Some(mg) = min_queued_gpus {
        format!("{queued} workload(s) queued (smallest waiting GPU shape: {mg}-GPU)")
    } else {
        format!("{queued} workload(s) queued in quota")
    };

    json!({
        "queued_workloads": queued,
        "min_fragment_blocked_gpus": min_fragment_gpus,
        "min_queued_gpus": min_queued_gpus,
        "max_position": max_position,
        "dispatch_hint": hint,
    })
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vpc {
    #[serde(rename = "VpcId")]
    pub vpc_id: String,
    #[serde(rename = "VSwitchId")]
    pub switch_id: String,
    #[serde(rename = "SecurityGroupId")]
    pub security_group_id: String,
}
impl Vpc {
    pub fn validate(&self) -> Result<()> {
        for (s, p) in [
            (&self.vpc_id, "vpc-"),
            (&self.switch_id, "vsw-"),
            (&self.security_group_id, "sg-"),
        ] {
            if !s.strip_prefix(p).is_some_and(|v| {
                !v.is_empty()
                    && v.bytes()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
            }) {
                return Err(Error("VPC"));
            }
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Storage {
    pub cpfs_uri: String,
    pub workspace_user: String,
    pub role_arn: String,
}
impl Storage {
    pub fn validate(&self, region: &str, vpc: Option<&Vpc>) -> Result<()> {
        component(&self.workspace_user)?;
        if self.workspace_user.len() > 64
            || !self.cpfs_uri.starts_with("bmcpfs://cpfs-")
            || !self
                .cpfs_uri
                .ends_with(&format!(".{region}.cpfs.aliyuncs.com/"))
            || !self.cpfs_uri[9..self.cpfs_uri.len() - 1]
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || b".-".contains(&c))
            || self.cpfs_uri.contains("-vpc-") && vpc.is_none()
        {
            return Err(Error("approved CPFS"));
        }
        let account = self
            .role_arn
            .strip_prefix("acs:ram::")
            .and_then(|s| s.strip_suffix(&format!(":role/pai-data-{}", self.workspace_user)))
            .ok_or(Error("personal data role"))?;
        if account.is_empty() || account.len() > 32 || !account.bytes().all(|c| c.is_ascii_digit())
        {
            return Err(Error("role account"));
        }
        Ok(())
    }
    pub fn mounts(&self) -> Vec<Value> {
        [
        (format!("users/{}/",self.workspace_user),"/mnt/workspace","RW"),
        ("public/models/".into(),"/mnt/models","RO"),("public/datasets/".into(),"/mnt/datasets","RO"),
    ].into_iter().map(|(path,mount,access)|json!({"Uri":format!("{}{path}",self.cpfs_uri),"MountPath":mount,"MountAccess":access})).collect()
    }
    pub fn credential_config(&self) -> Result<Value> {
        let account = self
            .role_arn
            .strip_prefix("acs:ram::")
            .and_then(|s| s.split(':').next())
            .ok_or(Error("role account"))?;
        Ok(
            json!({"EnableCredentialInject":true,"AliyunEnvRoleKey":"0","CredentialConfigItems":[{"Key":"0","Type":"Role","Roles":[{"RoleArn":self.role_arn,"RoleType":"service","AssumeRoleFor":account}]}]}),
        )
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub region: String,
    pub workspace_id: String,
    pub quota_id: String,
    pub max_gpus: u32,
    pub max_cpus: u32,
    pub max_memory_gb: u32,
    #[serde(default)]
    pub gpu_type: Option<String>,
    #[serde(default)]
    pub storage: Option<Storage>,
    #[serde(default)]
    pub vpc: Option<Vpc>,
}
impl Profile {
    pub fn validate(&self) -> Result<()> {
        region_id(&self.region)?;
        component(&self.workspace_id)?;
        component(&self.quota_id)?;
        if self.max_gpus > 4096
            || self.max_cpus == 0
            || self.max_cpus > 65536
            || self.max_memory_gb == 0
            || self.max_memory_gb > 1048576
        {
            return Err(Error("capacity"));
        }
        if let Some(gpu) = &self.gpu_type {
            component(gpu)?;
        }
        if let Some(vpc) = &self.vpc {
            vpc.validate()?;
        }
        if let Some(storage) = &self.storage {
            storage.validate(&self.region, self.vpc.as_ref())?;
        }
        Ok(())
    }
    pub fn scope(&self) -> Result<String> {
        self.validate()?;
        digest(&serde_json::to_value(self).map_err(|_| Error("profile"))?)
    }
    fn request(
        &self,
        product: Product,
        method: Method,
        action: &str,
        path: String,
        query: BTreeMap<String, String>,
        body: Option<Value>,
    ) -> Result<Request> {
        self.validate()?;
        request(
            Endpoint::Pai {
                product,
                region: self.region.clone(),
            },
            method,
            action,
            path,
            query,
            body,
            method == Method::Get,
        )
    }
    /// Compiles the CreateJob request. Sending it is `Adapter::create`, behind the outbox.
    pub fn create_request(&self, job: &Job, allocation: Allocation) -> Result<Request> {
        self.validate()?;
        job.validate()?;
        if job.max_time_seconds > MAX_JOB_SECONDS
            || job.gpus > self.max_gpus
            || job.cpus > self.max_cpus
            || job.memory_gb > self.max_memory_gb
        {
            return Err(Error("resource limit"));
        }
        if job.read_only_storage && self.storage.is_none() {
            return Err(Error("read-only storage requires CPFS"));
        }
        let mut mounts = self
            .storage
            .as_ref()
            .map(Storage::mounts)
            .unwrap_or_default();
        if job.read_only_storage {
            for mount in &mut mounts {
                mount["MountAccess"] = json!("RO");
            }
        }
        let mut document = json!({"WorkspaceId":self.workspace_id,"ResourceId":self.quota_id,"DisplayName":job.name()?,"JobType":"PyTorchJob","Accessibility":"PRIVATE",
            "UserCommand":shell_join(&job.command)?,"JobMaxRunningTimeMinutes":job.max_time_seconds.div_ceil(60),"Priority":job.priority,
            "DataSources":mounts,"UserVpc":self.vpc.as_ref().map(|v|serde_json::to_value(v).expect("VPC serialization")).unwrap_or(json!({})),
            "Settings":{"Tags":job.tags(&self.scope()?)?,"JobReservedMinutes":0,"EnableErrorMonitoringInAIMaster":false,"EnableRDMA":false,
                "EnableTideResource":allocation!=Allocation::Guaranteed,"OversoldType":allocation.oversold()},
            "JobSpecs":[{"Type":"Worker","PodCount":1,"UseSpotInstance":false,"RestartPolicy":"Never","Image":job.image,
                "OversoldType":allocation.oversold(),"ResourceConfig":{"CPU":job.cpus.to_string(),"Memory":format!("{}Gi",job.memory_gb),"GPU":job.gpus.to_string()}}]});
        if let Some(gpu) = &self.gpu_type {
            document["JobSpecs"][0]["ResourceConfig"]["GPUType"] = json!(gpu);
        }
        if let Some(storage) = &self.storage {
            document["CredentialConfig"] = storage.credential_config()?;
        }
        self.request(
            Product::PaiDlc,
            Method::Post,
            "CreateJob",
            "/api/v1/jobs".into(),
            BTreeMap::new(),
            Some(document),
        )
    }
    pub fn get(&self, job_id: &str) -> Result<Request> {
        component(job_id)?;
        self.request(
            Product::PaiDlc,
            Method::Get,
            "GetJob",
            format!("/api/v1/jobs/{job_id}"),
            BTreeMap::new(),
            None,
        )
    }
    pub fn list(&self, job: &Job, page: u32) -> Result<Request> {
        job.validate()?;
        if !(1..=100).contains(&page) {
            return Err(Error("page"));
        }
        self.request(
            Product::PaiDlc,
            Method::Get,
            "ListJobs",
            "/api/v1/jobs".into(),
            BTreeMap::from([
                ("WorkspaceId".into(), self.workspace_id.clone()),
                ("ResourceId".into(), self.quota_id.clone()),
                ("ShowOwn".into(), "true".into()),
                ("PageNumber".into(), page.to_string()),
                ("PageSize".into(), "100".into()),
                ("StartTime".into(), "2020-01-01T00:00:00Z".into()),
                ("DisplayName".into(), job.name()?),
                // The default mode is a fuzzy match. `term` asks for the exact name;
                // `validate_job` still compares every row, so a wider answer fails.
                ("DisplayNameSearchMode".into(), "term".into()),
                (
                    "Tags".into(),
                    serde_json::to_string(&job.tags(&self.scope()?)?).map_err(|_| Error("tags"))?,
                ),
            ]),
            None,
        )
    }
    pub fn stop(&self, job_id: &str) -> Result<Request> {
        component(job_id)?;
        self.request(
            Product::PaiDlc,
            Method::Post,
            "StopJob",
            format!("/api/v1/jobs/{job_id}/stop"),
            BTreeMap::new(),
            None,
        )
    }
    pub fn quota(&self) -> Result<Request> {
        self.request(
            Product::PaiStudio,
            Method::Get,
            "GetQuota",
            format!("/api/v1/quotas/{}", self.quota_id),
            BTreeMap::from([("Verbose".into(), "true".into())]),
            None,
        )
    }
    pub fn quota_workloads(&self) -> Result<Request> {
        self.request(
            Product::PaiStudio,
            Method::Get,
            "ListQuotaWorkloads",
            format!("/api/v1/quotas/{}/workloads", self.quota_id),
            BTreeMap::from([
                ("WorkspaceIds".into(), self.workspace_id.clone()),
                ("WorkloadType".into(), "dlc".into()),
                ("PageNumber".into(), "1".into()),
                ("PageSize".into(), "50".into()),
            ]),
            None,
        )
    }
    pub fn queue(&self, job_id: &str) -> Result<Request> {
        component(job_id)?;
        self.request(
            Product::PaiStudio,
            Method::Get,
            "ListQuotaWorkloads",
            format!("/api/v1/quotas/{}/workloads", self.quota_id),
            BTreeMap::from([
                ("WorkspaceIds".into(), self.workspace_id.clone()),
                ("WorkloadType".into(), "dlc".into()),
                ("WorkloadIds".into(), job_id.into()),
                ("PageNumber".into(), "1".into()),
                ("PageSize".into(), "2".into()),
            ]),
            None,
        )
    }
    pub fn pod_logs(&self, job_id: &str, pod: &str, tail: u32) -> Result<Request> {
        component(job_id)?;
        component(pod)?;
        if !(1..=10000).contains(&tail) {
            return Err(Error("log tail"));
        }
        self.request(
            Product::PaiDlc,
            Method::Get,
            "GetPodLogs",
            format!("/api/v1/jobs/{job_id}/pods/{pod}/logs"),
            BTreeMap::from([("MaxLines".into(), tail.to_string())]),
            None,
        )
    }
    pub fn job_events(&self, job_id: &str) -> Result<Request> {
        component(job_id)?;
        self.request(
            Product::PaiDlc,
            Method::Get,
            "GetJobEvents",
            format!("/api/v1/jobs/{job_id}/events"),
            BTreeMap::new(),
            None,
        )
    }
    pub fn validate_job(
        &self,
        row: &Value,
        job: &Job,
        expected_id: Option<&str>,
    ) -> Result<JobObservation> {
        self.validate()?;
        job.validate()?;
        let id = row["JobId"].as_str().ok_or(Error("job ID"))?;
        component(id)?;
        if expected_id.is_some_and(|expected| expected != id)
            || text(&row["WorkspaceId"])? != self.workspace_id
            || row["ResourceId"] != self.quota_id
            || row["DisplayName"] != job.name()?
            || row["Settings"]["Tags"] != job.tags(&self.scope()?)?
        {
            return Err(Error("job ownership"));
        }
        let raw = row["Status"].as_str().ok_or(Error("job state"))?;
        if raw.len() > 128 || raw.chars().any(char::is_control) {
            return Err(Error("job state"));
        }
        Ok(JobObservation {
            job_id: id.into(),
            provider_state: raw.into(),
            state: if is_preempted(row) {
                RunState::Preempted
            } else {
                normalize(raw)
            },
            queue: None,
        })
    }
    pub fn validate_queue(&self, row: &Value, job_id: &str) -> Result<Option<QueueDiagnostic>> {
        self.validate()?;
        component(job_id)?;
        let rows = row["Workloads"].as_array().ok_or(Error("queue rows"))?;
        if row["TotalCount"].as_u64() != Some(rows.len() as u64) || rows.len() > 1 {
            return Err(Error("ambiguous queue"));
        }
        let Some(row) = rows.first() else {
            return Ok(None);
        };
        if row["WorkloadId"] != job_id
            || text(&row["WorkspaceId"])? != self.workspace_id
            || row["QuotaId"] != self.quota_id
            || row["WorkloadType"] != "dlc"
        {
            return Err(Error("queue scope"));
        }
        QueueDiagnostic::pai(row).map(Some)
    }
}
pub(super) fn text(v: &Value) -> Result<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) if n.is_u64() => Ok(n.to_string()),
        _ => Err(Error("resource identity")),
    }
}
pub fn normalize(value: &str) -> RunState {
    match value {
        "Creating" | "Queuing" | "Bidding" => RunState::Queued,
        "Dequeued" | "WaitingConfig" | "EnvPreparing" | "SanityChecking" => RunState::Starting,
        "Running" | "Restarting" => RunState::Running,
        "SucceededReserving" | "Succeeded" => RunState::Succeeded,
        "Preempted" | "Evicted" => RunState::Preempted,
        "FailedReserving" | "Failed" => RunState::Failed,
        "Stopped" => RunState::Cancelled,
        _ => RunState::Unknown,
    }
}

pub fn is_preempted(row: &Value) -> bool {
    let status = row["Status"].as_str().unwrap_or("");
    if matches!(status, "Preempted" | "Evicted") {
        return true;
    }
    if !matches!(status, "Failed" | "FailedReserving") {
        return false;
    }
    let has_signal = |field: &Value| {
        let Some(text) = field.as_str() else {
            return false;
        };
        let lower = text.to_ascii_lowercase();
        ["preempt", "evict", "oversold", "reclaim", "spotinstance"]
            .iter()
            .any(|kw| lower.contains(kw))
    };
    has_signal(&row["SubStatus"])
        || has_signal(&row["ReasonCode"])
        || has_signal(&row["ReasonMessage"])
}

const DIAGNOSTIC_LINE_CHARS: usize = 4096;
const DIAGNOSTIC_TAIL_BYTES: usize = 256 * 1024;
pub(super) fn clipped(value: &str) -> String {
    value.chars().take(DIAGNOSTIC_LINE_CHARS).collect()
}
pub(super) fn provider_text(value: &Value) -> Value {
    value
        .as_str()
        .map_or(Value::Null, |text| json!(clipped(text)))
}
/// The provider's own account of a job, selected field by field so that
/// environment, credentials and command never leave the provider response.
pub fn diagnostic_job(row: &Value) -> Value {
    json!({"used_idle":row["UseOversoldResource"].as_bool(),
        "provider_state":provider_text(&row["Status"]),"sub_status":provider_text(&row["SubStatus"]),
        "reason_code":provider_text(&row["ReasonCode"]),"reason_message":provider_text(&row["ReasonMessage"]),
        "created_at":provider_text(&row["GmtCreateTime"]),"running_at":provider_text(&row["GmtRunningTime"]),
        "failed_at":provider_text(&row["GmtFailedTime"]),"finished_at":provider_text(&row["GmtFinishTime"])})
}
pub fn diagnostic_pod(pod: &Value) -> Value {
    json!({"pod_id":provider_text(&pod["PodId"]),"type":provider_text(&pod["Type"]),
        "status":provider_text(&pod["Status"]),"sub_status":provider_text(&pod["SubStatus"]),
        "started_at":provider_text(&pod["GmtStartTime"]),"finished_at":provider_text(&pod["GmtFinishTime"])})
}
/// The last lines of a provider list, bounded by count, line length and bytes.
pub fn diagnostic_tail(value: &Value, lines: usize) -> Vec<String> {
    let rows: Vec<String> = match value {
        Value::Array(rows) => rows.iter().filter_map(Value::as_str).map(clipped).collect(),
        Value::String(text) => text.lines().map(clipped).collect(),
        _ => Vec::new(),
    };
    let mut bytes = 0;
    let mut kept: Vec<String> = rows
        .into_iter()
        .rev()
        .take(lines)
        .take_while(|line| {
            bytes += line.len() + 1;
            bytes <= DIAGNOSTIC_TAIL_BYTES
        })
        .collect();
    kept.reverse();
    kept
}
