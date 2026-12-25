//! An existing object is an input reference, never authority to choose a bucket,
//! endpoint or another user's storage. These checks have no network effects.
use super::*;

/// Every directory below it is a dataset that any Run in the bucket's region may mount.
pub const PUBLIC: &str = "public/datasets/";
/// Where a job sees the directories that it mounts.
pub const MOUNT_ROOT: &str = "/mnt/oss";

/// The two prefixes whose objects may serve as data: the public one and the one of the
/// user whose storage holds `store_prefix`.
pub fn roots(store_prefix: &str) -> Result<[String; 2]> {
    let parts = store_prefix.split('/').collect::<Vec<_>>();
    if parts.len() < 4
        || parts[0] != "users"
        || !store_prefix.ends_with('/')
        || parts[..parts.len() - 1].iter().any(|s| !segment(s))
    {
        return Err(Error);
    }
    Ok([PUBLIC.into(), format!("users/{}/datasets/", parts[1])])
}
fn segment(s: &str) -> bool {
    !s.is_empty()
        && !matches!(s, "." | "..")
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

/// A directory below one of the approved `roots`. Its names may hold any text that OSS
/// accepts, because listing it opens nothing.
pub fn listable(prefix: &str, roots: &[String; 2]) -> bool {
    prefix.len() <= 1024
        && prefix.ends_with('/')
        && roots.iter().any(|root| prefix.starts_with(root.as_str()))
        && !prefix.chars().any(char::is_control)
        && prefix[..prefix.len() - 1]
            .split('/')
            .all(|s| !s.is_empty() && !matches!(s, "." | ".."))
}

/// Where a job sees the public directory `name`.
pub fn mount_path(name: &str) -> String {
    format!("{MOUNT_ROOT}/{name}")
}
/// How PAI names the public directory `name`, over the network inside `region`.
pub fn mount_uri(bucket: &str, region: &str, name: &str) -> Result<String> {
    let label = |s: &str| {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    };
    if !label(bucket) || !label(region) || identity::validate_id(name).is_err() {
        return Err(Error);
    }
    Ok(format!(
        "oss://{bucket}.oss-{region}-internal.aliyuncs.com/{PUBLIC}{name}/"
    ))
}
/// Whether `uri` is what `mount_uri` gives for `name` in `region`, whatever the bucket.
pub fn is_mount_uri(uri: &str, region: &str, name: &str) -> bool {
    uri.strip_prefix("oss://")
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(bucket, _)| mount_uri(bucket, region, name).as_deref() == Ok(uri))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Import {
    pub object_key: String,
    pub sha256: String,
    pub archive_bytes: u64,
}
impl Import {
    pub fn validate(&self) -> Result<()> {
        crate::sources::validate_archive_digest(&self.sha256).map_err(|_| Error)?;
        multipart::part_count(self.archive_bytes).map_err(|_| Error)?;
        if self.object_key.len() > 1024
            || !path(&self.object_key)
            || self.object_key.split('/').any(|s| {
                !s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
            })
        {
            return Err(Error);
        }
        Ok(())
    }
    pub fn bind(&self, approved_prefix: &str) -> Result<()> {
        self.validate()?;
        let approved = roots(approved_prefix)?
            .iter()
            .any(|root| self.object_key.starts_with(root.as_str()));
        if approved { Ok(()) } else { Err(Error) }
    }
    pub fn asset_id(&self) -> String {
        format!("asset.{}", self.sha256)
    }
    pub fn matches(&self, definition: &Definition) -> Result<()> {
        definition.validate()?;
        if definition.sha256 != self.sha256 || definition.archive_bytes != self.archive_bytes {
            return Err(Error);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request(key: &str) -> Import {
        Import {
            object_key: key.into(),
            sha256: "a".repeat(64),
            archive_bytes: 2048,
        }
    }
    #[test]
    fn only_approved_personal_and_public_datasets_are_inputs() {
        for key in [
            "users/alice/datasets/train.tar",
            "public/datasets/fineweb/train.tar",
            "public/datasets/.secret.tar",
            "public/datasets/credentials/a.tar",
        ] {
            request(key).bind("users/alice/ml-expd/").unwrap();
        }
        for key in [
            "users/bob/datasets/train.tar",
            "users/alice/results/train.tar",
            "users/alice/datasets/../results/train.tar",
            "public/datasets/%2e%2e/train.tar",
            "public/datasets//a.tar",
            "https://example.org/data.tar",
            "public/datasets/a.tar?x=1",
        ] {
            assert!(request(key).bind("users/alice/ml-expd/").is_err(), "{key}");
        }
        assert!(
            request("public/datasets/a.tar")
                .bind("users//ml-expd/")
                .is_err()
        );
    }
    #[test]
    fn only_directories_below_an_approved_root_are_listed() {
        let roots = roots("users/alice/ml-expd/").unwrap();
        for prefix in [
            "public/datasets/",
            "public/datasets/two words/部分/",
            "users/alice/datasets/noise/",
        ] {
            assert!(listable(prefix, &roots), "{prefix}");
        }
        for prefix in [
            "",
            "public/",
            "public/datasets",
            "public/datasets-private/",
            "public/datasets/../models/",
            "public/datasets//",
            "public/datasets/a\n/",
            "users/alice/",
            "users/bob/datasets/",
        ] {
            assert!(!listable(prefix, &roots), "{prefix}");
        }
    }
    #[test]
    fn a_mount_names_one_public_directory_in_its_own_region() {
        let uri = mount_uri("data-1", "us-southeast-1", "Nemotron-CC-v2.1").unwrap();
        assert_eq!(
            uri,
            "oss://data-1.oss-us-southeast-1-internal.aliyuncs.com/public/datasets/Nemotron-CC-v2.1/"
        );
        assert!(is_mount_uri(&uri, "us-southeast-1", "Nemotron-CC-v2.1"));
        assert!(!is_mount_uri(&uri, "cn-hangzhou", "Nemotron-CC-v2.1"));
        assert!(!is_mount_uri(&uri, "us-southeast-1", "other"));
        assert!(!is_mount_uri(
            &uri.replace("public/", "users/"),
            "us-southeast-1",
            "Nemotron-CC-v2.1"
        ));
        for (bucket, name) in [
            ("a.b/c", "x"),
            ("", "x"),
            ("a", ".."),
            ("a", "x/y"),
            ("a", ""),
        ] {
            assert!(mount_uri(bucket, "us-southeast-1", name).is_err());
        }
    }
    #[test]
    fn a_reference_requires_exact_nonempty_archive_identity() {
        let mut value = request("public/datasets/train.tar");
        value.archive_bytes = 0;
        assert!(value.validate().is_err());
        value.archive_bytes = 2048;
        value.sha256 = "A".repeat(64);
        assert!(value.validate().is_err());
        assert!(serde_json::from_str::<Import>(r#"{"object_key":"public/datasets/a.tar","sha256":"a","archive_bytes":1,"endpoint":"evil"}"#).is_err());
    }
}
