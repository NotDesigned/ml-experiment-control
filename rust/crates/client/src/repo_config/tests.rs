use super::*;

#[test]
fn evaluation_profile_overrides_inherited_checkpoint_management() {
    let cfg = RepoConfig::parse_ml_exp_toml(
        r#"
checkpoint_glob = "weights/step-*.pt"
checkpoint_archive = "all"
[profiles.eval]
no_checkpoints = true
"#,
    )
    .unwrap();
    let eval = cfg.with_profile("eval").unwrap();
    assert_eq!(eval.checkpoints.disabled, Some(true));
    assert_eq!(eval.checkpoints.glob, None);
    assert_eq!(eval.checkpoints.archive, None);
    assert_eq!(cfg.checkpoints.glob.as_deref(), Some("weights/step-*.pt"));
}

#[test]
fn parses_ml_exp_toml_and_pyproject_tool_section() {
    let toml_src = r#"
# R-GDN repo defaults
project = "slowrun-restart-20261016"
wandb_project = "r-gdn"
executor = "pai-h200"
dockerfile = "Docker/Dockerfile.pai"
allocation = "allow_idle"
retry_on_preempt = 5
keep_state = true
checkpoint_glob = "work/train/checkpoints/step_*.pt"
torchrun = true
time = "2h"
path_prepend = ["/opt/venv/bin"]
metrics = ["val/loss", "eval/recall6_f1_mean"]

[env]
OMP_NUM_THREADS = 4
PYTHONUNBUFFERED = "1"

[data]
eval_benchmarks = "@eval_v2"
"#;
    let cfg = RepoConfig::parse_ml_exp_toml(toml_src).unwrap();
    assert_eq!(cfg.project.as_deref(), Some("slowrun-restart-20261016"));
    assert_eq!(cfg.wandb_project.as_deref(), Some("r-gdn"));
    assert_eq!(cfg.executor.as_deref(), Some("pai-h200"));
    assert_eq!(cfg.dockerfile.as_deref(), Some("Docker/Dockerfile.pai"));
    assert_eq!(cfg.retry_on_preempt, Some(5));
    assert_eq!(cfg.keep_state, Some(true));
    assert_eq!(
        cfg.checkpoints.glob.as_deref(),
        Some("work/train/checkpoints/step_*.pt")
    );
    assert_eq!(cfg.torchrun, Some(true));
    assert_eq!(cfg.walltime_seconds, Some(7200));
    assert_eq!(cfg.metrics, vec!["val/loss", "eval/recall6_f1_mean"]);
    let env = cfg.effective_env();
    assert_eq!(env["OMP_NUM_THREADS"], "4");
    assert!(env["PATH"].starts_with("/opt/venv/bin:/usr/local/sbin:"));
    assert_eq!(
        cfg.data,
        vec![("eval_benchmarks".to_owned(), "@eval_v2".to_owned())]
    );

    let multi = r#"
project = "demo"
executor = "pai-h200"
allocation = "auto"
gpus = 2
time = "2h"

[executors.pai-h200]
allocation = "guaranteed"
gpus = 1

[executors.wyd-h200]
gpus = 4
time = "6h"
dockerfile = "Docker/Dockerfile.slurm"

[executors.wyd-h200.env]
NCCL_DEBUG = "INFO"
"#;
    let parsed = RepoConfig::parse_ml_exp_toml(multi).unwrap();
    let pai = parsed.for_executor(Some("pai-h200"));
    assert_eq!(pai.allocation.as_deref(), Some("guaranteed"));
    assert_eq!(pai.gpus, Some(1));
    assert_eq!(pai.walltime_seconds, Some(7200));
    let slurm = parsed.for_executor(Some("wyd-h200"));
    assert_eq!(slurm.gpus, Some(4));
    assert_eq!(slurm.walltime_seconds, Some(21600));
    assert_eq!(slurm.dockerfile.as_deref(), Some("Docker/Dockerfile.slurm"));
    assert_eq!(
        slurm.env.get("NCCL_DEBUG").map(String::as_str),
        Some("INFO")
    );

    let pyproj = r#"
[project]
name = "r-gdn"

[tool.ml-exp]
project = "r-gdn"
executor = "pai-h200"
gpus = 4

[tool.ml-exp.env]
TOKENIZERS_PARALLELISM = "false"
"#;
    let py_cfg = RepoConfig::parse_pyproject_toml(pyproj).unwrap().unwrap();
    assert_eq!(py_cfg.project.as_deref(), Some("r-gdn"));
    assert_eq!(py_cfg.gpus, Some(4));
    assert_eq!(py_cfg.env["TOKENIZERS_PARALLELISM"], "false");

    let profiled = r#"
project = "demo"
gpus = 1

[profiles.lm500m]
gpus = 2
time = "6h"
keep_state = true
launcher = "torchrun"
command = ["python3", "train.py", "--batch-size", "32"]

[profiles.lm500m.env]
HF_HUB_OFFLINE = "1"
"#;
    let base = RepoConfig::parse_ml_exp_toml(profiled).unwrap();
    let prof = base.with_profile("lm500m").unwrap();
    assert_eq!(prof.gpus, Some(2));
    assert_eq!(prof.walltime_seconds, Some(21600));
    assert_eq!(prof.keep_state, Some(true));
    assert_eq!(prof.torchrun, Some(true));
    assert_eq!(
        prof.command,
        vec!["python3", "train.py", "--batch-size", "32"]
    );
    assert_eq!(prof.env["HF_HUB_OFFLINE"], "1");
    assert!(base.with_profile("missing").is_err());

    // Singular `[executor.<name>]` alias works identically to `[executors.<name>]`.
    let singular = r#"
project = "demo"
gpus = 2

[executor.pai-h200]
allocation = "guaranteed"

[executor.pai-h200.env]
PAI_FLAG = "1"

[executor.wyd-h200]
gpus = 4
"#;
    let s_cfg = RepoConfig::parse_ml_exp_toml(singular).unwrap();
    let s_pai = s_cfg.for_executor(Some("pai-h200"));
    assert_eq!(s_pai.allocation.as_deref(), Some("guaranteed"));
    assert_eq!(s_pai.env.get("PAI_FLAG").map(String::as_str), Some("1"));
    let s_wyd = s_cfg.for_executor(Some("wyd-h200"));
    assert_eq!(s_wyd.allocation, None);
    assert_eq!(s_wyd.gpus, Some(4));

    let backend_filter_toml = r#"
project = "demo"
ignore_executors = ["wyd-*"]
active_executors = ["pai-*", "local-5090", "wyd-l40s"]
backend_timeout = "3s"
"#;
    let b_cfg = RepoConfig::parse_ml_exp_toml(backend_filter_toml).unwrap();
    assert_eq!(b_cfg.backend_timeout_seconds, Some(3));
    assert!(b_cfg.allows_executor_in_listing("pai-h200"));
    assert!(b_cfg.allows_executor_in_listing("local-5090"));
    // `wyd-l40s` matches `active_executors`, but `ignore_executors` still wins.
    assert!(!b_cfg.allows_executor_in_listing("wyd-l40s"));
    assert!(!b_cfg.allows_executor_in_listing("wyd-h100"));
    assert!(!b_cfg.allows_executor_in_listing("colab-a100"));
}

#[test]
fn every_spelling_of_a_table_sets_the_same_settings() {
    let body = |tables: [&str; 5]| {
        let [top, env, data, executor, profile] = tables;
        format!(
            "{top}\ngpus = 2\n{env}\nA = \"1\"\n{data}\nd = \"asset.{}\"\n\
             {executor}\nB = \"2\"\n{profile}\ncpus = 3\n",
            "a".repeat(64)
        )
    };
    let expected = RepoConfig::parse_ml_exp_toml(&body([
        "",
        "[env]",
        "[data]",
        "[executors.x.env]",
        "[profiles.y]",
    ]))
    .unwrap();
    assert_eq!(expected.gpus, Some(2));
    assert_eq!(expected.executors["x"].env["B"], "2");
    assert_eq!(expected.profiles["y"].cpus, Some(3));
    for name in ["ml-exp", "ml_exp"] {
        for (executor, profile) in [("executors", "profiles"), ("executor", "profile")] {
            let tables = |prefix: &str| {
                body([
                    &format!("[{prefix}]"),
                    &format!("[{prefix}.env]"),
                    &format!("[{prefix}.data]"),
                    &format!("[{prefix}.{executor}.x.env]"),
                    &format!("[{prefix}.{profile}.y]"),
                ])
            };
            assert_eq!(
                RepoConfig::parse_ml_exp_toml(&tables(name)).unwrap(),
                expected
            );
            let project = tables(&format!("tool.{name}"));
            assert_eq!(
                RepoConfig::parse_pyproject_toml(&project).unwrap(),
                Some(expected.clone())
            );
        }
    }
    let other = body([
        "[ml-exp.ml-exp]",
        "[x.env]",
        "[tool.env]",
        "[executors.]",
        "[a.b]",
    ]);
    assert_eq!(
        RepoConfig::parse_ml_exp_toml(&other).unwrap(),
        RepoConfig::default()
    );
    assert_eq!(RepoConfig::parse_pyproject_toml(&other).unwrap(), None);
}

#[test]
fn a_file_that_turns_wandb_off_takes_its_names_along_but_never_lifts_a_pin() {
    let mut cfg = RepoConfig::parse_ml_exp_toml(
        r#"
keep_state = true
tracking = "mlflow,wandb"
mlflow_experiment = "study/one"
wandb_project = "shared"
wandb_mirror = "always"
data = { train = "@one", test = "@two" }
"#,
    )
    .unwrap();
    let file = serde_json::json!({"run":{
        "keep_state":false,"wandb":{"enabled":false},
        "data":[{"name":"train","asset_id":"asset.other"}]}});
    let unused = cfg.beside_file(&file, None);
    assert_eq!(unused, ["data", "tracking"]);
    assert_eq!(cfg.keep_state, Some(true));
    let tracking = submit::Tracking {
        mlflow: true,
        wandb: false,
    };
    assert_eq!(cfg.tracking, Some(tracking));
    assert_eq!(cfg.mlflow_experiment.as_deref(), Some("study/one"));
    assert_eq!((cfg.wandb_project, cfg.wandb_mirror), (None, None));
    assert_eq!(cfg.data, [("test".to_owned(), "@two".to_owned())]);
}
