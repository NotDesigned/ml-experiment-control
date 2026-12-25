//! Which value counts when the command line, an experiment file and ml-exp.toml differ.
use super::*;

const REPOSITORY: &str = r#"
project = "demo"
executor = "large"
gpus = 8
time = "12h"
min_gpus = 4
queue_timeout = "5m"
priority = 3
retry_on_preempt = 5
drain_grace = "10m"
command = ["python", "from-the-repository.py"]
tracking = "mlflow,wandb"
wandb_project = "shared"
wandb_mirror = "always"

[env]
A = "repository"
B = "repository"

[display.accuracy]
publish = false

[display.loss]
publish = false

[executors.large]
cpus = 40

[executors.pai]
memory = 16
"#;

/// The Run that `ml-exp submit train` asks for, if it does, and what it prints beside it.
fn submitted(repository: &str, file: Option<Value>, args: &[&str]) -> (Option<Value>, String) {
    let files = Files::new();
    let home = files.root.path();
    std::fs::write(home.join("source/ml-exp.toml"), repository).unwrap();
    let row = |id: &str, kind: &str| {
        json!({"executor_id":id,"kind":kind,"enabled":true,"run_creation":true,"capabilities":{},
            "limits":{"gpus":8,"cpus":64,"memory_gb":512,"walltime_seconds":86400}})
    };
    let rows = [
        row("large", "pai-dlc"),
        row("pai", "pai-dlc"),
        row("cluster", "slurm"),
        row("laptop", "agent"),
    ];
    let mut world = World::new();
    world.continues_until_ready = 0;
    let page = (200, json!({"executors":rows}));
    world.pages.insert("/api/executors".into(), page);
    let fake = Fake::start(world);
    let client = fake.client();
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_ml-exp"));
    command.env_clear().env("HOME", home);
    #[cfg(windows)]
    command.env("SystemRoot", std::env::var_os("SystemRoot").unwrap());
    command
        .current_dir(home.join("source"))
        .env("ML_EXPD_API_TOKEN", "synthetic-token")
        .args(["--url", client.base_url(), "submit", "train"]);
    if let Some(file) = file {
        let path = home.join("experiment.json");
        std::fs::write(&path, file.to_string()).unwrap();
        command.arg("--file").arg(path);
    }
    let output = command.args(args).output().unwrap();
    let text = String::from_utf8_lossy(&output.stderr).into_owned();
    if !output.status.success() {
        assert_eq!(fake.mutations(), 0, "{text}");
        return (None, text);
    }
    (Some(fake.prepared_request()["run"].clone()), text)
}
fn sent(repository: &str, file: Option<Value>, args: &[&str]) -> (Value, String) {
    let (run, text) = submitted(repository, file, args);
    (run.unwrap_or_else(|| panic!("{text}")), text)
}

#[test]
fn the_experiment_file_comes_before_the_repository_and_after_the_command_line() {
    let file = json!({"run":{"executor":"pai","command":["python","train.py"],
        "resources":{"gpus":1},"walltime_seconds":600,"retry_on_preempt":2,"env":{"A":"file"},
        "wandb":{"mirror":"off"},"display":{"loss":{"publish":true}}}});
    let args = ["--env", "C=line", "--", "--lr", "1"];
    let (run, text) = sent(REPOSITORY, Some(file), &args);
    assert_eq!(run["executor"], "pai");
    assert_eq!(run["command"], json!(["python", "train.py", "--lr", "1"]));
    // The CPUs come from the GPU count, and the memory from the section of this executor.
    let resources = json!({"gpus":1,"cpus":8,"memory_gb":16});
    assert_eq!(run["resources"], resources);
    assert_eq!(run["walltime_seconds"], 600);
    assert_eq!(run["retry_on_preempt"], 2);
    assert_eq!(run["env"], json!({"A":"file","B":"repository","C":"line"}));
    assert_eq!(run["wandb"]["mirror"], "off");
    assert_eq!(run["display"]["loss"]["publish"], true);
    // What the file leaves out still comes from the repository.
    assert_eq!(run["display"]["accuracy"]["publish"], false);
    assert_eq!(run["wandb"]["project"], "shared");
    assert_eq!(run["scheduling"]["priority"], 3);
    // These have no room beside one GPU and ten minutes.
    for name in [
        "min_gpus",
        "fallback_timeout_seconds",
        "drain_grace_seconds",
    ] {
        assert_eq!(run[name], Value::Null, "{name}");
    }
    let note = text
        .lines()
        .find(|line| line.contains("--file comes before ml-exp.toml"))
        .unwrap_or_else(|| panic!("{text}"));
    for name in ["executor", "gpus", "time", "command", "env", "wandb_mirror"] {
        assert!(note.contains(name), "{note}");
    }
    assert!(!note.contains("priority"), "{note}");
}

#[test]
fn without_a_file_the_repository_decides_as_before() {
    let (run, text) = sent(REPOSITORY, None, &["--cpus", "16"]);
    assert_eq!(run["executor"], "large");
    assert_eq!(run["command"], json!(["python", "from-the-repository.py"]));
    let resources = json!({"gpus":8,"cpus":16,"memory_gb":256});
    assert_eq!(run["resources"], resources);
    assert_eq!(run["walltime_seconds"], 43200);
    assert_eq!(run["min_gpus"], 4);
    assert_eq!(run["fallback_timeout_seconds"], 300);
    assert_eq!(run["drain_grace_seconds"], 600);
    assert_eq!(run["env"], json!({"A":"repository","B":"repository"}));
    let wandb = json!({"enabled":true,"project":"shared","mirror":"always"});
    assert_eq!(run["wandb"], wandb);
    assert!(!text.contains("--file"), "{text}");
}

#[test]
fn the_default_mirror_fills_only_what_the_file_leaves_open() {
    let repository = "project = \"demo\"\nexecutor = \"pai\"\ngpus = 1\ntime = \"1h\"\n";
    let cases: [(Value, &[&str], Value); 5] = [
        (json!({}), &[], json!("on_metric")),
        (json!({"mirror":"always"}), &[], json!("always")),
        (json!({"mirror":"off"}), &[], json!("off")),
        (json!({"enabled":false}), &[], Value::Null),
        (
            json!({"mirror":"off"}),
            &["--tracking", "wandb"],
            json!("on_metric"),
        ),
    ];
    for (wandb, args, mirror) in cases {
        let file = json!({"run":{"command":["python","train.py"],"wandb":wandb}});
        let (run, _) = sent(repository, Some(file), args);
        assert_eq!(run["wandb"]["mirror"], mirror, "{wandb} {args:?}");
    }
}

#[test]
fn wandb_follows_the_command_line_and_the_file_with_the_names_of_the_repository() {
    let file = |enabled: bool| Some(json!({"run":{"wandb":{"enabled":enabled}}}));
    let (run, _) = sent(REPOSITORY, file(false), &["--tracking", "wandb"]);
    let wandb = json!({"enabled":true,"project":"shared","mirror":"always"});
    assert_eq!(run["wandb"], wandb);
    let off = REPOSITORY.replace("\"always\"", "\"off\"");
    let (run, text) = sent(&off, file(true), &[]);
    let wandb = json!({"enabled":true,"project":"shared","mirror":"on_metric"});
    assert_eq!(run["wandb"], wandb);
    assert!(text.contains("not used: wandb_mirror"), "{text}");
}

#[test]
fn a_zero_or_a_direct_launcher_on_the_command_line_replaces_the_value_of_the_file() {
    let repository = "project = \"demo\"\ngpus = 1\ntime = \"1h\"\n";
    let file = json!({"run":{"executor":"cluster","command":["python","train.py"],
        "max_continuations":3,"retry_on_preempt":2,"torchrun":true}});
    let args = "--max-continuations 0 --retry-on-preempt 0 --launcher direct";
    let args = args.split(' ').collect::<Vec<_>>();
    let (run, text) = sent(repository, Some(file), &args);
    assert_eq!(run["max_continuations"], 0);
    assert_eq!(run["retry_on_preempt"], 0);
    assert_eq!(run["torchrun"], false);
    assert!(!text.contains("PAI executor"), "{text}");
}

#[test]
fn a_note_about_every_run_of_a_batch_is_printed_once() {
    let files = Files::new();
    let path = files.root.path().join("batch.json");
    // The last Run is refused, so that nothing is sent.
    let runs = json!({"runs":[{"name":"a"},{"name":"b"},{"name":"c","min_gpus":9}]});
    std::fs::write(&path, runs.to_string()).unwrap();
    let file = json!({"run":{"resources":{"gpus":1},"walltime_seconds":3600}});
    let args = ["--batch", path.to_str().unwrap()];
    let (run, text) = submitted(REPOSITORY, Some(file), &args);
    assert!(run.is_none() && text.contains("--min-gpus (9)"), "{text}");
    let notes = text.matches("omitting ml-exp.toml min_gpus").count();
    assert_eq!(notes, 1, "{text}");
}

#[test]
fn options_that_only_pai_follows_are_refused_or_named_elsewhere() {
    let repository = r#"
project = "demo"
gpus = 1
time = "1h"
command = ["python", "train.py"]
max_continuations = 3
retry_on_preempt = 5
"#;
    for executor in ["cluster", "laptop"] {
        let on = ["--executor", executor];
        let (run, text) = sent(repository, None, &on);
        assert_eq!(run["max_continuations"], 3);
        let note = format!("{executor} is not a PAI executor and ignores max_continuations, retry");
        assert!(text.contains(&note), "{text}");
        for (option, value) in [
            ("--max-continuations", "2"),
            ("--total-time", "3h"),
            ("--target-gpus", "8"),
        ] {
            let args = [&on[..], &[option, value]].concat();
            let (run, text) = submitted(repository, None, &args);
            assert!(run.is_none() && text.contains(option), "{text}");
        }
    }
    let args = ["--executor", "pai", "--max-continuations", "2"];
    let (run, text) = sent(repository, None, &args);
    assert_eq!(run["max_continuations"], 2);
    assert!(!text.contains("PAI executor"), "{text}");
}
