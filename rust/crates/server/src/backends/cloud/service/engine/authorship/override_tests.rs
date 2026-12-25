use super::*;

#[test]
fn apply_command_overrides_replaces_existing_and_appends_new_tokens() {
    let mut cmd = vec![
        "python".to_owned(),
        "-m".to_owned(),
        "src.train".to_owned(),
        "--config".to_owned(),
        "configs/350m.yaml".to_owned(),
        "train.micro_batch_size=8".to_owned(),
        "--lr=0.0003".to_owned(),
    ];
    let mut params = serde_json::Map::new();
    apply_command_overrides(
        &mut cmd,
        &mut params,
        &[
            "train.micro_batch_size=16".to_owned(),
            "lr=0.0001".to_owned(),
            "model.use_l2_kernel=true".to_owned(),
        ],
    )
    .unwrap();
    assert_eq!(
        cmd,
        vec![
            "python",
            "-m",
            "src.train",
            "--config",
            "configs/350m.yaml",
            "train.micro_batch_size=16",
            "--lr=0.0001",
            "model.use_l2_kernel=true",
        ]
    );
    assert_eq!(params["train.micro_batch_size"], json!(16));
    assert_eq!(params["model.use_l2_kernel"], json!(true));
}

#[test]
fn an_inline_script_takes_an_override_only_when_it_passes_its_arguments_on() {
    let apply = |command: &[&str]| {
        let mut command: Vec<String> = command.iter().map(|&word| word.to_owned()).collect();
        let overrides = ["lr=2".to_owned()];
        let result = apply_command_overrides(&mut command, &mut serde_json::Map::new(), &overrides);
        result.map(|()| command.last().unwrap().clone())
    };
    let refused = Err(INLINE_SCRIPT);
    assert_eq!(apply(&["bash", "-lc", "python train.py lr=1"]), refused);
    assert_eq!(apply(&["/bin/sh", "-c", "lr=1 python train.py"]), refused);
    let strict = ["bash", "-eo", "pipefail", "-c", "python train.py", "train"];
    assert_eq!(apply(&strict), refused);
    let added = Ok("lr=2".to_owned());
    assert_eq!(
        apply(&["bash", "-c", "python train.py \"$@\"", "train"]),
        added
    );
    assert_eq!(
        apply(&["bash", "-c", "python \"$@\"", "train", "lr=1"]),
        added
    );
    assert_eq!(apply(&["bash", "run.sh"]), added);
    assert_eq!(apply(&["python", "-c", "import train"]), added);
}
