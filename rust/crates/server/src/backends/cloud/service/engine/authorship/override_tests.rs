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
