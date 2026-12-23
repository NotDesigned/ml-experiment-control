use super::*;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use flate2::read::ZlibDecoder;
use ml_exp_core::cloud::{MAX_COMMAND_ARG_BYTES, shell_join};
use std::io::Read as _;

#[test]
fn large_inline_scripts_round_trip_with_cached_code() {
    for size in [28 * 1024, 85 * 1024, MAX_SCRIPT_BYTES] {
        let mut script = "# 'λ'\n".repeat(size / 7);
        script.push_str(&" ".repeat(size - script.len()));
        let source = format!("source.{}", "a".repeat(64));
        let cfg = json!({"script":script,"code_source_id":source,"mounted_runs":{}});
        let raw = cfg.to_string();
        assert_eq!(shell_join(&[raw]).is_err(), size > MAX_COMMAND_ARG_BYTES);
        let arg = exec_config_argument(cfg).unwrap();
        assert!(shell_join(std::slice::from_ref(&arg)).is_ok());
        assert!(pai_exec_command(arg.clone()).is_ok());
        let packed: Value = serde_json::from_str(&arg).unwrap();
        assert_eq!(packed["code_source_id"], source);
        assert!(packed["script"].is_null());
        let bytes = STANDARD
            .decode(packed["script_zlib"].as_str().unwrap())
            .unwrap();
        let mut decoded = String::new();
        ZlibDecoder::new(bytes.as_slice())
            .read_to_string(&mut decoded)
            .unwrap();
        assert_eq!(decoded, script);
    }
}

#[test]
fn packed_script_can_fit_one_argument_but_exceed_the_pai_command_budget() {
    let mut state = 1_u32;
    let bytes: Vec<u8> = (0..30 * 1024)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect();
    let mut script = format!("#{}", STANDARD.encode(bytes));
    script.push_str(&" ".repeat(85 * 1024 - script.len()));
    let arg = exec_config_argument(json!({"script":script})).unwrap();
    assert!(arg.contains("script_zlib"));
    assert!(arg.len() < MAX_COMMAND_ARG_BYTES);
    let err = pai_exec_command(arg).unwrap_err();
    assert_eq!(err.code, "EXEC_CONFIG_TOO_LARGE");
    assert_eq!(err.http_status, Some(422));
    assert!(!err.uncertain);
}

#[test]
fn user_command_boundary_includes_launcher_and_shell_quoting() {
    let mut cfg = json!({"script":null,"env":{"DATA":"λ'"}});
    let initial = pai_exec_command(exec_config_argument(cfg.clone()).unwrap()).unwrap();
    let remaining = 32 * 1024 - shell_join(&initial).unwrap().len();
    let padding = "x".repeat(remaining);
    cfg["env"]["DATA"] = json!(format!("λ'{padding}"));
    let command = pai_exec_command(exec_config_argument(cfg.clone()).unwrap()).unwrap();
    assert_eq!(shell_join(&command).unwrap().len(), 32 * 1024);
    cfg["env"]["DATA"] = json!(format!("λ'{padding}x"));
    let arg = exec_config_argument(cfg).unwrap();
    assert!(arg.len() < 32 * 1024);
    let err = pai_exec_command(arg).unwrap_err();
    assert_eq!(err.code, "EXEC_CONFIG_TOO_LARGE");
    assert_eq!(err.http_status, Some(422));
}

#[test]
fn code_metadata_counts_toward_the_argument_limit() {
    let mut cfg = json!({"script":"#", "env":{"DATA":""}});
    let remaining = MAX_COMMAND_ARG_BYTES - cfg.to_string().len();
    cfg["env"]["DATA"] = json!("x".repeat(remaining));
    assert_eq!(exec_config_argument(cfg.clone()).unwrap(), cfg.to_string());
    cfg["code_source_id"] = json!(format!("source.{}", "b".repeat(64)));
    let err = exec_config_argument(cfg).unwrap_err();
    assert_eq!(err.code, "EXEC_CONFIG_TOO_LARGE");
    assert_eq!(err.http_status, Some(422));
}
