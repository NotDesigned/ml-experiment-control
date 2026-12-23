use super::*;

#[test]
fn planning_token_files_is_pure_and_scope_is_checked_before_io() {
    let missing = PathBuf::from("/deliberately-missing/native-token");
    let settings =
        Settings::from_token_reference("https://example.invalid/ml-expd/", missing.clone())
            .unwrap();
    let plan = settings.resolve(None, None, None).unwrap();
    assert_eq!(plan.base_url, "https://example.invalid/ml-expd");
    assert!(matches!(plan.token_source, TokenSource::File(path) if path == missing));
    assert!(matches!(
        settings.resolve(Some("https://other.invalid"), None, None),
        Err(Error::CredentialScope)
    ));
    let plan = settings
        .resolve(
            Some("https://other.invalid"),
            None,
            Some(Path::new("explicit-environment-token")),
        )
        .unwrap();
    assert_eq!(plan.base_url, "https://other.invalid");
    assert!(
        matches!(plan.token_source, TokenSource::File(path) if path == Path::new("explicit-environment-token"))
    );
}

#[test]
fn environment_precedence_is_explicit() {
    let (settings, plan) = synthetic_connection();
    assert_environment_precedence(settings, plan);
}

pub(crate) fn synthetic_connection() -> (Settings, ConnectionPlan) {
    let settings =
        Settings::from_token_reference("https://example.invalid", "saved-token".into()).unwrap();
    let plan = settings.resolve(None, None, None).unwrap();
    (settings, plan)
}

fn assert_environment_precedence(settings: Settings, plan: ConnectionPlan) {
    assert!(
        matches!(plan.token_source, TokenSource::File(path) if path == Path::new("saved-token"))
    );
    let plan = settings
        .resolve(
            Some("https://other.invalid"),
            Some("explicit-test-secret"),
            None,
        )
        .unwrap();
    assert!(
        matches!(plan.token_source, TokenSource::Inline(token) if token == "explicit-test-secret")
    );
    assert!(matches!(
        settings.resolve(None, Some("a"), Some(Path::new("ignored"))),
        Err(Error::Token)
    ));
    assert!(matches!(
        settings.resolve(None, Some("bad\r\nheader"), None),
        Err(Error::Token)
    ));
    assert!(matches!(
        Settings::default().resolve(Some("https://example.invalid"), None, None),
        Err(Error::Token)
    ));
}

#[test]
fn private_json_rejects_unbound_references_inline_tokens_and_unknown_fields() {
    for bytes in [
        br#"{"token_file":"private-token"}"#.as_slice(),
        br#"{"url":"https://example.invalid","token":"test-secret"}"#,
        br#"{"url":"https://example.invalid","unknown":true}"#,
        b"not JSON",
    ] {
        assert!(Settings::from_json(bytes).is_err());
    }
}

#[test]
fn url_and_api_path_validation_preserve_prefix_and_loopback_only_http() {
    for value in [
        "http://example.invalid",
        "https://u:p@example.invalid",
        "https://@example.invalid",
        "https://example.invalid?token=x",
        "https://example.invalid/#x",
        "https://example.invalid/white space",
        "https://example.invalid/\n",
        "file:///private/token",
    ] {
        assert!(normalize_url(value).is_err(), "{value:?}");
    }
    for value in [
        "http://localhost:1234",
        "http://127.0.0.1:1234/ml-expd",
        "http://[::1]:1234/ml-expd",
        "https://example.invalid/ml-expd",
    ] {
        assert!(normalize_url(value).is_ok(), "{value:?}");
    }
    for path in [
        "/outside",
        "//other.invalid/api/health",
        "/api/../../outside",
        "/api/%2e%2e/outside",
        "/api/health#fragment",
        "/api/health\\outside",
        "/api/health\0",
        "/api/heal\nth",
        "/api/health?limit=1\r\n",
        "/api/health\u{7f}",
    ] {
        assert!(api_url("https://example.invalid/ml-expd", path).is_err());
    }
    assert_eq!(
        api_url("https://example.invalid/ml-expd/", "/api/metrics?limit=1")
            .unwrap()
            .as_str(),
        "https://example.invalid/ml-expd/api/metrics?limit=1"
    );
}

#[test]
fn default_configuration_path_is_under_the_client_directory() {
    assert_eq!(
        default_config_path(None, Some(Path::new("/home/researcher"))),
        Path::new("/home/researcher/.config/ml-exp/client.json")
    );
    assert_eq!(
        default_config_path(
            Some(Path::new("/private/config")),
            Some(Path::new("ignored"))
        ),
        Path::new("/private/config/ml-exp/client.json")
    );
}

#[test]
fn proxy_validation_redaction_and_precedence() {
    for ok in [
        "http://127.0.0.1:7897",
        "https://proxy.example.invalid:8443/",
        "socks5://127.0.0.1:1080",
        "socks5h://alice:s3cr3t@127.0.0.1:7897",
    ] {
        assert!(validate_proxy_url(ok).is_ok(), "{ok:?}");
    }
    for bad in [
        "",
        "ftp://127.0.0.1:21",
        "http://127.0.0.1:7897/path",
        "http://127.0.0.1:7897?a=1",
        "http://127.0.0.1:7897#frag",
        "http://127.0.0.1:7897\n",
        "not-a-url",
    ] {
        assert!(validate_proxy_url(bad).is_err(), "{bad:?}");
    }
    assert_eq!(
        redact_proxy_url("http://alice:top-secret@127.0.0.1:7897"),
        "http://alice:***@127.0.0.1:7897"
    );
    assert_eq!(
        redact_proxy_url("socks5h://tokenonly@127.0.0.1:7897"),
        "socks5h://***@127.0.0.1:7897"
    );
    assert!(
        !format!(
            "{:?}",
            ProxyPolicy::Explicit("http://alice:top-secret@127.0.0.1:7897".into())
        )
        .contains("top-secret")
    );

    let mut settings = Settings::default();
    assert_eq!(
        settings.resolve_proxy(None, None).unwrap(),
        ProxyPolicy::Direct
    );
    settings.use_system_proxy = true;
    assert_eq!(
        settings.resolve_proxy(None, None).unwrap(),
        ProxyPolicy::System
    );
    assert_eq!(
        settings.resolve_proxy(None, Some(false)).unwrap(),
        ProxyPolicy::Direct
    );
    settings.proxy = Some("socks5h://alice:top-secret@127.0.0.1:7897".into());
    assert_eq!(
        settings.resolve_proxy(None, None).unwrap(),
        ProxyPolicy::Explicit("socks5h://alice:top-secret@127.0.0.1:7897".into())
    );
    assert_eq!(
        settings.resolve_proxy(None, Some(true)).unwrap(),
        ProxyPolicy::System
    );
    assert_eq!(
        settings.resolve_proxy(Some("direct"), Some(true)).unwrap(),
        ProxyPolicy::Direct
    );
    assert_eq!(
        settings.resolve_proxy(Some("system"), Some(false)).unwrap(),
        ProxyPolicy::System
    );
    let public = settings.public();
    assert_eq!(public["proxy"], "socks5h://alice:***@127.0.0.1:7897");
    assert_eq!(public["use_system_proxy"], true);
    assert!(!public.to_string().contains("top-secret"));
}
