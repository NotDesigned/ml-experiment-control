use super::*;
use std::{
    io::{BufRead, BufReader, Write},
    net::TcpListener,
};

const FIRST: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<ListBucketResult>\n  <Name>bucket</Name>\n  <Prefix>public%2Fdatasets%2F</Prefix>\n  <MaxKeys>1000</MaxKeys>\n  <Delimiter>%2F</Delimiter>\n  <EncodingType>url</EncodingType>\n  <IsTruncated>true</IsTruncated>\n  <NextContinuationToken>CiFwdWI-</NextContinuationToken>\n  <Contents>\n    <Key>public%2Fdatasets%2F</Key>\n    <LastModified>2026-10-23T01:07:53.000Z</LastModified>\n    <Size>0</Size>\n  </Contents>\n  <Contents>\n    <Key>public%2Fdatasets%2Fa%26b+c%3C%E9%83%A8.txt</Key>\n    <LastModified>2026-10-23T01:07:54.000Z</LastModified>\n    <Size>1024</Size>\n  </Contents>\n  <CommonPrefixes>\n    <Prefix>public%2Fdatasets%2FNemotron-CC-v2.1%2F</Prefix>\n  </CommonPrefixes>\n</ListBucketResult>";
const LAST: &str = "<ListBucketResult><Prefix>public%2Fdatasets%2F</Prefix><IsTruncated>false</IsTruncated><CommonPrefixes><Prefix>public%2Fdatasets%2Ffineweb-edu%2F</Prefix></CommonPrefixes></ListBucketResult>";
const DENIED: &str = "<Error><Code>AccessDenied</Code></Error>";

fn store(origin: Option<String>, token: Option<&str>) -> (tempfile::TempDir, Store) {
    let temp = tempfile::tempdir().unwrap();
    let credentials = temp.path().join("credentials");
    let secret = serde_json::json!({"access_key_id":"id","access_key_secret":"secret","security_token":token});
    ml_exp_io::write_atomic(&credentials, secret.to_string().as_bytes(), true).unwrap();
    let mut store = Store::open(Settings {
        provider: ObjectProvider::Oss,
        endpoint: "oss-us-southeast-1.aliyuncs.com".into(),
        bucket: "bucket".into(),
        prefix: "users/alice/ml-expd/".into(),
        credentials_file: credentials,
        region: None,
        path_style: false,
    })
    .unwrap();
    if let Some(origin) = origin {
        store.redirect_for_tests(origin);
    }
    (temp, store)
}

/// Answers each request in turn and returns its request line and headers.
fn serve(replies: Vec<(u16, &'static str)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let served = std::thread::spawn(move || {
        replies
            .into_iter()
            .map(|(status, body)| {
                let (mut socket, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(socket.try_clone().unwrap());
                let mut request = String::new();
                while !request.ends_with("\r\n\r\n") {
                    assert_ne!(reader.read_line(&mut request).unwrap(), 0);
                }
                write!(
                    socket,
                    "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                request
            })
            .collect()
    });
    (origin, served)
}

/// Both signatures were computed by a second implementation that the live bucket accepts.
#[test]
fn the_v4_signature_matches_an_independent_one() {
    let now = time::OffsetDateTime::parse(
        "2026-12-25T03:04:05Z",
        &time::format_description::well_known::Rfc3339,
    )
    .unwrap();
    let query =
        "delimiter=%2F&encoding-type=url&list-type=2&max-keys=1000&prefix=public%2Fdatasets%2F";
    for (token, signature) in [
        (
            None,
            "6cb7211e9e382d6729c24e2cb504c5f0634078ee1e45b735e06691bacce11e45",
        ),
        (
            Some("sts"),
            "f19d7071a498d608addf945ae87e23c3864850e15f031705cd988164219ce1d3",
        ),
    ] {
        let (_temp, store) = store(None, token);
        let headers = store.signed_v4("us-southeast-1", query, now).unwrap();
        assert_eq!(headers["x-oss-date"], "20261225T030405Z");
        assert_eq!(
            headers["authorization"],
            format!(
                "OSS4-HMAC-SHA256 Credential=id/20261225/us-southeast-1/oss/aliyun_v4_request,Signature={signature}"
            )
        );
        assert_eq!(
            headers.get("x-oss-security-token").map(String::as_str),
            token
        );
    }
}

#[test]
fn a_directory_is_listed_page_by_page_with_its_real_names() {
    let (origin, served) = serve(vec![(200, FIRST), (200, LAST)]);
    let (_temp, store) = store(Some(origin), None);
    let first = store.list("public/datasets/", None).unwrap();
    assert_eq!(first.directories, ["Nemotron-CC-v2.1/"]);
    assert_eq!(
        first.files,
        [File {
            name: "a&b c<部.txt".into(),
            bytes: 1024,
            modified: "2026-10-23T01:07:54.000Z".into()
        }]
    );
    let last = store
        .list("public/datasets/", first.next.as_deref())
        .unwrap();
    assert_eq!(last.directories, ["fineweb-edu/"]);
    assert_eq!((last.files.len(), last.next), (0, None));
    let requests = served.join().unwrap();
    assert!(requests[0].starts_with(
        "GET /?delimiter=%2F&encoding-type=url&list-type=2&max-keys=1000&prefix=public%2Fdatasets%2F HTTP/1.1"
    ));
    assert!(requests[1].starts_with("GET /?continuation-token=CiFwdWI-&delimiter=%2F&"));
    assert!(
        requests
            .iter()
            .all(|request| request.contains("authorization: OSS4-HMAC-SHA256 Credential=id/"))
    );
}

#[test]
fn nothing_is_asked_outside_the_approved_directories() {
    // Nobody listens here, so a request would fail in another way than these do.
    let (_temp, store) = store(None, None);
    assert_eq!(
        store.listing_roots().unwrap(),
        ["public/datasets/", "users/alice/datasets/"]
    );
    for (prefix, page) in [
        ("", None),
        ("public/models/", None),
        ("users/bob/datasets/", None),
        ("public/datasets/../models/", None),
        ("public/datasets/", Some("")),
        ("public/datasets/", Some("a\nb")),
    ] {
        assert!(store.list(prefix, page).is_err(), "{prefix}");
    }
}

#[test]
fn a_refusal_or_a_foreign_name_is_an_error_and_never_an_empty_directory() {
    for (status, body) in [
        (403, DENIED),
        (200, "<ListBucketResult></ListBucketResult>"),
        (
            200,
            "<ListBucketResult><IsTruncated>false</IsTruncated><CommonPrefixes><Prefix>users%2Fbob%2F</Prefix></CommonPrefixes></ListBucketResult>",
        ),
        (
            200,
            "<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>",
        ),
        (
            200,
            "<ListBucketResult><IsTruncated>false</IsTruncated><Contents>",
        ),
    ] {
        let (origin, served) = serve(vec![(status, body)]);
        let (_temp, store) = store(Some(origin), None);
        assert!(store.list("public/datasets/", None).is_err(), "{body}");
        served.join().unwrap();
    }
}
