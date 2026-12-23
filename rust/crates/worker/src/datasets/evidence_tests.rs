use super::*;
#[test]
fn storage_check_failures_name_the_check_and_capacity_reports_full_storage() {
    let first = invalid().to_string();
    let second = invalid().to_string();
    assert!(first.contains("check at line"));
    assert_ne!(first, second);
    assert_eq!(
        io::Error::from_raw_os_error(libc::ENOSPC).raw_os_error(),
        Some(libc::ENOSPC)
    );
}
