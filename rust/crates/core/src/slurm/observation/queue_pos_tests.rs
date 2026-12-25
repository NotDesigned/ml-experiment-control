use super::*;

#[test]
fn partition_queue_position_ranks_priority_sorted_pending_jobs() {
    let job = JobId::parse("24827").unwrap();
    let out = "24810\n24820_[1-4]\n24827\n24899\n";
    assert_eq!(parse_partition_queue_position(out, &job), Some((3, 4)));
    // Other users' heterogeneous jobs and long arrays do not hide the position.
    let mixed = "24810+0\n24810+1\n24820_[1,3,5,7,9,...%2]\n24827\n";
    assert_eq!(parse_partition_queue_position(mixed, &job), Some((4, 4)));
    assert_eq!(
        parse_partition_queue_position("24810 name\n24827\n", &job),
        None
    );
    let missing = JobId::parse("99999").unwrap();
    assert_eq!(parse_partition_queue_position(out, &missing), None);
}
