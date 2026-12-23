use super::*;

#[test]
fn partition_queue_position_ranks_priority_sorted_pending_jobs() {
    let job = JobId::parse("24827").unwrap();
    let out = "24810\n24820_[1-4]\n24827\n24899\n";
    assert_eq!(parse_partition_queue_position(out, &job), Some((3, 4)));
    let missing = JobId::parse("99999").unwrap();
    assert_eq!(parse_partition_queue_position(out, &missing), None);
}
