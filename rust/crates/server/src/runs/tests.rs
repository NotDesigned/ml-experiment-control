use super::*;

#[test]
fn only_a_slurm_refresh_reports_an_uncertain_sample_instead_of_an_uncertain_effect() {
    let refreshed = slurm_failure(true, slurm::Error::Uncertain);
    assert_eq!(
        (refreshed.status, refreshed.code),
        (503, "WORKER_OBSERVATION_CACHE_UNCERTAIN")
    );
    let effect = slurm_failure(false, slurm::Error::Uncertain);
    let public = Error::from(slurm::Error::Uncertain);
    assert_eq!((effect.status, effect.code), (public.status, public.code));
    let other = slurm_failure(true, slurm::Error::Busy);
    assert_eq!((other.status, other.code), (503, "SUBMISSION_BUSY"));
}

fn answer(result: Result<Owner, Error>) -> (u16, &'static str) {
    let error = result.err().unwrap();
    (error.status, error.code)
}
#[test]
fn an_absent_owner_answers_501_and_an_action_with_no_owner_is_unknown() {
    for (kind, expected) in [
        (ActionKind::Cloud, (501, "CLOUD_NOT_CONFIGURED")),
        (ActionKind::Slurm, (501, "SUBMISSION_NOT_CONFIGURED")),
        (ActionKind::Other, (404, "UNKNOWN_SUBMISSION")),
    ] {
        assert_eq!(answer(Owner::of_action_kind(kind, None, None)), expected);
    }
    for (kind, expected) in [
        (RunKind::Cloud, (501, "CLOUD_NOT_CONFIGURED")),
        (RunKind::Slurm, (501, "SUBMISSION_NOT_CONFIGURED")),
        (RunKind::Local, (501, "SUBMISSION_NOT_CONFIGURED")),
        (RunKind::Authored, (501, "SUBMISSION_NOT_CONFIGURED")),
    ] {
        assert_eq!(answer(Owner::of_kind(kind, None, None)), expected);
    }
    assert_eq!(
        answer(Owner::of_action(None, None, "action-1111111111111111")),
        (501, "SUBMISSION_NOT_CONFIGURED")
    );
}
