export const title = "Submitting a prepared run"
const labels = {
  Preparing: "Preparing environment", LooksBusy: "Ready but shown as building",
  Loop: "Rejected but still shown as building", Awaiting: "Awaiting submission",
  Delayed: "Retry pending", Rejected: "Rejected", Claimed: "Claim persisted",
  Sent: "Awaiting scheduler reply", Uncertain: "Checking original request", Bound: "Job bound",
}
export const state = v => labels[v.phase]
export const step = (action, from) => ({
  PreflightReject: "Invalid mount", ImageReady: "Image available", Busy: "Temporarily busy",
  BadSource: "Invalid source", Acquire: "Persist claim", Send: "Submit once",
  LostReply: "Reply lost", Confirmed: from.phase === "Sent" ? "Receipt" : "Found original job",
  WaitEvidence: "Wait for evidence", End: "End",
})[action]
export const group = v => v.job ? "bound" : v.invalid ? "invalid" : v.claim ? "claimed" : "waiting"
export const colors = {bound: "teal", invalid: "pink", claimed: "purple", waiting: "blue"}
