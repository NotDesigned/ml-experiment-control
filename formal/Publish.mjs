export const title = "Late evaluations and independent publishing progress"
const status = {
  Pending: "Reserved", Await: "Awaiting history", Flushed: "Session flushed",
  Matched: "Identity verified", Blocked: "Conflict",
}
export const state = v => ({
  Journal: v.last === 1 ? "Training ended" : "Evaluation arrived",
  "W&B": v.state === "Idle" ? (v.wb === v.last ? "Caught up" : "New row") : status[v.state],
  MLflow: v.transit ? "Awaiting reply" : v.mf === v.last ? "Caught up" : "New batch",
})
export const step = action => ({
  LateEval: "Append late evaluation", Reserve: "Reserve event", Send: "Send event",
  Unreadable: "History unavailable", ReadMatching: "Read matching history", Flush: "Flush session",
  StableMissing: "Confirmed absent", Conflict: "Identity conflict", Advance: "Advance verified cursor",
  SendBatch: "Send batch", LoseReply: "No response", Acknowledge: "Success response", Stay: "Idle",
})[action]
