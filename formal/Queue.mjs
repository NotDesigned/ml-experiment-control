export const title = "Automatic and requested checkpoint uploads"
export function state(v) {
  if (v.manual === "Absent") return v.auto === "Free" ? "Idle" : "Automatic upload busy"
  if (v.manual === "Queued") return v.auto === "Free" ? "Queued" : "Queued during upload"
  return {Working: "Archiving", Done: "Archived", Unseen: "Awaiting recovery"}[v.manual]
}
export const step = action => ({
  AutoBusy: "Start automatic upload", Release: "Free uploader", Request: "Persist request",
  Take: "Claim request", Repeat: "Repeat request", Restart: "Restart", Discover: "Recover request",
  Finish: "Record receipt", Retry: "Retry after backoff", End: "End",
})[action]
