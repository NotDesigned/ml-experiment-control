export const title = "Cross-storage checkpoint restore"
const labels = {
  Requested: "Archive requested", Registered: "Manifest registered", Retry: "Parts retained",
  Uploading: "Writing immutable parts", Checking: "Verifying parts and file",
  Sealed: "Receipt persisted", Restoring: "Restoring on target", Ready: "Target verified",
  Blocked: "Launch blocked", Started: "Evaluation started",
}
export const state = v => labels[v.phase]
export const step = action => ({
  Register: "Scan configured files", Begin: "Use registered manifest", Write: "Write part",
  Interrupt: "Timeout or restart", Check: "All parts written", ComparePart: "Verify part",
  CompareFile: "Verify file", Seal: "All checks match", Choose: "Select checkpoint ID",
  RestoreOK: "Target digest matches", Corrupt: "Digest mismatch", Launch: "Run command", End: "End",
})[action]
export const group = v => v.phase === "Blocked" ? "blocked" :
  v.targetOK ? "ready" : v.receipt ? "verified" : "pending"
export const colors = {blocked: "pink", ready: "teal", verified: "purple", pending: "blue"}
