export const title = "Automatic cleanup of Slurm attempt state"
const labels = {
  Local: "Keep state", Delay: "Retention period", Due: "Due", Locked: "Exclusive claim",
  Inventory: "Inspect directory", Protected: "Preserve unknown content", Removed: "State removed",
}
export const state = v => (v.eligible ? labels[v.phase] : "Automatic cleanup disabled") +
  (v.reader ? " · active reader" : "")
export const step = action => ({
  OpenReader: "Register reader", CloseReader: "Release reader", Ready: "Receipts complete",
  WaitElapsed: "Delay elapsed", Claim: "Claim without readers", OSSFail: "Recheck failed",
  OSSOK: "Archive verified", UnknownFile: "Unknown file", RemoveExact: "Remove exact manifest",
  Observe: "Keep state",
})[action]
