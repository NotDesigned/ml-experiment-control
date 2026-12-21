export const title = "Slurm completion and training receipts"
const receipts = {
  Clean: "Verified success", Failed: "Training failed", Invalid: "Invalid receipt",
  TimedOut: "Training timed out", Cancelled: "Training cancelled",
}
export function state(v) {
  if (!v.schedulerOK) return v.worker === "Missing" ? "Running" : "Worker first · " + receipts[v.worker]
  return v.worker === "Missing" ? v.display + " · misses " + v.misses : v.display
}
export const step = (action, from, to) => ({
  JobCompleted: "Scheduler reports completion", Receive: receipts[to.worker],
  WorkerMiss: "No final receipt", Busy: "Lock busy", HistoryError: "History unavailable", End: "Stop polling",
})[action]
export const group = v => v.display
export const colors = {
  RUNNING: "blue", FINALIZING: "purple", UNVERIFIED: "orange", SUCCEEDED: "teal",
  FAILED: "pink", TIMEOUT: "orange", CANCELLED: "pink",
}
