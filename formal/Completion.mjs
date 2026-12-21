export const title = "Slurm completion and training receipts"
const receipts = {Clean: "Verified success", Failed: "Training failed", Invalid: "Invalid receipt"}
export function state(v) {
  if (v.schedulerOK) return v.display.toUpperCase()
  return v.worker === "Missing" ? "Awaiting both reports" : "Worker first · " + receipts[v.worker]
}
export const step = (action, from, to) => ({
  JobCompleted: "Scheduler reports completion", Receive: receipts[to.worker],
  GiveUp: "Exhaust collection budget", End: "End",
})[action]
export const group = v => v.schedulerOK ? v.display : "Observing"
export const colors = {
  Observing: "blue", Finalizing: "purple", Unverified: "orange", Succeeded: "teal", Failed: "pink",
}
