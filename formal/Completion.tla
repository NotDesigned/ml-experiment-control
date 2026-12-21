------------------------------ MODULE Completion ------------------------------
EXTENDS Naturals
\* One running batch job that eventually reports COMPLETED. Either report
\* can arrive first. A manual refresh can find a receipt after polling stops.
CONSTANT Limit
VARIABLES schedulerOK, worker, misses, display
vars == <<schedulerOK, worker, misses, display>>
Observe(done, result, n) ==
    IF ~done THEN "RUNNING"
    ELSE CASE result = "Clean" -> "SUCCEEDED"
           [] result = "Failed" -> "FAILED"
           [] result = "TimedOut" -> "TIMEOUT"
           [] result = "Cancelled" -> "CANCELLED"
           [] result = "Invalid" \/ n >= Limit -> "UNVERIFIED"
           [] OTHER -> "FINALIZING"
Init == /\ schedulerOK = FALSE /\ worker = "Missing"
        /\ misses = 0 /\ display = "RUNNING"
JobCompleted ==
    /\ ~schedulerOK /\ schedulerOK' = TRUE
    /\ display' = Observe(TRUE,worker,misses)
    /\ UNCHANGED <<worker,misses>>
Receive ==
    /\ worker = "Missing"
    /\ worker' \in {"Clean","Failed","Invalid","Cancelled","TimedOut"}
    /\ misses' = 0
    /\ display' = Observe(schedulerOK,worker',0)
    /\ UNCHANGED schedulerOK
Polling == worker = "Missing" /\ misses < Limit
WorkerMiss ==
    /\ Polling
    /\ misses' = IF schedulerOK THEN misses + 1 ELSE misses
    /\ display' = Observe(schedulerOK,worker,misses')
    /\ UNCHANGED <<schedulerOK,worker>>
Busy == Polling /\ UNCHANGED vars
HistoryError == Polling /\ UNCHANGED vars
End == schedulerOK /\ ~Polling /\ UNCHANGED vars
Next == JobCompleted \/ Receive \/ WorkerMiss \/ Busy \/ HistoryError \/ End
AwaitScheduler == ~schedulerOK => (display = "RUNNING" /\ misses = 0)
SuccessRequiresBoth == (display = "SUCCEEDED") = (schedulerOK /\ worker = "Clean")
MissingStaysPending == (schedulerOK /\ Polling) => display = "FINALIZING"
UnknownRemainsVisible == (schedulerOK /\ (misses >= Limit \/ worker = "Invalid")) => display = "UNVERIFIED"
FailurePreserved ==
    /\ (schedulerOK /\ worker = "Failed") => display = "FAILED"
    /\ (schedulerOK /\ worker = "TimedOut") => display = "TIMEOUT"
    /\ (schedulerOK /\ worker = "Cancelled") => display = "CANCELLED"
=============================================================================
