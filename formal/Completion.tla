------------------------------ MODULE Completion ------------------------------
\* Only a Slurm batch job which may report success. Other scheduler exits omitted.
VARIABLES schedulerOK, worker, exhausted, display
vars == <<schedulerOK, worker, exhausted, display>>
Observe(done, result, expired) ==
    IF ~done THEN "Observing"
    ELSE CASE result = "Clean" -> "Succeeded"
           [] result = "Failed" -> "Failed"
           [] result = "Invalid" \/ expired -> "Unverified"
           [] OTHER -> "Finalizing"
Init == /\ schedulerOK = FALSE /\ worker = "Missing"
        /\ exhausted = FALSE /\ display = "Observing"
JobCompleted ==
    /\ ~schedulerOK /\ schedulerOK' = TRUE
    /\ display' = Observe(TRUE,worker,exhausted)
    /\ UNCHANGED <<worker,exhausted>>
Receive ==
    /\ worker = "Missing" /\ ~exhausted
    /\ worker' \in {"Clean","Failed","Invalid"}
    /\ display' = Observe(schedulerOK,worker',exhausted)
    /\ UNCHANGED <<schedulerOK,exhausted>>
GiveUp ==
    /\ schedulerOK /\ worker = "Missing" /\ ~exhausted
    /\ exhausted' = TRUE /\ display' = Observe(schedulerOK,worker,TRUE)
    /\ UNCHANGED <<schedulerOK,worker>>
End == /\ display \in {"Succeeded","Failed","Unverified"} /\ UNCHANGED vars
Next == JobCompleted \/ Receive \/ GiveUp \/ End
SuccessRequiresBoth == (display = "Succeeded") = (schedulerOK /\ worker = "Clean")
MissingStaysPending == (schedulerOK /\ worker = "Missing" /\ ~exhausted) => display = "Finalizing"
UnknownRemainsVisible == (schedulerOK /\ (exhausted \/ worker = "Invalid")) => display = "Unverified"
FailurePreserved == (schedulerOK /\ worker = "Failed") => display = "Failed"
=============================================================================
