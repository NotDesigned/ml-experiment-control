------------------------------ MODULE Dispatch -------------------------------
EXTENDS Naturals
CONSTANT Legacy
VARIABLES phase, ready, armed, invalid, claim, sends, job
vars == <<phase, ready, armed, invalid, claim, sends, job>>
Init == /\ phase = "Preparing"
        /\ armed = TRUE
        /\ ready = FALSE /\ invalid = FALSE
        /\ claim = FALSE /\ sends = 0 /\ job = FALSE

\* Existing preparations survive upgrades. A new request can fail earlier.
PreflightReject ==
    /\ ~Legacy /\ phase = "Preparing"
    /\ phase' = "Rejected" /\ invalid' = TRUE /\ armed' = FALSE
    /\ UNCHANGED <<ready, claim, sends, job>>
ImageReady ==
    /\ phase = "Preparing"
    /\ phase' = IF Legacy THEN "LooksBusy" ELSE "Awaiting"
    /\ ready' = TRUE
    /\ UNCHANGED <<armed, invalid, claim, sends, job>>
Pending == phase \in {"LooksBusy", "Awaiting", "Delayed", "Loop"}
Busy ==
    /\ Pending /\ ~invalid
    /\ phase' = "Delayed"
    /\ UNCHANGED <<ready, armed, invalid, claim, sends, job>>
BadSource ==
    /\ Pending /\ armed
    /\ invalid' = TRUE /\ armed' = Legacy
    /\ phase' = IF Legacy THEN "Loop" ELSE "Rejected"
    /\ UNCHANGED <<ready, claim, sends, job>>
Acquire ==
    /\ Pending /\ armed /\ ~invalid /\ ~claim
    /\ phase' = "Claimed" /\ claim' = TRUE /\ armed' = FALSE
    /\ UNCHANGED <<ready, invalid, sends, job>>
Send ==
    /\ phase = "Claimed"
    /\ phase' = "Sent" /\ sends' = sends + 1
    /\ UNCHANGED <<ready, armed, invalid, claim, job>>
LostReply ==
    /\ phase = "Sent"
    /\ phase' = "Uncertain"
    /\ UNCHANGED <<ready, armed, invalid, claim, sends, job>>
Confirmed ==
    /\ phase \in {"Sent","Uncertain"}
    /\ phase' = "Bound" /\ job' = TRUE
    /\ UNCHANGED <<ready, armed, invalid, claim, sends>>
WaitEvidence == /\ phase = "Uncertain" /\ UNCHANGED vars
End == /\ phase \in {"Bound","Rejected"} /\ UNCHANGED vars
Next == PreflightReject \/ ImageReady \/ Busy \/ BadSource \/ Acquire \/ Send
        \/ LostReply \/ Confirmed \/ WaitEvidence \/ End
PermanentStopsRetry == ~(invalid /\ armed)
ReadyShownAccurately == ready => phase \notin {"LooksBusy", "Loop"}
OneDispatch == sends <= 1
NoBadMount == invalid => sends = 0
ReceiptBindsClaim == job => (ready /\ claim /\ sends = 1)
=============================================================================
