------------------------------- MODULE Publish -------------------------------
EXTENDS Naturals
\* The training log is closed. One late evaluation can still be appended.
\* Each sink has a single-row window. Row identity and content are fixed.
VARIABLES last, wb, seen, state, mf, committed, transit
vars == <<last, wb, seen, state, mf, committed, transit>>
Init == /\ last = 1 /\ wb = 0 /\ seen = 0 /\ state = "Idle"
        /\ mf = 0 /\ committed = 0 /\ transit = FALSE
LateEval ==
    /\ last = 1 /\ last' = 2
    /\ UNCHANGED <<wb, seen, state, mf, committed, transit>>
Reserve ==
    /\ wb < last /\ state = "Idle" /\ state' = "Pending"
    /\ UNCHANGED <<last, wb, seen, mf, committed, transit>>
Send ==
    /\ state = "Pending" /\ state' = "Await"
    /\ UNCHANGED <<last, wb, seen, mf, committed, transit>>
Unreadable ==
    /\ state \in {"Await","Flushed"} /\ UNCHANGED vars
ReadMatching ==
    /\ state \in {"Await","Flushed"} /\ state' = "Matched" /\ seen' = wb+1
    /\ UNCHANGED <<last, wb, mf, committed, transit>>
Flush ==
    /\ state = "Await" /\ state' = "Flushed"
    /\ UNCHANGED <<last, wb, seen, mf, committed, transit>>
StableMissing ==
    /\ state = "Flushed" /\ state' = "Pending"
    /\ UNCHANGED <<last, wb, seen, mf, committed, transit>>
Conflict ==
    /\ state \in {"Await","Flushed"} /\ state' = "Blocked"
    /\ UNCHANGED <<last, wb, seen, mf, committed, transit>>
Advance ==
    /\ state = "Matched" /\ wb' = wb+1 /\ state' = "Idle"
    /\ UNCHANGED <<last, seen, mf, committed, transit>>
SendBatch ==
    /\ mf < last /\ ~transit /\ transit' = TRUE
    /\ UNCHANGED <<last, wb, seen, state, mf, committed>>
LoseReply ==
    /\ transit /\ transit' = FALSE /\ committed' \in {committed, mf+1}
    /\ UNCHANGED <<last, wb, seen, state, mf>>
Acknowledge ==
    /\ transit /\ transit' = FALSE /\ mf' = mf+1 /\ committed' = mf+1
    /\ UNCHANGED <<last, wb, seen, state>>
Stay == /\ mf = last /\ (wb = last \/ state = "Blocked") /\ UNCHANGED vars
Next == LateEval \/ Reserve \/ Send \/ Unreadable \/ ReadMatching \/ Flush
        \/ StableMissing \/ Conflict \/ Advance \/ SendBatch \/ LoseReply
        \/ Acknowledge \/ Stay
HistoryProven == (wb <= seen) /\ (seen <= last)
BatchCommitted == (mf <= committed) /\ (committed <= last)
PendingHasIdentity == (state # "Idle") => wb < last
LateRowEligible == (last = 2 /\ wb = 1 /\ state = "Idle") => ENABLED Reserve
=============================================================================
