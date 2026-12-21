------------------------------- MODULE Queue -------------------------------
CONSTANT Separate
\* The automatic and manual actions are distinct. Duplicate requests for
\* the manual action share one durable status and one worker.
VARIABLES auto, manual, durable, owned
vars == <<auto, manual, durable, owned>>
Init == /\ auto = "Free" /\ manual = "Absent"
        /\ durable = FALSE /\ owned = FALSE
AutoBusy ==
    /\ auto = "Free"
    /\ auto' = "Busy"
    /\ UNCHANGED <<manual, durable, owned>>
Release ==
    /\ auto = "Busy" /\ auto' = "Free"
    /\ UNCHANGED <<manual, durable, owned>>
Request ==
    /\ manual = "Absent"
    /\ durable' = TRUE /\ manual' = "Queued"
    /\ UNCHANGED <<auto, owned>>
CanTake == manual = "Queued" /\ ~owned /\ (Separate \/ auto = "Free")
Take ==
    /\ CanTake /\ manual' = "Working" /\ owned' = TRUE
    /\ UNCHANGED <<auto, durable>>
Repeat ==
    /\ durable
    /\ manual' = IF manual = "Unseen" THEN "Queued" ELSE manual
    /\ UNCHANGED <<auto, durable, owned>>
Restart ==
    /\ manual \in {"Working","Queued"}
    /\ manual' = "Unseen" /\ auto' = "Free" /\ owned' = FALSE
    /\ UNCHANGED durable
Discover ==
    /\ manual = "Unseen" /\ durable
    /\ manual' = "Queued"
    /\ UNCHANGED <<auto, owned, durable>>
Finish ==
    /\ manual = "Working" /\ owned
    /\ manual' = "Done" /\ owned' = FALSE
    /\ UNCHANGED <<auto, durable>>
\* Collapse the retry delay. The worker still owns the only queue entry.
Retry ==
    /\ manual = "Working" /\ owned
    /\ manual' = "Queued" /\ owned' = FALSE
    /\ UNCHANGED <<auto, durable>>
End == /\ manual = "Done" /\ UNCHANGED vars
Next == AutoBusy \/ Release \/ Request \/ Take \/ Repeat \/ Restart \/ Discover \/ Finish \/ Retry \/ End
ManualCanStart == (manual = "Queued") => CanTake
OnlyWorkingOwns == owned = (manual = "Working")
IntentSurvivesRestart == (manual = "Unseen") => durable
DurableUntilDone == durable = (manual # "Absent")
=============================================================================
