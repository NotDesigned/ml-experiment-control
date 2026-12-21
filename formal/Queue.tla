------------------------------- MODULE Queue -------------------------------
CONSTANT Separate
VARIABLES auto, manual, durable, owned
vars == <<auto, manual, durable, owned>>
Init == /\ auto = "Free" /\ manual = "Absent"
        /\ durable = FALSE /\ owned = FALSE
AutoBusy ==
    /\ auto = "Free" /\ manual \in {"Absent","Queued"}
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
    /\ durable /\ UNCHANGED vars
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
End == /\ manual = "Done" /\ UNCHANGED vars
Next == AutoBusy \/ Release \/ Request \/ Take \/ Repeat \/ Restart \/ Discover \/ Finish \/ End
ManualCanStart == (manual = "Queued") => CanTake
OnlyWorkingOwns == owned = (manual = "Working")
IntentSurvivesRestart == (manual = "Unseen") => durable
=============================================================================
