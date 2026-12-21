------------------------------- MODULE Restore -------------------------------
EXTENDS Naturals, FiniteSets
\* One immutable generation, two representative parts, one destination.
VARIABLES phase, parts, confirmed, fileOK, receipt, selected, targetOK, started
vars == <<phase, parts, confirmed, fileOK, receipt, selected, targetOK, started>>
All == {1, 2}
Init == /\ phase = "Requested" /\ parts = {} /\ confirmed = {}
        /\ fileOK = FALSE /\ receipt = FALSE /\ selected = FALSE
        /\ targetOK = FALSE /\ started = FALSE
Register ==
    /\ phase = "Requested" /\ phase' = "Registered"
    /\ UNCHANGED <<parts, confirmed, fileOK, receipt, selected, targetOK, started>>
Begin ==
    /\ phase \in {"Registered", "Retry"}
    /\ phase' = "Uploading"
    /\ UNCHANGED <<parts, confirmed, fileOK, receipt, selected, targetOK, started>>
Write ==
    /\ phase = "Uploading"
    /\ \E p \in All \ parts : parts' = parts \cup {p}
    /\ UNCHANGED <<phase, confirmed, fileOK, receipt, selected, targetOK, started>>
Interrupt ==
    /\ phase \in {"Uploading","Checking"}
    /\ phase' = "Retry"
    /\ confirmed' = {} /\ fileOK' = FALSE
    /\ UNCHANGED <<parts, receipt, selected, targetOK, started>>
Check ==
    /\ phase = "Uploading" /\ parts = All
    /\ phase' = "Checking"
    /\ UNCHANGED <<parts, confirmed, fileOK, receipt, selected, targetOK, started>>
ComparePart ==
    /\ phase = "Checking"
    /\ \E p \in parts \ confirmed : confirmed' = confirmed \cup {p}
    /\ UNCHANGED <<phase, parts, fileOK, receipt, selected, targetOK, started>>
CompareFile ==
    /\ phase = "Checking" /\ ~fileOK /\ fileOK' = TRUE
    /\ UNCHANGED <<phase, parts, confirmed, receipt, selected, targetOK, started>>
Seal ==
    /\ phase = "Checking" /\ confirmed = All /\ fileOK
    /\ phase' = "Sealed" /\ receipt' = TRUE
    /\ UNCHANGED <<parts, confirmed, fileOK, selected, targetOK, started>>
Choose ==
    /\ phase = "Sealed" /\ receipt
    /\ phase' = "Restoring" /\ selected' = TRUE
    /\ UNCHANGED <<parts, confirmed, fileOK, receipt, targetOK, started>>
RestoreOK ==
    /\ phase = "Restoring" /\ targetOK' = TRUE /\ phase' = "Ready"
    /\ UNCHANGED <<parts, confirmed, fileOK, receipt, selected, started>>
Corrupt ==
    /\ phase = "Restoring" /\ phase' = "Blocked"
    /\ UNCHANGED <<parts, confirmed, fileOK, receipt, selected, targetOK, started>>
Launch ==
    /\ phase = "Ready" /\ started' = TRUE /\ phase' = "Started"
    /\ UNCHANGED <<parts, confirmed, fileOK, receipt, selected, targetOK>>
End == /\ phase \in {"Started","Blocked"} /\ UNCHANGED vars
Next == Register \/ Begin \/ Write \/ Interrupt \/ Check \/ ComparePart
        \/ CompareFile \/ Seal \/ Choose \/ RestoreOK \/ Corrupt \/ Launch \/ End
EvidenceOnlyForWrittenParts == confirmed \subseteq parts
CompleteBeforeReceipt == receipt => (confirmed = All /\ fileOK)
RestoreNeedsArchive == selected => receipt
StartNeedsExactRestore == started => (selected /\ targetOK)
=============================================================================
