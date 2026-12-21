---------------------------- MODULE Retention -----------------------------
\* Managed Slurm automatic whole-state purge only. No forced or manual purge.
\* The decision gates stand for receipt checks, not assumptions about a job.
VARIABLES eligible, phase, reader, checked, removed
vars == <<eligible,phase,reader,checked,removed>>
Init == /\ eligible \in BOOLEAN
        /\ phase = "Local" /\ reader = FALSE
        /\ checked = FALSE /\ removed = FALSE
OpenReader ==
    /\ phase \in {"Local","Delay","Due"} /\ ~reader
    /\ reader' = TRUE
    /\ UNCHANGED <<eligible,phase,checked,removed>>
CloseReader ==
    /\ reader /\ reader' = FALSE
    /\ UNCHANGED <<eligible,phase,checked,removed>>
Ready ==
    /\ eligible /\ phase = "Local" /\ ~reader
    /\ phase' = "Delay"
    /\ UNCHANGED <<eligible,reader,checked,removed>>
WaitElapsed ==
    /\ phase = "Delay" /\ phase' = "Due"
    /\ UNCHANGED <<eligible,reader,checked,removed>>
Claim ==
    /\ phase = "Due" /\ ~reader
    /\ phase' = "Locked"
    /\ UNCHANGED <<eligible,reader,checked,removed>>
OSSFail ==
    /\ phase = "Locked" /\ phase' = "Due"
    /\ UNCHANGED <<eligible,reader,checked,removed>>
OSSOK ==
    /\ phase = "Locked" /\ phase' = "Inventory" /\ checked' = TRUE
    /\ UNCHANGED <<eligible,reader,removed>>
UnknownFile ==
    /\ phase = "Inventory" /\ phase' = "Protected"
    /\ UNCHANGED <<eligible,reader,checked,removed>>
RemoveExact ==
    /\ phase = "Inventory" /\ phase' = "Removed" /\ removed' = TRUE
    /\ UNCHANGED <<eligible,reader,checked>>
Observe ==
    /\ (phase \in {"Protected","Removed"} \/ ~eligible) /\ UNCHANGED vars
Next == OpenReader \/ CloseReader \/ Ready \/ WaitElapsed \/ Claim
        \/ OSSFail \/ OSSOK \/ UnknownFile \/ RemoveExact \/ Observe
NoReaderDuringClaim == (phase \in {"Locked","Inventory","Removed"}) => ~reader
NoRemovalWithoutReceipt == removed => (eligible /\ checked)
UnknownFileProtected == (phase = "Protected") => ~removed
OptOutNeverPurged == ~eligible => (phase = "Local" /\ ~removed)
=============================================================================
