---- MODULE RestorePipelineLifecycle ----
\* @covers: restore/restore.py
\* Models the multi-stage temp workdir, two-pass staged mastering, atomic
\* replacement of dst, and SIGTERM / repeat-SIGTERM teardown in restore/restore.py.
\*
\* Scope and exclusions:
\* - Models one restore invocation starting with dst absent or previously good.
\* - Excludes unmaskable SIGKILL and OS crash between mkstemp and finally.
EXTENDS Naturals

VARIABLES
    phase,              \* {"init", "decoding", "processing", "master_prep", "master_pass1",
                        \*  "measure_pass1", "master_pass2", "measure_pass2",
                        \*  "cleaning", "done", "failed", "terminated"}
    exitKind,           \* {"none", "ok", "error", "sigterm"}
    sigtermArmed,       \* BOOLEAN: TRUE until stop or cleanup installs SIG_IGN
    repeatSigtermSeen,  \* BOOLEAN: tracks repeat SIGTERM ignored during cleanup
    workDir,            \* {"absent", "present"} (TemporaryDirectory av-rescue-*)
    partialFile,        \* {"absent", "empty", "writing", "pass1_ready", "final_ready"}
    published,          \* BOOLEAN: TRUE only after partial.replace(dst)
    initialDst,         \* {"absent", "previous_good"}
    dstFile,            \* {"absent", "previous_good", "corrupt", "final_good"}
    childProc           \* Whole stage, including uv and its script. {"none", "running", "exited_ok", "exited_err", "killed"}

vars == <<
    phase, exitKind, sigtermArmed, repeatSigtermSeen, workDir,
    partialFile, published, initialDst, dstFile, childProc
>>

ActivePhases == {
    "decoding", "processing", "master_prep", "master_pass1",
    "measure_pass1", "master_pass2", "measure_pass2"
}

TerminalPhases == {"done", "failed", "terminated"}

TypeOK ==
    /\ phase \in ({"init", "cleaning"} \union ActivePhases \union TerminalPhases)
    /\ exitKind \in {"none", "ok", "error", "sigterm"}
    /\ sigtermArmed \in BOOLEAN
    /\ repeatSigtermSeen \in BOOLEAN
    /\ workDir \in {"absent", "present"}
    /\ partialFile \in {"absent", "empty", "writing", "pass1_ready", "final_ready"}
    /\ published \in BOOLEAN
    /\ initialDst \in {"absent", "previous_good"}
    /\ dstFile \in {"absent", "previous_good", "corrupt", "final_good"}
    /\ childProc \in {"none", "running", "exited_ok", "exited_err", "killed"}

\* What partial.replace(dst) leaves at dst: only a measured pass is a good output.
PublishedOutput ==
    IF partialFile \in {"pass1_ready", "final_ready"} THEN "final_good" ELSE "corrupt"

Init ==
    /\ phase = "init"
    /\ exitKind = "none"
    /\ sigtermArmed = TRUE
    /\ repeatSigtermSeen = FALSE
    /\ workDir = "absent"
    /\ partialFile = "absent"
    /\ published = FALSE
    /\ initialDst \in {"absent", "previous_good"}
    /\ dstFile = initialDst
    /\ childProc = "none"

\* Enter TemporaryDirectory and launch ffmpeg decode into workDir.
EnterWorkDirAndDecode == \* restore/restore.py:372-377
    /\ phase = "init"
    /\ workDir' = "present"
    /\ childProc' = "running"
    /\ phase' = "decoding"
    /\ UNCHANGED <<
        exitKind, sigtermArmed, repeatSigtermSeen, partialFile,
        published, initialDst, dstFile
        >>

\* Decode finishes and intermediate cleanup stages (wpe/denoise/level/sidon) run in workDir.
DecodeDoneStartStages == \* restore/restore.py:378-408
    /\ phase = "decoding"
    /\ childProc = "running"
    /\ childProc' = "running"
    /\ phase' = "processing"
    /\ UNCHANGED <<
        exitKind, sigtermArmed, repeatSigtermSeen, workDir, partialFile,
        published, initialDst, dstFile
        >>

\* Pre-master loudness check succeeds and mkstemp creates hidden partial beside dst.
StagesDoneCreatePartial == \* restore/restore.py:409-422
    /\ phase = "processing"
    /\ childProc = "running"
    /\ partialFile' = "empty"
    /\ childProc' = "none"
    /\ phase' = "master_prep"
    /\ UNCHANGED <<
        exitKind, sigtermArmed, repeatSigtermSeen, workDir,
        published, initialDst, dstFile
        >>

\* Mastering pass 1 starts writing into the hidden partial file beside dst.
StartMasterPass1 == \* restore/restore.py:427-436
    /\ phase = "master_prep"
    /\ partialFile' = "writing"
    /\ childProc' = "running"
    /\ phase' = "master_pass1"
    /\ UNCHANGED <<
        exitKind, sigtermArmed, repeatSigtermSeen, workDir,
        published, initialDst, dstFile
        >>

\* Mastering pass 1 ffmpeg exits 0 and measure(partial) runs.
MasterPass1Done == \* restore/restore.py:437
    /\ phase = "master_pass1"
    /\ childProc = "running"
    /\ partialFile' = "pass1_ready"
    /\ childProc' = "exited_ok"
    /\ phase' = "measure_pass1"
    /\ UNCHANGED <<
        exitKind, sigtermArmed, repeatSigtermSeen, workDir,
        published, initialDst, dstFile
        >>

\* Pass 1 meets loudness tolerance: atomically publish partial -> dst.
MeasurePass1Publish == \* restore/restore.py:437-447
    /\ phase = "measure_pass1"
    /\ dstFile' = PublishedOutput
    /\ partialFile' = "absent"
    /\ published' = TRUE
    /\ exitKind' = "ok"
    /\ childProc' = "none"
    /\ phase' = "cleaning"
    /\ sigtermArmed' = FALSE
    /\ UNCHANGED <<repeatSigtermSeen, workDir, initialDst>>

\* Pass 1 fell short by more than CORRECTION_THRESHOLD: start pass 2 into partial.
MeasurePass1NeedsPass2 == \* restore/restore.py:428-442
    /\ phase = "measure_pass1"
    /\ partialFile' = "writing"
    /\ childProc' = "running"
    /\ phase' = "master_pass2"
    /\ UNCHANGED <<
        exitKind, sigtermArmed, repeatSigtermSeen, workDir,
        published, initialDst, dstFile
        >>

\* Mastering pass 2 ffmpeg exits 0 and measure(partial) runs.
MasterPass2Done == \* restore/restore.py:437
    /\ phase = "master_pass2"
    /\ childProc = "running"
    /\ partialFile' = "final_ready"
    /\ childProc' = "exited_ok"
    /\ phase' = "measure_pass2"
    /\ UNCHANGED <<
        exitKind, sigtermArmed, repeatSigtermSeen, workDir,
        published, initialDst, dstFile
        >>

\* Pass 2 measurement succeeds: atomically publish partial -> dst.
MeasurePass2Publish == \* restore/restore.py:437-447
    /\ phase = "measure_pass2"
    /\ dstFile' = PublishedOutput
    /\ partialFile' = "absent"
    /\ published' = TRUE
    /\ exitKind' = "ok"
    /\ childProc' = "none"
    /\ phase' = "cleaning"
    /\ sigtermArmed' = FALSE
    /\ UNCHANGED <<repeatSigtermSeen, workDir, initialDst>>

\* Any active stage fails (CalledProcessError or silent-audio fail()) and unwinds.
StageFailure == \* restore/restore.py:411-412, restore/restore.py:438-439, restore/restore.py:482-483
    /\ phase \in ActivePhases
    /\ childProc' = IF childProc = "running" THEN "exited_err" ELSE "none"
    /\ exitKind' = "error"
    /\ phase' = "cleaning"
    /\ sigtermArmed' = FALSE
    /\ UNCHANGED <<
        repeatSigtermSeen, workDir, partialFile,
        published, initialDst, dstFile
        >>

\* SIGINT and SIGHUP take the same handler, so SIGTERM stands for all three.
\* SIGTERM disarms repeat SIGTERM, subprocess.run kills/reaps active child,
\* or kills the uv group and waits for its leader (restore/restore.py:179-195),
\* then unwinds into finally + TemporaryDirectory cleanup.
ReceiveSigterm == \* restore/restore.py:469-473
    /\ phase \in ActivePhases
    /\ sigtermArmed
    /\ sigtermArmed' = FALSE
    /\ childProc' = IF childProc = "running" THEN "killed" ELSE "none"
    /\ exitKind' = "sigterm"
    /\ phase' = "cleaning"
    /\ UNCHANGED <<repeatSigtermSeen, workDir, partialFile, published, initialDst, dstFile>>

\* Even the first stop during error or success cleanup is ignored (restore/restore.py:308-321).
RepeatSigtermIgnored == \* restore/restore.py:471-472
    /\ phase = "cleaning"
    /\ ~sigtermArmed
    /\ ~repeatSigtermSeen
    /\ repeatSigtermSeen' = TRUE
    /\ UNCHANGED <<
        phase, exitKind, sigtermArmed, workDir, partialFile,
        published, initialDst, dstFile, childProc
        >>

UnlinkPartial == \* restore/restore.py:448-451
    /\ phase = "cleaning" /\ partialFile /= "absent"
    /\ partialFile' = "absent"
    /\ UNCHANGED <<phase, exitKind, sigtermArmed, repeatSigtermSeen, workDir,
                   published, initialDst, dstFile, childProc>>

\* TemporaryDirectory removes workDir only after partial cleanup.
FinalizeCleanup == \* restore/restore.py:372, restore/restore.py:449-451
    /\ phase = "cleaning"
    /\ partialFile = "absent"
    /\ UNCHANGED partialFile
    /\ workDir' = "absent"
    /\ phase' =
        IF exitKind = "ok" THEN "done"
        ELSE IF exitKind = "error" THEN "failed"
        ELSE "terminated"
    /\ UNCHANGED <<
        exitKind, sigtermArmed, repeatSigtermSeen, published,
        initialDst, dstFile, childProc
        >>

\* Valid terminal stutter after cleanup and exit.
Terminated ==
    /\ phase \in TerminalPhases
    /\ UNCHANGED vars

Next ==
    \/ EnterWorkDirAndDecode
    \/ DecodeDoneStartStages
    \/ StagesDoneCreatePartial
    \/ StartMasterPass1
    \/ MasterPass1Done
    \/ MeasurePass1Publish
    \/ MeasurePass1NeedsPass2
    \/ MasterPass2Done
    \/ MeasurePass2Publish
    \/ StageFailure
    \/ ReceiveSigterm
    \/ RepeatSigtermIgnored
    \/ UnlinkPartial
    \/ FinalizeCleanup
    \/ Terminated

Spec == Init /\ [][Next]_vars

\* --- Safety invariants ---

NoCorruptOutput ==
    dstFile /= "corrupt"

NoPartialExposedAtDst ==
    ~published => dstFile = initialDst

FailurePreservesInitialOutput ==
    phase \in {"failed", "terminated"} => dstFile = initialDst

NoLeftoverWorkDirAtExit ==
    phase \in TerminalPhases => workDir = "absent"

NoLeftoverPartialAtExit ==
    phase \in TerminalPhases => partialFile = "absent"

NoLiveChildAtExit ==
    phase \in TerminalPhases => childProc /= "running"

DoneImpliesFinalOutput ==
    phase = "done" => (dstFile = "final_good" /\ published)
====
