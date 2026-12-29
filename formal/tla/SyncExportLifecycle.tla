---- MODULE SyncExportLifecycle ----
\* @covers: sync/sync.py
\* Models ExportJob + serve() + SIGTERM shutdown in sync/sync.py.
\* Verifies atomic spawn/tracking under _lock, post-exit partial cleanup,
\* no commit after cancel, and that repeat SIGINT or SIGTERM cannot stop teardown.
\*
\* Scope and exclusions:
\* - Bounded to MaxExports sequential export attempts in a single server run.
\* - Excludes unmaskable SIGKILL and OS filesystem corruption during rename.
EXTENDS Naturals

CONSTANT MaxExports

VARIABLES
    decoders,               \* Up to two concurrent envelope process groups
    closed,                 \* Children.close has taken its snapshot
    alias,                  \* Output names a source
    mainState,              \* {"serving", "cancelling_term", "cancelling_join", "cancelling_clean", "exited"}
    sigtermArmed,           \* BOOLEAN: TRUE until serve() ignores SIGINT and SIGTERM
    repeatSigtermSeen,      \* BOOLEAN: a repeat SIGINT or SIGTERM was ignored during cleanup
    jobState,               \* {"idle", "running", "done", "error"} (ExportJob._status["state"])
    cancelled,              \* BOOLEAN (ExportJob._cancelled)
    trackedProc,            \* {"none", "live"} (ExportJob._proc /= None)
    trackedPartial,         \* BOOLEAN (ExportJob._partial /= None)
    workerState,            \* {"idle", "started", "reading", "waited", "err_reporting"}
    procState,              \* {"none", "running", "exited_ok", "exited_err", "terminated"}
    partialFile,            \* {"absent", "writing", "complete"}
    outFile,                \* {"absent", "previous_good", "new_good"}
    cancelSnapProc,         \* BOOLEAN: local proc snapshot in cancel()
    cancelSnapPartial,      \* BOOLEAN: local partial snapshot in cancel()
    exportsStarted,         \* 0..MaxExports
    committedBeforeCancel   \* BOOLEAN: ghost bit set only on clean commit while ~cancelled

exportVars == <<
    mainState, sigtermArmed, repeatSigtermSeen, jobState, cancelled,
    trackedProc, trackedPartial, workerState, procState, partialFile,
    outFile, cancelSnapProc, cancelSnapPartial, exportsStarted,
    committedBeforeCancel
>>

vars == <<exportVars, decoders, closed, alias>>

TypeOK ==
    /\ decoders \in 0..2
    /\ closed \in BOOLEAN
    /\ alias \in BOOLEAN
    /\ mainState \in {"serving", "cancelling_term", "cancelling_join", "cancelling_clean", "exited"}
    /\ sigtermArmed \in BOOLEAN
    /\ repeatSigtermSeen \in BOOLEAN
    /\ jobState \in {"idle", "running", "done", "error"}
    /\ cancelled \in BOOLEAN
    /\ trackedProc \in {"none", "live"}
    /\ trackedPartial \in BOOLEAN
    /\ workerState \in {"idle", "started", "reading", "waited", "err_reporting"}
    /\ procState \in {"none", "running", "exited_ok", "exited_err", "terminated"}
    /\ partialFile \in {"absent", "writing", "complete"}
    /\ outFile \in {"absent", "previous_good", "new_good"}
    /\ cancelSnapProc \in BOOLEAN
    /\ cancelSnapPartial \in BOOLEAN
    /\ exportsStarted \in 0..MaxExports
    /\ committedBeforeCancel \in BOOLEAN

Init ==
    /\ decoders = 0
    /\ closed = FALSE
    /\ alias \in BOOLEAN
    /\ mainState = "serving"
    /\ sigtermArmed = TRUE
    /\ repeatSigtermSeen = FALSE
    /\ jobState = "idle"
    /\ cancelled = FALSE
    /\ trackedProc = "none"
    /\ trackedPartial = FALSE
    /\ workerState = "idle"
    /\ procState = "none"
    /\ partialFile = "absent"
    /\ outFile \in {"absent", "previous_good"}
    /\ cancelSnapProc = FALSE
    /\ cancelSnapPartial = FALSE
    /\ exportsStarted = 0
    /\ committedBeforeCancel = FALSE

\* POST /api/export calls ExportJob.start() under _lock, recording _partial
\* and starting the worker thread before releasing _lock.
StartExport == \* sync/sync.py:974-1000
    /\ mainState = "serving"
    /\ ~cancelled
    /\ jobState /= "running"
    /\ workerState = "idle"
    /\ ~alias
    /\ exportsStarted < MaxExports
    /\ jobState' = "running"
    /\ trackedProc' = "none"
    /\ trackedPartial' = TRUE
    /\ workerState' = "started"
    /\ procState' = "none"
    /\ exportsStarted' = exportsStarted + 1
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, cancelled, partialFile,
        outFile, cancelSnapProc, cancelSnapPartial, committedBeforeCancel
        >>

\* Worker enters _ffmpeg _lock after cancel() already set _cancelled.
WorkerSpawnSkipCancelled == \* sync/sync.py:1058-1062
    /\ workerState = "started"
    /\ cancelled
    /\ trackedPartial' = FALSE
    /\ jobState' = "error"
    /\ workerState' = "idle"
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, cancelled, trackedProc,
        procState, partialFile, outFile, cancelSnapProc, cancelSnapPartial,
        exportsStarted, committedBeforeCancel
        >>

\* Worker checks ~_cancelled, spawns Popen, and stores _proc atomically under _lock.
WorkerSpawnFfmpeg == \* sync/sync.py:1058-1068
    /\ workerState = "started"
    /\ ~cancelled
    /\ procState' = "running"
    /\ trackedProc' = "live"
    /\ workerState' = "reading"
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, jobState, cancelled,
        trackedPartial, partialFile, outFile, cancelSnapProc,
        cancelSnapPartial, exportsStarted, committedBeforeCancel
        >>

\* Popen fails (for example OSError) and _run exception boundary cleans up.
WorkerSpawnError == \* sync/sync.py:1046-1052
    /\ workerState = "started"
    /\ ~cancelled
    /\ partialFile' = "absent"
    /\ trackedProc' = "none"
    /\ trackedPartial' = FALSE
    /\ jobState' = "error"
    /\ workerState' = "idle"
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, cancelled, procState,
        outFile, cancelSnapProc, cancelSnapPartial, exportsStarted,
        committedBeforeCancel
        >>

\* Running ffmpeg creates and writes bytes into the hidden partial file.
FfmpegWritePartial == \* sync/sync.py:1063-1081
    /\ procState = "running"
    /\ partialFile = "absent"
    /\ partialFile' = "writing"
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, jobState, cancelled,
        trackedProc, trackedPartial, workerState, procState, outFile,
        cancelSnapProc, cancelSnapPartial, exportsStarted,
        committedBeforeCancel
        >>

\* Running ffmpeg finishes writing complete output and exits 0.
FfmpegFinishOk == \* sync/sync.py:1077-1081
    /\ procState = "running"
    /\ partialFile = "writing"
    /\ procState' = "exited_ok"
    /\ partialFile' = "complete"
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, jobState, cancelled,
        trackedProc, trackedPartial, workerState, outFile, cancelSnapProc,
        cancelSnapPartial, exportsStarted, committedBeforeCancel
        >>

\* Running ffmpeg exits non-zero (with or without partial bytes on disk).
\* _stop_if_stuck() killing a stuck ffmpeg ends here too, also when the partial
\* file cannot be read.
FfmpegFinishErr == \* sync/sync.py:1077-1081
    /\ procState = "running"
    /\ procState' = "exited_err"
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, jobState, cancelled,
        trackedProc, trackedPartial, workerState, partialFile, outFile,
        cancelSnapProc, cancelSnapPartial, exportsStarted,
        committedBeforeCancel
        >>

\* Worker finishes reading progress pipe and returns from proc.wait().
WorkerProcWaited == \* sync/sync.py:1081
    /\ workerState = "reading"
    /\ procState \in {"exited_ok", "exited_err", "terminated"}
    /\ workerState' = "waited"
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, jobState, cancelled,
        trackedProc, trackedPartial, procState, partialFile, outFile,
        cancelSnapProc, cancelSnapPartial, exportsStarted,
        committedBeforeCancel
        >>

\* Worker enters commit _lock after cancel() set _cancelled: unlinks partial,
\* never replaces out.
WorkerFinishCancelled == \* sync/sync.py:1086-1092
    /\ workerState = "waited"
    /\ cancelled
    /\ partialFile' = "absent"
    /\ trackedProc' = "none"
    /\ trackedPartial' = FALSE
    /\ jobState' = "error"
    /\ workerState' = "idle"
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, cancelled, procState,
        outFile, cancelSnapProc, cancelSnapPartial, exportsStarted,
        committedBeforeCancel
        >>

\* Worker enters commit _lock with ~_cancelled and returncode == 0:
\* atomically replaces out with partial and marks state done.
WorkerCommitOk == \* sync/sync.py:1093-1102
    /\ workerState = "waited"
    /\ ~cancelled
    /\ procState = "exited_ok"
    /\ ~alias
    /\ outFile' = "new_good"
    /\ partialFile' = "absent"
    /\ trackedProc' = "none"
    /\ trackedPartial' = FALSE
    /\ jobState' = "done"
    /\ workerState' = "idle"
    /\ committedBeforeCancel' = TRUE
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, cancelled, procState,
        cancelSnapProc, cancelSnapPartial, exportsStarted
        >>

\* Worker enters commit _lock with ~_cancelled and non-zero exit or source conflict (sync/sync.py:1046-1052):
\* unlinks partial and clears tracked handles before reading stderr tail.
WorkerCleanupErr == \* sync/sync.py:1103-1105
    /\ workerState = "waited"
    /\ ~cancelled
    /\ (procState \in {"exited_err", "terminated"} \/ (procState = "exited_ok" /\ alias))
    /\ partialFile' = "absent"
    /\ trackedProc' = "none"
    /\ trackedPartial' = FALSE
    /\ workerState' = "err_reporting"
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, jobState, cancelled,
        procState, outFile, cancelSnapProc, cancelSnapPartial,
        exportsStarted, committedBeforeCancel
        >>

\* Worker publishes final error message after reading stderr.
WorkerReportErr == \* sync/sync.py:1106-1110
    /\ workerState = "err_reporting"
    /\ jobState' = "error"
    /\ workerState' = "idle"
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, repeatSigtermSeen, cancelled, trackedProc,
        trackedPartial, procState, partialFile, outFile, cancelSnapProc,
        cancelSnapPartial, exportsStarted, committedBeforeCancel
        >>

\* Main thread receives SIGTERM, SIGHUP or SIGINT, enters serve() finally, ignores
\* all three from then on, and takes the ExportJob.cancel() lock section.
ReceiveSigterm == \* sync/sync.py:945-950, sync/sync.py:1456-1458, sync/sync.py:1503-1505
    /\ mainState = "serving"
    /\ sigtermArmed
    /\ sigtermArmed' = FALSE
    /\ cancelled' = TRUE
    /\ cancelSnapProc' = (trackedProc = "live")
    /\ cancelSnapPartial' = trackedPartial
    /\ mainState' = "cancelling_term"
    /\ UNCHANGED <<
        decoders, closed, alias,
        repeatSigtermSeen, jobState, trackedProc, trackedPartial, workerState,
        procState, partialFile, outFile, exportsStarted, committedBeforeCancel
        >>

\* A second SIGINT or SIGTERM during cancel() is ignored because SIG_IGN is set.
RepeatSigtermIgnored == \* sync/sync.py:1433-1436
    /\ mainState \in {"cancelling_term", "cancelling_join", "cancelling_clean"}
    /\ ~sigtermArmed
    /\ ~repeatSigtermSeen
    /\ repeatSigtermSeen' = TRUE
    /\ UNCHANGED <<
        decoders, closed, alias,
        mainState, sigtermArmed, jobState, cancelled, trackedProc,
        trackedPartial, workerState, procState, partialFile, outFile,
        cancelSnapProc, cancelSnapPartial, exportsStarted,
        committedBeforeCancel
        >>

\* cancel() terminates and waits for the snapshotted live ffmpeg child.
CancelTerminateProc == \* sync/sync.py:410-422
    /\ closed
    /\ mainState = "cancelling_term"
    /\ cancelSnapProc
    /\ procState = "running"
    /\ procState' = "terminated"
    /\ mainState' = "cancelling_join"
    /\ UNCHANGED <<
        decoders, closed, alias,
        sigtermArmed, repeatSigtermSeen, jobState, cancelled, trackedProc,
        trackedPartial, workerState, partialFile, outFile, cancelSnapProc,
        cancelSnapPartial, exportsStarted, committedBeforeCancel
        >>

\* cancel() sees no live process (never started or already exited).
CancelSkipTerminate == \* sync/sync.py:950
    /\ closed
    /\ mainState = "cancelling_term"
    /\ (~cancelSnapProc \/ procState /= "running")
    /\ mainState' = "cancelling_join"
    /\ UNCHANGED <<
        decoders, closed, alias,
        sigtermArmed, repeatSigtermSeen, jobState, cancelled, trackedProc,
        trackedPartial, workerState, procState, partialFile, outFile,
        cancelSnapProc, cancelSnapPartial, exportsStarted,
        committedBeforeCancel
        >>

\* cancel() joins the worker thread before final partial cleanup and process exit.
CancelJoinWorker == \* sync/sync.py:951-952
    /\ mainState = "cancelling_join"
    /\ workerState = "idle"
    /\ closed /\ decoders = 0
    /\ mainState' = "cancelling_clean"
    /\ UNCHANGED <<
        decoders, closed, alias,
        sigtermArmed, repeatSigtermSeen, jobState, cancelled, trackedProc,
        trackedPartial, workerState, procState, partialFile, outFile,
        cancelSnapProc, cancelSnapPartial, exportsStarted,
        committedBeforeCancel
        >>

\* cancel() clears handles, marks running status as cancelled, and unlinks any
\* remaining partial file before the process exits.
CancelFinalizeExit == \* sync/sync.py:953-961
    /\ mainState = "cancelling_clean"
    /\ partialFile' = IF (trackedPartial \/ cancelSnapPartial) THEN "absent" ELSE partialFile
    /\ trackedProc' = "none"
    /\ trackedPartial' = FALSE
    /\ jobState' = IF jobState = "running" THEN "error" ELSE jobState
    /\ mainState' = "exited"
    /\ UNCHANGED <<
        decoders, closed, alias,
        sigtermArmed, repeatSigtermSeen, cancelled, workerState, procState,
        outFile, cancelSnapProc, cancelSnapPartial, exportsStarted,
        committedBeforeCancel
        >>

\* Valid terminal stutter once the server has cleanly exited.
Terminated ==
    /\ mainState = "exited"
    /\ workerState = "idle"
    /\ UNCHANGED vars

StartAnalysis == \* sync/sync.py:390-398
    /\ ~closed /\ decoders < 2
    /\ decoders' = decoders + 1
    /\ UNCHANGED <<exportVars, closed, alias>>

CloseRegistry == \* sync/sync.py:410-413
    /\ cancelled /\ ~closed
    /\ closed' = TRUE
    /\ UNCHANGED <<exportVars, decoders, alias>>

\* A normal wait or a group kill and wait during shutdown.
ReapAnalysis == \* sync/sync.py:399-422
    /\ decoders > 0
    /\ decoders' = decoders - 1
    /\ UNCHANGED <<exportVars, closed, alias>>

\* Assume no outside directory changes within the final check and rename.
AliasDuringEncode == \* sync/sync.py:1093-1095
    /\ workerState = "reading" /\ ~alias
    /\ alias' = TRUE
    /\ UNCHANGED <<exportVars, decoders, closed>>

Next ==
    \/ StartExport
    \/ WorkerSpawnSkipCancelled
    \/ WorkerSpawnFfmpeg
    \/ WorkerSpawnError
    \/ FfmpegWritePartial
    \/ FfmpegFinishOk
    \/ FfmpegFinishErr
    \/ WorkerProcWaited
    \/ WorkerFinishCancelled
    \/ WorkerCommitOk
    \/ WorkerCleanupErr
    \/ WorkerReportErr
    \/ ReceiveSigterm
    \/ RepeatSigtermIgnored
    \/ CancelTerminateProc
    \/ CancelSkipTerminate
    \/ CancelJoinWorker
    \/ CancelFinalizeExit
    \/ Terminated
    \/ StartAnalysis
    \/ CloseRegistry
    \/ ReapAnalysis
    \/ AliasDuringEncode

SourceProtected == alias => jobState /= "done"

Spec == Init /\ [][Next]_vars

\* --- Safety invariants ---

NoOrphanProcessAtExit ==
    mainState = "exited" => (procState /= "running" /\ closed /\ decoders = 0)

NoPartialFileAtExit ==
    mainState = "exited" => partialFile = "absent"

CommittedOnlyFromComplete ==
    (workerState = "waited" /\ procState = "exited_ok") => partialFile = "complete"

NoCommitAfterCancel ==
    (cancelled /\ ~committedBeforeCancel) => outFile /= "new_good"

DoneImpliesCommitted ==
    jobState = "done" => (outFile = "new_good" /\ partialFile = "absent")

IdleServerClean ==
    (mainState = "serving" /\ workerState = "idle") =>
        (partialFile = "absent" /\ procState /= "running" /\ jobState /= "running")

LiveProcIsTracked ==
    procState = "running" => trackedProc = "live"
====
