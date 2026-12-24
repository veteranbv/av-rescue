---
name: verify-av-rescue-formal
description: >-
  Verify av-rescue formal TLA+ models and source-code sync whenever changing
  sync/sync.py, restore/restore.py, or specs under formal/tla/. Runs strict
  drift checks and TLC model checking with coverage and zero dead actions.
---

# Verify av-rescue Formal Models

Use this skill whenever editing `sync/sync.py`, `restore/restore.py`, or any
file under `formal/tla/`.

## Why TLA+ and TLC

The two models guard concurrent export shutdown, atomic temp-file replacement,
two-pass mastering staging, and SIGTERM teardown invariants where unit tests
rarely hit every interleaving. Bounded model checking with TLC exhaustively
checks every reachable state in under a second locally via `formal/tla/run_tlc.py`
and in `.github/workflows/ci.yml` against SHA-256-pinned `tla2tools.jar`
`v1.7.4` (`936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88`).

## Sync Policy

Specs under `formal/tla/` declare `\* @covers: <repo-relative-path>` headers
and inline `\* <repo-relative-path>:<line>` anchors, and omit
`\* @sync-commit:` so `formal/tla/check_spec_drift.py` tracks each spec's git
last-modified commit automatically on `main` (and PR diffs via `--pr-base`).

## Coverage Map

### Sync Export Lifecycle (`SyncExportLifecycle`)

- **Guarded promise:** Stopping the sync server (also with repeated Ctrl+C or
  SIGTERM) while an export is starting, running, or finishing never orphans `ffmpeg`,
  never leaves a `.partial` file behind, never commits an incomplete or
  cancelled export over the target output, and keeps concurrent exports
  mutually exclusive.
- **Harm if broken:** Orphaned background `ffmpeg` processes, leaked partial
  video files beside user recordings, or overwritten/corrupted exported videos.

| Spec | Covered Files | Invariants | Explicit Bounds |
| :--- | :--- | :--- | :--- |
| `formal/tla/SyncExportLifecycle.tla` / `.cfg` | `sync/sync.py` | `TypeOK`, `NoOrphanProcessAtExit`, `NoPartialFileAtExit`, `CommittedOnlyFromComplete`, `NoCommitAfterCancel`, `DoneImpliesCommitted`, `IdleServerClean`, `LiveProcIsTracked` | `MaxExports = 2`, single server process |

### Restore Pipeline Lifecycle (`RestorePipelineLifecycle`)

- **Guarded promise:** Multi-stage speech restoration stages mastering in a
  hidden temp file beside `dst` and atomically replaces `dst` only after all
  passes succeed, so failures or repeated SIGTERM never corrupt or clobber
  `dst`, never leak `av-rescue-*` work directories or partial files, and never
  leave a live child process at exit.
- **Harm if broken:** Truncated or uncalibrated output WAVs, destroyed previous
  restored copies, leaked multi-gigabyte intermediate audio directories, or
  orphaned `ffmpeg` / `deep-filter` child processes.

| Spec | Covered Files | Invariants | Explicit Bounds |
| :--- | :--- | :--- | :--- |
| `formal/tla/RestorePipelineLifecycle.tla` / `.cfg` | `restore/restore.py` | `TypeOK`, `NoCorruptOutput`, `NoPartialExposedAtDst`, `FailurePreservesInitialOutput`, `NoLeftoverWorkDirAtExit`, `NoLeftoverPartialAtExit`, `NoLiveChildAtExit`, `DoneImpliesFinalOutput` | Single invocation; `initialDst` in `{"absent", "previous_good"}` |

## Assumptions and Exclusions

- **Unmaskable `SIGKILL` and power loss:** Neither spec models `SIGKILL`, which
  cannot execute Python `finally:` blocks or `TemporaryDirectory.__exit__`.
- **Single-step OS rename:** Both specs assume POSIX atomic `Path.replace()` on
  same-filesystem staging files and do not model filesystem corruption.
- **Post-publish SIGTERM in `restore.py`:** `RestorePipelineLifecycle` models
  SIGTERM across all active pre-publish stages and repeat SIGTERM during
  cleanup; a SIGTERM arriving inside `TemporaryDirectory.__exit__` after
  `partial.replace(dst)` already succeeded leaves `dst` intact as `final_good`.

## Verification Commands

Run from the repository (or worktree) root:

```bash
# 1. Strict anchor and git-drift check (full history on main)
python3 formal/tla/check_spec_drift.py --repo . --strict --format text

# 1b. PR-scoped strict drift check on a feature branch
python3 formal/tla/check_spec_drift.py --repo . --strict --pr-base origin/main --format text

# 2. Exhaustive TLC model checking with coverage and dead-action failure
python3 formal/tla/run_tlc.py --workers 1 --coverage 1 --fail-on-dead-actions
```

To verify against the exact CI `v1.7.4` JAR digest:

```bash
python3 formal/tla/run_tlc.py \
  --jar /path/to/tla2tools.jar \
  --expected-sha256 936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88 \
  --workers 1 \
  --coverage 1 \
  --fail-on-dead-actions
```

## Reading the Verdict: Real Bug vs. Modeling Drift

- **`check_spec_drift.py`:**
  - Exit `0`: all specs are `in_sync` with valid `@covers` and `path:line`
    anchors.
  - Exit `2`: stale spec, broken anchor, or unanchored spec under `--strict`.
    Re-run with `--format json` to inspect exact lines and stale commits.
  - Exit `1`: invalid CLI arguments or git error (ensure full history is
    available).
- **`run_tlc.py`:**
  - Exit `0`: every spec completed without invariant violations, deadlocks, or
    dead actions (`dead=0`).
  - Exit `1`: invariant violation, deadlock, dead action (`0` executions),
    timeout, or missing completion banner/coverage block.
  - Exit `2`: missing `tla2tools.jar` or `java`, SHA-256 mismatch, or unpaired
    `.tla`/`.cfg`.
- **Separating a product bug from modeling drift:**
  1. Map each transition in a TLC counterexample back to its `\* <path>:<line>`
     anchor in the `.tla` file.
  2. Read the Python code at those lines and verify whether that step order and
     atomicity can occur at runtime.
  3. If the real code allows the counterexample, fix the code and add a
     regression test; never weaken an invariant to make TLC pass.
  4. If the code already prevents the step (for example after an intentional
     refactor), update the `.tla` model and line anchors to match the code,
     then rerun both drift and TLC checks.

## Visual Inspection and Maintenance

- To compile a reachable state graph into a Mermaid `stateDiagram-v2` or inspect
  shortest counterexample paths in plain English, use the `statechart` skill by
  name.
- Only edit a `.tla` spec (which advances its git last-modified sync baseline)
  after confirming every action, guard, atomicity boundary, and `path:line`
  anchor matches the code and both strict drift and TLC coverage checks pass.
- For periodic post-merge drift audits, use the
  `maintain-formal-verification-skill` skill by name.
