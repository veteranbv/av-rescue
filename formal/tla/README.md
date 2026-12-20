# Formal TLA+ Specifications

This directory holds executable TLA+ specifications for the stateful file-swap,
export, mastering, and signal-teardown workflows in `av-rescue`. Every spec
models current code on `main` and runs in CI with TLC action coverage and
strict anchor/drift verification.

## Conventions

- Every `<Spec>.tla` file has a sibling `<Spec>.cfg` file with the same stem.
- Specs extend only standard TLA+ modules (`Naturals`) so they run identically
  on CI's SHA-256-pinned `tla2tools.jar` `v1.7.4` and newer local TLC builds.
- Specs declare `\* @covers: <repo-relative-path>` header lines and inline
  `\* <repo-relative-path>:<line>` action anchors. Omit `\* @sync-commit:` so
  `check_spec_drift.py` tracks each spec's git history automatically.
- Valid terminal states include an explicit `Terminated` stutter action so TLC
  deadlock checking stays enabled by default.

## Running Locally

Both scripts use the Python standard library only. `run_tlc.py` executes TLC in
an isolated temporary directory so no `states/` or `*_TTrace_*.tla` artifacts
can touch the working tree.

```bash
# Check anchors and git drift (strict mode)
python3 formal/tla/check_spec_drift.py --repo . --strict --format text

# PR-scoped drift check against origin/main
python3 formal/tla/check_spec_drift.py --repo . --strict --pr-base origin/main --format text

# Run all specs with coverage and fail closed on dead actions
python3 formal/tla/run_tlc.py --workers 1 --coverage 1 --fail-on-dead-actions

# Run a single spec with JSON output
python3 formal/tla/run_tlc.py --spec SyncExportLifecycle --workers 1 --coverage 1 --fail-on-dead-actions --json
```

## Specification Inventory

| Spec | Covered Files | Key Invariants | Explicit Bounds |
| :--- | :--- | :--- | :--- |
| `SyncExportLifecycle.tla` / `.cfg` | `sync/sync.py` | `TypeOK`, `NoOrphanProcessAtExit`, `NoPartialFileAtExit`, `CommittedOnlyFromComplete`, `NoCommitAfterCancel`, `DoneImpliesCommitted`, `IdleServerClean`, `LiveProcIsTracked` | `MaxExports = 2`, single server run |
| `RestorePipelineLifecycle.tla` / `.cfg` | `restore/restore.py` | `TypeOK`, `NoCorruptOutput`, `NoPartialExposedAtDst`, `FailurePreservesInitialOutput`, `NoLeftoverWorkDirAtExit`, `NoLeftoverPartialAtExit`, `NoLiveChildAtExit`, `DoneImpliesFinalOutput` | Single restore invocation, `initialDst` in `{"absent", "previous_good"}` |
