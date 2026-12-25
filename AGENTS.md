# Agent guide

Two standalone tools for separately recorded audio and video: `sync/sync.py`
and `restore/restore.py` (plus the optional `restore/wpe.py`,
`restore/sidon.py` and `restore/compare.py`). Each script declares its own
dependencies (PEP 723) and runs with `uv run`; keep it that way, with no
shared environment. See README.md.

Never commit recordings, renders or model weights. Tests use synthetic
signals only.

Run before pushing:

```bash
uv run --no-project --with pytest --with numpy --with hypothesis --with pyyaml pytest
uvx ruff check . && uvx ruff format --check .
python3 formal/tla/check_spec_drift.py --repo . --strict --pr-base origin/main --format text
python3 formal/tla/run_tlc.py --workers 1 --coverage 1 --fail-on-dead-actions
```

## Pull requests and review

Finish and test a coherent change locally, then run a local code and security
review before asking for remote review. The owner requests Codex review for
the exact pushed head (`@codex review <full head SHA>`), one request at a
time. Address every finding on the same pull request and resolve its thread;
after three rounds that still find substantive issues, stop and reconsider the
change. Merge only a qualified head.

Required checks are `quality` and `review-gate`. `review-gate` comes from
`.github/workflows/review-gate-trusted.yml` (`pull_request_target`): it runs
the default branch's copy with a read-only token and never runs pull request
code, so a pull request cannot rewrite it. Protection pins the check to the
GitHub Actions app, not that workflow, so a pull request could still add a
same-named job; merge substantive PRs only through the owner's qualification
tooling, which counts the trusted run alone. Dependabot minor and patch PRs
are the sole exception and may arm GitHub auto-merge via
`.github/workflows/dependabot-auto-merge.yml` (metadata-only
`pull_request_target`, never checking out PR code); `.github/` updates still
require owner-requested review before auto-merge completes. No AI attribution in commits, titles or
descriptions, and commits come from a person's identity, not an app or bot
account (Dependabot excepted); `review-gate` rejects both.

The files in `.github/scripts/` are vendored. Do not edit them here; change
them at their source and re-vendor. CI tools are
pinned with hashes in `.github/ci-requirements.txt`; edit
`.github/ci-requirements.in` and recompile with the command in its header.

### Review guidelines

Reviewers (Codex, Claude Code, humans) apply these to every pull request.

- Failure here means: an export that overwrites or loses the source video or
  audio; a sync or drift result that is silently wrong (offset, drift ratio or
  confidence); `restore.py` changing duration or timeline; the sync server
  listening beyond 127.0.0.1 or serving files outside the chosen inputs;
  unpinned model downloads; recordings or personal media committed; CI that
  runs pull request code with secrets or write tokens. Prioritize these.
- Report only issues the change introduces or makes worse; mark pre-existing
  problems as pre-existing.
- Every finding needs file:line evidence and a concrete failure scenario.
- At most three nitpicks per review; skip what ruff enforces.
- Skip vendored files in `.github/scripts/`. Always check tests and fixtures
  for real recordings or private content.
- Start the summary with the number of findings; say plainly when nothing
  needs fixing.

## Enforced rules

| Mistake | Check |
| --- | --- |
| A stop signal leaves intermediate audio, a partial export or a running program | `tests/test_termination.py`, `formal/tla/SyncExportLifecycle.tla`, `formal/tla/RestorePipelineLifecycle.tla` |
| An unpinned Hub download can change model weights | `tests/test_pinned_downloads.py` |
| Parser, range, probe, or origin regressions on edge inputs | `tests/test_properties.py` |
| The page moves the new audio again before it has landed, or starts it outside a click in Safari | `tests/test_page.py` |
