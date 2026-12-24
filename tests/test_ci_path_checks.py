"""CI must run lint and tests for every change that can alter their result."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
STEPS = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["changes"]["steps"]
CLASSIFY = next(step["run"] for step in STEPS if step.get("id") == "classify")


def classify(repo, changed):
    """Run the workflow's own script on a commit that touches one file."""

    def git(*args):
        config = [
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "-c",
            "commit.gpgsign=false",
        ]
        done = subprocess.run(
            ["git", *config, *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
        return done.stdout.strip()

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "base")
    base = git("rev-parse", "HEAD")
    target = repo / changed
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("changed\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "change")
    output = repo / ".git" / "github-output"
    env = os.environ | {
        "EVENT_NAME": "pull_request",
        "BASE_SHA": base,
        "HEAD_SHA": git("rev-parse", "HEAD"),
        "GITHUB_OUTPUT": str(output),
    }
    subprocess.run(
        ["bash", "-c", CLASSIFY], cwd=repo, env=env, check=True, capture_output=True
    )
    lines = output.read_text(encoding="utf-8").splitlines()
    return {line.partition("=")[0] for line in lines if line.endswith("=true")}


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        (".github/workflows/ci.yml", {"workflows", "code", "formal_models"}),
        (".github/scripts/check_workflow_pinning.py", {"workflows", "code"}),
        (".github/ci-requirements.txt", {"workflows", "code"}),
        (".github/workflows/review-gate-trusted.yml", {"workflows"}),
        ("restore/restore.py", {"code", "formal_models"}),
        ("tests/test_sync.py", {"code"}),
        ("README.md", {"docs_only"}),
    ],
)
def test_changed_path_selects_the_checks(tmp_path, changed, expected):
    assert classify(tmp_path, changed) == expected
