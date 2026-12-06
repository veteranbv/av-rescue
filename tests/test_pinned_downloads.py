"""Hub downloads must name a 40-character commit.

eb0510e called hf_hub_download and from_pretrained with no revision, so a
change on the Hub could swap in different TorchScript. dad8bb4 pinned both
models. These checks fail on that older shape.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = {"hf_hub_download", "snapshot_download", "from_pretrained"}
COMMIT = re.compile(r"^[0-9a-f]{40}$")

# The three calls in restore/sidon.py before dad8bb4.
UNPINNED_SIDON = """
REPO = "sarulab-speech/sidon-v0.1"
FEATURE_MODEL = "facebook/w2v-bert-2.0"

def load_models():
    hf_hub_download(REPO, "feature_extractor_cpu.pt")
    hf_hub_download(REPO, "decoder_cpu.pt")
    transformers.SeamlessM4TFeatureExtractor.from_pretrained(FEATURE_MODEL)
"""


def _callee(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _download_names(tree: ast.Module) -> set[str]:
    """Callees that download weights, including `import hf_hub_download as other`."""
    names = set(DOWNLOADS)
    for node in tree.body:
        if not isinstance(node, (ast.ImportFrom, ast.Import)):
            continue
        for alias in node.names:
            leaf = alias.name.rpartition(".")[2]
            if leaf in DOWNLOADS and alias.asname:
                names.add(alias.asname)
    return names


def _strings(tree: ast.AST) -> dict[str, str]:
    bound: dict[str, str] = {}
    for node in tree.body if isinstance(tree, ast.Module) else []:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            bound[node.targets[0].id] = node.value.value
    return bound


def unpinned_downloads(source: str, filename: str = "<snippet>") -> list[str]:
    """Lines that download weights without a full commit revision."""
    tree = ast.parse(source)
    bound = _strings(tree)
    names = _download_names(tree)
    findings = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _callee(node) not in names:
            continue
        revision = next(
            (kw.value for kw in node.keywords if kw.arg == "revision"), None
        )
        if isinstance(revision, ast.Constant) and isinstance(revision.value, str):
            text = revision.value
        elif isinstance(revision, ast.Name):
            text = bound.get(revision.id)
        else:
            text = None
        name = _callee(node)
        where = f"{filename}:{node.lineno}: {name}()"
        if text is None:
            findings.append(
                f"{where} must pass revision=<40-hex commit>. "
                "An omitted revision downloads whatever the Hub holds now."
            )
        elif not COMMIT.fullmatch(text):
            findings.append(
                f"{where} revision={text!r} is not a 40-hex commit. "
                "Pin the revision this script was tested with."
            )
    return findings


def test_repository_downloads_pin_a_commit():
    findings = []
    for path in ROOT.rglob("*.py"):
        rel_parts = path.relative_to(ROOT).parts
        if any(
            part.startswith(".") or part in {"__pycache__", "venv"}
            for part in rel_parts
        ):
            continue
        findings.extend(
            unpinned_downloads(path.read_text(), str(path.relative_to(ROOT)))
        )
    assert findings == []


def test_unpinned_sidon_downloads_are_rejected():
    findings = unpinned_downloads(UNPINNED_SIDON, "restore/sidon.py")
    assert len(findings) == 3
    assert all("revision=<40-hex commit>" in item for item in findings)


def test_branch_name_revision_is_rejected():
    source = 'hf_hub_download("org/repo", "weights.pt", revision="main")\n'
    (finding,) = unpinned_downloads(source, "restore/sidon.py")
    assert "not a 40-hex commit" in finding


def test_renamed_download_is_rejected():
    source = (
        "from huggingface_hub import hf_hub_download as fetch\n"
        'fetch("org/repo", "weights.pt")\n'
    )
    (finding,) = unpinned_downloads(source, "restore/sidon.py")
    assert "fetch()" in finding
    assert "revision=<40-hex commit>" in finding
