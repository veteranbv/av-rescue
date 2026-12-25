"""Which mastered files restore.py publishes, with every audio tool faked."""

import math
from pathlib import Path

import pytest


@pytest.fixture
def master(restore, tmp_path, monkeypatch):
    """Run restore over a good earlier output. Returns that path and the pass count."""
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    src.write_bytes(b"recording")
    dst.write_bytes(b"earlier output")

    def run(cleaned_lufs, *pass_lufs, dst=dst):
        levels = iter(pass_lufs)
        passes = []

        def ffmpeg(*args):
            target = Path(args[-1])
            if ".partial-" in target.name:
                passes.append(target)
            target.write_bytes(f"pass {len(passes)}".encode())

        def measure(path):
            return (next(levels) if ".partial-" in path.name else cleaned_lufs), -3.0

        argv = ["restore.py", str(src), "-o", str(dst), "--no-level"]
        info = {"sample_rate": "16000", "channels": 1, "duration_ts": "16000"}
        monkeypatch.setattr("sys.argv", argv)
        monkeypatch.setattr(restore.shutil, "which", lambda tool: f"/bin/{tool}")
        monkeypatch.setattr(restore, "probe", lambda *_: info)
        monkeypatch.setattr(restore, "denoise", lambda _src, out, _: out.touch())
        monkeypatch.setattr(restore, "ffmpeg", ffmpeg)
        monkeypatch.setattr(restore, "measure", measure)
        try:
            restore.main()
        finally:
            assert list(tmp_path.glob(".*.partial-*")) == []
        return passes

    return dst, run


def test_output_name_may_be_as_long_as_the_drive_allows(master, tmp_path):
    longest = tmp_path / ("a" * 251 + ".wav")
    master[1](-25.0, -18.0, dst=longest)
    assert longest.read_bytes() == b"pass 1"


def test_silent_master_is_not_published(master):
    dst, run = master
    with pytest.raises(SystemExit, match="mastered output is silent"):
        run(-25.0, -math.inf, -math.inf)
    assert dst.read_bytes() == b"earlier output"


@pytest.mark.parametrize("cleaned_lufs", [-80.0, -math.inf])
def test_silent_recording_is_refused_before_mastering(master, cleaned_lufs):
    dst, run = master
    with pytest.raises(SystemExit, match="silent after cleanup"):
        run(cleaned_lufs, -18.0)
    assert dst.read_bytes() == b"earlier output"


@pytest.mark.parametrize(("pass_lufs", "count"), [([-18.0], 1), ([-22.0, -18.1], 2)])
def test_quiet_master_gets_a_second_pass(master, pass_lufs, count):
    dst, run = master
    assert len(run(-25.0, *pass_lufs)) == count
    assert dst.read_bytes() == f"pass {count}".encode()
