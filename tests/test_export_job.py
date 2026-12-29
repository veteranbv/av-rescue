"""What a failed or stopped export does to ffmpeg and to the files on disk."""

import subprocess
import threading
import time
from pathlib import Path

import pytest


class FakeFfmpeg:
    """Stands in for Popen. Its output closes a moment after it exits."""

    def __init__(self, returncode=0, *, running=False, ignores_terminate=False):
        self.returncode = returncode
        self.ignores_terminate = ignores_terminate
        self.signals = []
        self.exited = threading.Event()
        if not running:
            self.exited.set()
        self.stdout = self._output()

    def _output(self):
        self.exited.wait()
        time.sleep(0.1)
        yield from ()

    def poll(self):
        return self.returncode if self.exited.is_set() else None

    def terminate(self):
        self.signals.append("terminate")
        if not self.ignores_terminate:
            self.exited.set()

    def kill(self):
        self.signals.append("kill")
        self.exited.set()

    def wait(self, timeout=None):
        if not self.exited.wait(None if timeout is None else 0.1):
            raise subprocess.TimeoutExpired("ffmpeg", timeout)
        return self.returncode


@pytest.fixture
def export(sync, tmp_path, monkeypatch):
    """Start an export over a good earlier one, with a fake ffmpeg."""
    out = tmp_path / "clip.synced.mp4"
    out.write_bytes(b"earlier export")

    def signal_fake(proc, *, force):
        if proc.poll() is None:
            proc.kill() if force else proc.terminate()

    monkeypatch.setattr(sync, "stop_group", signal_fake)

    def start(proc):
        spawned = threading.Event()

        def popen(cmd, **_kwargs):
            partial = Path(cmd[-1])
            assert partial != out
            partial.write_bytes(b"new bytes")
            spawned.set()
            if isinstance(proc, Exception):
                raise proc
            return proc

        monkeypatch.setattr(sync.subprocess, "Popen", popen)
        job = sync.ExportJob()
        job.start(["ffmpeg", str(out)], out, 1.0)
        assert spawned.wait(5)
        return job, out

    return start


@pytest.mark.parametrize("proc", [FakeFfmpeg(returncode=1), OSError("no ffmpeg")])
def test_failed_export_keeps_the_earlier_one(export, proc):
    job, out = export(proc)
    job._thread.join(5)
    assert job.status()["state"] == "error"
    assert out.read_bytes() == b"earlier export"
    assert list(out.parent.iterdir()) == [out]


def test_export_ends_when_its_partial_name_is_too_long(sync, tmp_path, monkeypatch):
    """The name of the partial file is longer than that of the export."""
    out = tmp_path / f"{'a' * 240}.mp4"
    out.write_bytes(b"earlier export")
    monkeypatch.setattr(
        sync.subprocess, "Popen", lambda *args, **kwargs: FakeFfmpeg(returncode=1)
    )
    job = sync.ExportJob()
    for _ in range(2):  # a second export can start
        job.start(["ffmpeg", str(out)], out, 1.0)
        job._thread.join(5)
        assert job.status()["state"] == "error"
        assert "too long" in job.status()["error"]
    assert out.read_bytes() == b"earlier export"


def test_second_export_is_refused_while_one_runs(sync, export):
    proc = FakeFfmpeg(running=True)
    job, out = export(proc)
    try:
        with pytest.raises(sync.ApiError) as error:
            job.start(["ffmpeg", str(out)], out, 1.0)
        assert error.value.status == sync.HTTPStatus.CONFLICT
    finally:
        proc.kill()


@pytest.mark.parametrize("ignores_terminate", [False, True])
def test_cancel_stops_ffmpeg_and_waits_for_the_worker(export, ignores_terminate):
    proc = FakeFfmpeg(running=True, ignores_terminate=ignores_terminate)
    job, out = export(proc)
    worker = job._thread
    try:
        job.cancel()
        expected = ["terminate", "kill"] if ignores_terminate else ["terminate"]
        assert proc.signals == expected
        assert not worker.is_alive()
        assert out.read_bytes() == b"earlier export"
        assert list(out.parent.iterdir()) == [out]
    finally:
        proc.exited.set()


def test_cancel_removes_a_partial_the_worker_left(sync, tmp_path):
    job = sync.ExportJob()
    job._partial = tmp_path / "left.partial.mp4"
    job._partial.write_bytes(b"new bytes")
    job.cancel()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("late", [False, True], ids=["start", "publish"])
def test_unselected_source_alias(sync, tmp_path, monkeypatch, late):
    source = tmp_path / "clip.synced.MP4"
    out = tmp_path / "clip.synced.mp4"
    job = sync.ExportJob([tmp_path / "clip.mp4", tmp_path / "sound.wav", source])

    def alias():
        source.write_bytes(b"original")
        if not out.exists():  # Case-sensitive CI
            out.hardlink_to(source)

    def encode(cmd, **kwargs):
        if late:
            alias()
        Path(cmd[-1]).write_bytes(b"export")
        return FakeFfmpeg()

    monkeypatch.setattr(sync.subprocess, "Popen", encode)
    if late:
        job.start(["ffmpeg", str(out)], out, 1)
        job._thread.join(5)
        assert job.status()["state"] == "error"
    else:
        alias()
        with pytest.raises(sync.ApiError) as exc:
            job.start(["ffmpeg", str(out)], out, 1)
        assert exc.value.status == 409
    assert out.samefile(source)
    assert source.read_bytes() == b"original"
    assert not list(tmp_path.glob(".*.partial-*"))
