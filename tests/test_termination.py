"""SIGTERM must not leave intermediate audio behind.

restore.py grew a handler for this in 14475fe. sync.py's export still
writes a partial file beside the video and only deletes it when the
process exits normally.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import http.client
import numpy as np
import pytest

from conftest import write_wav

ROOT = Path(__file__).resolve().parents[1]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait(ready, timeout: float, detail: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if ready():
            return
        time.sleep(0.05)
    raise AssertionError(detail)


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)


def test_restore_sigterm_removes_intermediate_audio(tmp_path, ffmpeg):
    """A SIGTERM mid-restore leaves no work directory and no output file."""
    src = write_wav(tmp_path / "in.wav", np.full(16_000, 0.2), 16_000)
    dst = tmp_path / "out.wav"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pid_file = tmp_path / "deep-filter.pid"
    (bin_dir / "deep-filter").write_text(
        f'#!/bin/sh\necho $$ > "{pid_file}"\nexec sleep 60\n'
    )
    (bin_dir / "deep-filter").chmod(0o755)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["TMPDIR"] = str(scratch)
    proc = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "restore" / "restore.py"),
            str(src),
            "-o",
            str(dst),
        ],
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:

        def work() -> list[Path]:
            return list(scratch.glob("av-rescue-*"))

        _wait(work, 15, "restore never created its work directory")
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
        assert work() == []
        assert not dst.exists()
    finally:
        _stop(proc)
        if pid_file.exists():
            child = int(pid_file.read_text().strip() or "0")
            if child and _alive(child):
                os.kill(child, signal.SIGKILL)


@pytest.mark.parametrize(
    ("signals", "code"),
    [
        pytest.param([signal.SIGTERM], 128 + signal.SIGTERM, id="term"),
        pytest.param([signal.SIGINT, signal.SIGINT], 0, id="int-int"),
        pytest.param([signal.SIGINT, signal.SIGTERM], 0, id="int-term"),
        pytest.param(
            [signal.SIGTERM, signal.SIGINT], 128 + signal.SIGTERM, id="term-int"
        ),
    ],
)
def test_sync_stop_drops_partial_export(tmp_path, ffmpeg, signals, code):
    """Stopping mid-export deletes the partial file and ffmpeg, also when asked twice."""
    real_ffmpeg = shutil.which("ffmpeg")
    tone = write_wav(tmp_path / "tone.wav", np.full(16_000, 0.2), 8_000)
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            real_ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x48:r=5:d=2",
            "-i",
            str(tone),
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-shortest",
            str(clip),
        ],
        check=True,
    )
    partial = tmp_path / ".clip.synced.partial.mp4"
    final = tmp_path / "clip.synced.mp4"
    pid_file = tmp_path / "encoder.pid"
    stopping = tmp_path / "encoder.stopping"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "ffmpeg"
    wrapper.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        '  case "$arg" in\n'
        "    *.partial.*)\n"
        "      trap '' INT\n"
        f"""      trap ': > "{stopping}"; sleep 1; exit 255' TERM\n"""
        "      sleep 0.3\n"
        f'      echo $$ > "{pid_file}"\n'
        '      printf partial > "$arg"\n'
        "      while :; do sleep 0.05; done\n"
        "      ;;\n"
        "  esac\n"
        "done\n"
        f'exec "{real_ffmpeg}" "$@"\n'
    )
    wrapper.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "sync" / "sync.py"),
            str(clip),
            str(tone),
            "--no-browser",
            "--port",
            "0",
        ],
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        url = ""
        log = ""
        deadline = time.monotonic() + 15
        assert proc.stdout is not None
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            log += line
            if "av-sync running at " in line:
                url = line.split("av-sync running at ", 1)[1].split()[0]
                break
        assert url, log
        port = urllib.parse.urlsplit(url).port
        body = json.dumps(
            {"video": "m0", "audio": "m1", "anchors": [{"video": 0, "audio": 0}]}
        ).encode()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/export",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            },
        )
        status = conn.getresponse().status
        assert status == 200, log
        _wait(partial.exists, 10, f"export never wrote a partial file\n{log}")
        os.kill(proc.pid, signals[0])
        for repeat in signals[1:]:
            _wait(stopping.exists, 10, "ffmpeg was never asked to stop")
            os.kill(proc.pid, repeat)
        assert proc.wait(timeout=10) == code
        assert not partial.exists()
        assert not final.exists()
        assert not _alive(int(pid_file.read_text()))
    finally:
        _stop(proc)
        if pid_file.exists():
            child = int(pid_file.read_text().strip() or "0")
            if child and _alive(child):
                os.kill(child, signal.SIGKILL)


def _fake_restore_bin(
    tmp_path: Path, real_ffmpeg: str, master_action: str, pid_file: Path | None = None
) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    # Pass-through deep-filter that copies staged input into -o dir.
    df = bin_dir / "deep-filter"
    df.write_text(
        "#!/bin/sh\n"
        'out_dir=""\n'
        'src=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "-o" ]; then out_dir="$2"; shift 2; continue; fi\n'
        '  src="$1"; shift\n'
        "done\n"
        'mkdir -p "$out_dir"\n'
        'cp "$src" "$out_dir/$(basename "$src")"\n'
    )
    df.chmod(0o755)
    pid_line = f'      echo $$ > "{pid_file}"\n' if pid_file else ""
    wrapper = bin_dir / "ffmpeg"
    wrapper.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        '  case "$arg" in\n'
        "    *.partial-*)\n"
        f"{pid_line}"
        '      printf partial > "$arg"\n'
        f"      {master_action}\n"
        "      ;;\n"
        "  esac\n"
        "done\n"
        f'exec "{real_ffmpeg}" "$@"\n'
    )
    wrapper.chmod(0o755)
    return bin_dir


def test_restore_sigterm_during_master_preserves_existing_dst_and_cleans_partial(
    tmp_path, ffmpeg
):
    """SIGTERM during mastering leaves existing dst intact and removes partials."""
    real_ffmpeg = shutil.which("ffmpeg")
    assert real_ffmpeg is not None
    src = write_wav(tmp_path / "in.wav", np.full(16_000, 0.2), 16_000)
    dst = tmp_path / "out.wav"
    dst.write_bytes(b"existing-good-master")
    pid_file = tmp_path / "master.pid"
    bin_dir = _fake_restore_bin(tmp_path, real_ffmpeg, "exec sleep 60", pid_file)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["TMPDIR"] = str(scratch)
    proc = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "restore" / "restore.py"),
            str(src),
            "-o",
            str(dst),
            "--no-level",
        ],
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:

        def master_running() -> bool:
            return pid_file.exists() and bool(pid_file.read_text().strip())

        _wait(master_running, 15, "restore never reached staged mastering ffmpeg")
        assert list(tmp_path.glob(".out.partial-*")) != []
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
        assert dst.read_bytes() == b"existing-good-master"
        assert list(tmp_path.glob(".out.partial-*")) == []
        assert list(scratch.glob("av-rescue-*")) == []
        assert not _alive(int(pid_file.read_text().strip()))
    finally:
        _stop(proc)
        if pid_file.exists():
            child = int(pid_file.read_text().strip() or "0")
            if child and _alive(child):
                os.kill(child, signal.SIGKILL)


def test_restore_master_failure_preserves_existing_dst_and_cleans_partial(
    tmp_path, ffmpeg
):
    """An ffmpeg error during mastering leaves existing dst intact and no partial."""
    real_ffmpeg = shutil.which("ffmpeg")
    assert real_ffmpeg is not None
    src = write_wav(tmp_path / "in.wav", np.full(16_000, 0.2), 16_000)
    dst = tmp_path / "out.wav"
    dst.write_bytes(b"existing-good-master")
    bin_dir = _fake_restore_bin(tmp_path, real_ffmpeg, "exit 1")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["TMPDIR"] = str(scratch)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "restore" / "restore.py"),
            str(src),
            "-o",
            str(dst),
            "--no-level",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert dst.read_bytes() == b"existing-good-master"
    assert list(tmp_path.glob(".out.partial-*")) == []
    assert list(scratch.glob("av-rescue-*")) == []
