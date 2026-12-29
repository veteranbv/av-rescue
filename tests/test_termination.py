"""Stop signals must not leave intermediate audio or running programs behind."""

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


def ignore_hangup() -> None:
    """What nohup does before it starts a program."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)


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
    ("signals", "code", "nohup"),
    [
        pytest.param([signal.SIGTERM], 128 + signal.SIGTERM, False, id="term"),
        pytest.param([signal.SIGHUP], 128 + signal.SIGHUP, False, id="hup"),
        pytest.param([signal.SIGTERM], 128 + signal.SIGTERM, True, id="nohup-term"),
        pytest.param([signal.SIGINT, signal.SIGINT], 0, False, id="int-int"),
        pytest.param([signal.SIGINT, signal.SIGTERM], 0, False, id="int-term"),
        pytest.param([signal.SIGINT, signal.SIGHUP], 0, False, id="int-hup"),
        pytest.param(
            [signal.SIGTERM, signal.SIGINT], 128 + signal.SIGTERM, False, id="term-int"
        ),
        pytest.param(
            [signal.SIGTERM, signal.SIGHUP], 128 + signal.SIGTERM, False, id="term-hup"
        ),
        pytest.param(
            [signal.SIGHUP, signal.SIGTERM], 128 + signal.SIGHUP, False, id="hup-term"
        ),
    ],
)
def test_sync_stop_drops_partial_export(tmp_path, ffmpeg, signals, code, nohup):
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
        "    *.partial-*)\n"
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
        preexec_fn=ignore_hangup if nohup else None,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def partials() -> list[Path]:
        return list(tmp_path.glob(".clip.synced.partial-*.mp4"))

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
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/media")
        video, audio = [m["id"] for m in json.load(conn.getresponse())["media"]]
        body = json.dumps(
            {"video": video, "audio": audio, "anchors": [{"video": 0, "audio": 0}]}
        ).encode()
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
        _wait(partials, 10, f"export never wrote a partial file\n{log}")
        if nohup:
            os.kill(proc.pid, signal.SIGHUP)
            with pytest.raises(subprocess.TimeoutExpired):
                proc.wait(timeout=0.5)
        os.kill(proc.pid, signals[0])
        for repeat in signals[1:]:
            _wait(stopping.exists, 10, "ffmpeg was never asked to stop")
            os.kill(proc.pid, repeat)
        assert proc.wait(timeout=10) == code
        assert not partials()
        assert not final.exists()
        assert not _alive(int(pid_file.read_text()))
    finally:
        _stop(proc)
        if pid_file.exists():
            child = int(pid_file.read_text().strip() or "0")
            if child and _alive(child):
                os.kill(child, signal.SIGKILL)


@pytest.mark.parametrize("copying", [True, False], ids=["copying", "serving"])
@pytest.mark.parametrize(
    ("stop", "code"),
    [(signal.SIGTERM, 143), (signal.SIGHUP, 129), (signal.SIGINT, None)],
    ids=["term", "hup", "int"],
)
def test_sync_stop_drops_the_copies_for_the_page(tmp_path, ffmpeg, stop, code, copying):
    """The copy of a file that starts late can be as large as the recording."""
    real_ffmpeg = shutil.which("ffmpeg")
    clip = tmp_path / "late.mkv"
    subprocess.run(
        [real_ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s=64x48:r=5:d=3",
         "-c:v", "mpeg4", "-output_ts_offset", "1.5", str(clip)],
        check=True,
    )  # fmt: skip
    tone = write_wav(tmp_path / "tone.wav", np.full(16_000, 0.2), 8_000)
    pid_file = tmp_path / "copy.pid"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "ffmpeg"
    wrapper.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        '  case "$arg" in\n'
        "    */av-sync-*/*.mkv)\n"
        '      printf partial > "$arg"\n'
        f'      echo $$ > "{pid_file}"\n'
        "      exec sleep 60\n"
        "      ;;\n"
        "  esac\n"
        "done\n"
        f'exec "{real_ffmpeg}" "$@"\n'
    )
    wrapper.chmod(0o755)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = os.environ.copy()
    if copying:
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["TMPDIR"] = str(scratch)
    log = tmp_path / "log"
    with log.open("wb") as out:
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "sync" / "sync.py"), str(clip), str(tone),
             "--no-browser", "--port", "0"],
            env=env,
            start_new_session=True,
            stdout=out,
            stderr=subprocess.STDOUT,
        )  # fmt: skip
    try:

        def ready() -> bool:
            if copying:
                return pid_file.exists() and pid_file.read_text().endswith("\n")
            return b"av-sync running at " in log.read_bytes()

        _wait(ready, 15, "sync never got this far")
        assert len(list(scratch.glob("av-sync-*/*.mkv"))) == 1
        os.kill(proc.pid, stop)
        if code is None:  # Ctrl+C is how to end the server, but not a copy.
            code = 130 if copying else 0
        assert proc.wait(timeout=10) == code, log.read_text()
        assert list(scratch.iterdir()) == []
        assert "Traceback" not in log.read_text()
        assert not copying or not _alive(int(pid_file.read_text()))
    finally:
        _stop(proc)


def _fake_restore_bin(
    tmp_path: Path,
    real_ffmpeg: str,
    master_action: str | None,
    pid_file: Path | None = None,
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
    if master_action is None:  # The real ffmpeg will do.
        return bin_dir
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


@pytest.mark.parametrize(
    "stop", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT], ids=["term", "hup", "int"]
)
def test_restore_stopped_during_master_preserves_existing_dst_and_cleans_partial(
    tmp_path, ffmpeg, stop
):
    """Stopping during mastering leaves existing dst intact and removes partials."""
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
        os.kill(proc.pid, stop)
        assert proc.wait(timeout=10) == 128 + stop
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


def _restore(tmp_path: Path, *args: str, **kwargs):
    """Start restore.py with the stand-in programs from _fake_restore_bin."""
    write_wav(tmp_path / "in.wav", np.full(16_000, 0.2), 16_000)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    path = f"{tmp_path / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    return subprocess.Popen(
        [sys.executable, str(ROOT / "restore" / "restore.py"), str(tmp_path / "in.wav"),
         "--no-level", *args],
        env={**os.environ, "PATH": path, "TMPDIR": str(scratch)},
        start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kwargs,
    )  # fmt: skip


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT], ids=["term", "hup", "int"])  # fmt: skip
def test_restore_stops_the_program_that_uv_started(tmp_path, ffmpeg, stop):
    """uv runs a stage as its own child, which a signal to uv alone may not reach."""
    bin_dir = _fake_restore_bin(tmp_path, shutil.which("ffmpeg"), "exit 1")
    pid_file = tmp_path / "stage.pid"
    (bin_dir / "uv").write_text(
        f'#!/bin/sh\nsleep 60 &\necho $! > "{pid_file}"\nwait\n'
    )
    (bin_dir / "uv").chmod(0o755)
    proc = _restore(tmp_path, "--wpe")
    child = 0
    try:
        _wait(
            lambda: pid_file.exists() and pid_file.read_text().strip(),
            15,
            "uv never ran",
        )
        child = int(pid_file.read_text())
        os.kill(proc.pid, stop)
        assert proc.wait(timeout=10) == 128 + stop
        _wait(lambda: not _alive(child), 5, "the stage is still running")
        assert list((tmp_path / "scratch").glob("av-rescue-*")) == []
    finally:
        _stop(proc)
        if child and _alive(child):
            os.kill(child, signal.SIGKILL)


def test_restore_reports_a_failed_stage(tmp_path, ffmpeg):
    bin_dir = _fake_restore_bin(tmp_path, shutil.which("ffmpeg"), "exit 1")
    (bin_dir / "uv").write_text("#!/bin/sh\nexit 3\n")
    (bin_dir / "uv").chmod(0o755)
    output, _ = (proc := _restore(tmp_path, "--wpe")).communicate(timeout=20)
    assert proc.returncode == 1 and "uv failed (exit 3)" in output


def test_nohup_keeps_a_restore_running(tmp_path, ffmpeg):
    """A program started with nohup must go on when the terminal closes."""
    pid_file = tmp_path / "master.pid"
    _fake_restore_bin(tmp_path, shutil.which("ffmpeg"), "exec sleep 60", pid_file)
    proc = _restore(tmp_path, preexec_fn=ignore_hangup)
    try:
        _wait(
            lambda: pid_file.exists() and pid_file.read_text().strip(),
            15,
            "no mastering",
        )
        os.kill(proc.pid, signal.SIGHUP)
        with pytest.raises(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)
        os.kill(proc.pid, signal.SIGTERM)
        assert proc.wait(timeout=10) == 128 + signal.SIGTERM
    finally:
        _stop(proc)


@pytest.mark.parametrize(
    ("before", "after"), [(None, 0o640), (0o664, 0o664)], ids=["new", "replaced"]
)
def test_restore_output_is_as_readable_as_any_other_file(
    tmp_path, ffmpeg, before, after
):
    _fake_restore_bin(tmp_path, shutil.which("ffmpeg"), None)
    dst = tmp_path / "out.wav"
    if before is not None:
        dst.write_bytes(b"old")
        dst.chmod(before)
    proc = _restore(tmp_path, "-o", str(dst), preexec_fn=lambda: os.umask(0o027))
    output, _ = proc.communicate(timeout=20)
    assert proc.returncode == 0, output
    assert dst.stat().st_mode & 0o777 == after


@pytest.mark.parametrize("suffix", [".mp3", ".flac", ".m4a", ".xyz"])
def test_restore_refuses_an_output_format_before_the_work(tmp_path, ffmpeg, suffix):
    bin_dir = _fake_restore_bin(tmp_path, shutil.which("ffmpeg"), None)
    (bin_dir / "deep-filter").write_text(
        f'#!/bin/sh\necho ran > "{tmp_path}/ran"\nexit 1\n'
    )
    dst = tmp_path / f"out{suffix}"
    output, _ = (proc := _restore(tmp_path, "-o", str(dst))).communicate(timeout=20)
    assert proc.returncode == 1
    assert suffix in output and ".wav" in output
    assert not dst.exists() and not (tmp_path / "ran").exists()


@pytest.mark.parametrize("name", ["out.WAV", "out.mka", "out"])
def test_restore_still_writes_every_format_that_worked(tmp_path, ffmpeg, name):
    _fake_restore_bin(tmp_path, shutil.which("ffmpeg"), None)
    output, _ = (proc := _restore(tmp_path, "-o", str(tmp_path / name))).communicate(
        timeout=20
    )
    assert proc.returncode == 0, output
    assert (tmp_path / name).stat().st_size > 1000


@pytest.mark.parametrize("where", ["unlink", "rmtree"])
def test_stop_during_failed_restore_cleanup(tmp_path, ffmpeg, monkeypatch, where):
    tools = _fake_restore_bin(tmp_path, shutil.which("ffmpeg"), "exit 1")
    if where == "rmtree":
        (tools / "deep-filter").write_text("#!/bin/sh\nexit 1\n")
    # Deliver the first stop precisely as Python starts removing the file or tree.
    event, pattern = (
        ("os.remove", ".partial-")
        if where == "unlink"
        else ("shutil.rmtree", "av-rescue-")
    )
    (tmp_path / "sitecustomize.py").write_text(
        f"""
import os, sys, signal
def stop(event, args):
    if event == {event!r} and {pattern!r} in str(args[0]):
        open({str(tmp_path / "hit")!r}, "w").close()
        os.kill(os.getpid(), signal.SIGTERM)
sys.addaudithook(stop)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    dst = tmp_path / "out.wav"
    dst.write_bytes(b"original")
    proc = _restore(tmp_path, "-o", str(dst))
    output, _ = proc.communicate(timeout=15)
    assert (tmp_path / "hit").exists(), output
    assert not list(tmp_path.glob(".*.partial-*"))
    assert not list((tmp_path / "scratch").iterdir())
    assert dst.read_bytes() == b"original"
    assert proc.returncode != 0


def test_stop_during_envelope(tmp_path):
    pid = tmp_path / "analysis.pid"
    wrapper = tmp_path / "ffmpeg"
    wrapper.write_text(f'#!/bin/sh\ntrap "" TERM\necho $$ > "{pid}"\nexec sleep 60\n')
    wrapper.chmod(0o755)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            """
import signal, sync
from pathlib import Path
signal.signal(signal.SIGTERM, sync._handle_stop)
item = sync.Media("a", Path("a.wav"), "a.wav", False, 1, 8000)
sync.serve(sync.App([item]), 0, False)
""",
        ],
        cwd=ROOT / "sync",
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        url = proc.stdout.readline().split()[3]
        conn = http.client.HTTPConnection(
            "127.0.0.1", urllib.parse.urlsplit(url).port, timeout=5
        )
        conn.request("GET", "/api/envelope/a")
        _wait(lambda: pid.exists() and pid.read_text().strip(), 5, "no decoder")
        proc.terminate()
        assert proc.wait(timeout=10) == 143
        assert not _alive(int(pid.read_text()))
    finally:
        _stop(proc)
        if pid.exists() and pid.read_text().strip() and _alive(int(pid.read_text())):
            os.kill(int(pid.read_text()), signal.SIGKILL)
