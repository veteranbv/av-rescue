import os
import signal
import subprocess
import wave

import numpy as np
import pytest
from conftest import speech_like, write_wav

LOUDNORM_REPORT = """
[Parsed_loudnorm_0 @ 0x600]
{
	"input_i" : "-25.31",
	"input_tp" : "-3.02",
	"input_lra" : "11.50",
	"input_thresh" : "-35.80",
	"output_i" : "-24.00",
	"output_tp" : "-2.00",
	"output_lra" : "9.10",
	"output_thresh" : "-34.40",
	"normalization_type" : "dynamic",
	"target_offset" : "0.10"
}
"""


def test_parse_loudnorm(restore):
    assert restore.parse_loudnorm("ffmpeg log noise\n" + LOUDNORM_REPORT) == (
        -25.31,
        -3.02,
    )


def test_parse_loudnorm_silence(restore):
    report = LOUDNORM_REPORT.replace('"-25.31"', '"-inf"')
    assert restore.parse_loudnorm(report)[0] == float("-inf")


@pytest.mark.parametrize("title", ["Réunion".encode("latin-1"), "会议".encode("gbk")])
def test_measure_reads_past_a_tag_that_is_not_utf8(restore, ffmpeg, tmp_path, title):
    wav = write_wav(tmp_path / "in.wav", speech_like(3, 16_000, 1), 16_000)
    plain = restore.measure(wav)
    title += b"\0" * (2 - len(title) % 2)
    tag = b"INFOINAM" + len(title).to_bytes(4, "little") + title
    data = bytearray(wav.read_bytes())
    data += b"LIST" + len(tag).to_bytes(4, "little") + tag
    data[4:8] = (len(data) - 8).to_bytes(4, "little")
    wav.write_bytes(data)
    assert restore.measure(wav) == plain


def test_master_filter_keeps_length_and_timing(restore):
    chain = restore.master_filter(4.5, 16_000, 320_000)
    assert chain.startswith("volume=4.50dB,aresample=64000,alimiter=")
    assert "latency=1" in chain
    assert chain.endswith("apad=whole_len=320000,atrim=end_sample=320000")


def read_wav(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float64)


def test_master_stage_is_sample_exact(restore, ffmpeg, tmp_path):
    """Mastering adds gain and limits peaks without moving or resizing audio."""
    rate = 16_000
    source = speech_like(12, rate, seed=7) * 0.2
    src = write_wav(tmp_path / "in.wav", source, rate)
    out = tmp_path / "out.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(src),
            "-af",
            restore.master_filter(12.0, rate, len(source)),
            str(out),
        ],
        check=True,
    )
    a, b = read_wav(src), read_wav(out)
    assert len(b) == len(a)
    corr = np.correlate(b[1000:-1000], a[1000 + 50 : -1000 - 50], mode="valid")
    assert int(np.argmax(corr)) - 50 == 0
    lufs, true_peak = restore.measure(out)
    assert true_peak <= restore.PEAK_CEILING_DB + 0.5
    assert lufs == pytest.approx(restore.measure(src)[0] + 12, abs=1.5)


def test_restore_hardlink_output_rejected(restore, tmp_path, monkeypatch):
    src = write_wav(tmp_path / "in.wav", np.full(16_000, 0.2), 16_000)
    hardlink = tmp_path / "same.wav"
    hardlink.hardlink_to(src)
    monkeypatch.setattr("sys.argv", ["restore.py", str(src), "-o", str(hardlink)])
    with pytest.raises(SystemExit, match="overwrite the input"):
        restore.main()


def test_restore_refuses_an_unusable_output_before_it_starts(
    restore, tmp_path, monkeypatch
):
    src = write_wav(tmp_path / "in.wav", np.full(16_000, 0.2), 16_000)
    folder = tmp_path / "folder"
    folder.mkdir()
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)

    def started(*args, **kwargs):
        raise AssertionError("started to work on the recording")

    monkeypatch.setattr(restore.subprocess, "run", started)
    outputs = {
        folder: "is a folder",
        tmp_path / ("a" * 252 + ".wav"): "cannot write",
        locked / "out.wav": "cannot write to",
    }
    if os.name == "nt" or os.geteuid() == 0:
        del outputs[locked / "out.wav"]  # the mode does not keep these out
    for output, message in outputs.items():
        monkeypatch.setattr("sys.argv", ["restore.py", str(src), "-o", str(output)])
        with pytest.raises(SystemExit, match=message):
            restore.main()
    assert list(folder.iterdir()) == []


def test_restore_stop_handler_disarms_every_stop_signal(restore, monkeypatch):
    calls = []
    monkeypatch.setattr(
        restore.signal, "signal", lambda sig, handler: calls.append((sig, handler))
    )
    with pytest.raises(SystemExit) as exc_info:
        restore._handle_stop(restore.signal.SIGTERM, None)
    assert exc_info.value.code == 128 + restore.signal.SIGTERM
    names = ("SIGINT", "SIGTERM", "SIGHUP")
    assert calls == [
        (getattr(restore.signal, name), restore.signal.SIG_IGN) for name in names
    ]


def test_stop_reaches_the_program_without_process_groups(
    restore, tmp_path, monkeypatch
):
    """Windows has no killpg, and no SIGKILL either."""
    uv = tmp_path / "uv"
    uv.write_text("#!/bin/sh\nexec sleep 60\n")
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.delattr(os, "killpg")
    monkeypatch.delattr(signal, "SIGKILL")
    started = []

    class Interrupted(subprocess.Popen):
        def wait(self, timeout=None):
            if self not in started:
                started.append(self)
                raise KeyboardInterrupt
            return super().wait(timeout)

        def kill(self):
            self.send_signal(9)

    monkeypatch.setattr(subprocess, "Popen", Interrupted)
    try:
        with pytest.raises(KeyboardInterrupt):
            restore.uv_script("wpe.py")
        assert started[0].returncode == -9
    finally:
        started[0].kill()
        started[0].wait(timeout=10)
