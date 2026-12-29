#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Clean up a speech recording: denoise, level, and master it to a loudness.

The default chain never invents audio. DeepFilterNet removes noise, slow
leveling evens out near and far talkers, and a fixed gain into a limiter sets
the final loudness. Two optional stages go further on reverb:

  --wpe    linear-prediction dereverb. Mild, cannot change what was said.
  --sidon  generative restoration. Removes reverb that filters cannot and
           extends bandwidth to 48 kHz, but it regenerates the voice and can
           garble words in very quiet or noisy stretches. Listen to all of it.

The output is mono with the same duration and timeline as the input, so it
drops into a video edit in place of the original track.

Needs ffmpeg/ffprobe and the DeepFilterNet `deep-filter` binary on PATH.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NoReturn

HERE = Path(__file__).resolve().parent

# Slow, non-pumping leveling: 500 ms frames, a 71-frame (~35 s) Gaussian
# window, 0.9 peak target, at most 20x (26 dB) gain, light compression. Tuned
# on an hour-long meeting whose regions ranged from -48 to -32 LUFS, where
# fast loudness normalization pumped the noise and reverb back up.
LEVEL_FILTER = "dynaudnorm=f=500:g=71:p=0.9:m=20:s=8"

# The limiter runs at 4x the sample rate, the oversampling BS.1770 uses to
# measure true peak, so its ceiling approximates a true-peak ceiling.
OVERSAMPLE = 4
PEAK_CEILING_DB = -1.5
LIMITER = "alimiter=limit={limit:.4f}:attack=5:release=50:level=false:latency=1"

# DeepFilterNet's suppression depends on input level: a 30 s clip at -52 LUFS
# came out silent, speech and all. Measured across quiet and loud stretches of
# a real meeting, -30 LUFS kept the most speech for the noise removed. Peaks
# stay under full scale because its output is 16-bit.
DENOISE_INPUT_LUFS = -30.0
DENOISE_PEAK_DB = -1.0

# DeepFilterNet works up to 48 kHz; higher input rates are resampled to this.
MAX_WORK_RATE = 48_000

# Pad audio that starts after its container does (common in screen
# recordings) so the output timeline begins where the file's does.
FROM_ZERO = "aresample=async=1:first_pts=0"
SIDON_RATE = 48_000
SILENCE_LUFS = -70.0
# EBU R128's tolerance for meeting a loudness target. Misses under half of it
# are not worth another mastering pass.
LOUDNESS_TOLERANCE = 1.0
CORRECTION_THRESHOLD = LOUDNESS_TOLERANCE / 2

# Ctrl+C, a stop request, and the terminal closing, which Windows does not have.
STOP_SIGNALS = [signal.SIGINT, signal.SIGTERM]
if hasattr(signal, "SIGHUP"):
    STOP_SIGNALS.append(signal.SIGHUP)


def fail(message: str) -> NoReturn:
    sys.exit(f"error: {message}")


def ffmpeg(*args: str | Path) -> None:
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-y", *map(str, args)]
    subprocess.run(cmd, check=True)


def probe(path: Path, entries: str) -> dict:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            entries,
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    streams = json.loads(out).get("streams", [])
    if not streams:
        fail(f"{path} has no audio stream")
    return streams[0]


def parse_loudnorm(stderr: str) -> tuple[float, float]:
    """Return (integrated LUFS, true peak dBTP) from loudnorm's JSON report."""
    decoder = json.JSONDecoder()
    pos = len(stderr)
    while True:
        start = stderr.rfind("{", 0, pos)
        if start == -1:
            raise ValueError("no loudnorm JSON report in ffmpeg stderr")
        try:
            obj, _ = decoder.raw_decode(stderr, start)
        except ValueError:
            pos = start
            continue
        if isinstance(obj, dict) and "input_i" in obj and "input_tp" in obj:
            raw_i, raw_tp = obj["input_i"], obj["input_tp"]
            if not (isinstance(raw_i, bool) or isinstance(raw_tp, bool)):
                try:
                    return float(raw_i), float(raw_tp)
                except (TypeError, ValueError):
                    pass
        pos = start


def measure(path: Path) -> tuple[float, float]:
    stderr = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "loudnorm=print_format=json",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
        errors="replace",  # ffmpeg prints the file's tags as they are
    ).stderr
    return parse_loudnorm(stderr)


def master_filter(gain_db: float, rate: int, samples: int) -> str:
    """Fixed gain, oversampled peak limiter, then pad/trim to exact length."""
    if isinstance(gain_db, bool) or not math.isfinite(gain_db):
        raise ValueError("gain_db must be finite")
    if isinstance(rate, bool) or rate <= 0:
        raise ValueError("rate must be positive")
    if isinstance(samples, bool) or samples <= 0:
        raise ValueError("samples must be positive")
    limit = 10 ** (PEAK_CEILING_DB / 20)
    return ",".join(
        [
            f"volume={gain_db:.2f}dB",
            f"aresample={rate * OVERSAMPLE}",
            LIMITER.format(limit=limit),
            f"aresample={rate}",
            f"apad=whole_len={samples}",
            f"atrim=end_sample={samples}",
        ]
    )


def uv_script(name: str, *args: str | Path) -> None:
    cmd = ["uv", "run", "--script", str(HERE / name), *map(str, args)]
    # uv runs the script as its own child, so give both a process group that
    # can be stopped as one.
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        code = proc.wait()
    except BaseException:
        with contextlib.suppress(OSError):  # It may have ended just now.
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGKILL)
            else:  # Windows
                proc.kill()
        proc.wait()
        raise
    if code:
        raise subprocess.CalledProcessError(code, cmd)


def decode(src: Path, dst: Path) -> int:
    """Write the sound of src as mono, and return the sample rate it gets."""
    info = probe(src, "stream=sample_rate,channels,channel_layout")
    rate = min(int(info["sample_rate"]), MAX_WORK_RATE)
    chain = [FROM_ZERO]
    count = info["channels"]
    if count > 2 and "channel_layout" not in info:
        # Tracks of a recorder. ffmpeg guesses that they are surround sound, and
        # would drop one of them as the subwoofer.
        tracks = "+".join(f"c{i}" for i in range(count))
        chain = ["aformat=fltp", f"pan=mono|c0={tracks}", FROM_ZERO]
    ffmpeg(
        "-i",
        src,
        "-map",
        "0:a:0",
        "-af",
        ",".join(chain),
        "-ac",
        "1",
        "-ar",
        rate,
        "-c:a",
        "pcm_f32le",
        dst,
    )
    return rate


def check_format(path: Path) -> None:
    """Write a moment of silence, to find out before the work if PCM fits there."""
    test = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", "anullsrc",
         "-t", "0.1", "-c:a", "pcm_s16le", str(path)],
        capture_output=True,
    )  # fmt: skip
    if test.returncode:
        fail(f"cannot write 16-bit PCM audio to a {path.suffix} file; use .wav")


def output_mode(dst: Path) -> int:
    """The permissions dst has, or those a new file would get."""
    if dst.exists():
        return stat.S_IMODE(dst.stat().st_mode)
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def denoise(src: Path, dst: Path, deep_filter: str) -> None:
    loudness, peak = measure(src)
    if not math.isfinite(loudness) or loudness < SILENCE_LUFS:
        fail("the recording is silent")
    staged = dst.with_name("denoise-input.wav")
    gain = min(DENOISE_INPUT_LUFS - loudness, DENOISE_PEAK_DB - peak)
    ffmpeg("-i", src, "-af", f"volume={gain:.2f}dB", "-c:a", "pcm_f32le", staged)
    # -D compensates the model's 30 ms lookahead so the timeline is unchanged.
    out_dir = dst.parent / "deep-filter"
    subprocess.run(
        [deep_filter, "--pf", "-D", "-o", str(out_dir), str(staged)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    (out_dir / staged.name).rename(dst)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("input", type=Path, help="audio or video file")
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output WAV (default: INPUT.restored.wav beside the input)",
    )
    p.add_argument("--wpe", action="store_true", help="add WPE dereverb first")
    p.add_argument(
        "--sidon",
        action="store_true",
        help="add generative Sidon restoration (slow on CPU)",
    )
    p.add_argument(
        "--no-level",
        action="store_true",
        help="keep the original dynamics instead of leveling",
    )
    p.add_argument(
        "--loudness",
        type=float,
        default=-18.0,
        metavar="LUFS",
        help="integrated loudness target (default: -18)",
    )
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="device for --sidon (default: auto)",
    )
    p.add_argument(
        "--deep-filter",
        default="deep-filter",
        metavar="PATH",
        help="DeepFilterNet binary (default: deep-filter on PATH)",
    )
    return p.parse_args()


def shield_cleanup() -> None:
    # A first stop during normal unwinding must not interrupt unlink or rmtree.
    for sig in STOP_SIGNALS:
        if signal.getsignal(sig) is _handle_stop:
            signal.signal(sig, signal.SIG_IGN)


@contextlib.contextmanager
def work_directory():
    with tempfile.TemporaryDirectory(prefix="av-rescue-") as tmp:
        try:
            yield Path(tmp)
        finally:
            shield_cleanup()


def main() -> None:
    args = parse_args()
    if not math.isfinite(args.loudness):
        fail("loudness target must be finite")
    src = args.input.resolve()
    dst = (args.output or src.with_name(f"{src.stem}.restored.wav")).resolve()
    if not src.is_file():
        fail(f"{src} not found")
    try:
        with contextlib.suppress(FileNotFoundError):
            dst.lstat()
    except OSError as e:  # the name can be too long
        fail(f"cannot write {dst}: {e.strerror}")
    if dst == src or (dst.exists() and src.samefile(dst)):
        fail("output would overwrite the input")
    if not dst.parent.is_dir():
        fail(f"output directory not found: {dst.parent}")
    if dst.is_dir():
        fail(f"output is a folder: {dst}")
    try:
        with tempfile.TemporaryFile(dir=dst.parent):
            pass
    except OSError as e:
        fail(f"cannot write to {dst.parent}: {e.strerror}")

    needed = ["ffmpeg", "ffprobe"] + (["uv"] if args.wpe or args.sidon else [])
    missing = [tool for tool in needed if not shutil.which(tool)]
    deep_filter = shutil.which(args.deep_filter)
    if not deep_filter:
        missing.append(
            f"{args.deep_filter} (https://github.com/Rikorose/DeepFilterNet/releases)"
        )
    if missing:
        fail("missing " + ", ".join(missing))

    plan = [
        ("decode", True),
        ("wpe", args.wpe),
        ("denoise", True),
        ("level", not args.no_level),
        ("sidon", args.sidon),
        ("master", True),
    ]
    stages = [name for name, enabled in plan if enabled]

    def step(name: str) -> None:
        print(f"[{stages.index(name) + 1}/{len(stages)}] {name}", flush=True)

    with work_directory() as work:
        out_suffix = dst.suffix or ".wav"
        check_format(work / f"format-test{out_suffix}")
        stage = work / "0-input.wav"
        step("decode")
        rate = decode(src, stage)
        samples = int(probe(stage, "stream=duration_ts")["duration_ts"])

        if args.wpe:
            step("wpe")
            uv_script("wpe.py", stage, work / "1-wpe.wav")
            stage = work / "1-wpe.wav"

        step("denoise")
        denoise(stage, work / "2-denoise.wav", deep_filter)
        stage = work / "2-denoise.wav"

        if not args.no_level:
            step("level")
            ffmpeg(
                "-i",
                stage,
                "-af",
                LEVEL_FILTER,
                "-c:a",
                "pcm_f32le",
                work / "3-level.wav",
            )
            stage = work / "3-level.wav"

        if args.sidon:
            step("sidon")
            uv_script("sidon.py", stage, work / "4-sidon.wav", "--device", args.device)
            stage = work / "4-sidon.wav"
            samples = round(samples * SIDON_RATE / rate)
            rate = SIDON_RATE

        step("master")
        loudness, _ = measure(stage)
        if not math.isfinite(loudness) or loudness < SILENCE_LUFS:
            fail("the recording is silent after cleanup; nothing to master")
        # Write beside dst and rename only after all passes finish so a signal
        # or ffmpeg failure never truncates dst or exposes an uncalibrated pass.
        fd, raw_partial = tempfile.mkstemp(
            dir=dst.parent,
            prefix=f".{dst.stem[:50]}.partial-",  # or it may get too long
            suffix=out_suffix,
        )
        os.close(fd)
        partial = Path(raw_partial)
        published = False
        try:
            # Limiting costs loudness, so a second pass adds back what the first
            # fell short by, as loudnorm's two-pass mode does.
            gain = args.loudness - loudness
            for _ in range(2):
                ffmpeg(
                    "-i",
                    stage,
                    "-af",
                    master_filter(gain, rate, samples),
                    "-c:a",
                    "pcm_s16le",
                    partial,
                )
                final_lufs, final_tp = measure(partial)
                if not math.isfinite(final_lufs):
                    fail("mastered output is silent")
                if args.loudness - final_lufs <= CORRECTION_THRESHOLD:
                    break
                gain += args.loudness - final_lufs
            # mkstemp keeps its files private. Some drives have no permissions.
            with contextlib.suppress(OSError):
                partial.chmod(output_mode(dst))
            partial.replace(dst)
            published = True
        finally:
            shield_cleanup()
            if not published:
                partial.unlink(missing_ok=True)

    print(
        f"wrote {dst}\n  {samples / rate:.2f} s at {rate} Hz, "
        f"{final_lufs:.1f} LUFS, {final_tp:.1f} dBTP"
    )
    if args.loudness - final_lufs > LOUDNESS_TOLERANCE:
        advice = (
            "Leveling first gets closer: drop --no-level."
            if args.no_level
            else "That is as loud as this recording goes cleanly."
        )
        print(
            f"  note: reaching {args.loudness:g} LUFS would take heavy limiting, "
            f"so the limiter stopped at {final_lufs:.1f}. {advice}"
        )


def _handle_stop(signum: int, _frame: object) -> None:
    # Ignore repeats while finally blocks remove intermediates and partials.
    for sig in STOP_SIGNALS:
        signal.signal(sig, signal.SIG_IGN)
    sys.exit(128 + signum)


if __name__ == "__main__":
    for sig in STOP_SIGNALS:
        if signal.getsignal(sig) is not signal.SIG_IGN:  # nohup ignores SIGHUP
            signal.signal(sig, _handle_stop)
    try:
        main()
    except subprocess.CalledProcessError as e:
        fail(f"{Path(e.cmd[0]).name} failed (exit {e.returncode})")
