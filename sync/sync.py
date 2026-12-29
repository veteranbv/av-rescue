#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# [tool.uv]
# exclude-newer = "2026-10-31T00:00:00Z"
# ///
"""Line up separately recorded audio with a video, then export the result.

  uv run sync/sync.py screen.mp4 meeting.wav [more audio ...]
  uv run sync/sync.py ~/Recordings/standup     # every media file in a folder

Opens a page in your browser. Slide the audio under the video until the lips
match, or press Auto-sync when the video has its own scratch audio. Two sync
points correct clock drift between devices. Export writes a copy of the video
with the new track; the picture is copied, not re-encoded.

Alignment is saved beside the video (talk.mp4 gets talk.mp4.av-sync.json), so
you can stop and come back. The server listens on 127.0.0.1 only. Needs ffmpeg
and ffprobe.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import glob
import hashlib
import json
import math
import os
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from collections import defaultdict
from dataclasses import dataclass, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, NamedTuple
from urllib.parse import parse_qs, urlsplit

import numpy as np

PAGE = Path(__file__).resolve().parent / "index.html"
STATE_SUFFIX = ".av-sync.json"

MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
    ".caf": "audio/x-caf",
}
# Folders are searched for these too. Most browsers cannot play them, so a copy
# for the page is an .mp4 or .m4a.
OTHER_MEDIA = {".3gp", ".flv", ".m2ts", ".mpeg", ".mpg", ".mts", ".vob", ".wma", ".wmv"}
# Sound files without an index, by container and codec as ffprobe calls them. After
# a jump a browser guesses the place and can be half a minute off or more: WebKit
# (Safari) in all of these, the others in MP3 and AAC. The page plays a copy in a
# container that has an index and that all of them open. There is none for Vorbis:
# WebKit and Firefox refuse it in .mp4, and in .webm it came 23 ms late in a test.
INDEXED = {
    ("mp3", "mp3"): ".mov",  # WebKit refuses it in .mp4
    ("aac", "aac"): ".m4a",
    ("flac", "flac"): ".mp4",
    ("ogg", "opus"): ".mp4",
}
# The same by codec only, for sound that needs a copy for another reason.
SOUND_COPIES = {codec: suffix for (_, codec), suffix in INDEXED.items()}
# These containers, as ffprobe calls them, do not store when to show each picture.
# Other containers need that, so ffmpeg has to work it out.
NO_PICTURE_TIMES = {"avi", "mpeg", "mpegvideo"}
# Containers that take a copied video stream plus AAC (or Opus for WebM). Any
# other input container is exported as Matroska, which accepts every codec.
EXPORT_CONTAINERS = {".mp4", ".m4v", ".mov", ".mkv", ".webm"}
EXPORT_AUDIO_RATE = 48_000
# Opus takes only these. The surround sound of a camcorder is 5.1(side), which
# becomes 5.1 without a change to any speaker.
OPUS_LAYOUTS = "7.1|6.1|5.1|5.0|quad|3.0|stereo|mono"
# An export whose position and file both stand still this long is stuck. It is
# long because skipping far into a recording on a slow disk shows neither.
EXPORT_STALL_SECONDS = 600
# Drift is corrected by resampling, which is sample-accurate (atempo's
# time-stretching wanders by tens of ms). asetrate only takes whole rates, so
# the change happens at 384 kHz, where rounding costs at most 1.3 ppm (5 ms
# per hour). The pitch shift at clock-drift ratios is a fraction of a cent.
DRIFT_RESAMPLE_RATE = 384_000

# Pad audio that starts after the container does (common in screen recordings)
# so sample 0 is time 0, as it is for the picture, the page, and the export.
FROM_ZERO = "aresample=async=1:first_pts=0"

# A file can start later than 0, for example after a cut without re-encoding.
# ffmpeg counts from its start, but browsers show the file's own times. Past
# this difference, the page plays a copy that starts at 0.
MAX_START_S = 0.05
SPARE_DISK_BYTES = 1 << 30

# Analysis: a speech-band loudness envelope with 10 ms frames.
DECODE_RATE = 8_000
ENV_RATE = 100
ENV_RANGE_DB = 60

# Auto-sync: correlate onset envelopes over the whole overlap, then re-check
# the lag in segments across it to detect drift between the two clocks.
MIN_OVERLAP_S = 30
PEAK_GUARD_S = 1.0
CONFIDENT_PSR = 8.0
PIECES = 16
SEGMENTS = 8  # or more, so that none is longer than MAX_SEGMENT_S
MIN_SEGMENT_S = 60
MAX_SEGMENT_S = 120  # over a longer one, drift smears the peak
SEGMENT_SEARCH_S = 2.0
SEGMENT_GUARD_S = 0.2
SEGMENT_PSR = 6.0
OUTLIER_S = 0.03
MIN_DRIFT_S = 0.02
# Even a clear match can be wrong, see find_doubt. In made-up recordings, the second
# best place was at most 0.7 times as good as the right one. For a part that fits
# somewhere by chance, it was at least 0.6 times as good as the best.
REPEAT_RATIO = 0.75
PART_RATIO = 0.5
MIN_GAP_S = 0.1

# Sanity bound on the audio/video speed ratio. Clock drift is well under 0.1%;
# 10% still admits PAL speed-up (4%) while rejecting misplaced sync points.
MAX_RATE_ERROR = 0.10
MIN_ANCHOR_GAP_S = 1.0
MAX_BODY = 64 * 1024

# Besides Ctrl+C: a stop request, and the terminal closing, which Windows does
# not have.
STOP_SIGNALS = [signal.SIGTERM]
if hasattr(signal, "SIGHUP"):
    STOP_SIGNALS.append(signal.SIGHUP)


class ApiError(Exception):
    def __init__(self, status: HTTPStatus, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Media:
    id: str
    path: Path
    name: str
    is_video: bool
    duration: float  # inf when the file does not store it
    sample_rate: int | None  # None when the file has no audio stream
    start: float = 0.0  # the file's own time at its first picture or sound
    # Container and codec, not from the name. The codec is the picture's if it has one.
    kind: tuple[str, str] = ("", "")
    tracks: int = 0  # of a recorder, if there are more than two, see mix_tracks
    played: Path | None = None  # copy for the page, see play_from_zero
    warning: str = ""

    def public(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "duration": self.duration,
            "kind": "video" if self.is_video else "audio",
            "hasAudio": self.sample_rate is not None,
            "warning": self.warning,
            "exportName": export_path(self).name if self.is_video else "",
        }


# --- media discovery --------------------------------------------------------


def parse_probe(
    stdout: str,
) -> tuple[bool, float, int | None, float, tuple[str, str], int] | None:
    """Parse ffprobe JSON into what probe() returns."""
    try:
        info = json.loads(stdout)
    except ValueError:
        return None
    if not isinstance(info, dict):
        return None
    raw_streams = info.get("streams")
    if not isinstance(raw_streams, list):
        raw_streams = []
    streams = [s for s in raw_streams if isinstance(s, dict)]
    pictures = [
        s
        for s in streams
        if s.get("codec_type") == "video"
        and not (
            isinstance(s.get("disposition"), dict)
            and s["disposition"].get("attached_pic")
        )
    ]
    is_video = bool(pictures)
    sample_rate: int | None = None
    codec = None
    tracks = 0
    for s in streams:
        if s.get("codec_type") != "audio":
            continue
        raw_rate = s.get("sample_rate")
        if isinstance(raw_rate, bool):
            continue
        if isinstance(raw_rate, int):
            parsed = raw_rate
        elif isinstance(raw_rate, str) and _is_ascii_digits(raw_rate.strip()):
            parsed = int(raw_rate.strip())
        else:
            continue
        if parsed > 0:
            sample_rate = parsed
            codec = s.get("codec_name")
            count = s.get("channels")
            if isinstance(count, int) and count > 2 and "channel_layout" not in s:
                tracks = count
            break
    fmt = info.get("format")
    if not isinstance(fmt, dict) or not (is_video or sample_rate):
        return None
    raw_duration = fmt.get("duration")
    if raw_duration is None:  # a browser recording, or one cut short by a crash
        duration = math.inf
    else:
        try:
            duration = float(raw_duration)
        except (TypeError, ValueError):
            return None
        if isinstance(raw_duration, bool) or not 1 <= duration < math.inf:
            return None
    try:
        start = float(fmt.get("start_time") or 0)
    except (TypeError, ValueError):  # not every container has one
        start = 0.0
    if not math.isfinite(start):
        start = 0.0
    if is_video:
        codec = pictures[0].get("codec_name")
    kind = str(fmt.get("format_name")), str(codec)
    return is_video, duration, sample_rate, start, kind, tracks


def probe(
    path: Path,
) -> tuple[bool, float, int | None, float, tuple[str, str], int] | None:
    """The fields of Media from is_video to tracks, or None if not usable."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-of",
            "json",
            "-show_entries",
            "format=format_name,duration,start_time"
            ":stream=codec_type,codec_name,sample_rate,channels,channel_layout"
            ":stream_disposition=attached_pic",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        return None
    return parse_probe(result.stdout)


def discover(inputs: list[Path]) -> list[Media]:
    files: list[Path] = []
    for item in inputs:
        item = item.expanduser().resolve()
        if item.is_dir():
            files += sorted(
                p
                for p in item.iterdir()
                if p.is_file()
                and not p.name.startswith(".")
                and p.suffix.lower() in MEDIA_TYPES.keys() | OTHER_MEDIA
            )
        elif item.is_file():
            files.append(item)
        else:
            sys.exit(f"error: {item} not found")
    files = list(dict.fromkeys(files))
    names = [p.name for p in files]

    media = []
    for path in files:
        info = probe(path)
        if info is None:
            print(f"skipping {path.name}: no readable picture or sound of 1 s or more")
            continue
        name = (
            path.name
            if names.count(path.name) == 1
            else f"{path.parent.name}/{path.name}"
        )
        # Every run uses the same port, so a page from an earlier one may ask for files.
        # It must not get at others than its own.
        key = hashlib.sha256(os.fsencode(path)).hexdigest()[:16]
        media.append(Media(key, path, name, *info))
    return media


def mix_tracks(count: int) -> list[str]:
    """Filters that mix the tracks of a recorder into one, each at its own level.

    Such a file does not say which speaker a track is for. ffmpeg then guesses
    surround sound, and drops one of the tracks from a mix as the subwoofer.
    """
    if not count:
        return []
    return [
        "aformat=fltp",  # with whole numbers, a loud sum overflows before the limiter
        "pan=mono|c0=" + "+".join(f"c{i}" for i in range(count)),
        "alimiter=limit=0.9:level=false:latency=1",
    ]


def picture_times(item: Media) -> list[str]:
    """ffmpeg input options for copying the video stream of this file."""
    return ["-fflags", "+genpts"] if item.kind[0] in NO_PICTURE_TIMES else []


def copy_suffix(item: Media) -> str:
    """The container for a copy of this file: its own, unless the name is wrong.

    Browsers record WebM or Matroska, but pages save that under any name, .mp3 and
    .mp4 included. They also say .webm for H.264, which WebM does not take.
    """
    suffix = item.path.suffix.lower()
    container, codec = item.kind
    if not item.is_video:
        return SOUND_COPIES.get(codec, suffix)
    takes = {
        ".m4v": codec in {"h264", "mpeg4"},
        ".mkv": True,
        ".mp4": codec != "vp8",
        ".webm": codec in {"av1", "vp8", "vp9"},
    }
    if takes.get(suffix, container != "matroska,webm"):
        return suffix
    return ".mp4" if takes[".mp4"] else ".webm"


def stop_group(proc: subprocess.Popen, *, force: bool) -> None:
    """A wrapper can exit while its child still holds the progress pipe."""
    if hasattr(os, "killpg"):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
    elif force:
        proc.kill()
    else:
        proc.terminate()


class Children:
    """Serialize ffmpeg launches with closing the server to new work."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: set[subprocess.Popen] = set()
        self._closed = False

    @contextlib.contextmanager
    def run(self, cmd: list[str], **kwargs):
        with self._lock:
            if self._closed:
                raise ApiError(
                    HTTPStatus.SERVICE_UNAVAILABLE, "server is shutting down"
                )
            proc = subprocess.Popen(cmd, start_new_session=True, **kwargs)
            self._active.add(proc)
        try:
            yield proc
            if proc.returncode is None:
                proc.wait()
        except BaseException:
            stop_group(proc, force=True)
            proc.wait()
            raise
        finally:
            with self._lock:
                self._active.discard(proc)

    def close(self, encoder: subprocess.Popen | None) -> None:
        with self._lock:
            self._closed = True
            active = self._active.copy()
        for proc in active:
            if proc is encoder and proc.poll() is None:
                stop_group(proc, force=False)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            stop_group(proc, force=True)
            proc.wait()


def play_from_zero(
    item: Media, folder: Path, children: Children | None = None
) -> Media | None:
    """Give the page a copy if it cannot play the file as the export has it.

    The copy starts at 0, has a length and has an index. The tracks of a recorder
    are mixed in it. Only the page uses it.
    The export and the analysis read the original.
    The result is None if that leaves the length unknown.
    """
    has_length = math.isfinite(item.duration)
    starts_late = abs(item.start) > MAX_START_S
    indexed = None if item.is_video else INDEXED.get(item.kind)
    mix = [] if item.is_video else mix_tracks(item.tracks)
    if has_length and not starts_late and not indexed and not mix:
        return item
    if not has_length:
        reason = f"{item.name} does not say how long it is"
        result = "it is left out"
    elif starts_late:
        reason = f"{item.name} starts at {item.start:.2f} s, not 0"
        result = "the page can show it that far off from the export"
    elif indexed:
        reason = f"{item.name} has no index"
        result = "after a jump the page can play it seconds off from the export"
    else:
        reason = f"{item.name} has {item.tracks} tracks"
        result = "the page may not play all of them"
    print(f"{reason}: making a temporary copy for the page", flush=True)
    suffix = copy_suffix(item)
    codec = ["-c", "copy"]
    if mix:
        suffix, codec = ".mp4", ["-af", ",".join(mix), "-c:a", "flac"]
    copyable = suffix in MEDIA_TYPES
    if not copyable:
        suffix = ".mp4" if item.is_video else ".m4a"
    copy = folder / f"{item.id}{suffix}"
    streams = ["-map", "0:v:0"] if item.is_video else []
    if item.sample_rate is not None:
        streams += ["-map", "0:a:0"]
    cmd = ["ffmpeg", *picture_times(item), "-i", str(item.path)]
    cmd += [*streams, *codec, str(copy)]

    problem = ""
    try:
        size = item.path.stat().st_size
        if shutil.disk_usage(folder).free < size + SPARE_DISK_BYTES:
            problem = f"not enough free disk space in {folder.parent}"
        else:
            quiet = ["-hide_banner", "-nostdin", "-v", "error"]
            with (children or Children()).run(
                [cmd[0], *quiet, *cmd[1:]],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
            ) as proc:
                _, stderr = proc.communicate()
            info = None if proc.returncode else probe(copy)
            if (
                info
                and info[0] == item.is_video
                and math.isfinite(info[1])
                and abs(info[3]) <= MAX_START_S
            ):
                return replace(item, played=copy, duration=info[1])
            problem = (stderr.strip().splitlines() or ["the copy is unusable"])[-1]
            copyable = False
    except OSError as e:
        problem = str(e)
    with contextlib.suppress(OSError):
        copy.unlink(missing_ok=True)

    # The user can make the same copy elsewhere, unless copying is what failed. Then
    # the command converts. So it does for a container that the page has no type for.
    by_hand = ["ffmpeg", "-i", str(item.path), *streams]
    if copyable or mix:
        by_hand += codec
    by_hand.append(str(item.path.with_name(f"{item.path.stem}.from-zero{suffix}")))
    warning = f"{reason}, so {result}."
    print(
        f"warning: {warning}\n"
        f"  The temporary copy failed: {problem}\n"
        f"  Make a copy yourself and use that one:\n  {shlex.join(by_hand)}",
        flush=True,
    )
    if not has_length:
        return None
    return replace(item, warning=warning + " The terminal shows how to fix it.")


# --- analysis ---------------------------------------------------------------


def envelope(
    path: Path, tracks: int = 0, children: Children | None = None
) -> np.ndarray:
    """Speech-band loudness in dB, ENV_RATE frames per second."""
    hop = DECODE_RATE // ENV_RATE
    chain = [*mix_tracks(tracks), FROM_ZERO, "highpass=f=150", "lowpass=f=3800"]
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-af",
        ",".join(chain),
        "-ar",
        str(DECODE_RATE),
        "-f",
        "f32le",
        "-",
    ]
    power, rest = [], np.empty(0, np.float32)
    with tempfile.TemporaryFile() as errors:
        with (children or Children()).run(
            cmd, stdout=subprocess.PIPE, stderr=errors
        ) as proc:
            while chunk := proc.stdout.read(hop * 4 * 8192):
                x = np.concatenate([rest, np.frombuffer(chunk, np.float32)])
                whole = len(x) // hop * hop
                power.append(
                    np.mean(
                        np.square(x[:whole].reshape(-1, hop), dtype=np.float64), axis=1
                    )
                )
                rest = x[whole:]
        if proc.returncode:
            errors.seek(0)
            message = errors.read().decode(errors="replace").strip()
            raise ApiError(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                f"could not decode {path.name}: {message}",
            )
    frames = np.concatenate([np.empty(0), *power])
    if not len(frames):
        raise ApiError(
            HTTPStatus.UNPROCESSABLE_ENTITY, f"the audio track of {path.name} is empty"
        )
    return (10 * np.log10(frames + 1e-12)).astype(np.float32)


def display_envelope(db: np.ndarray) -> bytes:
    """Envelope quantized to 0-255 over ENV_RANGE_DB below the loud frames."""
    top = np.percentile(db, 99.5)
    scaled = (db - (top - ENV_RANGE_DB)) / ENV_RANGE_DB
    return (np.clip(scaled, 0, 1) * 255).astype(np.uint8).tobytes()


def onsets(db: np.ndarray) -> np.ndarray:
    """Normalized rises in loudness: the feature two microphones agree on."""
    level = np.maximum(db, np.percentile(db, 99.5) - ENV_RANGE_DB)
    rise = np.maximum(np.diff(level, prepend=level[:1]), 0)
    spread = rise.std()
    if spread < 1e-6:
        raise ApiError(HTTPStatus.UNPROCESSABLE_ENTITY, "one of the tracks is silent")
    return (rise - rise.mean()) / spread


def peak_offset(y: np.ndarray, i: int) -> float:
    """Sub-frame position of a peak by parabolic interpolation."""
    if 0 < i < len(y) - 1:
        left, mid, right = y[i - 1], y[i], y[i + 1]
        curve = left - 2 * mid + right
        if curve < 0:
            return float(0.5 * (left - right) / curve)
    return 0.0


def sharpness(c: np.ndarray, i: int, guard: int) -> float:
    """Peak-to-sidelobe ratio: how far the peak stands above the rest."""
    side = np.concatenate([c[: max(0, i - guard)], c[i + guard + 1 :]])
    if len(side) < 2 or side.std() == 0:
        return 0.0
    return float((c[i] - side.mean()) / side.std())


def segment_lag(
    v: np.ndarray, a: np.ndarray, start: int, stop: int, center: int, radius: int
) -> tuple[float, float]:
    """(lag, sharpness) for video frames [start, stop), searching center +- radius."""
    lo, hi = start + center - radius, stop + center + radius
    window = np.pad(a[max(0, lo) : max(0, hi)], (max(0, -lo), max(0, hi - len(a))))
    c = np.correlate(window, v[start:stop], mode="valid")
    i = int(np.argmax(c))
    return center - radius + i + peak_offset(c, i), sharpness(
        c, i, round(SEGMENT_GUARD_S * ENV_RATE)
    )


def overall_lag(v: np.ndarray, a: np.ndarray) -> tuple[float, float, float]:
    """(lag, sharpness, second best / best) where the whole of v fits best."""
    size = 1 << (len(v) + len(a) - 2).bit_length()
    corr = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(v, size)), size)
    lags = np.arange(-(len(v) - 1), len(a))
    overlap = np.minimum(len(v), len(a) - lags) - np.maximum(0, -lags)
    usable = overlap >= MIN_OVERLAP_S * ENV_RATE
    if not usable.any():
        raise ApiError(
            HTTPStatus.UNPROCESSABLE_ENTITY,
            f"the tracks need at least {MIN_OVERLAP_S} s in common",
        )
    lags, c = lags[usable], corr[lags[usable] % size]
    i = int(np.argmax(c))
    guard = round(PEAK_GUARD_S * ENV_RATE)
    others = np.concatenate([c[: max(0, i - guard)], c[i + guard + 1 :]])
    second = float(others.max() / c[i]) if len(others) and c[i] > 0 else 0.0
    return float(lags[i] + peak_offset(c, i)), sharpness(c, i, guard), second


def common_line(t: np.ndarray, k: np.ndarray, limit: float) -> np.ndarray:
    """Which points are within limit of the line that fits the most of them."""
    best = np.zeros(len(t), bool)
    for i in range(len(t) - 1):  # try the line through every two points
        slopes = (k[i + 1 :] - k[i]) / (t[i + 1 :] - t[i])
        near = np.abs(k - k[i] - slopes[:, None] * (t - t[i])) <= limit
        most = near[np.argmax(near.sum(axis=1))]
        if most.sum() > best.sum():
            best = most
    return best


class LagLine(NamedTuple):
    """The lag at video frame t is slope * t + intercept."""

    slope: float
    intercept: float
    segments: list[tuple[int, int]]  # those that agree, as video frames


def lag_line(v: np.ndarray, a: np.ndarray, lag: float) -> LagLine | None:
    """Fit a line to the lag across the overlap, if three segments agree on one."""
    start = max(0, -round(lag))
    span = min(len(v), len(a) - round(lag)) - start
    count = max(
        1,
        min(SEGMENTS, span // (MIN_SEGMENT_S * ENV_RATE)),
        span // (MAX_SEGMENT_S * ENV_RATE),
    )
    edges = [start + s * span // count for s in range(count + 1)]
    radius = round(SEGMENT_SEARCH_S * ENV_RATE)

    def measure(s: int, center: float) -> tuple[float, float]:
        return segment_lag(v, a, edges[s], edges[s + 1], round(center), radius)

    # Drift can move the lag by seconds over a long recording, so the given lag fits
    # only one part of it. Start at that part and follow the lag to both ends.
    clearest = max(range(count), key=lambda s: measure(s, lag)[1])
    found = {}
    for way in (range(clearest, count), range(clearest, -1, -1)):
        center = lag
        for s in way:
            seg, seg_sharpness = measure(s, center)
            if seg_sharpness >= SEGMENT_PSR:
                found[s] = center = seg
    if len(found) < 3:
        return None
    t = np.array([(edges[s] + edges[s + 1]) / 2 for s in sorted(found)])
    k = np.array([found[s] for s in sorted(found)])
    keep = common_line(t, k, OUTLIER_S * ENV_RATE)
    if keep.sum() < 3:
        return None
    slope, intercept = np.polyfit(t[keep], k[keep], 1)
    on_line = [s for s, agrees in zip(sorted(found), keep) if agrees]
    return LagLine(
        float(slope), float(intercept), [(edges[s], edges[s + 1]) for s in on_line]
    )


def find_doubt(v: np.ndarray, a: np.ndarray, line: LagLine) -> dict | None:
    """Why a clear match may still be wrong for all or part of the video.

    The same sound can be in the audio twice. And a part of the video can fit at
    another lag, because one device was paused or lost sound.
    """
    on_line = np.zeros(len(v), bool)
    for start, stop in line.segments:
        on_line[start:stop] = True
    # Undo the drift, which would smear the peaks.
    t = np.arange(round(len(v) * (1 + line.slope)))
    at = np.minimum(np.round(t / (1 + line.slope)).astype(int), len(v) - 1)
    _, _, second = overall_lag(np.where(on_line, v, 0)[at], a)
    if second >= REPEAT_RATIO:
        return {"kind": "repeats"}
    lag, found, second = overall_lag(np.where(on_line, 0, v)[at], a)
    shift = lag - line.intercept
    clear = found >= CONFIDENT_PSR and second < PART_RATIO
    if not clear or abs(shift) < MIN_GAP_S * ENV_RATE:
        return None

    def fit(k: float) -> np.ndarray:
        """How well each frame of the video fits at lag k."""
        i = np.arange(len(at)) + round(k)
        return np.where((i >= 0) & (i < len(a)), v[at] * a[i % len(a)], 0)

    # The part where the other lag fits better than the line.
    gain = np.cumsum(fit(lag) - fit(line.intercept))
    stop = int(np.argmax(gain - np.minimum.accumulate(gain)))
    start = int(np.argmin(gain[: stop + 1]))
    return {
        "kind": "gap",
        "from": float(at[start]) / ENV_RATE,
        "to": float(at[stop]) / ENV_RATE,
        "shift": shift / ENV_RATE,
    }


def estimate(v_db: np.ndarray, a_db: np.ndarray) -> dict:
    """Sync points mapping video time to audio time, from two envelopes.

    Lag k means audio frame t + k sounds at video frame t.
    """
    v, a = onsets(v_db), onsets(a_db)
    lag, confidence, _ = overall_lag(v, a)
    line = lag_line(v, a, lag)
    if confidence < CONFIDENT_PSR:
        # Over a long recording, drift can smear the match until it drowns. A short
        # piece still stands out. It can also fit somewhere by chance, so it only
        # counts if segments across the recording agree with it.
        size = MAX_SEGMENT_S * ENV_RATE
        starts = range(0, len(v) - size, max(size, len(v) // PIECES))
        pieces = [(*overall_lag(v[at : at + size], a), at) for at in starts]
        if pieces:
            piece_lag, piece_confidence, _, at = max(pieces, key=lambda p: p[1])
            piece_line = lag_line(v, a, piece_lag - at)
            if piece_line:
                confidence, line = piece_confidence, piece_line

    if line is None:
        line = LagLine(
            0.0, lag, [(max(0, round(-lag)), min(len(v), round(len(a) - lag)))]
        )
    slope, intercept, segments = line
    first, last = sum(segments[0]) / 2, sum(segments[-1]) / 2
    if abs(slope * (last - first)) >= MIN_DRIFT_S * ENV_RATE:
        drift, times = slope, [first, last]
    else:
        drift, times = 0.0, [(first + last) / 2]
    anchors = [(t, t + slope * t + intercept) for t in times]

    doubt = find_doubt(v, a, line) if confidence >= CONFIDENT_PSR else None
    return {
        "anchors": [{"video": x / ENV_RATE, "audio": y / ENV_RATE} for x, y in anchors],
        "confidence": round(confidence, 1),
        "confident": confidence >= CONFIDENT_PSR and doubt is None,
        "driftPpm": round(drift * 1e6, 1),
        "doubt": doubt,
    }


# --- sync points and export --------------------------------------------------


def parse_anchors(raw: object) -> list[dict]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= 2:
        raise ApiError(HTTPStatus.BAD_REQUEST, "expected one or two sync points")
    anchors = []
    for point in raw:
        if not isinstance(point, dict):
            raise ApiError(
                HTTPStatus.BAD_REQUEST, "sync points need video and audio times"
            )
        raw_video, raw_audio = point.get("video"), point.get("audio")
        if isinstance(raw_video, bool) or isinstance(raw_audio, bool):
            raise ApiError(
                HTTPStatus.BAD_REQUEST, "sync points need video and audio times"
            )
        try:
            video, audio = float(raw_video), float(raw_audio)
        except (TypeError, ValueError):
            raise ApiError(
                HTTPStatus.BAD_REQUEST, "sync points need video and audio times"
            )
        if not (math.isfinite(video) and math.isfinite(audio)) or video < 0:
            raise ApiError(HTTPStatus.BAD_REQUEST, "sync point times are out of range")
        anchors.append({"video": video, "audio": audio})
    anchors.sort(key=lambda p: p["video"])
    linear_map(anchors)
    return anchors


def linear_map(anchors: list[dict]) -> tuple[float, float]:
    """(rate, offset) with audio_time = rate * video_time + offset."""
    first = anchors[0]
    if len(anchors) == 1:
        rate, offset = 1.0, first["audio"] - first["video"]
    else:
        last = anchors[-1]
        gap = last["video"] - first["video"]
        if not math.isfinite(gap) or gap < MIN_ANCHOR_GAP_S:
            raise ApiError(
                HTTPStatus.BAD_REQUEST, "sync points must be at least 1 s apart"
            )
        rate = (last["audio"] - first["audio"]) / gap
        if not math.isfinite(rate) or abs(rate - 1) > MAX_RATE_ERROR:
            raise ApiError(
                HTTPStatus.BAD_REQUEST,
                "those sync points imply a speed change over 10%; one is misplaced",
            )
        offset = first["audio"] - rate * first["video"]
    if not (math.isfinite(rate) and math.isfinite(offset)):
        raise ApiError(HTTPStatus.BAD_REQUEST, "sync point times are out of range")
    return rate, offset


def export_path(video: Media) -> Path:
    suffix = copy_suffix(video)
    suffix = suffix if suffix in EXPORT_CONTAINERS else ".mkv"
    return video.path.with_name(f"{video.path.stem}.synced{suffix}")


def export_command(
    video: Media, audio: Media, anchors: list[dict], out: Path
) -> list[str]:
    if audio.sample_rate is None or audio.sample_rate <= 0:
        raise ApiError(HTTPStatus.BAD_REQUEST, "audio track has no valid sample rate")
    if not math.isfinite(video.duration) or video.duration <= 0:
        raise ApiError(HTTPStatus.BAD_REQUEST, "video duration is out of range")
    rate, offset = linear_map(anchors)
    chain = [*mix_tracks(audio.tracks), FROM_ZERO]
    if offset > 0:
        trim_samples = offset * audio.sample_rate
        if not math.isfinite(trim_samples):
            raise ApiError(HTTPStatus.BAD_REQUEST, "sync point times are out of range")
        chain += [
            f"atrim=start_sample={round(trim_samples)}",
            "asetpts=PTS-STARTPTS",
        ]
    if rate != 1:
        chain += [
            f"aresample={DRIFT_RESAMPLE_RATE}",
            f"asetrate={round(DRIFT_RESAMPLE_RATE * rate)}",
        ]
    chain.append(f"aresample={EXPORT_AUDIO_RATE}")
    if offset < 0:
        delay_samples = -offset / rate * EXPORT_AUDIO_RATE
        if not math.isfinite(delay_samples):
            raise ApiError(HTTPStatus.BAD_REQUEST, "sync point times are out of range")
        chain.append(f"adelay=delays={round(delay_samples)}S:all=1")
    chain.append("apad")

    suffix = out.suffix.lower()
    if suffix == ".webm":
        chain.append(f"aformat=channel_layouts={OPUS_LAYOUTS}")
        codec = ["-c:a", "libopus", "-b:a", "128k"]
    else:
        # ffmpeg's other coders, its default included, can loop forever on
        # speech between stretches of digital silence.
        codec = ["-c:a", "aac", "-aac_coder", "fast", "-b:a", "192k"]
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-y",
        *picture_times(video),
        "-i",
        str(video.path),
        "-i",
        str(audio.path),
        "-filter_complex",
        f"[1:a:0]{','.join(chain)}[a]",
        "-map",
        "0:v:0",
        "-map",
        "[a]",
        "-map_chapters",
        "0",  # those of the audio file have its times
        "-c:v",
        "copy",
        *codec,
        "-t",
        f"{video.duration:.6f}",
    ]
    if suffix in {".mp4", ".m4v", ".mov"}:
        cmd += ["-movflags", "+faststart"]
    return cmd + [str(out)]


def last_lines(log: IO[bytes], count: int = 12) -> str:
    """The end of a log, which can be huge: a damaged file reports every frame."""
    size = log.seek(0, os.SEEK_END)
    log.seek(max(0, size - 64 * 1024))
    return "\n".join(log.read().decode(errors="replace").strip().splitlines()[-count:])


def remove_abandoned(out: Path, sources: list[Path]) -> None:
    """Delete partial files of this export that a crash left behind.

    A running export is stopped once its file stands still for this long.
    Any doubt about a file, such as a source that cannot be read, keeps it.
    """
    ours = f".{glob.escape(out.stem)}.partial-{'[0-9a-f]' * 8}{out.suffix}"
    for path in out.parent.glob(ours):
        with contextlib.suppress(OSError):
            if time.time() - path.stat().st_mtime > EXPORT_STALL_SECONDS and not any(
                path.samefile(source) for source in sources
            ):
                path.unlink()


class ExportJob:
    """One ffmpeg export at a time, with progress for the page to poll."""

    def __init__(self, sources: list[Path] | None = None) -> None:
        self.children = Children()
        self._sources = sources or []  # never deleted, whatever their name
        self._lock = threading.Lock()
        self._status: dict = {"state": "idle"}
        self._proc: subprocess.Popen | None = None
        self._partial: Path | None = None
        self._thread: threading.Thread | None = None
        self._cancelled = False

    def cancel(self) -> None:
        """Stop any running or starting export and remove its partial file."""
        with self._lock:
            self._cancelled = True
            proc, partial, thread = self._proc, self._partial, self._thread
        self.children.close(proc)
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        with self._lock:
            remaining = self._partial or partial
            self._proc = None
            self._partial = None
            self._thread = None
            if self._status["state"] == "running":
                self._status = {"state": "error", "error": "export cancelled"}
        if remaining is not None:
            remaining.unlink(missing_ok=True)

    def status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def check_output(self, out: Path) -> None:
        for source in self._sources:
            if out == source or (
                out.exists() and source.exists() and out.samefile(source)
            ):
                raise ApiError(HTTPStatus.CONFLICT, f"{out.name} is one of the sources")

    def start(self, cmd: list[str], out: Path, duration: float) -> None:
        self.check_output(out)
        # Another server may be exporting this video too.
        partial = out.with_name(
            f".{out.stem}.partial-{secrets.token_hex(4)}{out.suffix}"
        )
        with self._lock:
            if self._cancelled:
                raise ApiError(
                    HTTPStatus.SERVICE_UNAVAILABLE, "server is shutting down"
                )
            if self._status["state"] == "running":
                raise ApiError(HTTPStatus.CONFLICT, "an export is already running")
            self._proc = None
            self._partial = partial
            self._status = {
                "state": "running",
                "progress": 0.0,
                "output": str(out),
                "command": shlex.join(cmd),
            }
            thread = threading.Thread(
                target=self._run, args=(cmd, partial, out, duration), daemon=True
            )
            self._thread = thread
            thread.start()

    def _update(self, **changes) -> None:
        with self._lock:
            self._status.update(changes)

    def _stop_if_stuck(
        self,
        proc: subprocess.Popen,
        partial: Path,
        ended: threading.Event,
        stuck: threading.Event,
    ) -> None:
        """Kill ffmpeg once neither its position nor its file has moved for too long."""
        seen, since = None, time.monotonic()
        while not ended.wait(EXPORT_STALL_SECONDS / 20):
            try:
                file = partial.stat()
                now = (self.status().get("progress"), file.st_size, file.st_mtime_ns)
            except OSError:  # not written yet, or its disk is gone
                now = None
            if now != seen:
                seen, since = now, time.monotonic()
            elif time.monotonic() - since >= EXPORT_STALL_SECONDS:
                stuck.set()
                stop_group(proc, force=True)
                return

    def _run(self, cmd: list[str], partial: Path, out: Path, duration: float) -> None:
        # Write beside the target and rename on success, so a failed export
        # never leaves a truncated file where a good one used to be.
        try:
            remove_abandoned(out, self._sources)
            self._ffmpeg(
                [
                    *cmd[:-1],
                    "-v",
                    "error",
                    "-nostats",
                    "-progress",
                    "pipe:1",
                    str(partial),
                ],
                partial,
                out,
                duration,
            )
        except Exception as e:  # noqa: BLE001  thread boundary: report anything, or the page waits forever
            with contextlib.suppress(OSError):
                partial.unlink(missing_ok=True)
            with self._lock:
                self._proc = None
                self._partial = None
                self._status.update(state="error", error=str(e))

    def _ffmpeg(
        self, argv: list[str], partial: Path, out: Path, duration: float
    ) -> None:
        with tempfile.TemporaryFile() as errors, contextlib.ExitStack() as stack:
            with self._lock:
                if self._cancelled:
                    self._partial = None
                    self._status.update(state="error", error="export cancelled")
                    return
                proc = stack.enter_context(
                    self.children.run(
                        argv, stdout=subprocess.PIPE, stderr=errors, text=True
                    )
                )
                self._proc = proc
            assert proc.stdout is not None
            ended, stuck = threading.Event(), threading.Event()
            threading.Thread(
                target=self._stop_if_stuck,
                args=(proc, partial, ended, stuck),
                daemon=True,
            ).start()
            try:
                for line in proc.stdout:
                    key, _, value = line.strip().partition("=")
                    if key == "out_time_us" and value.isdigit():
                        self._update(progress=min(1.0, int(value) / 1e6 / duration))
                proc.wait()
            finally:
                ended.set()
            stack.close()
            log = last_lines(errors)
            with self._lock:
                if self._cancelled:
                    partial.unlink(missing_ok=True)
                    self._proc = None
                    self._partial = None
                    self._status.update(state="error", error="export cancelled")
                    return
                if proc.returncode == 0:
                    self.check_output(out)
                    partial.replace(out)
                    self._proc = None
                    self._partial = None
                    self._status.update(state="done", progress=1.0)
                    if log:
                        # ffmpeg exits 0 after skipping audio it cannot decode.
                        self._status["warning"] = log
                    return
                partial.unlink(missing_ok=True)
                self._proc = None
                self._partial = None
            if stuck.is_set():
                log = (
                    f"stopped: no progress for {EXPORT_STALL_SECONDS} s\n{log}".strip()
                )
            self._update(state="error", error=log or f"ffmpeg exited {proc.returncode}")


# --- saved sync points --------------------------------------------------------


def state_file(video: Media) -> Path:
    return video.path.with_name(video.path.name + STATE_SUFFIX)


def state_key(video: Media, audio: Media) -> str:
    return os.path.relpath(audio.path, video.path.parent)


def load_state(video: Media) -> dict:
    try:
        state = json.loads(state_file(video).read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise ApiError(HTTPStatus.INTERNAL_SERVER_ERROR, f"cannot read saved sync: {e}")
    if not isinstance(state, dict) or not isinstance(state.get("audio", {}), dict):
        raise ApiError(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            f"{state_file(video).name} is not a saved sync file",
        )
    return state


def saved_anchors(video: Media, audio: Media) -> list[dict] | None:
    """The pair's saved sync points, or None if missing or no longer valid."""
    entry = load_state(video).get("audio", {}).get(state_key(video, audio))
    try:
        return parse_anchors(entry["anchors"])
    except (ApiError, KeyError, TypeError):
        return None


# Requests are handled on threads; serialize the file's read-modify-write.
_state_lock = threading.Lock()


def save_state(video: Media, audio: Media, anchors: list[dict]) -> None:
    """Save the pair's sync points; an empty list forgets them."""
    with _state_lock:
        _write_state(video, audio, anchors)


def _write_state(video: Media, audio: Media, anchors: list[dict]) -> None:
    state = load_state(video)
    pairs = state.setdefault("audio", {})
    if anchors:
        pairs[state_key(video, audio)] = {"anchors": anchors}
    else:
        pairs.pop(state_key(video, audio), None)
    path = state_file(video)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        tmp.replace(path)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise ApiError(HTTPStatus.INTERNAL_SERVER_ERROR, f"cannot save sync: {e}")


# --- HTTP ---------------------------------------------------------------------


def _is_ascii_digits(text: str) -> bool:
    return bool(text) and text.isascii() and text.isdigit()


def is_allowed_origin(host: str | None, origin: str | None, port: int) -> bool:
    """Allow requests only for this loopback port from its own HTTP origin."""
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if host not in allowed_hosts:
        return False
    if origin is None:
        return True
    return origin in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}


def is_embedded(site: str | None, dest: str | None) -> bool:
    """Whether a page of another origin asks for a part of itself.

    Following a link from there is fine: only the user sees the result.
    """
    return site not in {None, "same-origin", "none"} and dest != "document"


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Byte range from a Range header, None to send the whole file.

    Raises ValueError when the range cannot be satisfied (HTTP 416) or size < 0.
    Multiple ranges and malformed headers are ignored, which RFC 9110 allows.
    """
    if size < 0:
        raise ValueError("negative size")
    if not header or not header.startswith("bytes=") or "," in header:
        return None
    first, sep, last = header[6:].strip().partition("-")
    if not sep:
        return None
    if first and not _is_ascii_digits(first):
        return None
    if last and not _is_ascii_digits(last):
        return None
    if not first and not last:
        return None
    if not first:  # suffix range: the final N bytes
        length = int(last)
        if length == 0 or size == 0:
            raise ValueError("empty suffix range")
        return max(0, size - length), size - 1
    start = int(first)
    if last:
        raw_end = int(last)
        if start > raw_end:
            return None
        if start >= size:
            raise ValueError("range starts past the end")
        return start, min(raw_end, size - 1)
    if start >= size:
        raise ValueError("range starts past the end")
    return start, size - 1


class App:
    def __init__(self, media: list[Media], export: ExportJob | None = None):
        self.media = {m.id: m for m in media}
        self.export = export or ExportJob([m.path for m in media])
        self._envelopes: dict[str, np.ndarray] = {}
        self._locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)
        self._locks_guard = threading.Lock()

    def get(self, media_id: str | None, *, video: bool = False) -> Media:
        item = self.media.get(media_id or "")
        if item is None or (video and not item.is_video):
            raise ApiError(
                HTTPStatus.NOT_FOUND, "this page is from an earlier run; reload it"
            )
        return item

    def pair(self, video_id: str | None, audio_id: str | None) -> tuple[Media, Media]:
        video, audio = self.get(video_id, video=True), self.get(audio_id)
        if audio.sample_rate is None or audio.id == video.id:
            raise ApiError(HTTPStatus.BAD_REQUEST, "choose a different audio file")
        return video, audio

    def envelope(self, item: Media) -> np.ndarray:
        if item.sample_rate is None:
            raise ApiError(HTTPStatus.NOT_FOUND, f"{item.name} has no audio")
        with self._locks_guard:
            lock = self._locks[item.id]
        with lock:
            if item.id not in self._envelopes:
                self._envelopes[item.id] = envelope(
                    item.path, item.tracks, self.export.children
                )
            return self._envelopes[item.id]


class Handler(BaseHTTPRequestHandler):
    app: App
    server_version = "av-sync"

    # Routing --------------------------------------------------------------

    def do_GET(self) -> None:
        self._handle(self._get)

    def do_PUT(self) -> None:
        self._handle(self._put)

    def do_POST(self) -> None:
        self._handle(self._post)

    def _handle(self, route) -> None:
        url = urlsplit(self.path)
        try:
            self._check_origin()
            route(url.path, {k: v[0] for k, v in parse_qs(url.query).items()})
        except ApiError as e:
            self._json({"error": str(e)}, e.status)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001  answer the page rather than drop it
            traceback.print_exc()
            self._json(
                {"error": f"server error: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR
            )

    def _get(self, path: str, query: dict) -> None:
        app = self.app
        if path == "/":
            self._file(PAGE, "text/html; charset=utf-8")
        elif path.startswith("/media/"):
            item = app.get(path.removeprefix("/media/"))
            file = item.played or item.path
            self._file(file, MEDIA_TYPES.get(file.suffix.lower()))
        elif path == "/api/media":
            self._json(
                {"envRate": ENV_RATE, "media": [m.public() for m in app.media.values()]}
            )
        elif path.startswith("/api/envelope/"):
            item = app.get(path.removeprefix("/api/envelope/"))
            self._send(
                HTTPStatus.OK,
                display_envelope(app.envelope(item)),
                "application/octet-stream",
            )
        elif path == "/api/sync":
            video, audio = app.pair(query.get("video"), query.get("audio"))
            self._json({"anchors": saved_anchors(video, audio)})
        elif path == "/api/export":
            self._json(app.export.status())
        else:
            raise ApiError(HTTPStatus.NOT_FOUND, "not found")

    def _put(self, path: str, query: dict) -> None:
        if path != "/api/sync":
            raise ApiError(HTTPStatus.NOT_FOUND, "not found")
        body = self._body()
        video, audio = self.app.pair(body.get("video"), body.get("audio"))
        raw = body.get("anchors")
        save_state(video, audio, parse_anchors(raw) if raw != [] else [])
        self._json({"ok": True})

    def _post(self, path: str, query: dict) -> None:
        body = self._body()
        video, audio = self.app.pair(body.get("video"), body.get("audio"))
        if path == "/api/autosync":
            if video.sample_rate is None:
                raise ApiError(
                    HTTPStatus.BAD_REQUEST, "this video has no audio to sync from"
                )
            self._json(estimate(self.app.envelope(video), self.app.envelope(audio)))
        elif path == "/api/export":
            anchors = parse_anchors(body.get("anchors"))
            out = export_path(video)
            # One file can go by several names: other case on a Mac, a hard link.
            if out in {video.path, audio.path} or any(
                out.exists() and path.exists() and out.samefile(path)
                for path in (video.path, audio.path)
            ):
                raise ApiError(HTTPStatus.CONFLICT, f"{out.name} is one of the sources")
            cmd = export_command(video, audio, anchors, out)
            self.app.export.start(cmd, out, video.duration)
            self._json(self.app.export.status())
        else:
            raise ApiError(HTTPStatus.NOT_FOUND, "not found")

    # Guards ---------------------------------------------------------------

    def _check_origin(self) -> None:
        # Refuse requests that reach this port through another site: a
        # rebinding DNS name (wrong Host), a cross-site form (wrong Origin), or
        # a page that embeds the video, for which browsers send no Origin.
        port = self.server.server_address[1]
        if not is_allowed_origin(
            self.headers.get("Host"), self.headers.get("Origin"), port
        ) or is_embedded(
            self.headers.get("Sec-Fetch-Site"), self.headers.get("Sec-Fetch-Dest")
        ):
            raise ApiError(HTTPStatus.FORBIDDEN, "forbidden")

    def _body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BODY:
            raise ApiError(HTTPStatus.BAD_REQUEST, "missing or oversized body")
        try:
            body = json.loads(self.rfile.read(length))
        except ValueError:
            raise ApiError(HTTPStatus.BAD_REQUEST, "body is not JSON")
        if not isinstance(body, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "body must be a JSON object")
        return body

    # Responses ------------------------------------------------------------

    def _send(self, status: HTTPStatus, data: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def _file(self, path: Path, ctype: str | None) -> None:
        size = path.stat().st_size
        try:
            span = parse_range(self.headers.get("Range"), size)
        except ValueError:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        start, end = span or (0, size - 1)
        self.send_response(HTTPStatus.PARTIAL_CONTENT if span else HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        if span:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0 and (chunk := f.read(min(1 << 16, remaining))):
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, format: str, *args) -> None:
        pass


def ignore_stop_signals() -> None:
    """A second signal must not interrupt the cleanup after the first."""
    for sig in (signal.SIGINT, *STOP_SIGNALS):
        signal.signal(sig, signal.SIG_IGN)


def serve(app: App, port: int, open_browser: bool) -> None:
    handler = type("BoundHandler", (Handler,), {"app": app})
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"av-sync running at {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            ignore_stop_signals()
            app.export.cancel()


def need_pair(media: list[Media]) -> None:
    if not any(
        v.is_video and any(a is not v and a.sample_rate for a in media) for v in media
    ):
        sys.exit("error: need a video and at least one other file with audio")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "media", nargs="+", type=Path, help="video and audio files, or folders"
    )
    p.add_argument(
        "--port", type=int, default=8765, help="default: 8765, or any free port"
    )
    p.add_argument("--no-browser", action="store_true", help="do not open a browser")
    args = p.parse_args()

    missing = [tool for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]
    if missing:
        sys.exit(
            f"error: missing {', '.join(missing)} (https://ffmpeg.org/download.html)"
        )
    media = discover(args.media)
    need_pair(media)
    with tempfile.TemporaryDirectory(
        prefix="av-sync-", ignore_cleanup_errors=True
    ) as folder:
        try:
            export = ExportJob([m.path for m in media])
            played = [play_from_zero(m, Path(folder), export.children) for m in media]
            media = [m for m in played if m]
            need_pair(media)
            serve(App(media, export), args.port, not args.no_browser)
        except KeyboardInterrupt:
            sys.exit(128 + signal.SIGINT)
        finally:
            ignore_stop_signals()


def _handle_stop(signum: int, _frame: object) -> None:
    ignore_stop_signals()
    sys.exit(128 + signum)


if __name__ == "__main__":
    for sig in STOP_SIGNALS:
        if signal.getsignal(sig) is not signal.SIG_IGN:  # nohup ignores SIGHUP
            signal.signal(sig, _handle_stop)
    main()
