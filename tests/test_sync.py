import dataclasses
import http.client
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import speech_like, write_wav

ANALYSIS_RATE = 8_000


def envelope_db(x: np.ndarray, sync) -> np.ndarray:
    """The server's envelope, computed directly from samples at 8 kHz."""
    hop = ANALYSIS_RATE // sync.ENV_RATE
    frames = x[: len(x) // hop * hop].reshape(-1, hop)
    return (10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)).astype(np.float32)


def camera_track(
    source: np.ndarray, rate: float, offset: float, seconds: float, seed: int
) -> np.ndarray:
    """What a second device hears: source at audio time rate*t + offset, plus noise."""
    t = np.arange(round(seconds * ANALYSIS_RATE)) / ANALYSIS_RATE
    src_t = np.arange(len(source)) / ANALYSIS_RATE
    heard = np.interp(rate * t + offset, src_t, source, left=0, right=0)
    noise = np.random.default_rng(seed).standard_normal(len(t)) * 0.003
    return 0.4 * heard + noise


# --- auto-sync -------------------------------------------------------------------


def test_estimate_recovers_offset(sync):
    source = speech_like(400, ANALYSIS_RATE, seed=1)
    camera = camera_track(source, 1.0, 50.01375, 300, seed=2)
    result = sync.estimate(envelope_db(camera, sync), envelope_db(source, sync))
    (point,) = result["anchors"]
    assert point["audio"] - point["video"] == pytest.approx(50.01375, abs=0.003)
    assert result["confident"]
    assert result["driftPpm"] == 0


def test_estimate_measures_drift(sync):
    source = speech_like(700, ANALYSIS_RATE, seed=3)
    camera = camera_track(source, 1.0003, 20.0, 600, seed=4)
    result = sync.estimate(envelope_db(camera, sync), envelope_db(source, sync))
    assert result["driftPpm"] == pytest.approx(300, abs=20)
    for point in result["anchors"]:
        assert point["audio"] == pytest.approx(
            1.0003 * point["video"] + 20.0, abs=0.005
        )


def long_talk(sync, hours, rate, offset, seed, quiet=(0, 0)):
    """Envelopes of a talk that a camera (video time) and a recorder both heard.

    Built without samples, because hours of them would make the tests slow.
    """
    rng = np.random.default_rng(seed)
    count = round(hours * 3600 / 0.5)
    length = rng.uniform(0.08, 0.35, count)
    pause = np.where(
        rng.random(count) < 0.04,
        rng.uniform(1, 6, count),
        rng.uniform(0.05, 0.6, count),
    )
    start = np.cumsum(pause + length) - length
    power = rng.uniform(0.2, 1, count) ** 2
    power[(start > quiet[0]) & (start < quiet[1])] = 0

    def heard(clock, noise):
        ms = np.zeros(round(hours * 3_600_000) + 1)
        for edge, sign in ((start, 1), (start + length, -1)):
            at = np.round(clock(edge) * 1000).clip(0, len(ms) - 1).astype(int)
            np.add.at(ms, at, sign * power)
        frames = np.cumsum(ms)[:-1].reshape(-1, 1000 // sync.ENV_RATE).mean(axis=1)
        frames = frames.clip(0) + noise * rng.uniform(0.8, 1.2, len(frames))
        return (10 * np.log10(frames)).astype(np.float32)

    return heard(lambda t: (t - offset) / rate, 0.01), heard(lambda t: t, 1e-5)


@pytest.mark.parametrize(
    ("hours", "ppm", "seed", "quiet"),
    [
        (2, 200, 10, (0, 0)),  # the overall match is clear, but fits only one part
        (5, -200, 5, (0, 0)),  # the overall match drowns
        (3, 400, 9, (3600, 7200)),  # a long break, in which the clocks drift on
    ],
)
def test_estimate_follows_drift_through_a_long_recording(sync, hours, ppm, seed, quiet):
    """The drift adds up to 1.4 s, 3.6 s, and 4.3 s.

    The part to start from is late in the recording of seed 5, and early in seed 9's.
    """
    rate = 1 + ppm / 1e6
    camera, recorder = long_talk(sync, hours, rate, 50, seed, quiet)
    result = sync.estimate(camera, recorder)
    assert result["confident"]
    assert result["driftPpm"] == pytest.approx(ppm, abs=2)
    speed, offset = sync.linear_map(result["anchors"])
    for second in (0, hours * 1800, hours * 3600):
        assert speed * second + offset == pytest.approx(rate * second + 50, abs=0.01)
    # The sync points are where the drift shows most.
    first, last = result["anchors"]
    assert first["video"] < 120 and last["video"] > hours * 3600 - 180


@pytest.mark.parametrize(
    ("minutes", "part"),
    [
        (3, (1, 2)),  # one minute per segment: no three of them agree
        (20, (16, 20)),
    ],
)
def test_estimate_is_not_bent_by_a_part_that_is_out_of_place(sync, minutes, part):
    """One second is missing from the recorder before that part."""
    _, recorder = long_talk(sync, minutes / 60, 1, 0, seed=6)
    start, stop = part[0] * 6000, part[1] * 6000
    camera = recorder.copy()
    camera[start:stop] = recorder[start - 100 : stop - 100]
    result = sync.estimate(camera, recorder)
    (point,) = result["anchors"]
    assert 0 < point["video"] < minutes * 60
    assert point["audio"] == pytest.approx(point["video"], abs=0.003)


@pytest.mark.parametrize(("started", "stopped"), [(200, 245), (-80, 40)])
def test_estimate_finds_a_clip_that_is_too_short_for_segments(sync, started, stopped):
    """Its times are those of the recorder, which starts at 0."""
    _, talk = long_talk(sync, 0.2, 1, 0, seed=6)
    clip = talk[8_000 + started * 100 : 8_000 + stopped * 100]
    result = sync.estimate(clip, talk[8_000:])
    (point,) = result["anchors"]
    assert max(0, started) < point["audio"] < stopped
    assert point["audio"] - point["video"] == pytest.approx(started, abs=0.003)
    assert result["confident"]


def test_estimate_is_not_confident_about_two_different_talks(sync):
    """One piece of this camera track fits the recorder by chance, with a score of 8.6."""
    camera, _ = long_talk(sync, 0.5, 1, 50, seed=10)
    _, recorder = long_talk(sync, 0.5, 1, 50, seed=1010)
    result = sync.estimate(camera, recorder)
    assert not result["confident"]
    assert result["doubt"] is None  # the score says enough


def with_noise(track, power):
    noise = power * np.random.default_rng(1).uniform(0.8, 1.2, len(track))
    return (10 * np.log10(10 ** (track / 10) + noise)).astype(np.float32)


def without(track, *parts):
    """The track without these parts, given in minutes."""
    keep = np.ones(len(track), bool)
    for start, stop in parts:
        keep[round(start * 6000) : round(stop * 6000)] = False
    return track[keep]


@pytest.mark.parametrize(
    ("hours", "ppm", "camera_lacks", "recorder_lacks", "off", "shift"),
    [
        # The recorder was paused for 6 seconds, and stopped 10 minutes too early.
        (0.5, 0, [], [(9, 9.1), (20, 30)], (0, 9), 6),
        # The camera was paused for 3 minutes, and the recorder started late.
        (0.5, 0, [(22, 25)], [(0, 10)], (22, 27), 180),
        # The recorder lost half a second, and its clock is fast.
        (3, 300, [], [(120, 120 + 0.5 / 60)], (120, 180), -0.5),
    ],
)
def test_estimate_tells_which_part_does_not_fit(
    sync, hours, ppm, camera_lacks, recorder_lacks, off, shift
):
    camera, recorder = long_talk(sync, hours, 1 + ppm / 1e6, 0, seed=6)
    result = sync.estimate(
        without(camera, *camera_lacks), without(recorder, *recorder_lacks)
    )
    assert not result["confident"]
    assert result["driftPpm"] == pytest.approx(ppm, abs=2)
    assert result["doubt"] == {
        "kind": "gap",
        "from": pytest.approx(off[0] * 60, abs=10),
        "to": pytest.approx(off[1] * 60, abs=10),
        "shift": pytest.approx(shift, abs=0.02),
    }


def test_estimate_tells_which_part_in_the_middle_does_not_fit(sync):
    camera, recorder = long_talk(sync, 0.5, 1, 0, seed=6)
    camera[60_000:84_000] = camera[59_000:83_000]
    doubt = sync.estimate(camera, recorder)["doubt"]
    assert (doubt["from"], doubt["to"]) == pytest.approx((600, 840), abs=10)
    assert doubt["shift"] == pytest.approx(-10, abs=0.02)


def test_estimate_does_not_mind_a_tiny_gap(sync):
    camera, recorder = long_talk(sync, 0.5, 1, 0, seed=6)
    result = sync.estimate(camera, without(recorder, (20, 20 + 0.09 / 60)))
    assert result["confident"]


@pytest.mark.parametrize("seconds", [45, 600])
@pytest.mark.parametrize("order", [1, -1])
def test_estimate_is_not_confident_about_a_sound_that_is_there_twice(
    sync, seconds, order
):
    camera, recorder = long_talk(sync, 0.5, 1, 0, seed=6)
    part = slice(30_000, 30_000 + seconds * sync.ENV_RATE)
    # The first or the last one is a little clearer.
    copy = with_noise(recorder[part], 3e-5)
    recorder = np.concatenate([recorder, copy][::order])
    result = sync.estimate(camera[part], recorder)
    assert result["confidence"] >= sync.CONFIDENT_PSR
    assert result["doubt"] == {"kind": "repeats"}
    assert not result["confident"]


def test_estimate_trusts_a_short_clip_in_loud_noise(sync):
    """Its second best place is 0.62 times as good as the right one."""
    camera, recorder = long_talk(sync, 0.5, 1, 0, seed=6)
    result = sync.estimate(with_noise(camera[80_000:84_500], 2), recorder)
    (point,) = result["anchors"]
    assert point["audio"] - point["video"] == pytest.approx(800, abs=0.02)
    assert result["confident"]


def test_common_line_ignores_the_points_that_others_do_not_agree_with(sync):
    t = np.arange(20.0) * 100
    k = 7 + 0.02 * t + np.resize([0.5, -0.5, 0.2], 20)
    wrong = [0, 3, 4, 5, 11, 12, 18, 19]
    k[wrong] += [90, 60, 61, 59, -40, -45, 30, 35]
    assert np.flatnonzero(~sync.common_line(t, k, 3)).tolist() == wrong


def test_estimate_rejects_silence(sync):
    silent = np.full(10_000, -120, np.float32)
    with pytest.raises(sync.ApiError):
        sync.estimate(silent, silent)


# --- sync model ----------------------------------------------------------------------


def test_linear_map_single_point(sync):
    assert sync.linear_map([{"video": 10, "audio": 55.5}]) == (1.0, pytest.approx(45.5))


def test_linear_map_two_points(sync):
    rate, offset = sync.linear_map(
        [{"video": 0, "audio": 5}, {"video": 1000, "audio": 1005.2}]
    )
    assert rate == pytest.approx(1.0002)
    assert offset == pytest.approx(5)


@pytest.mark.parametrize(
    "anchors",
    [
        [],
        [{"video": 1, "audio": 2}] * 3,
        [{"video": -1, "audio": 2}],
        [{"video": "x", "audio": 2}],
        [{"video": 1}],
        [{"video": 10, "audio": 20}, {"video": 10.5, "audio": 21}],  # too close
        [{"video": 10, "audio": 20}, {"video": 100, "audio": 200}],  # 2x speed
    ],
)
def test_parse_anchors_rejects(sync, anchors):
    with pytest.raises(sync.ApiError):
        sync.parse_anchors(anchors)


def test_parse_anchors_sorts(sync):
    anchors = sync.parse_anchors(
        [{"video": 90, "audio": 100}, {"video": 10, "audio": 20}]
    )
    assert [p["video"] for p in anchors] == [10, 90]


# --- export ------------------------------------------------------------------------------


def media(sync, path: str, is_video: bool, duration: float, rate: int | None):
    return sync.Media("m", Path(path), Path(path).name, is_video, duration, rate)


def filters(cmd: list[str]) -> str:
    return cmd[cmd.index("-filter_complex") + 1]


def test_export_trims_audio_that_starts_early(sync):
    video = media(sync, "/v/talk.mp4", True, 120, 48_000)
    audio = media(sync, "/a/rec.wav", False, 600, 16_000)
    cmd = sync.export_command(
        video, audio, [{"video": 0, "audio": 2.5}], Path("/v/out.mp4")
    )
    assert filters(cmd) == (
        "[1:a:0]aresample=async=1:first_pts=0,atrim=start_sample=40000,"
        "asetpts=PTS-STARTPTS,aresample=48000,apad[a]"
    )
    assert cmd[-1] == "/v/out.mp4" and "+faststart" in cmd
    assert cmd[cmd.index("-t") + 1] == "120.000000"


def test_export_delays_late_audio_and_corrects_drift(sync):
    video = media(sync, "/v/talk.mkv", True, 120, None)
    audio = media(sync, "/a/rec.wav", False, 600, 16_000)
    anchors = [{"video": 0, "audio": -1.5}, {"video": 100, "audio": 98.6}]
    graph = filters(sync.export_command(video, audio, anchors, Path("/v/out.mkv")))
    assert graph == (
        "[1:a:0]aresample=async=1:first_pts=0,"
        "aresample=384000,asetrate=384384,aresample=48000,"
        f"adelay=delays={round(1.5 / 1.001 * 48_000)}S:all=1,apad[a]"
    )


@pytest.mark.parametrize("name", ["talk.mp4", "talk.mov", "talk.mkv"])
def test_export_picks_the_aac_coder_that_finishes(sync, name):
    """ffmpeg's other AAC coders can loop forever on speech between digital silence."""
    video = media(sync, f"/v/{name}", True, 120, None)
    audio = media(sync, "/a/rec.wav", False, 600, 16_000)
    cmd = sync.export_command(
        video, audio, [{"video": 0, "audio": 0}], sync.export_path(video)
    )
    assert cmd[cmd.index("-c:a") + 1] == "aac"
    assert cmd[cmd.index("-aac_coder") + 1] == "fast"


MP4, MATROSKA = "mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"


@pytest.mark.parametrize(
    ("name", "kind", "expected"),
    [
        ("a.mov", (MP4, "prores"), "a.synced.mov"),
        ("a.MP4", (MP4, "hevc"), "a.synced.mp4"),
        ("a.avi", ("avi", "mpeg4"), "a.synced.mkv"),
        ("a.webm", (MATROSKA, "vp8"), "a.synced.webm"),
        ("a.webm", (MATROSKA, "av1"), "a.synced.webm"),
        ("a.mkv", (MATROSKA, "h264"), "a.synced.mkv"),
        # The name's container does not take this kind of video.
        ("a.webm", (MATROSKA, "h264"), "a.synced.mp4"),
        ("a.m4v", (MP4, "h264"), "a.synced.m4v"),
        ("a.m4v", (MP4, "hevc"), "a.synced.mp4"),
        # A browser recorded these, and the page gave them a wrong name.
        ("a.mp4", (MATROSKA, "vp9"), "a.synced.mp4"),
        ("a.mp4", (MATROSKA, "vp8"), "a.synced.webm"),
        ("a.mov", (MATROSKA, "vp8"), "a.synced.webm"),
        ("a.avi", (MATROSKA, "h264"), "a.synced.mp4"),
    ],
)
def test_export_container_choice(sync, name, kind, expected):
    video = dataclasses.replace(media(sync, f"/v/{name}", True, 10, None), kind=kind)
    assert sync.export_path(video).name == expected
    assert video.public()["exportName"] == expected


def test_webm_is_exported_with_opus(sync):
    webm = media(sync, "/v/a.webm", True, 10, None)
    webm = dataclasses.replace(webm, kind=(MATROSKA, "vp9"))
    cmd = sync.export_command(
        webm,
        media(sync, "/a/r.wav", False, 10, 8000),
        [{"video": 0, "audio": 0}],
        sync.export_path(webm),
    )
    assert "libopus" in cmd and "+faststart" not in cmd


@pytest.mark.parametrize(
    ("layout", "expected"),
    [("mono", 1), ("stereo", 2), ("4.0", 5), ("5.1", 6), ("5.1(side)", 6)],
)
def test_surround_sound_fits_in_webm(sync, ffmpeg, tmp_path, layout, expected):
    """Opus takes fewer arrangements of speakers than other codecs have.

    The sound of a camcorder is 5.1(side).
    """
    clip, sound = tmp_path / "clip.webm", tmp_path / "surround.wav"
    make = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i"]
    subprocess.run([*make, "color=s=64x48:r=5:d=2", "-c:v", "libvpx", clip], check=True)
    count = {"mono": 1, "stereo": 2, "4.0": 4}.get(layout, 6)
    tones = "|".join(f"0.1*sin({(i + 3) * 200}*PI*t)" for i in range(count))
    subprocess.run(
        [*make, f"aevalsrc={tones}:c={layout}:s=48000:d=2", sound], check=True
    )
    [video, audio] = sync.discover([clip, sound])
    assert not audio.tracks  # the file names its speakers
    out = sync.export_path(video)
    done = subprocess.run(
        sync.export_command(video, audio, [{"video": 0, "audio": 0}], out),
        check=False,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]

    decode = ["ffmpeg", "-v", "error", "-i", out, "-f", "f32le", "-"]
    raw = subprocess.run(decode, check=True, capture_output=True).stdout
    heard = np.frombuffer(raw, np.float32).reshape(-1, expected)[24_000:72_000]
    levels = 2 * np.abs(np.fft.rfft(heard, axis=0)).max(axis=1) / len(heard)
    for i in range(count):  # one second has a frequency step of 1 Hz
        assert levels[(i + 3) * 100] > 0.05


@pytest.mark.parametrize("rate,offset", [(1.0, 7.25), (1.004, -3.0)])
def test_export_end_to_end(sync, ffmpeg, tmp_path, rate, offset):
    """Exported audio lines up with the camera's own track across the whole video."""
    seconds = 200
    source = speech_like(seconds + 20, ANALYSIS_RATE, seed=5)
    recorder = write_wav(tmp_path / "recorder.wav", source, ANALYSIS_RATE)
    scratch = write_wav(
        tmp_path / "scratch.wav",
        camera_track(source, rate, offset, seconds, seed=6),
        ANALYSIS_RATE,
    )
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=gray:s=64x48:r=5:d={seconds}",
            "-i",
            str(scratch),
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-shortest",
            str(clip),
        ],
        check=True,
    )
    video = sync.Media("v", clip, clip.name, *sync.probe(clip))
    audio = sync.Media("a", recorder, recorder.name, *sync.probe(recorder))
    anchors = [{"video": v, "audio": rate * v + offset} for v in (10, 190)]
    out = tmp_path / "out.mp4"
    # The time limit turns an encoder that never finishes into a failure.
    subprocess.run(
        sync.export_command(video, audio, anchors, out),
        check=True,
        capture_output=True,
        timeout=60,
    )

    result = sync.estimate(sync.envelope(clip), sync.envelope(out))
    assert result["confident"]
    assert abs(result["driftPpm"]) < 100
    for point in result["anchors"]:
        assert point["audio"] == pytest.approx(point["video"], abs=0.005)


def picture_times(path: Path) -> list[float]:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v",
         "-show_entries", "packet=pts_time", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    return sorted(float(p["pts_time"]) for p in json.loads(probe.stdout)["packets"])


@pytest.mark.parametrize("b_frames", [0, 2])
@pytest.mark.parametrize("name", ["clip.avi", "clip.divx", "clip.mpg", "clip.MOD"])
def test_a_file_without_picture_times_keeps_every_picture_in_place(
    sync, ffmpeg, tmp_path, name, b_frames
):
    """AVI and MPEG files do not store when to show each picture."""
    clip = tmp_path / name
    is_mpeg = name in {"clip.mpg", "clip.MOD"}
    codec, container = ("mpeg2video", "mpeg") if is_mpeg else ("mpeg4", "avi")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=64x48:r=25:d=4",
         "-c:v", codec, "-bf", str(b_frames), "-f", container, str(clip)],
        check=True,
    )  # fmt: skip
    tone = write_wav(
        tmp_path / "tone.wav", np.full(ANALYSIS_RATE * 4, 0.3), ANALYSIS_RATE
    )
    [video, audio] = sync.discover([clip, tone])
    video = sync.play_from_zero(video, tmp_path)
    out = sync.export_path(video)
    done = subprocess.run(
        sync.export_command(video, audio, [{"video": 0, "audio": 0}], out),
        check=False,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    # MPEG files start late, so the page plays a copy.
    assert (video.played is None) == (not is_mpeg)
    for file in filter(None, [out, video.played]):
        shown = picture_times(file)
        assert len(shown) == 100
        # ffmpeg starts video with B-frames one picture late.
        assert shown[0] == pytest.approx(0, abs=0.041)
        assert np.diff(shown) == pytest.approx(0.04, abs=0.0015)


def test_an_empty_audio_track_is_named(sync, ffmpeg, tmp_path):
    clip = tmp_path / "clip.mov"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x48:r=5:d=3",
         "-f", "lavfi", "-i", "sine=r=8000:d=0.005", "-c:v", "mpeg4",
         "-c:a", "pcm_s16le", str(clip)],
        check=True,
    )  # fmt: skip
    with pytest.raises(
        sync.ApiError, match="audio track of clip.mov is empty"
    ) as error:
        sync.envelope(clip)
    assert error.value.status == 422


def test_a_folder_offers_camera_and_recorder_files(sync, tmp_path, monkeypatch):
    offered = ["a.MTS", "b.m2ts", "c.mpg", "d.3gp", "e.wma", "f.wmv", "g.flv", "h.mp4"]
    for name in [*offered, "notes.txt", ".hidden.mp4"]:
        (tmp_path / name).touch()
    monkeypatch.setattr(sync, "probe", lambda path: (True, 3.0, 48_000, 0.0, ("", "")))
    assert [m.name for m in sync.discover([tmp_path])] == offered


def test_a_cover_is_not_the_picture(sync):
    cover, sound, film = (
        {
            "codec_type": "video",
            "codec_name": "png",
            "disposition": {"attached_pic": 1},
        },
        {"codec_type": "audio", "codec_name": "mp3", "sample_rate": "44100"},
        {"codec_type": "video", "codec_name": "h264", "disposition": {}},
    )
    for streams, expected in [
        ([cover, sound], (False, "mp3")),
        ([cover, sound, film], (True, "h264")),
    ]:
        info = {"format": {"duration": "9"}, "streams": streams}
        is_video, *_, (_, codec), _ = sync.parse_probe(json.dumps(info))
        assert (is_video, codec) == expected


def test_envelope_keeps_late_audio_in_place(sync, ffmpeg, tmp_path):
    """Audio that starts after the picture is padded, not pulled to time 0."""
    tone = write_wav(
        tmp_path / "tone.wav", np.full(ANALYSIS_RATE * 5, 0.3), ANALYSIS_RATE
    )
    clip = tmp_path / "late.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x48:r=5:d=10",
         "-itsoffset", "1.5", "-i", str(tone), "-map", "0:v", "-map", "1:a",
         "-c:v", "mpeg4", "-c:a", "aac", str(clip)],
        check=True,
    )  # fmt: skip
    db = sync.envelope(clip)
    onset = int(np.argmax(db > db.max() - 20)) / sync.ENV_RATE
    assert onset == pytest.approx(1.5, abs=0.05)


# --- files that start late ---------------------------------------------------------------


def late_clip(tmp_path: Path, suffix: str, start: float = 1.5) -> Path:
    """Three seconds of picture and sound whose own times begin at `start`."""
    clip = tmp_path / f"late{suffix}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x48:r=5:d=3",
         "-f", "lavfi", "-i", "sine=r=48000:d=3", "-c:v", "mpeg4", "-c:a", "aac",
         "-output_ts_offset", str(start), str(clip)],
        check=True,
    )  # fmt: skip
    return clip


@pytest.mark.parametrize("suffix", [".mp4", ".mov", ".mkv"])
def test_page_plays_a_late_file_from_zero(sync, ffmpeg, tmp_path, suffix):
    """Browsers show a file's own times; the export counts from its start."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    [late] = sync.discover([late_clip(tmp_path, suffix)])
    assert late.start == pytest.approx(1.5, abs=0.05)

    item = sync.play_from_zero(late, folder)
    assert item.played.parent == folder
    has_picture, duration, rate, start, *_ = sync.probe(item.played)
    assert (has_picture, rate) == (True, 48_000)
    assert start == pytest.approx(0, abs=0.03)
    # Matroska counts the late start as part of the duration.
    assert item.duration == duration == pytest.approx(3, abs=0.1)
    # The export still reads the recording itself.
    assert (item.path, item.warning) == (late.path, "")


@pytest.mark.parametrize("start", [0, 0.04])
@pytest.mark.parametrize(
    ("is_video", "kind"),
    [
        (True, ("mov", "aac")),
        (False, ("wav", "pcm_s16le")),
        # The copies are for sound files, and Vorbis has no container that suits.
        (True, ("ogg", "opus")),
        (False, ("ogg", "vorbis")),
    ],
)
def test_a_file_that_starts_near_zero_is_not_copied(
    sync, tmp_path, start, is_video, kind
):
    item = dataclasses.replace(
        media(sync, str(tmp_path / "talk"), is_video, 10, 48_000),
        start=start,
        kind=kind,
    )
    assert sync.play_from_zero(item, tmp_path) is item
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("cause", ["disk", "ffmpeg", "still late", "folder"])
def test_a_failed_copy_leaves_nothing_and_says_what_to_do(
    sync, ffmpeg, tmp_path, monkeypatch, capsys, cause
):
    folder = tmp_path / "temporary"
    folder.mkdir()
    [late] = sync.discover([late_clip(tmp_path, ".mp4")])
    if cause == "disk":
        full = sync.shutil.disk_usage(tmp_path)._replace(free=1000)
        monkeypatch.setattr(sync.shutil, "disk_usage", lambda path: full)
        reason = "not enough free disk space"
    elif cause == "folder":
        folder.rmdir()
        reason = "No such file or directory"
    else:
        tool = tmp_path / "bin" / "ffmpeg"
        tool.parent.mkdir()
        if cause == "ffmpeg":
            script = f'"{sync.shutil.which("ffmpeg")}" "$@"; echo no room >&2; exit 1'
        else:
            script = f'for last in "$@"; do :; done; cp "{late.path}" "$last"'
        tool.write_text(f"#!/bin/sh\n{script}\n")
        tool.chmod(0o755)
        monkeypatch.setenv("PATH", str(tool.parent), prepend=os.pathsep)
        reason = "no room" if cause == "ffmpeg" else "the copy is unusable"

    item = sync.play_from_zero(late, folder)
    assert item.played is None
    assert f"late.mp4 starts at {late.start:.2f} s" in item.public()["warning"]
    said = capsys.readouterr().out
    assert reason in said
    # The same command would fail again if ffmpeg is the cause.
    copied = "-c copy " if cause in {"disk", "folder"} else ""
    assert f"-map 0:a:0 {copied}{tmp_path / 'late.from-zero.mp4'}" in said
    assert cause == "folder" or list(folder.iterdir()) == []


# --- files that do not store their length ------------------------------------------------


def endless_clip(
    tmp_path: Path, suffix: str, start: float = 0, codecs: list[str] | None = None
) -> Path:
    """Three seconds in a file written like a browser recording: no length in it."""
    clip = tmp_path / f"endless{suffix}"
    codecs = (
        codecs
        or {
            ".webm": ["-c:v", "libvpx", "-c:a", "libopus", "-f", "webm"],
            ".mkv": ["-c:v", "mpeg4", "-c:a", "aac"],
        }[suffix]
    )
    with clip.open("wb") as file:  # ffmpeg cannot go back to add the length
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x48:r=5:d=3",
             "-f", "lavfi", "-i", "sine=r=48000:d=3", "-f", "matroska", *codecs,
             "-output_ts_offset", str(start), "pipe:1"],
            check=True, stdout=file,
        )  # fmt: skip
    return clip


@pytest.mark.parametrize("start", [0, 1.5])
@pytest.mark.parametrize("suffix", [".webm", ".mkv"])
def test_a_file_without_a_length_is_played_from_a_copy_that_has_one(
    sync, ffmpeg, tmp_path, capsys, suffix, start
):
    folder = tmp_path / "temporary"
    folder.mkdir()
    [endless] = sync.discover([endless_clip(tmp_path, suffix, start)])
    assert endless.duration == float("inf")

    item = sync.play_from_zero(endless, folder)
    assert (
        "endless" + suffix + " does not say how long it is" in capsys.readouterr().out
    )
    has_picture, duration, rate, begins, *_ = sync.probe(item.played)
    assert (has_picture, rate) == (True, 48_000)
    assert begins == pytest.approx(0, abs=0.03)
    assert item.duration == duration == pytest.approx(3, abs=0.1)
    assert (item.path, item.warning) == (endless.path, "")

    out = sync.export_path(item)
    tone = write_wav(tmp_path / "t.wav", np.full(ANALYSIS_RATE * 4, 0.3), ANALYSIS_RATE)
    [audio] = sync.discover([tone])
    subprocess.run(
        sync.export_command(item, audio, [{"video": 0, "audio": 0}], out), check=True
    )
    assert sync.probe(out)[1] == pytest.approx(3, abs=0.1)


@pytest.mark.parametrize(
    ("suffix", "video", "copied_to", "exported_to"),
    [
        # A page asks the browser for WebM with H.264, and gets Matroska.
        (".webm", "libx264", ".mp4", ".mp4"),
        # A page does not ask, and gives the file a wrong name.
        (".mp4", "libvpx", ".webm", ".webm"),
        (".mov", "libx264", ".mp4", ".mp4"),
        (".mp3", None, ".mp4", None),
        (".wav", None, ".mp4", None),
        (".webm", None, ".mp4", None),
    ],
)
def test_a_browser_recording_is_copied_whatever_its_name_is(
    sync, ffmpeg, tmp_path, suffix, video, copied_to, exported_to
):
    codecs = ["-c:v", video, "-pix_fmt", "yuv420p"] if video else ["-vn"]
    clip = endless_clip(tmp_path, suffix, codecs=[*codecs, "-c:a", "libopus"])
    [recording] = sync.discover([clip])
    assert recording.duration == float("inf")
    folder = tmp_path / "temporary"
    folder.mkdir()
    item = sync.play_from_zero(recording, folder)
    assert item.played.suffix == copied_to
    assert item.duration == pytest.approx(3, abs=0.1)
    if video:
        out = sync.export_path(item)
        assert out.name == f"endless.synced{exported_to}"
        tone = write_wav(tmp_path / "t.wav", np.full(32_000, 0.3), ANALYSIS_RATE)
        [audio] = sync.discover([tone])
        command = sync.export_command(item, audio, [{"video": 0, "audio": 0}], out)
        subprocess.run(command, check=True, capture_output=True)
        # Some versions of ffmpeg shift all of them by the few milliseconds that Opus
        # needs to start. The export has to show what the page showed.
        shown = picture_times(item.played)
        assert len(shown) == len(picture_times(clip))
        assert picture_times(out) == pytest.approx(shown, abs=0.002)


@pytest.mark.parametrize("cause", ["disk", "still endless"])
def test_a_file_whose_length_stays_unknown_is_left_out(
    sync, ffmpeg, tmp_path, monkeypatch, capsys, cause
):
    clip = endless_clip(tmp_path, ".webm")
    tone = write_wav(tmp_path / "t.wav", np.full(ANALYSIS_RATE * 4, 0.3), ANALYSIS_RATE)
    if cause == "disk":
        full = sync.shutil.disk_usage(tmp_path)._replace(free=0)
        monkeypatch.setattr(sync.shutil, "disk_usage", lambda path: full)
        reason = "not enough free disk space"
    else:
        tool = tmp_path / "bin" / "ffmpeg"
        tool.parent.mkdir()
        tool.write_text(f'#!/bin/sh\nfor last; do :; done; cp "{clip}" "$last"\n')
        tool.chmod(0o755)
        monkeypatch.setenv("PATH", str(tool.parent), prepend=os.pathsep)
        reason = "the copy is unusable"
    monkeypatch.setattr(sync, "serve", lambda *args: pytest.fail("the page opened"))
    # main() ends its process. Here that is pytest, whose later tests need signals.
    monkeypatch.setattr(sync, "ignore_stop_signals", lambda: None)
    monkeypatch.setattr(sys, "argv", ["sync.py", str(clip), str(tone), "--no-browser"])
    with pytest.raises(SystemExit, match="need a video and at least one other file"):
        sync.main()
    said = capsys.readouterr().out
    assert "endless.webm does not say how long it is, so it is left out." in said
    assert reason in said
    copied = "-c copy " if cause == "disk" else ""
    assert f"-map 0:a:0 {copied}{tmp_path / 'endless.from-zero.webm'}" in said


def test_a_file_that_cannot_be_copied_is_converted_by_hand(
    sync, ffmpeg, tmp_path, capsys
):
    """A browser can record uncompressed sound, which WebM does not take."""
    codecs = ["-c:v", "libvpx", "-c:a", "pcm_f32le"]
    [recording] = sync.discover([endless_clip(tmp_path, ".webm", codecs=codecs)])
    assert sync.play_from_zero(recording, tmp_path) is None
    by_hand = capsys.readouterr().out.splitlines()[-1]
    subprocess.run(shlex.split(by_hand), check=True, capture_output=True)
    [made] = sync.discover([tmp_path / "endless.from-zero.webm"])
    assert made.duration == pytest.approx(3, abs=0.1)
    assert sync.play_from_zero(made, tmp_path) is made


def test_an_unknown_container_is_converted_by_hand(
    sync, ffmpeg, tmp_path, monkeypatch, capsys
):
    """Copying may be what failed, so the printed command does not copy."""
    [late] = sync.discover([late_clip(tmp_path, ".ts")])
    assert sync.play_from_zero(late, tmp_path).played.suffix == ".mp4"

    full = sync.shutil.disk_usage(tmp_path)._replace(free=0)
    monkeypatch.setattr(sync.shutil, "disk_usage", lambda path: full)
    sync.play_from_zero(late, tmp_path)
    said = capsys.readouterr().out
    assert f"-map 0:v:0 -map 0:a:0 {tmp_path / 'late.from-zero.mp4'}" in said


# --- files without an index --------------------------------------------------------------


def speech_file(tmp_path: Path, name: str, codec: list[str]) -> Path:
    """30 s of speech whose bitrate follows the sound, as recorders and editors save it."""
    wav = write_wav(
        tmp_path / "speech.wav", speech_like(30, ANALYSIS_RATE, seed=7), ANALYSIS_RATE
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(wav), "-ar", "44100", *codec,
         str(tmp_path / name)],
        check=True,
    )  # fmt: skip
    return tmp_path / name


def decoded(path: Path, sync) -> np.ndarray:
    """The sound as the export reads it."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-af",
         sync.FROM_ZERO, "-f", "s16le", "-"],
        check=True, capture_output=True,
    )  # fmt: skip
    return np.frombuffer(raw.stdout, "<i2")


@pytest.mark.parametrize(
    ("name", "codec", "copied_to"),
    [
        ("talk.mp3", ["-c:a", "libmp3lame", "-q:a", "2"], ".mov"),
        # The content decides, not the name.
        ("raw.m4a", ["-c:a", "aac", "-f", "adts"], ".m4a"),
        ("talk.flac", ["-c:a", "flac"], ".mp4"),
        ("talk.opus", ["-ar", "48000", "-c:a", "libopus"], ".mp4"),
    ],
)
def test_a_file_without_an_index_is_played_from_a_copy_that_has_one(
    sync, ffmpeg, tmp_path, capsys, name, codec, copied_to
):
    """After a jump, browsers guess the place in these files and can be far off."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    [talk] = sync.discover([speech_file(tmp_path, name, codec)])

    item = sync.play_from_zero(talk, folder)
    assert f"{name} has no index: making a temporary copy" in capsys.readouterr().out
    assert (item.path, item.warning) == (talk.path, "")
    assert item.played.suffix == copied_to
    has_picture, duration, rate, start, copied, _ = sync.probe(item.played)
    assert (has_picture, rate) == (False, talk.sample_rate)
    assert start == pytest.approx(0, abs=0.03)
    assert copied[1] == talk.kind[1] and copied not in sync.INDEXED
    # ffprobe can only estimate the length of the original.
    assert item.duration == duration == pytest.approx(30, abs=0.1)
    # The page and the export hear the same sound at the same time.
    page, export = decoded(item.played, sync), decoded(talk.path, sync)
    assert len(page) == pytest.approx(len(export), abs=2 * 1152)  # padding at the end
    shared = min(len(page), len(export))
    assert np.array_equal(page[:shared], export[:shared])


def test_a_failed_copy_of_a_file_without_an_index_is_no_dead_end(
    sync, ffmpeg, tmp_path, monkeypatch, capsys
):
    talk = speech_file(tmp_path, "talk.mp3", ["-c:a", "libmp3lame"])
    [talk] = sync.discover([talk])
    full = sync.shutil.disk_usage(tmp_path)._replace(free=0)
    monkeypatch.setattr(sync.shutil, "disk_usage", lambda path: full)
    item = sync.play_from_zero(talk, tmp_path)
    assert item.played is None
    assert "talk.mp3 has no index, so after a jump" in item.public()["warning"]
    by_hand = tmp_path / "talk.from-zero.mov"
    command = f"ffmpeg -i {talk.path} -map 0:a:0 -c copy {by_hand}"
    assert command in capsys.readouterr().out
    subprocess.run(shlex.split(command), check=True, capture_output=True)
    [made] = sync.discover([by_hand])
    assert sync.play_from_zero(made, tmp_path) is made


# --- recorder files with several tracks --------------------------------------------------


def recorder_file(
    path: Path, tracks: int, loudness: float = 0.1, rate: int = 16_000
) -> Path:
    """4 s with one tone per track: 300 Hz, 400 Hz, and so on."""
    pitch = 300 + 100 * np.arange(tracks)
    t = np.arange(4 * rate)[:, None] / rate
    return write_wav(path, loudness * np.sin(2 * np.pi * pitch * t), rate)


def tones(path: Path, tracks: int) -> tuple[list[float], float]:
    """How loud each track is in this mono file, and all that is no track."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ar", "16000",
         "-f", "f32le", "-"],
        check=True, capture_output=True,
    )  # fmt: skip
    sound = np.frombuffer(raw.stdout, "<f4")[16_000:32_000]
    level = np.abs(np.fft.rfft(sound * np.hanning(16_000))) / 4_000
    found = [float(level[300 + 100 * k]) for k in range(tracks)]
    for k in range(tracks):
        level[298 + 100 * k : 303 + 100 * k] = 0
    return found, float(np.hypot.reduce(level))


@pytest.fixture
def picture(ffmpeg, tmp_path) -> Path:
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=5:d=6",
         str(clip)],
        check=True,
    )  # fmt: skip
    return clip


@pytest.mark.parametrize("tracks", [3, 6, 9])
def test_no_track_of_a_recorder_is_lost(
    sync, restore, picture, tmp_path, capsys, tracks
):
    """ffmpeg takes 3 or 6 for surround sound, and cannot mix or encode 9."""
    recording = recorder_file(tmp_path / "talk.wav", tracks)
    video, talk = sync.discover([picture, recording])
    exported, decoded = tmp_path / "out.mp4", tmp_path / "decoded.wav"
    command = sync.export_command(video, talk, [{"video": 0, "audio": 0}], exported)
    subprocess.run(command, check=True, capture_output=True)
    assert restore.decode(recording, decoded) == 16_000
    played = sync.play_from_zero(talk, tmp_path).played
    assert f"talk.wav has {tracks} tracks: making a" in capsys.readouterr().out
    assert played.suffix == ".mp4"
    for path in (exported, decoded, played):
        found, rest = tones(path, tracks)
        assert found == pytest.approx([0.1] * tracks, abs=0.01)
        assert rest < 0.01


@pytest.mark.parametrize(
    ("names", "downmix"),
    [
        ([], [0.071, 0.071]),
        (["-ac", "6", "-channel_layout", "5.1"], [0.071, 0.071, 0.1, 0, 0.05, 0.05]),
    ],
    ids=["stereo", "surround"],
)
def test_stereo_and_surround_sound_stay_as_they_are(
    sync, restore, picture, tmp_path, names, downmix
):
    recording = recorder_file(tmp_path / "talk.wav", len(downmix))
    named = tmp_path / "named.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", recording, *names, named], check=True
    )
    video, sound = sync.discover([picture, named])
    assert sync.play_from_zero(sound, tmp_path) is sound
    command = sync.export_command(video, sound, [{"video": 0, "audio": 0}], tmp_path)
    assert "pan=" not in " ".join(command)
    restore.decode(named, tmp_path / "decoded.wav")
    found, _ = tones(tmp_path / "decoded.wav", len(downmix))
    assert found == pytest.approx(downmix, abs=0.005)


@pytest.mark.parametrize("owner", ["video", "sound"])
def test_export_has_the_chapters_of_the_video(sync, picture, tmp_path, owner):
    """Those of the sound file are for its own times, so they would be wrong."""
    marks = tmp_path / "marks.txt"
    marks.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1\nSTART=0\nEND=1\n")
    tone = write_wav(tmp_path / "tone.wav", np.full(16_000, 0.1), 8_000)
    files = {"video": picture, "sound": tone}
    marked = tmp_path / ("marked" + picture.suffix)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", files[owner], "-i", marks, "-map", "0",
         "-map_chapters", "1", marked],
        check=True,
    )  # fmt: skip
    video, sound = sync.discover((files | {owner: marked}).values())
    exported = tmp_path / "out.mp4"
    command = sync.export_command(video, sound, [{"video": 0, "audio": 0}], exported)
    subprocess.run(command, check=True, capture_output=True)
    chapters = subprocess.run(
        ["ffprobe", "-v", "error", "-show_chapters", "-of", "csv", exported],
        check=True,
        capture_output=True,
    ).stdout.splitlines()
    assert len(chapters) == (owner == "video")


def test_auto_sync_hears_the_track_that_ffmpeg_takes_for_a_subwoofer(
    sync, ffmpeg, tmp_path
):
    talk = 0.3 * speech_like(60, ANALYSIS_RATE, seed=1)
    alone = write_wav(tmp_path / "alone.wav", talk, ANALYSIS_RATE)
    third = np.stack([0 * talk, 0 * talk, talk], axis=1)
    recording = write_wav(tmp_path / "third.wav", third, ANALYSIS_RATE)
    [item] = sync.discover([recording])
    heard, expected = sync.App([item]).envelope(item), sync.envelope(alone)
    assert expected.max() > -30
    assert np.allclose(heard.clip(-60), expected.clip(-60), atol=0.2)


def test_loud_tracks_do_not_clip(sync, restore, ffmpeg, tmp_path):
    recording = recorder_file(tmp_path / "loud.wav", 6, loudness=0.5, rate=96_000)
    [loud] = sync.discover([recording])
    played = sync.play_from_zero(loud, tmp_path).played
    assert np.abs(decoded(played, sync)).max() < 0.95 * 32768
    found, rest = tones(played, 6)
    assert rest < 0.1 * np.hypot.reduce(found)
    # Here nothing is limited yet, the last step does that.
    assert restore.decode(recording, tmp_path / "decoded.wav") == 48_000
    found, rest = tones(tmp_path / "decoded.wav", 6)
    assert found == pytest.approx([0.5] * 6, abs=0.01)
    assert rest < 0.01


def test_tracks_that_start_after_the_picture_stay_there(
    sync, restore, picture, tmp_path
):
    recording = recorder_file(tmp_path / "talk.wav", 3)
    clip = tmp_path / "late.mov"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(picture), "-guess_layout_max", "0",
         "-itsoffset", "1.5", "-i", str(recording), "-c", "copy", str(clip)],
        check=True,
    )  # fmt: skip
    [late] = sync.discover([clip])
    assert late.is_video and late.tracks == 3
    assert sync.play_from_zero(late, tmp_path) is late  # the page gets the picture
    restore.decode(clip, tmp_path / "decoded.wav")
    heard = sync.App([late]).envelope(late)
    for db in (heard, sync.envelope(tmp_path / "decoded.wav")):
        onset = int(np.argmax(db > db.max() - 20)) / sync.ENV_RATE
        assert onset == pytest.approx(1.5, abs=0.02)


def test_a_failed_copy_of_a_recorder_file_is_no_dead_end(
    sync, ffmpeg, tmp_path, monkeypatch, capsys
):
    [talk] = sync.discover([recorder_file(tmp_path / "talk.wav", 3)])
    full = sync.shutil.disk_usage(tmp_path)._replace(free=0)
    monkeypatch.setattr(sync.shutil, "disk_usage", lambda path: full)
    warning = sync.play_from_zero(talk, tmp_path).public()["warning"]
    assert "talk.wav has 3 tracks, so the page may not play all of them." in warning
    by_hand = capsys.readouterr().out.splitlines()[-1]
    subprocess.run(shlex.split(by_hand), check=True, capture_output=True)
    [made] = sync.discover([tmp_path / "talk.from-zero.mp4"])
    assert tones(made.path, 3)[0] == pytest.approx([0.1] * 3, abs=0.01)
    assert sync.play_from_zero(made, tmp_path) is made


# --- saved state -----------------------------------------------------------------------


def test_state_round_trip(sync, tmp_path):
    video = media(sync, str(tmp_path / "talk.mp4"), True, 60, None)
    audio = media(sync, str(tmp_path / "rec.wav"), False, 60, 16_000)
    anchors = [{"video": 1.0, "audio": 3.5}]
    sync.save_state(video, audio, anchors)
    saved = json.loads((tmp_path / "talk.mp4.av-sync.json").read_text())
    assert saved == {"audio": {"rec.wav": {"anchors": anchors}}}
    sync.save_state(video, audio, [])
    assert sync.load_state(video) == {"audio": {}}


def test_invalid_saved_points_are_ignored(sync, tmp_path):
    video = media(sync, str(tmp_path / "talk.mp4"), True, 60, None)
    audio = media(sync, str(tmp_path / "rec.wav"), False, 60, 16_000)
    state = tmp_path / "talk.mp4.av-sync.json"
    state.write_text(json.dumps({"audio": {"rec.wav": {"anchors": [
        {"video": 1, "audio": 2}, {"video": 1.2, "audio": 9}]}}}))  # fmt: skip
    assert sync.saved_anchors(video, audio) is None
    state.write_text("[]")
    with pytest.raises(sync.ApiError):
        sync.load_state(video)


# --- HTTP ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "header,expected",
    [
        (None, None),
        ("", None),
        ("bytes=0-99", (0, 99)),
        ("bytes=100-", (100, 999)),
        ("bytes=-100", (900, 999)),
        ("bytes=-5000", (0, 999)),
        ("bytes=990-5000", (990, 999)),
        ("bytes=0-1,5-6", None),
        ("items=0-1", None),
        ("bytes=abc", None),
        ("bytes=50-10", None),
    ],
)
def test_parse_range(sync, header, expected):
    assert sync.parse_range(header, 1000) == expected


@pytest.mark.parametrize("header", ["bytes=1000-", "bytes=-0"])
def test_parse_range_unsatisfiable(sync, header):
    with pytest.raises(ValueError):
        sync.parse_range(header, 1000)


@pytest.fixture
def server(sync, tmp_path):
    data = tmp_path / "rec.wav"
    data.write_bytes(bytes(range(256)) * 4)
    app = sync.App(
        [
            media(sync, str(tmp_path / "v.mp4"), True, 10, None),
            sync.Media("m1", data, "rec.wav", False, 10, 8000),
        ]
    )
    handler = type("TestHandler", (sync.Handler,), {"app": app})
    httpd = sync.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def request(port: int, path: str, headers: dict | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port)
    conn.request("GET", path, headers=headers or {})
    response = conn.getresponse()
    return response.status, dict(response.getheaders()), response.read()


def test_serves_media_list(server):
    status, _, body = request(server, "/api/media")
    assert status == 200
    assert [m["kind"] for m in json.loads(body)["media"]] == ["video", "audio"]


def test_a_page_from_an_earlier_run_only_reaches_its_own_files(
    sync, tmp_path, monkeypatch
):
    monkeypatch.setattr(sync, "probe", lambda path: (path.suffix == ".mp4", 10, 8000))
    for day in ("monday", "tuesday"):
        (tmp_path / day).mkdir()
        for name in ("talk.mp4", "talk.wav"):
            (tmp_path / day / name).touch()

    def run(day):
        return sync.App(sync.discover([tmp_path / day]))

    page = list(run("monday").media)
    with pytest.raises(sync.ApiError, match="reload"):
        run("tuesday").pair(*page)
    assert [m.path.parent.name for m in run("monday").pair(*page)] == ["monday"] * 2


def test_serves_the_copy_that_starts_at_zero(sync, server, tmp_path):
    copy = tmp_path / "copy.m4a"
    copy.write_bytes(b"copy")
    app = sync.App(
        [
            dataclasses.replace(
                media(sync, str(tmp_path / "rec.wav"), False, 10, 8000), played=copy
            )
        ]
    )
    handler = type("CopyHandler", (sync.Handler,), {"app": app})
    httpd = sync.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        status, headers, body = request(httpd.server_address[1], "/media/m")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert (status, body) == (200, b"copy")
    assert headers["Content-Type"] == "audio/mp4"


def test_serves_byte_ranges(server):
    status, headers, body = request(server, "/media/m1", {"Range": "bytes=10-19"})
    assert status == 206
    assert headers["Content-Range"] == "bytes 10-19/1024"
    assert body == bytes(range(10, 20))


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://example.com"},
        {"Host": "attacker.example"},
        # What browsers send when another page embeds the video or this page.
        {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "video"},
        {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "iframe"},
        # A page from another port of this computer.
        {"Sec-Fetch-Site": "same-site", "Sec-Fetch-Dest": "video"},
    ],
)
def test_refuses_other_sites(server, headers):
    for path in ("/", "/api/media", "/media/m1"):
        assert request(server, path, headers)[0] == 403


@pytest.mark.parametrize(
    "site,dest",
    [
        ("same-origin", "video"),  # the page's own player
        ("same-origin", "empty"),  # the page's own requests
        ("none", "document"),  # a typed address
        ("cross-site", "document"),  # a link in a note or a chat
    ],
)
def test_serves_its_own_page_and_links_to_it(server, site, dest):
    headers = {"Sec-Fetch-Site": site, "Sec-Fetch-Dest": dest}
    assert request(server, "/", headers)[0] == 200
    assert request(server, "/media/m1", headers)[0] == 200


def test_unknown_media_is_404(server):
    assert request(server, "/media/nope")[0] == 404


def test_bad_content_length_is_400(server):
    conn = http.client.HTTPConnection("127.0.0.1", server)
    conn.putrequest("POST", "/api/autosync")
    conn.putheader("Content-Length", "lots")
    conn.endheaders()
    assert conn.getresponse().status == 400


@pytest.mark.parametrize("alias", ["other name", "other case", "none"])
def test_export_never_replaces_the_sound_source(
    sync, server, tmp_path, monkeypatch, alias
):
    """The export is named v.synced.mp4, and rec.wav is the sound source."""
    out = tmp_path / "v.synced.mp4"
    if alias == "other name":
        out.hardlink_to(tmp_path / "rec.wav")
    elif alias == "other case":
        typed = tmp_path / "V.Synced.mp4"
        (tmp_path / "rec.wav").rename(typed)
        if not out.exists():
            pytest.skip("upper and lower case are different files here")
        monkeypatch.setattr(sync.App, "pair", other_case(sync, typed))
    started = []
    monkeypatch.setattr(sync.ExportJob, "start", lambda *args: started.append(args))
    conn = http.client.HTTPConnection("127.0.0.1", server)
    body = {"video": "m", "audio": "m1", "anchors": [{"video": 0, "audio": 0}]}
    conn.request("POST", "/api/export", json.dumps(body))
    status = conn.getresponse().status
    assert (status, len(started)) == ((200, 1) if alias == "none" else (409, 0))


def other_case(sync, typed):
    pair = sync.App.pair

    def with_typed_name(*args):
        video, audio = pair(*args)
        return video, dataclasses.replace(audio, path=typed)

    return with_typed_name


# --- ExportJob and state-file lifecycle regressions --------------------------


def test_export_job_cancel_before_spawn_never_launches_ffmpeg(
    sync, tmp_path, monkeypatch
):
    """Cancel winning the lock before Popen must prevent spawning ffmpeg."""
    out = tmp_path / "clip.synced.mp4"
    spawned = []
    job = sync.ExportJob()
    job._cancelled = True

    def fake_popen(*args, **kwargs):
        spawned.append((args, kwargs))
        raise AssertionError("Popen must not be called after cancel")

    monkeypatch.setattr(sync.subprocess, "Popen", fake_popen)
    partial = out.with_name(f".{out.stem}.partial{out.suffix}")
    job._partial = partial
    job._status = {"state": "running"}
    job._ffmpeg(["ffmpeg", str(partial)], partial, out, 10.0)
    assert spawned == []
    assert job.status()["state"] == "error"
    assert not partial.exists()
    assert not out.exists()


def test_export_job_rejects_start_after_cancel(sync, tmp_path):
    job = sync.ExportJob()
    job.cancel()
    with pytest.raises(sync.ApiError) as exc_info:
        job.start(["ffmpeg", str(tmp_path / "out.mp4")], tmp_path / "out.mp4", 10.0)
    assert exc_info.value.status == sync.HTTPStatus.SERVICE_UNAVAILABLE


def test_export_job_cancel_after_nonzero_exit_removes_partial(
    sync, tmp_path, monkeypatch
):
    """Cancel arriving after ffmpeg exits non-zero must still remove the partial."""
    out = tmp_path / "clip.synced.mp4"
    entered_wait = threading.Event()
    release_wait = threading.Event()

    monkeypatch.setattr(sync, "stop_group", lambda proc, force: None)

    class FakeProc:
        def __init__(self):
            self.stdout = iter([])
            self.returncode = 1

        def poll(self):
            return self.returncode

        def terminate(self):
            pass

        def wait(self, timeout=None):
            entered_wait.set()
            release_wait.wait(timeout=5)
            return self.returncode

    def fake_popen(argv, **kwargs):
        Path(argv[-1]).write_bytes(b"partial-bytes")
        return FakeProc()

    monkeypatch.setattr(sync.subprocess, "Popen", fake_popen)
    job = sync.ExportJob()
    job.start(["ffmpeg", str(out)], out, 10.0)
    assert entered_wait.wait(timeout=5)
    # Release wait slightly after cancel enters so cancel joins and cleans up.
    timer = threading.Timer(0.05, release_wait.set)
    timer.start()
    try:
        job.cancel()
    finally:
        timer.cancel()
    assert list(tmp_path.iterdir()) == []
    assert job.status()["state"] == "error"


def test_export_job_cancel_blocks_post_cancel_commit(sync, tmp_path, monkeypatch):
    """If cancel wins before the commit lock, existing out must not be replaced."""
    out = tmp_path / "clip.synced.mp4"
    out.write_bytes(b"previous-good-export")
    ready_to_commit = threading.Event()
    release_commit = threading.Event()

    monkeypatch.setattr(sync, "stop_group", lambda proc, force: None)

    class FakeProc:
        def __init__(self):
            self.stdout = iter([])
            self.returncode = 0

        def poll(self):
            return self.returncode

        def terminate(self):
            pass

        def wait(self, timeout=None):
            ready_to_commit.set()
            release_commit.wait(timeout=5)
            return 0

    def fake_popen(argv, **kwargs):
        Path(argv[-1]).write_bytes(b"new-bytes")
        return FakeProc()

    monkeypatch.setattr(sync.subprocess, "Popen", fake_popen)
    job = sync.ExportJob()
    job.start(["ffmpeg", str(out)], out, 10.0)
    assert ready_to_commit.wait(timeout=5)
    timer = threading.Timer(0.05, release_commit.set)
    timer.start()
    try:
        job.cancel()
    finally:
        timer.cancel()
    assert out.read_bytes() == b"previous-good-export"
    assert list(tmp_path.iterdir()) == [out]
    assert job.status()["state"] == "error"


def run_export(sync, tmp_path, script: str) -> tuple[dict, Path]:
    """Run an export job with a shell script as ffmpeg. "$out" is its output file."""
    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\nfor out; do :; done\n" + script)
    fake.chmod(0o755)
    out = tmp_path / "clip.synced.mp4"
    out.write_bytes(b"previous-good-export")
    job = sync.ExportJob()
    job.start([str(fake), str(out)], out, 10.0)
    try:
        deadline = time.monotonic() + 15
        while job.status()["state"] == "running" and time.monotonic() < deadline:
            time.sleep(0.02)
        return job.status(), out
    finally:
        job.cancel()


def test_two_servers_can_export_one_video(sync, tmp_path):
    """Each writes its own file, so neither publishes a mix of both."""
    fake = tmp_path / "ffmpeg"
    fake.write_text(
        "#!/bin/sh\nfor out; do :; done\n"
        'echo "$1" > "$out"\n'
        f'echo "$out" >> "{tmp_path}/started"\n'
        f'while [ "$(wc -l < "{tmp_path}/started")" -lt 2 ]; do sleep 0.02; done\n'
        'echo "$1" >> "$out"\n'
    )
    fake.chmod(0o755)
    out = tmp_path / "clip.synced.mp4"
    jobs = [sync.ExportJob(), sync.ExportJob()]
    for name, job in zip("ab", jobs):
        job.start([str(fake), name, str(out)], out, 10.0)
    for job in jobs:
        job._thread.join(timeout=15)
        assert job.status()["state"] == "done"
    assert out.read_text() in ("a\na\n", "b\nb\n")
    assert list(tmp_path.glob(".clip.synced.partial*")) == []


def test_export_removes_what_a_crash_left(sync, tmp_path):
    """A killed server cannot clean up. The next export of that video does."""
    dead, live, other = (
        tmp_path / f".{name}.mp4"
        for name in (
            "clip.synced.partial-0123dead",
            "clip.synced.partial-0123beef",
            "clip2.synced.partial-0123dead",
        )
    )
    for path in (dead, live, other):
        path.write_bytes(b"left")
    old = time.time() - sync.EXPORT_STALL_SECONDS - 60
    os.utime(dead, (old, old))
    os.utime(other, (old, old))
    status, _ = run_export(sync, tmp_path, 'echo new > "$out"\n')
    assert status["state"] == "done"
    assert not dead.exists() and live.exists() and other.exists()


def test_export_keeps_what_it_did_not_make_and_what_was_selected(sync, tmp_path):
    """Someone may be rescuing the sound of an export that a crash cut short."""
    names = ("0123dead", "4567dead", "89abdead", "saved")
    left, chosen, linked, foreign = files = [
        tmp_path / f".v.synced.partial-{name}.mp4" for name in names
    ]
    for path in files:
        path.write_bytes(b"left")
        os.utime(path, (0, 0))
    link = tmp_path / "rescue.mp4"
    link.symlink_to(linked)
    app = sync.App(
        [
            media(sync, str(tmp_path / "v.mp4"), True, 10, None),
            sync.Media("m1", chosen, chosen.name, True, 10, 48000),
            sync.Media("m2", link, link.name, True, 10, 48000),
        ]
    )
    app.media["m"].path.write_bytes(b"video")
    out = tmp_path / "v.synced.mp4"
    app.export.start(["false", str(out)], out, 10.0)
    app.export._thread.join(timeout=15)
    assert not left.exists()
    assert chosen.exists() and linked.exists() and foreign.exists()


def test_leftovers_are_found_for_a_name_with_brackets(sync, tmp_path):
    left = tmp_path / ".talk [1].synced.partial-0123dead.mp4"
    left.write_bytes(b"left")
    os.utime(left, (0, 0))
    sync.remove_abandoned(tmp_path / "talk [1].synced.mp4", [])
    assert not left.exists()


def test_stuck_export_is_stopped(sync, tmp_path, monkeypatch):
    """ffmpeg keeps reporting the same position when its encoder is stuck."""
    monkeypatch.setattr(sync, "EXPORT_STALL_SECONDS", 0.4)
    status, out = run_export(
        sync,
        tmp_path,
        f'echo $$ > "{tmp_path}/pid"\necho start > "$out"\n'
        "while :; do echo out_time_us=600000; sleep 0.05; done\n",
    )
    assert status["state"] == "error"
    assert "no progress" in status["error"]
    assert out.read_bytes() == b"previous-good-export"
    assert list(tmp_path.glob(".clip.synced.partial*")) == []
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)


def test_stuck_export_is_stopped_when_its_file_cannot_be_read(
    sync, tmp_path, monkeypatch
):
    """A disk that went away gives another error than a missing file."""
    monkeypatch.setattr(sync, "EXPORT_STALL_SECONDS", 0.4)
    (tmp_path / "file").write_text("")
    ended, stuck = threading.Event(), threading.Event()
    with subprocess.Popen(["sleep", "30"], start_new_session=True) as proc:
        try:
            sync.ExportJob()._stop_if_stuck(
                proc, tmp_path / "file" / "partial.mp4", ended, stuck
            )
            assert stuck.is_set()
            assert proc.wait(timeout=5) == -signal.SIGKILL
        finally:
            proc.kill()


@pytest.mark.parametrize(
    "step",
    [
        pytest.param('echo more >> "$out"', id="file-grows"),
        pytest.param("echo out_time_us=${i}00000", id="position-moves"),
    ],
)
def test_slow_export_is_left_alone(sync, tmp_path, monkeypatch, step):
    """Either sign of life is enough, for longer than the limit."""
    monkeypatch.setattr(sync, "EXPORT_STALL_SECONDS", 0.6)
    status, out = run_export(
        sync,
        tmp_path,
        'echo new > "$out"\n'
        f"for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do {step}; sleep 0.1; done\n",
    )
    assert status["state"] == "done"
    assert out.read_bytes().startswith(b"new")


def test_finished_export_reports_what_ffmpeg_complained_about(sync, tmp_path):
    status, out = run_export(
        sync, tmp_path, 'echo new > "$out"\necho "invalid residual" >&2\n'
    )
    assert status["state"] == "done"
    assert status["warning"] == "invalid residual"
    assert out.read_bytes() == b"new\n"


def test_long_ffmpeg_log_is_cut_to_its_end(sync, tmp_path):
    status, _ = run_export(
        sync,
        tmp_path,
        'echo new > "$out"\nseq -f "bad frame %.0f" 1 20000 >&2\n',
    )
    lines = status["warning"].splitlines()
    assert len(lines) == 12 and lines[-1] == "bad frame 20000"


@pytest.mark.parametrize("damaged", [False, True])
def test_damaged_audio_is_not_exported_silently(sync, ffmpeg, tmp_path, damaged):
    """ffmpeg skips what it cannot decode, pads the gap and still exits 0."""
    clip, recording = tmp_path / "clip.mp4", tmp_path / "rec.flac"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x48:r=5:d=20",
         "-c:v", "mpeg4", str(clip)],
        check=True,
    )  # fmt: skip
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=20", str(recording)],
        check=True,
    )
    if damaged:
        # Cut short: every ffmpeg reports this. ffmpeg 6.1 says nothing about
        # damage in the middle of a FLAC file, so that cannot be tested here.
        os.truncate(recording, recording.stat().st_size // 2)
    video = sync.Media("v", clip, clip.name, *sync.probe(clip))
    audio = sync.Media("a", recording, recording.name, *sync.probe(recording))
    out = sync.export_path(video)
    job = sync.ExportJob()
    job.start(
        sync.export_command(video, audio, [{"video": 0, "audio": 0}], out),
        out,
        video.duration,
    )
    job._thread.join(timeout=60)
    assert job.status()["state"] == "done"
    assert bool(job.status().get("warning")) is damaged


def test_write_state_cleans_temp_file_on_replace_error(sync, tmp_path, monkeypatch):
    video = media(sync, str(tmp_path / "talk.mp4"), True, 60, None)
    audio = media(sync, str(tmp_path / "rec.wav"), False, 60, 16_000)
    tmp_file = tmp_path / ".talk.mp4.av-sync.json.tmp"
    orig_replace = Path.replace

    def fail_replace(self, target):
        if self == tmp_file:
            raise OSError("simulated replace failure")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(sync.ApiError):
        sync.save_state(video, audio, [{"video": 1.0, "audio": 2.0}])
    assert not tmp_file.exists()


def test_sync_stop_handler_disarms_every_stop_signal(sync, monkeypatch):
    calls = []
    monkeypatch.setattr(
        sync.signal, "signal", lambda sig, handler: calls.append((sig, handler))
    )
    with pytest.raises(SystemExit) as exc_info:
        sync._handle_stop(sync.signal.SIGTERM, None)
    assert exc_info.value.code == 128 + sync.signal.SIGTERM
    names = ("SIGINT", "SIGTERM", "SIGHUP")
    assert calls == [
        (getattr(sync.signal, name), sync.signal.SIG_IGN) for name in names
    ]
