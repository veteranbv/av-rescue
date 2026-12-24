"""Property-based tests for av-rescue parsers, validators, and plan builders.

All tests run purely in-memory against synthetic inputs. Deterministic `ci`
profile settings are registered and loaded in tests/conftest.py.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import hypothesis
from hypothesis import example, given, strategies as st
import numpy as np
import pytest

assert hypothesis.__version__

SAFE_STEM = st.text(
    alphabet=st.sampled_from("abcdefghijklmnopqrstuvwxyz0123456789_-"),
    min_size=1,
    max_size=24,
)

JSON_PRIMITIVES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10_000, 10_000),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(max_size=20),
)


# --- sync.parse_range --------------------------------------------------------


@given(
    header=st.one_of(
        st.none(),
        st.text(max_size=40),
        st.builds(
            lambda a, b: f"bytes={a}-{b}",
            st.text(max_size=12),
            st.text(max_size=12),
        ),
    ),
    size=st.integers(min_value=0, max_value=10_000_000),
)
@example(header="bytes=abc-10", size=1000)
@example(header="bytes=0-abc", size=1000)
@example(header="bytes=\u00b2-1", size=1000)
@example(header="bytes=0-\u00b2", size=1000)
@example(header="bytes=-\u00b2", size=1000)
@example(header="bytes=5000-10", size=1000)
@example(header="bytes=0-10-20", size=1000)
@example(header="bytes=0-0", size=0)
def test_prop_parse_range_arbitrary_strings_contract(
    sync, header: str | None, size: int
) -> None:
    try:
        result = sync.parse_range(header, size)
    except ValueError:
        # 416 is only valid for syntactically well-formed ASCII byte ranges
        # that cannot be satisfied against `size`.
        assert header is not None and header.startswith("bytes=") and "," not in header
        first, sep, last = header[6:].strip().partition("-")
        assert sep == "-"
        assert first or last
        assert (not first) or (first.isascii() and first.isdigit())
        assert (not last) or (last.isascii() and last.isdigit())
        if first and last:
            assert int(first) <= int(last)
            assert int(first) >= size
        elif first:
            assert int(first) >= size
        else:
            assert int(last) == 0 or size == 0
        return

    if result is not None:
        start, end = result
        assert isinstance(start, int) and isinstance(end, int)
        assert 0 <= start <= end < size


@given(
    size=st.integers(min_value=1, max_value=1_000_000),
    kind=st.sampled_from(["explicit", "open", "suffix"]),
    a=st.integers(min_value=0, max_value=1_500_000),
    b=st.integers(min_value=0, max_value=1_500_000),
)
@example(size=1, kind="explicit", a=0, b=0)
@example(size=1, kind="suffix", a=0, b=1)
@example(size=1000, kind="open", a=1000, b=0)
@example(size=1000, kind="suffix", a=0, b=0)
@example(size=1000, kind="explicit", a=500, b=2000)
@example(size=1000, kind="explicit", a=1500, b=500)
def test_prop_parse_range_valid_specs_exact_bounds(
    sync, size: int, kind: str, a: int, b: int
) -> None:
    if kind == "explicit":
        header = f"bytes={a}-{b}"
        if a > b:
            assert sync.parse_range(header, size) is None
        elif a >= size:
            with pytest.raises(ValueError):
                sync.parse_range(header, size)
        else:
            assert sync.parse_range(header, size) == (a, min(b, size - 1))
    elif kind == "open":
        header = f"bytes={a}-"
        if a >= size:
            with pytest.raises(ValueError):
                sync.parse_range(header, size)
        else:
            assert sync.parse_range(header, size) == (a, size - 1)
    else:
        header = f"bytes=-{b}"
        if b == 0:
            with pytest.raises(ValueError):
                sync.parse_range(header, size)
        else:
            start, end = sync.parse_range(header, size)
            assert end == size - 1
            assert end - start + 1 == min(b, size)


# --- sync.parse_anchors & sync.linear_map ------------------------------------


@given(
    raw=st.one_of(
        JSON_PRIMITIVES,
        st.lists(
            st.one_of(
                JSON_PRIMITIVES,
                st.fixed_dictionaries(
                    {
                        "video": st.one_of(
                            st.floats(allow_nan=True, allow_infinity=True),
                            st.booleans(),
                            st.text(max_size=8),
                        ),
                        "audio": st.one_of(
                            st.floats(allow_nan=True, allow_infinity=True),
                            st.booleans(),
                            st.text(max_size=8),
                        ),
                    }
                ),
            ),
            max_size=4,
        ),
    )
)
@example(raw=[{"video": 1e308, "audio": -1e308}])
@example(
    raw=[
        {"video": 1.7e308, "audio": -1.7e308},
        {"video": 1.75e308, "audio": -1.65e308},
    ]
)
@example(raw=[{"video": True, "audio": False}])
@example(raw=[{"video": 0.0, "audio": 5.0}])
@example(raw=[{"video": -0.001, "audio": 0.0}])
def test_prop_parse_anchors_rejects_invalid_and_stays_finite(sync, raw: object) -> None:
    try:
        anchors = sync.parse_anchors(raw)
    except sync.ApiError as exc:
        assert exc.status == sync.HTTPStatus.BAD_REQUEST
        return

    assert 1 <= len(anchors) <= 2
    for point in anchors:
        assert isinstance(point["video"], float)
        assert isinstance(point["audio"], float)
        assert math.isfinite(point["video"]) and point["video"] >= 0.0
        assert math.isfinite(point["audio"])
    if len(anchors) == 2:
        assert anchors[1]["video"] - anchors[0]["video"] >= sync.MIN_ANCHOR_GAP_S

    rate, offset = sync.linear_map(anchors)
    assert math.isfinite(rate) and math.isfinite(offset)
    assert abs(rate - 1.0) <= sync.MAX_RATE_ERROR
    # Parsing already-parsed anchors is idempotent.
    assert sync.parse_anchors(anchors) == anchors


@given(
    v1=st.floats(min_value=0.0, max_value=43_200.0, allow_nan=False),
    gap=st.floats(min_value=1.01, max_value=43_200.0, allow_nan=False),
    rate=st.floats(min_value=0.905, max_value=1.095, allow_nan=False),
    offset=st.floats(min_value=-10_000.0, max_value=10_000.0, allow_nan=False),
)
@example(v1=0.0, gap=100.0, rate=1.0003, offset=-12.5)
@example(v1=10.0, gap=1.01, rate=0.905, offset=0.0)
def test_prop_linear_map_interpolation_and_order_invariance(
    sync, v1: float, gap: float, rate: float, offset: float
) -> None:
    v2 = v1 + gap
    p1 = {"video": v1, "audio": rate * v1 + offset}
    p2 = {"video": v2, "audio": rate * v2 + offset}

    forward = sync.parse_anchors([p1, p2])
    reversed_order = sync.parse_anchors([p2, p1])
    assert forward == reversed_order

    fit_rate, fit_offset = sync.linear_map(forward)
    assert fit_rate == pytest.approx(rate, abs=1e-7)
    for point in forward:
        assert fit_rate * point["video"] + fit_offset == pytest.approx(
            point["audio"], abs=1e-5
        )


# --- sync.parse_probe --------------------------------------------------------


@given(
    payload=st.one_of(
        st.text(max_size=80),
        st.builds(
            json.dumps,
            st.fixed_dictionaries(
                {
                    "format": st.one_of(
                        st.none(),
                        st.fixed_dictionaries(
                            {
                                "duration": st.one_of(
                                    st.none(),
                                    st.booleans(),
                                    st.sampled_from(["", "N/A", "nan", "inf", "-inf"]),
                                    st.floats(
                                        min_value=-10.0,
                                        max_value=86_400.0,
                                        allow_nan=False,
                                    ).map(str),
                                )
                            }
                        ),
                    ),
                    "streams": st.lists(
                        st.fixed_dictionaries(
                            {
                                "codec_type": st.sampled_from(
                                    ["video", "audio", "subtitle", "data"]
                                ),
                                "sample_rate": st.one_of(
                                    st.none(),
                                    st.booleans(),
                                    st.sampled_from(
                                        [
                                            "N/A",
                                            "0",
                                            "-48000",
                                            "48000.5",
                                            "48000",
                                            "\u00b2",
                                        ]
                                    ),
                                    st.integers(-10, 192_000),
                                ),
                                "disposition": st.one_of(
                                    st.none(),
                                    st.fixed_dictionaries(
                                        {"attached_pic": st.sampled_from([0, 1])}
                                    ),
                                ),
                            }
                        ),
                        max_size=4,
                    ),
                }
            ),
        ),
    )
)
@example(
    payload='{"format": {"duration": "nan"}, "streams": [{"codec_type": "audio", "sample_rate": "48000"}]}'
)
@example(
    payload='{"format": {"duration": "inf"}, "streams": [{"codec_type": "video"}]}'
)
@example(payload='{"format": {}, "streams": [{"codec_type": "video"}]}')
@example(
    payload='{"format": {"duration": "0.5"}, "streams": [{"codec_type": "video"}]}'
)
@example(
    payload='{"format": {"duration": "12.0"}, "streams": [{"codec_type": "audio", "sample_rate": "N/A"}]}'
)
@example(
    payload='{"format": {"duration": "12.0"}, "streams": [{"codec_type": "audio"}]}'
)
@example(
    payload='{"format": {"duration": "12.0"}, "streams": [{"codec_type": "audio", "sample_rate": "0"}]}'
)
@example(
    payload='{"format": null, "streams": [{"codec_type": "video", "disposition": null}]}'
)
@example(
    payload='{"format": {"duration": "12.0"}, "streams": [{"codec_type": "video", "disposition": {"attached_pic": 1}}]}'
)
@example(
    payload='{"format": {"duration": "12.0"}, "streams": [{"codec_type": "audio", "sample_rate": "8000", "channels": "N/A"}]}'
)
def test_prop_parse_probe_contract(sync, payload: str) -> None:
    result = sync.parse_probe(payload)
    if result is None:
        return
    is_video, duration, sample_rate, start, kind, tracks = result
    assert isinstance(is_video, bool)
    assert isinstance(duration, float) and duration >= 1.0
    # Only a file that stores no length has none.
    stored = json.loads(payload)["format"].get("duration")
    assert math.isinf(duration) == (stored is None)
    assert isinstance(start, float) and math.isfinite(start)
    assert [type(part) for part in kind] == [str, str]
    assert sample_rate is None or (
        isinstance(sample_rate, int)
        and not isinstance(sample_rate, bool)
        and sample_rate > 0
    )
    assert is_video or sample_rate is not None
    assert tracks == 0 or tracks > 2


# --- sync.export_path & sync.export_command ----------------------------------


@given(
    stem=SAFE_STEM,
    ext=st.sampled_from(
        [".mp4", ".MP4", ".m4v", ".MOV", ".mkv", ".webm", ".WEBM", ".avi"]
    ),
    duration=st.floats(min_value=1.0, max_value=36_000.0, allow_nan=False),
    audio_rate=st.sampled_from([8_000, 16_000, 44_100, 48_000, 96_000]),
    offset=st.floats(min_value=-3600.0, max_value=3600.0, allow_nan=False),
    use_drift=st.booleans(),
    drift_ppm=st.integers(min_value=-5000, max_value=5000).filter(lambda x: x != 0),
)
@example(
    stem="clip",
    ext=".WEBM",
    duration=60.0,
    audio_rate=48_000,
    offset=2.5,
    use_drift=False,
    drift_ppm=100,
)
@example(
    stem="clip",
    ext=".MP4",
    duration=60.0,
    audio_rate=16_000,
    offset=-1.5,
    use_drift=True,
    drift_ppm=300,
)
@example(
    stem="clip",
    ext=".avi",
    duration=30.0,
    audio_rate=44_100,
    offset=0.0,
    use_drift=False,
    drift_ppm=50,
)
def test_prop_export_command_and_path_invariants(
    sync,
    stem: str,
    ext: str,
    duration: float,
    audio_rate: int,
    offset: float,
    use_drift: bool,
    drift_ppm: int,
) -> None:
    video_path = Path("/media") / f"{stem}{ext}"
    audio_path = Path("/media") / f"{stem}_rec.wav"
    video = sync.Media("v0", video_path, video_path.name, True, duration, 48_000)
    audio = sync.Media("a0", audio_path, audio_path.name, False, duration, audio_rate)

    out = sync.export_path(video)
    assert out != video.path
    assert out.parent == video.path.parent
    assert out.suffix in sync.EXPORT_CONTAINERS

    if use_drift:
        rate = 1.0 + drift_ppm / 1e6
        anchors = [
            {"video": 0.0, "audio": offset},
            {"video": 100.0, "audio": 100.0 * rate + offset},
        ]
    else:
        anchors = [{"video": 0.0, "audio": offset}]

    # Also pass uppercase variant of out to test case-insensitive container choice.
    target = out.with_suffix(out.suffix.upper()) if ext.isupper() else out
    cmd = sync.export_command(video, audio, anchors, target)

    assert cmd[0] == "ffmpeg"
    assert "-nostdin" in cmd
    assert cmd[cmd.index("-c:v") + 1] == "copy"
    assert cmd[-1] == str(target)

    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.startswith(f"[1:a:0]{sync.FROM_ZERO},")
    assert graph.endswith(",apad[a]")
    assert not ("atrim=" in graph and "adelay=" in graph)
    if use_drift:
        assert "asetrate=" in graph
    else:
        assert "asetrate=" not in graph

    if target.suffix.lower() == ".webm":
        assert "libopus" in cmd
        assert "+faststart" not in cmd
    else:
        assert "aac" in cmd
        if target.suffix.lower() in {".mp4", ".m4v", ".mov"}:
            assert "+faststart" in cmd
        else:
            assert "+faststart" not in cmd


# --- sync.is_allowed_origin --------------------------------------------------


@given(
    port=st.integers(min_value=1, max_value=65_535),
    host=st.one_of(
        st.none(),
        st.text(max_size=30),
        st.sampled_from(["127.0.0.1", "localhost", "evil.example", "127.0.0.1:8765"]),
    ),
    origin=st.one_of(
        st.none(),
        st.text(max_size=40),
        st.sampled_from(
            [
                "http://127.0.0.1:8765",
                "http://localhost:8765",
                "https://127.0.0.1:8765",
                "http://127.0.0.1:8765/evil",
                "javascript://127.0.0.1:8765",
                "http://evil.example:8765",
                "null",
            ]
        ),
    ),
)
@example(port=8765, host="127.0.0.1:8765", origin="https://127.0.0.1:8765")
@example(port=8765, host="127.0.0.1:8765", origin="http://127.0.0.1:8765/evil")
@example(port=8765, host="localhost:8765", origin="http://localhost:8765")
@example(port=8765, host="127.0.0.1:8765", origin=None)
@example(port=8765, host="127.0.0.1:9999", origin="http://127.0.0.1:8765")
def test_prop_is_allowed_origin_loopback_boundary(
    sync, port: int, host: str | None, origin: str | None
) -> None:
    allowed = sync.is_allowed_origin(host, origin, port)
    expected_host = host in {f"127.0.0.1:{port}", f"localhost:{port}"}
    expected_origin = origin is None or origin in {
        f"http://127.0.0.1:{port}",
        f"http://localhost:{port}",
    }
    assert allowed is (expected_host and expected_origin)


# --- sync.display_envelope & sync.peak_offset --------------------------------


@given(
    values=st.lists(
        st.floats(min_value=-120.0, max_value=20.0, allow_nan=False, width=32),
        min_size=1,
        max_size=256,
    ),
    shift=st.floats(min_value=-30.0, max_value=30.0, allow_nan=False, width=32),
)
@example(values=[-60.0] * 10, shift=12.0)
@example(values=[-120.0, -30.0, 0.0], shift=-10.0)
def test_prop_display_envelope_bounds_and_shift_invariance(
    sync, values: list[float], shift: float
) -> None:
    db = np.asarray(values, dtype=np.float32)
    encoded = sync.display_envelope(db)
    assert isinstance(encoded, bytes)
    assert len(encoded) == len(db)
    shifted = sync.display_envelope((db + np.float32(shift)).astype(np.float32))
    # Shifting every frame by a constant dB gain leaves quantized envelope
    # identical up to at most 1 LSB from float32 rounding.
    diff = np.abs(
        np.frombuffer(encoded, dtype=np.uint8).astype(np.int16)
        - np.frombuffer(shifted, dtype=np.uint8).astype(np.int16)
    )
    assert int(diff.max()) <= 1


@given(
    mid=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
    drop_left=st.floats(min_value=0.0, max_value=1e6, allow_nan=False),
    drop_right=st.floats(min_value=0.0, max_value=1e6, allow_nan=False),
)
@example(mid=1.0, drop_left=1.0, drop_right=1.0)
@example(mid=1.0, drop_left=0.8, drop_right=0.1)
@example(mid=0.0, drop_left=0.0, drop_right=0.0)
def test_prop_peak_offset_local_max_bounds_and_symmetry(
    sync, mid: float, drop_left: float, drop_right: float
) -> None:
    y = np.array([mid - drop_left, mid, mid - drop_right], dtype=np.float64)
    offset = sync.peak_offset(y, 1)
    assert math.isfinite(offset)
    assert -0.5 - 1e-12 <= offset <= 0.5 + 1e-12
    # Parabolic interpolation must lean toward the higher neighbor.
    if y[2] > y[0] and (y[0] - 2 * y[1] + y[2]) < 0:
        assert offset >= 0.0
    elif y[0] > y[2] and (y[0] - 2 * y[1] + y[2]) < 0:
        assert offset <= 0.0
    mirrored = sync.peak_offset(y[::-1], 1)
    assert mirrored == pytest.approx(-offset, abs=1e-12)


# --- restore.parse_loudnorm --------------------------------------------------


@given(
    prefix=st.text(max_size=60),
    lufs=st.one_of(
        st.just("-inf"),
        st.floats(min_value=-70.0, max_value=0.0, allow_nan=False).map(
            lambda x: f"{x:.2f}"
        ),
    ),
    tp=st.one_of(
        st.just("-inf"),
        st.floats(min_value=-80.0, max_value=12.0, allow_nan=False).map(
            lambda x: f"{x:.2f}"
        ),
    ),
    suffix=st.text(
        alphabet=st.characters(blacklist_categories=("Cs",)),
        max_size=60,
    ).filter(lambda s: '"input_i"' not in s),
)
@example(
    prefix="Input #0: take_{0}.wav\n",
    lufs="-25.31",
    tp="-3.02",
    suffix="\nclosing {stream} }\n",
)
@example(prefix="", lufs="-inf", tp="-inf", suffix="trailing {1}\n")
@example(
    prefix='{"input_i": "-10.0", "input_tp": "-1.0"}\n',
    lufs="-18.50",
    tp="-1.20",
    suffix='{"other": 42}\n',
)
def test_prop_parse_loudnorm_roundtrip_with_noisy_stderr(
    restore, prefix: str, lufs: str, tp: str, suffix: str
) -> None:
    report = json.dumps({"input_i": lufs, "input_tp": tp, "input_lra": "7.50"})
    stderr = f"{prefix}\n[Parsed_loudnorm_0 @ 0x600]\n{report}\n{suffix}"
    parsed_i, parsed_tp = restore.parse_loudnorm(stderr)
    assert parsed_i == float(lufs)
    assert parsed_tp == float(tp)


@given(
    garbage=st.text(max_size=80).filter(lambda s: '"input_i"' not in s),
)
@example(garbage="")
@example(garbage="{not json}")
@example(garbage='{"input_i": true, "input_tp": -1.0}')
@example(garbage='{"input_i": "bad", "input_tp": "-1.0"}')
def test_prop_parse_loudnorm_rejects_missing_or_invalid_report(
    restore, garbage: str
) -> None:
    with pytest.raises(ValueError):
        restore.parse_loudnorm(garbage)


# --- restore.master_filter ---------------------------------------------------


@given(
    gain_db=st.floats(min_value=-60.0, max_value=60.0, allow_nan=False),
    rate=st.integers(min_value=8_000, max_value=192_000),
    samples=st.integers(min_value=1, max_value=10**9),
)
@example(gain_db=0.0, rate=48_000, samples=48_000)
@example(gain_db=-12.5, rate=16_000, samples=320_000)
def test_prop_master_filter_preserves_timing_and_length(
    restore, gain_db: float, rate: int, samples: int
) -> None:
    chain = restore.master_filter(gain_db, rate, samples)
    stages = chain.split(",")
    assert stages[0] == f"volume={gain_db:.2f}dB"
    assert stages[1] == f"aresample={rate * restore.OVERSAMPLE}"
    assert stages[2].startswith("alimiter=")
    assert "latency=1" in stages[2]
    assert "level=false" in stages[2]
    assert stages[3] == f"aresample={rate}"
    assert stages[4] == f"apad=whole_len={samples}"
    assert stages[5] == f"atrim=end_sample={samples}"


@given(
    bad_case=st.sampled_from(
        ["nan_gain", "inf_gain", "bool_gain", "bad_rate", "bad_samples"]
    ),
    non_pos=st.integers(min_value=-10_000, max_value=0),
)
@example(bad_case="nan_gain", non_pos=0)
@example(bad_case="inf_gain", non_pos=0)
@example(bad_case="bool_gain", non_pos=0)
@example(bad_case="bad_rate", non_pos=0)
@example(bad_case="bad_samples", non_pos=-1)
def test_prop_master_filter_rejects_invalid_params(
    restore, bad_case: str, non_pos: int
) -> None:
    if bad_case == "nan_gain":
        args = (float("nan"), 48_000, 48_000)
    elif bad_case == "inf_gain":
        args = (float("inf"), 48_000, 48_000)
    elif bad_case == "bool_gain":
        args = (True, 48_000, 48_000)
    elif bad_case == "bad_rate":
        args = (0.0, non_pos, 48_000)
    else:
        args = (0.0, 48_000, non_pos)
    with pytest.raises(ValueError):
        restore.master_filter(*args)
