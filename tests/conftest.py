import importlib.util
import os
import shutil
import sys
import wave
from pathlib import Path

import hypothesis
import numpy as np
import pytest

hypothesis.settings.register_profile(
    "ci",
    derandomize=True,
    database=None,
    deadline=None,
    print_blob=True,
    max_examples=int(os.environ.get("HYPOTHESIS_MAX_EXAMPLES", "100")),
)
hypothesis.settings.register_profile(
    "explore",
    derandomize=False,
    database=None,
    deadline=None,
    print_blob=True,
    max_examples=int(os.environ.get("HYPOTHESIS_MAX_EXAMPLES", "500")),
)
hypothesis.settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    # dataclasses look their module up in sys.modules while it executes.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def speech_like(seconds: float, rate: int, seed: int) -> np.ndarray:
    """Noise bursts with syllable-like lengths, gaps, and loudness."""
    rng = np.random.default_rng(seed)
    gate = np.zeros(round(seconds * rate))
    t = 0.0
    while t < seconds:
        t += rng.uniform(0.05, 0.6)
        length = rng.uniform(0.08, 0.35)
        gate[round(t * rate) : round(min(seconds, t + length) * rate)] = rng.uniform(
            0.2, 1
        )
        t += length
    return 0.3 * gate * rng.standard_normal(len(gate))


def write_wav(path: Path, samples: np.ndarray, rate: int) -> Path:
    """One row per sample. With several columns, each is a track without a name."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(samples.shape[1] if samples.ndim > 1 else 1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return path


@pytest.fixture(scope="session")
def sync():
    return load("av_sync", "sync/sync.py")


@pytest.fixture(scope="session")
def restore():
    return load("av_restore", "restore/restore.py")


@pytest.fixture
def ffmpeg():
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("needs ffmpeg and ffprobe")
