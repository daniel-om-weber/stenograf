"""Shared test doubles and helpers.

Import them explicitly — ``from conftest import FakeASR`` — pytest loads this
file once as the ``conftest`` module, so these are ordinary importable names.
Specialized doubles (``WordlessASR``, ``TwoSpeakerASR``, …) live in the test
files that need them, as thin subclasses of these; a double lives here once a
second file needs it.
"""

import os
import wave
from pathlib import Path

import numpy as np
import pytest

from stenograf.asr.base import ASRBackend, Segment, Word
from stenograf.capture.base import SAMPLE_RATE, AudioFrame, CaptureProvider, Channel
from stenograf.diarization.base import DiarizationResult, Diarizer, SpeakerTurn
from stenograf.vad import SpeechSegment

# Re-exported: the library's callable-backed view is exactly the test double
# the session tests need (update/status forward; language/error fold onto
# on_status).
from stenograf.view import CallbackView  # noqa: F401

# Every test that starts a real program passes this as its own subprocess
# timeout, so a stuck tool fails that one test and names itself. Without it the
# per-test cap fires instead, and pytest-timeout's thread method ends the whole
# session with os._exit(1) — one slow spawn then discards every other test's
# result. Hence a value under that cap (30 s, pyproject.toml) and ~20x the
# slowest such spawn measured here (1.1 s, 2026-08-12).
TOOL_TIMEOUT_S = 20

# Shell-level overrides a developer's environment may carry; any one of them
# would give that machine a different run than CI, so isolation clears them.
# STENOGRAF_CACHE deliberately survives: the live byte-parity tests skip
# without a cached model, and redirecting the cache would skip them on the
# one machine that has it.
_ENV_OVERRIDES = (
    "STENOGRAF_ASR_BACKEND",
    "STENOGRAF_ASR_PROVIDER",
    "STENOGRAF_NOTES_BACKEND",
    "STENOGRAF_NOTES_MODEL",
    "STENOGRAF_OUTPUT_HOME",
    "STENOGRAF_MEETING_DIR",
    "STENOGRAF_CAPTURE_HELPER",
    "STENOGRAF_DIAR_HELPER",
    "STENOGRAF_APP_BUNDLE",
    "STENOGRAF_UPDATE_URL",
    "STENOGRAF_UPDATE_UNMEASURED",
)


@pytest.fixture(autouse=True)
def _isolated_machine(tmp_path, monkeypatch):
    """No test reads or writes the real machine.

    Settings and voiceprints land in a per-test ``$STENOGRAF_DATA``; a run
    without ``--out`` creates its meeting folder in a per-test output home
    instead of the real ~/Documents/Meetings; and the developer's own
    STENOGRAF_* overrides are cleared. Autouse and function-scoped, so it runs
    before every other function-scope fixture — fixture-time code (the GUI
    shell build) sees only the isolated paths too.
    """
    from stenograf import output, update

    monkeypatch.setenv("STENOGRAF_DATA", str(tmp_path / "steno-data"))
    # The Windows Installed apps entry would land in the real HKEY_CURRENT_USER.
    monkeypatch.setenv("STENOGRAF_NO_REGISTRY", "1")
    monkeypatch.setattr(output, "default_output_home", lambda: tmp_path / "meetings-home")
    for name in _ENV_OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    # Update state has a fixed home that no variable moves (the lock every
    # command takes is in it), so it is the function that is redirected. The
    # lock is per process and would otherwise outlive the test that took it;
    # and no test asks PyPI anything.
    monkeypatch.setattr(update, "root", lambda: tmp_path / "steno-update")
    monkeypatch.setattr(update, "_held", None)
    monkeypatch.setattr(update, "_lock_state", "")
    monkeypatch.setattr(update, "_uv", None)
    monkeypatch.setattr(update, "fetch", _no_network)


def _no_network():
    raise OSError("tests do not reach the network")


def write_settings(body: str) -> Path:
    """Drop a settings.toml into the test's isolated ``$STENOGRAF_DATA`` dir."""
    data = Path(os.environ["STENOGRAF_DATA"])
    data.mkdir(parents=True, exist_ok=True)
    path = data / "settings.toml"
    path.write_text(body, encoding="utf-8")
    return path




class FakeASR(ASRBackend):
    """One "wort" per transcribed window; records each call's sample count."""

    name = "fake"

    def __init__(self) -> None:
        self.calls: list[int] = []

    def load(self) -> None:
        pass

    def transcribe(self, samples: np.ndarray, language) -> list[Segment]:
        self.calls.append(len(samples))
        return [Segment(text="wort", start=0.1, end=0.5, words=(Word("wort", 0.1, 0.5),))]

    def unload(self) -> None:
        pass


class GermanASR(FakeASR):
    """Transcribes to fixed German text, for language-detection paths."""

    name = "german"

    def transcribe(self, samples: np.ndarray, language) -> list[Segment]:
        self.calls.append(len(samples))
        text = "und das ist wirklich eine gute idee für uns"
        return [Segment(text=text, start=0.1, end=1.0, words=(Word(text, 0.1, 1.0),))]


class CliASR(FakeASR):
    """Fixed German text *with word timestamps* — the whole CLI path (LID
    included) runs offline, and word-level output (subtitles, captions)
    has something to show."""

    model_id = "fake/model"

    def transcribe(self, samples: np.ndarray, language) -> list[Segment]:
        self.calls.append(len(samples))
        text = "und das ist wirklich eine gute idee für uns alle"
        tokens = text.split()
        step = 0.9 / len(tokens)
        words = tuple(
            Word(tok, round(0.1 + i * step, 3), round(0.1 + (i + 1) * step, 3))
            for i, tok in enumerate(tokens)
        )
        return [Segment(text=text, start=0.1, end=1.0, words=words)]


class _WholeBufferStream:
    """Streaming half of :class:`WholeBufferVAD`: one run, open until finish."""

    def __init__(self, origin: float) -> None:
        self._origin = origin
        self._pushed = 0
        self._finished = False
        self._emitted = False

    def push(self, samples) -> None:
        self._pushed += len(samples)

    def _edge(self) -> float:
        return self._origin + self._pushed / SAMPLE_RATE

    def take_completed(self) -> list[SpeechSegment]:
        if self._finished and not self._emitted and self._pushed:
            self._emitted = True
            return [SpeechSegment(self._origin, self._edge())]
        return []

    def open_segment(self) -> SpeechSegment | None:
        if self._finished or not self._pushed:
            return None
        return SpeechSegment(self._origin, self._edge())

    def finish(self) -> None:
        self._finished = True


class WholeBufferVAD:
    """Everything is speech: the whole buffer packs into one window.

    The live pass (which requires a streaming VAD) keeps one run open until
    ``finish()`` and so decodes once at flush; the batch scan reports the
    entire buffer as a single speech run — the same single window either way.
    """

    def speech_segments(self, samples) -> list[SpeechSegment]:
        if len(samples) == 0:
            return []
        return [SpeechSegment(0.0, len(samples) / SAMPLE_RATE)]

    def stream(self, origin: float) -> _WholeBufferStream:
        return _WholeBufferStream(origin)


class FakeDiarizer(Diarizer):
    """Preset turns; records the speaker count of the last ``diarize`` call.

    ``seen_num_speakers`` starts as ``"unset"`` so a never-called diarizer is
    distinguishable from one called with ``num_speakers=None``."""

    def __init__(self, turns: list[SpeakerTurn]) -> None:
        self.turns = turns
        self.seen_num_speakers: object = "unset"

    def diarize(self, samples, num_speakers=None):
        self.seen_num_speakers = num_speakers
        return self.turns


class EmbeddingDiarizer(Diarizer):
    """A diarizer that also carries per-cluster embeddings (the re-ID surface)."""

    def __init__(self, turns: list[SpeakerTurn], embeddings: dict[str, np.ndarray]):
        self.turns = turns
        self.embeddings = embeddings
        self.diarize_calls = 0
        self.embed_calls = 0
        self.channel_embed_calls = 0

    def diarize(self, samples, num_speakers=None):
        self.diarize_calls += 1
        return self.turns

    def diarize_with_embeddings(self, samples, num_speakers=None):
        self.embed_calls += 1
        return DiarizationResult(turns=self.turns, embeddings=self.embeddings)

    def channel_embedding(self, samples, turns):
        self.channel_embed_calls += 1
        if not turns:
            return None
        return self.embeddings.get(turns[0].speaker)


class EnrollmentDiarizer(Diarizer):
    """Fixed clusters with fixed unit embeddings — no ONNX model, no real audio.

    Lets the re-ID/enrollment paths run offline: enrollment reads
    ``diarize_with_embeddings`` and the finalize pass matches against the same
    vectors, so a profile enrolled from this diarizer self-matches (cosine 1.0).
    """

    def __init__(self, embeddings, turns=None):
        self._embeddings = {k: np.asarray(v, dtype=np.float32) for k, v in embeddings.items()}
        # One long turn per cluster by default (covers every word's midpoint).
        self._turns = turns or [SpeakerTurn(s, 0.0, 1e9) for s in embeddings]

    def diarize(self, samples, num_speakers=None):
        return list(self._turns)

    def diarize_with_embeddings(self, samples, num_speakers=None):
        return DiarizationResult(turns=list(self._turns), embeddings=dict(self._embeddings))


class RaisingDiarizer(Diarizer):
    """Fails on every call — stands in for a backend that throws on odd input."""

    def __init__(self) -> None:
        self.calls = 0

    def diarize(self, samples, num_speakers=None):
        self.calls += 1
        raise RuntimeError("diarizer exploded")


class ListProvider(CaptureProvider):
    """Yields a preset list of frames — an in-process stand-in for a device.

    Stops yielding once ``stop()`` lands; ``yielded`` counts the frames
    actually consumed, so a test can see an early stop (``max_seconds``)."""

    def __init__(self, frames: list[AudioFrame]):
        self._frames = frames
        self.started_channels: set[Channel] | None = None
        self.stopped = False
        self.yielded = 0

    def start(self, channels: set[Channel]) -> None:
        self.started_channels = channels

    def frames(self):
        for f in self._frames:
            if self.stopped:
                return
            self.yielded += 1
            yield f

    def stop(self) -> None:
        self.stopped = True


class ChannelASR(FakeASR):
    """Decodes each buffer's peak amplitude into a channel-specific word stem.

    A split run's mic (amplitude 1000) decodes to ``foxtrot…`` and its system
    channel (amplitude 3000) to ``quebec…`` — letter-disjoint stems, so the
    tests can see exactly which channel every transcript line came from (and
    the echo backstop can never mistake one channel's text for the other's).
    """

    name = "channel"
    model_id = "fake/channel"

    def transcribe(self, samples, language) -> list[Segment]:
        pcm = np.asarray(samples)
        if pcm.dtype == np.int16:
            pcm = pcm.astype(np.float32) / 32768.0
        peak = float(np.abs(pcm).max()) * 32768
        if peak == 0:
            return []
        stem = "foxtrot" if peak < 2000 else "quebec"
        words = tuple(Word(f"{stem}{i}", 0.4 * i + 0.1, 0.4 * i + 0.4) for i in range(4))
        return [Segment(" ".join(w.text for w in words), words[0].start, words[-1].end, words)]


def write_stereo_wav(path, left: np.ndarray, right: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.column_stack([left, right]).ravel().astype(np.int16).tobytes())


def voice_channel_pcms(seconds: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Turn-taking voice channels: local speaks the first half, remote the second."""
    left = np.zeros(seconds * SAMPLE_RATE, dtype=np.int16)
    right = np.zeros(seconds * SAMPLE_RATE, dtype=np.int16)
    left[: seconds * (SAMPLE_RATE // 2)] = 1000
    right[seconds * (SAMPLE_RATE // 2) :] = 3000
    return left, right


def fake_load_backends(*, need_diarizer, asr_backend=None, asr_ep=None, announce=None, **_):
    """The loaders seam, offline: whole-buffer VAD (one window), no diarizer."""
    return CliASR(), WholeBufferVAD(), None


def fake_channel_backends(
    *, need_diarizer, asr_backend=None, asr_ep=None, announce=None, **_
):
    return ChannelASR(), WholeBufferVAD(), None


@pytest.fixture
def stub_backends(monkeypatch):
    """Route the loaders seam to the offline fakes — no weights, no downloads.

    Tests that need a *custom* fake (a recording wrapper, a specific diarizer)
    still patch ``loaders.load_backends`` themselves."""
    from stenograf import loaders

    monkeypatch.setattr(loaders, "load_backends", fake_load_backends)


@pytest.fixture
def backend_calls(monkeypatch):
    """``stub_backends`` plus a record of the call's keyword arguments.

    Assert on ``backend_calls["need_diarizer"]`` (or any other kwarg the
    caller passed) after the run."""
    from stenograf import loaders

    calls: dict[str, object] = {}

    def recording(*, need_diarizer, **kwargs):
        calls["need_diarizer"] = need_diarizer
        calls.update(kwargs)
        return fake_load_backends(need_diarizer=need_diarizer)

    monkeypatch.setattr(loaders, "load_backends", recording)
    return calls


def write_wav(
    path,
    samples: np.ndarray | None = None,
    *,
    seconds: float = 1.0,
    rate: int = SAMPLE_RATE,
    channels: int = 1,
) -> None:
    """Write an int16 WAV; ``samples=None`` writes ``seconds`` of silence."""
    if samples is None:
        samples = np.zeros(int(rate * seconds), dtype=np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
