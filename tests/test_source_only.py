"""Hermetic smoke tests that do not require the separately licensed TTS weights."""

import numpy as np

from voice_io import SpeechToText, SttBackend, TextToSpeech, TtsBackend


class _TtsBackend:
    @property
    def sample_rate(self) -> int:
        return 16000

    @property
    def voices(self) -> tuple[str, ...]:
        return ("test",)

    @property
    def max_frames(self) -> int:
        return 100

    def seed(self, seed_value: int) -> None:
        del seed_value

    def synthesize_raw(
        self,
        text: str,
        *,
        temp: float = 0.5,
        eos: float = 0.9,
    ) -> tuple[np.ndarray, int]:
        del text, temp, eos
        return np.full(4000, 0.1, dtype=np.float32), 4


class _SttBackend:
    @property
    def sample_rate(self) -> int:
        return 16000

    @property
    def model_name(self) -> str:
        return "test"

    def transcribe_pcm(self, audio: np.ndarray) -> tuple[str, int]:
        return f"samples={len(audio)}", 1


def test_custom_speech_backends_work_without_default_model_weights() -> None:
    """Exercises SDK synthesis, WAV serialization, and transcription via plugins."""
    tts = TextToSpeech(backend=_TtsBackend(), normalize=False, retries=0)
    audio = tts("Hello.")

    assert audio.dtype == np.float32
    assert audio.size == 4000
    assert tts.synthesize_wav_bytes("Hello.")[:4] == b"RIFF"

    stt = SpeechToText(backend=_SttBackend())
    result = stt.transcribe_array(audio, sample_rate=16000)

    assert result.text == "samples=4000"
    assert result.num_tokens == 1


class _RecordingTtsBackend(_TtsBackend):
    """Stub that records ``synthesize_raw`` calls so tests can assert on them."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize_raw(
        self,
        text: str,
        *,
        temp: float = 0.5,
        eos: float = 0.9,
    ) -> tuple[np.ndarray, int]:
        self.calls.append(text)
        return super().synthesize_raw(text, temp=temp, eos=eos)


class _Inert:
    """Carries none of the backend protocol members."""


def test_backend_instances_conform_to_protocols() -> None:
    """Custom backends satisfy the runtime-checkable protocol interfaces.

    These ``isinstance`` checks require ``@runtime_checkable`` on the
    ``TtsBackend``/``SttBackend`` protocols and fail loudly with
    ``TypeError`` if the decorator is ever dropped.
    """
    assert isinstance(_TtsBackend(), TtsBackend)
    assert isinstance(_SttBackend(), SttBackend)


def test_protocol_isinstance_rejects_objects_missing_backend_members() -> None:
    """Protocol checks have teeth: objects lacking the members do not conform."""
    assert not isinstance(_Inert(), TtsBackend)
    assert not isinstance(_Inert(), SttBackend)


def test_voices_forwarding_and_empty_input_short_circuit() -> None:
    """``voices`` forwards from the backend; empty input never reaches it."""
    backend = _RecordingTtsBackend()
    tts = TextToSpeech(backend=backend, normalize=False, retries=0)

    # 1. TTS backend voices configuration forwards from the backend.
    assert tts.backend.voices == ("test",)

    # 2. Empty and whitespace-only input return empty float32 waveforms and
    #    short-circuit before the backend is invoked, independent of how the
    #    stub responds to text.
    for text in ("", "   "):
        audio = tts(text)
        assert isinstance(audio, np.ndarray)
        assert audio.dtype == np.float32
        assert audio.size == 0
    assert backend.calls == []
