"""ASR/TTS provider factory. PROVIDER_MODE=mock never calls external APIs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from config.settings import Settings


@dataclass
class TranscriptResult:
    text: str
    language: str = "yue"
    is_final: bool = True


class ASRProvider(ABC):
    name: str

    @abstractmethod
    async def transcribe(self, audio_pcm: bytes, *, language: str = "yue") -> TranscriptResult:
        pass


class TTSProvider(ABC):
    name: str

    @abstractmethod
    async def synthesize(self, text: str, *, language: str = "yue") -> bytes:
        pass


class MockASRProvider(ASRProvider):
    name = "mock"

    async def transcribe(self, audio_pcm: bytes, *, language: str = "yue") -> TranscriptResult:
        return TranscriptResult(
            text="[mock transcript]",
            language=language,
            is_final=True,
        )


class MockTTSProvider(TTSProvider):
    name = "mock"

    async def synthesize(self, text: str, *, language: str = "yue") -> bytes:
        return b""


class AzureASRProvider(ASRProvider):
    """Streaming Azure ASR — full implementation in M10."""

    name = "azure"

    def __init__(self, settings: Settings):
        self._settings = settings

    async def transcribe(self, audio_pcm: bytes, *, language: str = "yue") -> TranscriptResult:
        raise NotImplementedError("Azure ASR is implemented in milestone M10 (voice)")


class AzureTTSProvider(TTSProvider):
    """Streaming Azure TTS — full implementation in M10."""

    name = "azure"

    def __init__(self, settings: Settings):
        self._settings = settings

    async def synthesize(self, text: str, *, language: str = "yue") -> bytes:
        raise NotImplementedError("Azure TTS is implemented in milestone M10 (voice)")


def get_asr_provider(settings: Settings) -> ASRProvider:
    if settings.provider_mode == "mock":
        return MockASRProvider()
    if settings.asr_provider == "azure":
        return AzureASRProvider(settings)
    return MockASRProvider()


def get_tts_provider(settings: Settings) -> TTSProvider:
    if settings.provider_mode == "mock":
        return MockTTSProvider()
    if settings.tts_provider == "azure":
        voice = settings.tts_voice_for_lang("yue")
        _ = voice  # reserved for M10
        return AzureTTSProvider(settings)
    return MockTTSProvider()