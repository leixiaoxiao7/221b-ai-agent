import pytest

from services.voice.providers import get_asr_provider, get_tts_provider


@pytest.mark.asyncio
async def test_mock_mode_never_uses_azure(mock_settings):
    mock_settings.provider_mode = "mock"
    mock_settings.asr_provider = "azure"
    mock_settings.tts_provider = "azure"
    mock_settings.azure_speech_key = "should-not-be-used"

    asr = get_asr_provider(mock_settings)
    tts = get_tts_provider(mock_settings)
    assert asr.name == "mock"
    assert tts.name == "mock"

    transcript = await asr.transcribe(b"\x00\x01", language="yue")
    assert transcript.text == "[mock transcript]"
    assert transcript.language == "yue"

    audio = await tts.synthesize("你好", language="yue")
    assert audio == b""


@pytest.mark.asyncio
async def test_real_mode_returns_azure_stubs(mock_settings):
    mock_settings.provider_mode = "real"
    mock_settings.asr_provider = "azure"
    mock_settings.tts_provider = "azure"
    mock_settings.azure_speech_key = "key"

    asr = get_asr_provider(mock_settings)
    tts = get_tts_provider(mock_settings)
    assert asr.name == "azure"
    assert tts.name == "azure"

    with pytest.raises(NotImplementedError):
        await asr.transcribe(b"\x00", language="yue")