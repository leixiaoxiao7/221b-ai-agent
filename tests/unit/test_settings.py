from config.settings import Settings


def test_settings_from_explicit_values():
    settings = Settings(
        _env_file=None,
        provider_mode="mock",
        llm_provider="deepseek",
        deepseek_api_key="x",
        asr_provider="azure",
        tts_provider="azure",
        azure_speech_region="eastasia",
    )
    assert settings.provider_mode == "mock"
    assert settings.llm_provider == "deepseek"
    assert settings.tts_voice_for_lang("yue") == settings.tts_voice_yue
    assert settings.tts_voice_for_lang("en") == settings.tts_voice_en
    assert settings.tts_voice_for_lang("zh") == settings.tts_voice_zh


def test_mock_settings_fixture(mock_settings):
    assert mock_settings.provider_mode == "mock"
    assert mock_settings.deepseek_api_key == "test-deepseek-key"