"""Lightweight tests for shadow profile lifecycle behavior."""

from __future__ import annotations

from pathlib import Path


def test_shadow_profiles_are_isolated_from_authoritative_profiles(tmp_path) -> None:
    from speaker_recognition.models import Config
    from speaker_recognition.shadow import ShadowRecognitionService

    for engine in ("ecapa_tdnn", "campplus"):
        service = ShadowRecognitionService()
        config = Config(embeddings_directory=str(tmp_path), shadow_engine=engine)
        service.configure(config)
        assert service.engine_id == engine
        assert service.recognizer.embeddings_directory == tmp_path / "shadow" / engine
        assert config.profile_directory == tmp_path


def test_health_does_not_take_shadow_lock() -> None:
    api = Path("speaker_recognition/api.py").read_text(encoding="utf-8")
    health_start = api.index("def health_check")
    next_endpoint = api.index("@app.post", health_start)
    health_source = api[health_start:next_endpoint]
    assert "_RECOGNIZER_LOCK" in health_source
    assert "_SHADOW_LOCK" not in health_source
