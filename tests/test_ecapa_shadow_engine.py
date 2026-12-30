"""Regression coverage for the opt-in ECAPA shadow engine."""

from __future__ import annotations

import base64
from pathlib import Path
import sys

from fastapi import HTTPException
import numpy as np
import pytest

from speaker_recognition.const import DEFAULT_SHADOW_ENGINE, ECAPA_ENGINE_ID
from speaker_recognition.engines import EcapaTdnnEngine, available_engines
from speaker_recognition.models import (
    AudioInput, Config, ProfileSyncRequest, RecognitionRequest, ShadowTrainingRequest,
)


def _pcm_sine(sample_rate: int, seconds: float = 0.2) -> bytes:
    samples = np.arange(int(sample_rate * seconds), dtype=np.float32)
    waveform = 0.1 * np.sin(2 * np.pi * 220.0 * samples / sample_rate)
    return (waveform * 32767.0).astype(np.int16).tobytes()


def test_ecapa_engine_is_known_but_not_default() -> None:
    """ECAPA is discoverable while normal installations remain lightweight."""
    config = Config()
    assert config.shadow_engine == DEFAULT_SHADOW_ENGINE == "none"
    engines = {item.engine_id: item for item in available_engines()}
    assert ECAPA_ENGINE_ID in engines
    assert engines[ECAPA_ENGINE_ID].experimental is True


def test_ecapa_preparation_does_not_load_or_download_model(tmp_path: Path) -> None:
    """Audio preparation must remain local until an actual shadow embedding is needed."""
    engine = EcapaTdnnEngine(str(tmp_path))
    audio = AudioInput(
        audio_data=base64.b64encode(_pcm_sine(8000)).decode("ascii"),
        sample_rate=8000,
    )

    prepared = engine.prepare_audio(audio)

    assert engine._classifier is None
    assert prepared.dtype == np.float32
    assert 3000 <= prepared.size <= 3400
    assert not (tmp_path / ECAPA_ENGINE_ID).exists()


def test_ecapa_runtime_import_is_lazy() -> None:
    """Importing the service/test suite must not require SpeechBrain to be installed."""
    source = Path("speaker_recognition/engines.py").read_text(encoding="utf-8")
    class_start = source.index("class EcapaTdnnEngine")
    load_start = source.index("    def _load_classifier", class_start)
    speechbrain_import = source.index("from speechbrain.inference.classifiers", load_start)
    assert speechbrain_import > load_start


@pytest.mark.parametrize(("damage", "expected"), [
    (b"{", "JSONDecodeError"),
    (b"[" * (sys.getrecursionlimit() + 1), "RecursionError"),
])
def test_damaged_shadow_journal_is_isolated_and_preserved(tmp_path, monkeypatch, damage, expected):
    from speaker_recognition import api
    from speaker_recognition.shadow import ShadowRecognitionService

    config = Config(embeddings_directory=str(tmp_path), shadow_engine=ECAPA_ENGINE_ID)
    shadow = ShadowRecognitionService()
    monkeypatch.setattr(api, "shadow_service", shadow)
    before = api.health_check()
    shadow.configure(config)
    assert shadow.enabled
    directory = tmp_path / "shadow" / ECAPA_ENGINE_ID
    directory.mkdir(parents=True)
    journal = directory / ".speaker-transaction.json"
    journal.write_bytes(damage)
    shadow.configure(config)
    assert not shadow.enabled
    after = api.health_check()
    assert after.shadow_error == expected
    assert after.shadow_engine_id is None and not after.shadow_trained
    assert after.status == before.status
    assert after.profile_revisions == before.profile_revisions
    assert journal.read_bytes() == damage
    journal.write_text("{}", encoding="utf-8")
    shadow.configure(config)
    assert shadow.enabled and shadow.last_error is None


def test_damaged_primary_journal_pauses_recognition_until_confirmed(tmp_path):
    from speaker_recognition.recognizer import SpeakerRecognizer, recognizer

    (tmp_path / ".speaker-transaction.json").write_bytes(b"{")
    model = SpeakerRecognizer(Config(embeddings_directory=str(tmp_path)), engine=recognizer.engine)
    assert model.recovery and model.recovery.token and not model.is_trained


@pytest.mark.parametrize("failure", [RuntimeError, OSError])
def test_optional_load_failure_stops_batch_and_recovers_on_retry(tmp_path, monkeypatch, failure):
    import torch

    from speaker_recognition import api
    from speaker_recognition.shadow import ShadowRecognitionService

    class Classifier:
        def encode_batch(self, tensor, normalize):
            return torch.ones(1, 1, 192)

    available = False
    attempts = 0

    def load():
        nonlocal attempts
        attempts += 1
        if not available:
            raise failure("private model path")
        return Classifier()

    shadow = ShadowRecognitionService()
    shadow.configure(Config(embeddings_directory=str(tmp_path), shadow_engine=ECAPA_ENGINE_ID))
    monkeypatch.setattr(api, "shadow_service", shadow)
    monkeypatch.setattr(shadow.recognizer.engine, "_load_classifier", load)
    before = api.health_check()
    request = ShadowTrainingRequest(voice_samples=[
        {"user": "test", "audio": {"audio_data": base64.b64encode(
            _pcm_sine(16000) + bytes((i, 0))
        ).decode()}} for i in range(6)
    ])
    with pytest.raises(HTTPException) as unavailable:
        api.train_shadow(request)
    assert unavailable.value.status_code == 503
    assert "private" not in unavailable.value.detail
    assert attempts == 1 and not shadow.recognizer.enrolled_users
    assert api.health_check().shadow_error == "EngineLoadError"
    api.sync_shadow_profiles(ProfileSyncRequest(desired_users=[], remove_revisions={}))
    assert api.health_check().shadow_error == "EngineLoadError"

    available = True
    result = api.train_shadow(request)
    assert result.accepted_samples == {"test": 6}
    assert api.health_check().shadow_error is None
    turn = RecognitionRequest(audio=request.voice_samples[0].audio, profile_revisions=result.profile_revisions)
    available = False
    with pytest.raises(HTTPException) as unavailable:
        api.recognize_shadow(turn)
    assert unavailable.value.status_code == 503
    assert "private" not in unavailable.value.detail
    after = api.health_check()
    assert after.shadow_error == "EngineLoadError"
    assert after.shadow_profile_revisions == result.profile_revisions
    assert after.status == before.status and after.profile_revisions == before.profile_revisions
    available = True
    assert api.recognize_shadow(turn).candidate_user_id == "test"
    assert api.health_check().shadow_error is None

    # Stale rosters and invalid recordings are not model outages.
    with pytest.raises(HTTPException) as conflict:
        api.recognize_shadow(RecognitionRequest(audio=turn.audio, profile_revisions={"test": "stale"}))
    assert conflict.value.status_code == 409
    with pytest.raises(HTTPException) as invalid:
        api.recognize_shadow(RecognitionRequest(audio=AudioInput(audio_data="AAA=")))
    assert invalid.value.status_code == 400
    assert api.health_check().shadow_error is None
