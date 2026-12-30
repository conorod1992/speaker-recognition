"""CAM++ feature, model, packaging and primary/shadow isolation regressions."""

from __future__ import annotations

import base64
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys
import wave

import numpy as np
from pydantic import ValidationError
import pytest
from typer.testing import CliRunner

from speaker_recognition import campplus as cam
from speaker_recognition.engines import EngineLoadError, InsufficientSpeechError, create_engine
from speaker_recognition.models import (
    AcceptanceThresholds, AudioInput, Config, RecognitionRequest, TrainingRequest, VoiceSample,
)


def audio(offset: int = 0, rate: int = 16000, seconds: float = 1, gain: float = 1) -> AudioInput:
    from scipy.signal import resample_poly

    with wave.open("example_data/speaker1_1.wav", "rb") as wav:
        signal = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        samples = resample_poly(signal.astype(np.float32), rate, wav.getframerate())
    pcm = (samples[offset:offset + int(rate * seconds)] * gain).astype("<i2").tobytes()
    return AudioInput(audio_data=base64.b64encode(pcm).decode(), sample_rate=rate)


def test_config_has_independent_defaults_and_rejects_recursive_comparisons(monkeypatch):
    assert Config().primary_engine == "resemblyzer"
    config = Config(shadow_engine="campplus")
    assert config.acceptance_thresholds.min_similarity == 0.55
    config.shadow_engine = "none"
    config.primary_engine = "campplus"
    assert config.acceptance_thresholds == AcceptanceThresholds(min_similarity=0.45, min_margin=0.05)
    config.acceptance_thresholds = AcceptanceThresholds(min_similarity=0.7)
    config.cpu_threads = 2
    assert config.acceptance_thresholds.min_similarity == 0.7
    with pytest.raises(ValidationError):
        Config(primary_engine="ecapa_tdnn")
    with pytest.raises(ValidationError):
        Config(primary_engine="campplus", shadow_engine="campplus")
    from speaker_recognition import __main__ as script
    monkeypatch.setattr(script, "config", Config())
    result = CliRunner().invoke(script.cli, ["--primary-engine", "campplus", "--shadow-engine", "campplus"])
    assert result.exit_code == 2


def test_cam_download_is_pinned_verified_atomic_and_reusable_offline(tmp_path, monkeypatch):
    weights = b"test weights"
    monkeypatch.setattr(cam, "MODEL_BYTES", len(weights))
    monkeypatch.setattr(cam, "MODEL_SHA256", sha256(weights).hexdigest())
    target = tmp_path / "model" / "net.onnx"
    calls = []

    def download(url, timeout):
        assert cam.MODEL_REVISION in url and timeout > 0
        calls.append(url)
        return BytesIO(weights)

    monkeypatch.setattr(cam, "urlopen", download)
    assert cam._read_model(target) == weights
    assert cam._read_model(target) == weights
    target.write_bytes(b"bad weights!")
    with pytest.raises(ValueError, match="checksum"):
        cam._read_model(target)
    assert target.read_bytes() == b"bad weights!"
    assert calls == [cam.MODEL_URL]
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("data", [b"", b"bad", b"dcba", b"abcdtoo-long"])
def test_failed_download_is_never_installed(tmp_path, monkeypatch, data):
    monkeypatch.setattr(cam, "MODEL_BYTES", 4)
    monkeypatch.setattr(cam, "MODEL_SHA256", sha256(b"abcd").hexdigest())
    monkeypatch.setattr(cam, "urlopen", lambda *a, **k: BytesIO(data))
    with pytest.raises(ValueError, match="checksum"):
        cam._read_model(tmp_path / "net.onnx")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("rate", [8000, 16000, 44100])
def test_local_features_match_model_contract_and_load_once(tmp_path, monkeypatch, rate):
    import onnxruntime

    engine = create_engine("campplus", model_cache_directory=str(tmp_path), cpu_threads=2)
    assert isinstance(engine, cam.CampPlusEngine)
    prepared = engine.prepare_audio(audio(rate=rate))
    assert len(prepared) == 16000 and engine._session is None
    assert not list(tmp_path.iterdir())
    sessions, features = [], []

    class Session:
        def __init__(self, weights, options, providers):
            assert weights == b"verified" and providers == ["CPUExecutionProvider"]
            assert options.intra_op_num_threads == 2
            sessions.append(self)

        def run(self, names, inputs):
            assert names == ["embs"]
            features.append(inputs["feats"])
            return [np.ones((1, 512), dtype=np.float32)]

    monkeypatch.setattr(cam, "_read_model", lambda path: b"verified")
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    assert engine.embed_prepared(prepared).shape == (512,)
    engine.embed_prepared(prepared)
    assert len(sessions) == 1
    assert features[0].shape == (1, 98, 80)
    assert features[0].dtype == np.float32
    assert np.allclose(features[0].mean(axis=1), 0, atol=2e-5)
    assert np.array_equal(*features)


def test_cam_rejects_unusable_audio_without_loading_the_model(tmp_path):
    engine = cam.CampPlusEngine(str(tmp_path), 1)
    for clip in [audio(gain=0), audio(seconds=0.1)]:
        with pytest.raises(InsufficientSpeechError):
            engine.prepare_audio(clip)
    with pytest.raises(ValueError, match="30 seconds"):
        engine.prepare_audio(AudioInput(audio_data=base64.b64encode(b"\x01\x00\x00\x00" * 248000).decode(),
                                        sample_rate=16000))
    assert engine._session is None


@pytest.mark.parametrize("volume", [0.0001, 0.05])
def test_noise_cannot_reach_cam_inference_or_enrollment(tmp_path, monkeypatch, volume):
    from speaker_recognition.recognizer import SpeakerRecognizer

    model = SpeakerRecognizer(Config(primary_engine="campplus", embeddings_directory=str(tmp_path)))
    monkeypatch.setattr(model.engine, "embed_prepared", lambda *_: pytest.fail("noise reached inference"))
    noise = np.random.default_rng(42).normal(0, volume * 32767, 32000).astype("<i2")
    clip = AudioInput(audio_data=base64.b64encode(noise.tobytes()).decode(), sample_rate=16000)
    training = TrainingRequest(voice_samples=[VoiceSample(user="alice", audio=clip)])
    assert model.enrollment_quality(training).samples[0].assessment == "insufficient_speech"
    with pytest.raises(ValueError):
        model.train(training)
    assert not model.enrolled_users
    with pytest.raises(InsufficientSpeechError):
        model.engine.prepare_audio(clip)


@pytest.mark.parametrize("gain", [1.0, 0.03])
def test_short_speech_passes_unchanged(tmp_path, gain):
    engine = cam.CampPlusEngine(str(tmp_path), 1)
    clip = audio(seconds=0.75, gain=gain)
    original = np.frombuffer(base64.b64decode(clip.audio_data), dtype="<i2")
    np.testing.assert_array_equal(engine.prepare_audio(clip), original / 32768.0)


def test_missing_runtime_cannot_produce_a_match_or_publish_a_profile(tmp_path, monkeypatch):
    from speaker_recognition import api
    from speaker_recognition.recognizer import SpeakerRecognizer
    from fastapi import HTTPException

    model = SpeakerRecognizer(Config(primary_engine="campplus", embeddings_directory=str(tmp_path)))
    monkeypatch.setattr(api, "recognizer", model)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(EngineLoadError):
        model.engine.embed_prepared(np.ones(4000, dtype=np.float32))
    with pytest.raises(HTTPException) as exc:
        api.train(TrainingRequest(voice_samples=[VoiceSample(user="a", audio=audio())]))
    assert exc.value.status_code == 503
    assert model.enrolled_users == []
    assert not any(path.is_file() for path in tmp_path.rglob("*"))


def test_shadow_cannot_be_promoted_implicitly_and_switching_back_preserves_profiles(tmp_path, monkeypatch):
    from speaker_recognition.recognizer import SpeakerRecognizer
    from speaker_recognition.shadow import ShadowRecognitionService

    root = str(tmp_path)
    legacy = tmp_path / "alice_embedding.npy"
    np.save(legacy, np.ones(256))
    before = legacy.read_bytes()
    monkeypatch.setattr(cam.CampPlusEngine, "embed_prepared", lambda self, x: np.ones(512))
    training = TrainingRequest(voice_samples=[VoiceSample(user="alice", audio=audio(i))
                                             for i in (170, 190, 210)])
    shadow = ShadowRecognitionService()
    shadow.configure(Config(embeddings_directory=root, shadow_engine="campplus"))
    shadow.recognizer.train(training)
    assert shadow.recognizer.embeddings_directory == tmp_path / "shadow" / "campplus"
    config = Config(primary_engine="campplus", embeddings_directory=root)
    primary = SpeakerRecognizer(config)
    assert primary.embeddings_directory == tmp_path / "primary" / "campplus"
    assert primary.enrolled_users == []
    primary.train(training)
    assert primary.profile_revisions != shadow.recognizer.profile_revisions
    persisted = SpeakerRecognizer(config)
    decision = persisted.recognize(RecognitionRequest(audio=audio(230)))
    assert decision.engine_id == "campplus" and decision.user_id == "alice"
    assert decision.acceptance_thresholds.min_similarity == 0.45
    assert legacy.read_bytes() == before
    assert SpeakerRecognizer(Config(embeddings_directory=root)).enrolled_users == ["alice"]


@pytest.mark.skipif(not os.getenv("CAMPPLUS_TEST_CACHE"), reason="requires pre-provisioned model")
def test_real_model_on_included_recordings(monkeypatch):
    """Opt-in offline smoke test. These four files cannot establish household accuracy."""
    engine = cam.CampPlusEngine(os.environ["CAMPPLUS_TEST_CACHE"], 1)
    monkeypatch.setattr(cam, "urlopen", lambda *a, **k: pytest.fail("offline test"))
    vectors = []
    for path in sorted(Path("example_data").glob("speaker[12]_[12].wav")):
        with wave.open(str(path), "rb") as wav:
            clip = AudioInput(sample_rate=wav.getframerate(),
                              audio_data=base64.b64encode(wav.readframes(wav.getnframes())).decode())
        vector = engine.embed_prepared(engine.prepare_audio(clip))
        vectors.append(vector / np.linalg.norm(vector))
    similarities = np.stack(vectors) @ np.stack(vectors).T
    assert similarities.shape == (4, 4)
    assert min(similarities[0, 1], similarities[2, 3]) > 0.45 > similarities[:2, 2:].max()
