"""Profile preservation and identity regressions. Backends use temporary storage."""
from __future__ import annotations

import importlib
from io import BytesIO
from pathlib import Path
import wave

import numpy as np
from pydantic import ValidationError
import pytest

from test_ha_recognition_status import _FakeHass, _load_recognition_module
from speaker_recognition.models import ProfileTransaction, Config, ProfileSyncRequest, RecognitionRequest, TrainingRequest
from speaker_recognition.recognizer import RevisionConflict, InsufficientSpeechError, SpeakerRecognizer, recognizer


@pytest.fixture
def backend(tmp_path, monkeypatch):
    monkeypatch.setattr(type(recognizer.engine), "embedding_dimension", 2)
    model = SpeakerRecognizer(Config(embeddings_directory=str(tmp_path)), engine=recognizer.engine)

    def embed(audio):
        if audio.audio_data == "AAA=":
            raise InsufficientSpeechError("synthetic unusable sample")
        return np.array([0, 1] if audio.audio_data == "AgA=" else [1, 0], dtype=np.float32)

    monkeypatch.setattr(model, "_embed_audio", embed)
    return model


@pytest.fixture
def ha(monkeypatch):
    client = _load_recognition_module(monkeypatch)
    lifecycle = importlib.import_module(client.__package__ + ".lifecycle")
    return client.SpeakerRecognition, lifecycle


def training(users, clips=("AQA=",) * 5):
    return TrainingRequest(voice_samples=[
        {"user": u, "audio": {"audio_data": clip}} for u in users for clip in clips
    ])


def media(users, count=6):
    return [{"user": u, "samples": [
        {"media_content_id": f"media-source://{u}-{i}.wav"} for i in range(count)
    ]} for u in users]


async def wav(_):
    data = BytesIO()
    with wave.open(data, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(b"\x01\x00" * 16000)
    return data.getvalue()


def bridge(ha, backend, samples):
    client, _ = ha
    runtime = client(_FakeHass(), samples)

    async def get(path):
        assert path == "/health"
        return {"trained": backend.is_trained, "enrolled_users": backend.enrolled_users}

    async def post(path, payload, **kwargs):
        if path == "/train":
            return backend.train(TrainingRequest.model_validate(payload)).model_dump()
        if path == "/recognize":
            return backend.recognize(RecognitionRequest.model_validate(payload)).model_dump()
        assert path == "/profiles/sync"
        desired = ProfileSyncRequest.model_validate(payload).desired_users
        removed = backend.sync_profiles(set(desired))
        return {"enrolled_users": backend.enrolled_users, "removed_users": removed}

    runtime._async_read_media = wav
    runtime._async_get, runtime._async_post = get, post
    return runtime


@pytest.mark.parametrize("body", [{}, {"users": ["A"]}])
def test_missing_sync_list_is_invalid(body):
    with pytest.raises(ValidationError):
        ProfileSyncRequest.model_validate(body)


@pytest.mark.asyncio
async def test_empty_new_pairing_preserves_preexisting_profiles(ha, backend):
    backend.train(training("AB"))
    runtime = bridge(ha, backend, [])
    await ha[1].async_initialize_recognition(runtime)
    assert set(backend.enrolled_users) == {"A", "B"}


@pytest.mark.asyncio
async def test_restore_nine_users_in_bounded_batches(ha, backend):
    users = "ABCDEFGHI"
    runtime = bridge(ha, backend, media(users))
    await ha[1].async_initialize_recognition(runtime)
    assert set(backend.enrolled_users) == set(users)


@pytest.mark.asyncio
async def test_lost_ack_does_not_silently_change_active_voice(ha, backend):
    backend.train(training("A"))
    original = backend._reference_embeddings["A"].copy()
    runtime = bridge(ha, backend, media("A", 5))
    await runtime.async_refresh_status()
    post = runtime._async_post

    async def drop_ack(path, payload, **kwargs):
        if path == "/train":
            backend.train(training("A", ["AgA="] * 6))
            raise OSError("response lost after successful commit")
        return await post(path, payload, **kwargs)

    runtime._async_post = drop_ack
    with pytest.raises(ha[1].EnrollmentUpdateFailed):
        await ha[1].async_apply_enrollment_update(runtime, media("A", 6))
    runtime._async_post = post
    await ha[1].async_initialize_recognition(runtime)
    assert len(runtime.voice_samples[0]["samples"]) == 5
    np.testing.assert_array_equal(original, backend._reference_embeddings["A"])


@pytest.mark.parametrize("content", [b"", b"PK\x03\x04truncated"])
def test_damaged_archive_does_not_disable_healthy_profile(backend, tmp_path, content):
    backend.train(training("A"))
    (tmp_path / "damaged_profile.npz").write_bytes(content)
    backend._load_embeddings()
    assert backend.enrolled_users == ["A"]


def test_outlier_uses_original_input_number(backend):
    request = training("A", ["AAA=", "AQA=", "AQA=", "AQA=", "AgA="])
    preview = backend.enrollment_quality(request)
    assert [s.sample_index for s in preview.samples if s.outlier] == [5]
    assert backend.train(request).outlier_samples["A"] == [5]


def test_exact_tie_is_not_an_identity_even_with_margin_disabled(backend):
    backend.train(training("AB"))
    result = backend.recognize(RecognitionRequest(
        audio={"audio_data": "AQA="}, acceptance_thresholds={"min_margin": 0.0}
    ))
    assert result.margin == 0
    assert not result.accepted and result.user_id is None


@pytest.mark.asyncio
async def test_inconsistent_accepted_identity_is_discarded(ha, backend):
    backend.train(training("AB"))
    runtime = bridge(ha, backend, media("AB"))
    await runtime.async_refresh_status()

    async def inconsistent(*args, **kwargs):
        return dict(accepted=True, user_id="B", candidate_user_id="A", confidence=0.94,
                    similarity=0.94, margin=0.92, all_scores={"A": 0.94, "B": 0.02})

    runtime._async_post = inconsistent
    assert await runtime.async_recognize(b"\x01\x00") is None


def test_legacy_centroid_is_not_a_recorded_sample(backend, tmp_path):
    np.save(tmp_path / "A_embedding.npy", np.array([1.0, 0.0]))
    backend._load_embeddings()
    health = backend.profile_health(backend.profile_snapshot()).profiles[0]
    assert health.sample_data_incomplete and health.sample_count == 0


def versioned(clips=("AQA=",) * 5, *, op="1", previous=None, required=None):
    request = training("A", clips)
    request.transaction = ProfileTransaction(
        operation_id=op * 32, expected_revision=previous, required_sample=required
    )
    return request


def test_replay_survives_restart_but_rejects_reuse_and_stale_changes(backend):
    request = versioned()
    result = backend.train(request)
    assert result.profile_revisions == {"A": "1" * 32}
    backend._load_embeddings()
    assert backend.train(request) == result
    with pytest.raises(RevisionConflict):
        backend.train(versioned(["AgA="] * 5))
    with pytest.raises(RevisionConflict):
        backend.train(versioned(op="2"))
    backend.train(versioned(op="2", previous="1" * 32))
    with pytest.raises(RevisionConflict):
        backend.train(request)
    assert backend.profile_revisions == {"A": "2" * 32}


@pytest.mark.parametrize("clip", ["AgA=", "AAA="])
def test_required_replacement_must_be_used_or_previous_profile_is_unchanged(backend, clip):
    backend.train(versioned())
    path = backend._profile_path("A")
    prior = path.read_bytes()
    with pytest.raises(ValueError, match="Replacement"):
        backend.train(versioned(["AQA="] * 4 + [clip], op="2", previous="1" * 32, required=5))
    assert path.read_bytes() == prior
    assert backend.profile_revisions == {"A": "1" * 32}
    result = backend.train(versioned(["AAA="] + ["AQA="] * 4 + ["AgA="],
                                     op="3", previous="1" * 32, required=3))
    assert result.failed_samples == {"A": [1]}
    assert result.outlier_samples == {"A": [6]}


def test_scoped_recognition_and_removal_ignore_other_owners(backend):
    backend.train(training("ABC"))
    versions = backend.profile_revisions
    scope = {"A": versions["A"]}
    decision = backend.recognize(RecognitionRequest(
        audio={"audio_data": "AQA="}, profile_revisions=scope
    ))
    assert decision.user_id == "A" and set(decision.all_scores) == {"A"}
    assert backend.sync_profiles(set(), {}) == []
    backend.train(training("A"))
    with pytest.raises(RevisionConflict):
        backend.score(RecognitionRequest(audio={"audio_data": "AQA="}, profile_revisions=scope))
    with pytest.raises(RevisionConflict):
        backend.sync_profiles(set(), {**scope, "B": versions["B"]})
    assert backend.sync_profiles(set(), {"B": versions["B"]}) == ["B"]
    assert backend.sync_profiles(set(), {"B": versions["B"]}) == []
    backend._load_embeddings()
    assert set(backend.enrolled_users) == {"A", "C"}


@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_process_death_mid_install_rolls_back_old_and_new_users(backend, tmp_path, monkeypatch, fail_at):
    class ProcessStopped(BaseException):
        pass

    backend.train(training("AB"))
    original = backend.profile_revisions
    replace = Path.replace
    installed = 0

    def stop_after_replace(path, target):
        nonlocal installed
        result = replace(path, target)
        if path.suffix == ".txn":
            installed += 1
            if installed == fail_at:
                raise ProcessStopped()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", stop_after_replace)
        with pytest.raises(ProcessStopped):
            backend.train(training("ABC", ["AgA="] * 5))
    assert (tmp_path / ".speaker-transaction.json").exists()
    backend._load_embeddings()
    backend._load_embeddings()
    assert backend.profile_revisions == original
    assert len(list(tmp_path.iterdir())) == 2
    for embedding in backend._reference_embeddings.values():
        np.testing.assert_array_equal(embedding, [1, 0])


def test_archive_with_wrong_width_cannot_set_dimension_and_bad_primary_uses_backup(backend):
    backend.train(training("AB"))
    a, b = [backend._profile_path(user) for user in "AB"]
    b.with_suffix(".bak").write_bytes(b.read_bytes())
    b.write_bytes(b"")
    np.savez(a, schema_version=2, engine_id="resemblyzer", user_id="A",
             centroid=np.ones(3), sample_embeddings=np.ones((5, 3)))
    backend._load_embeddings()
    assert backend.enrolled_users == ["B"] and backend.invalid_profile_count == 1
    assert not b.with_suffix(".bak").exists()


@pytest.mark.parametrize("body", [
    {"desired_users": [" "]}, {"desired_users": ["A", "A"]},
    {"desired_users": [], "remove_revisions": None},
    {"desired_users": ["A"], "remove_revisions": {"A": "1"}},
])
def test_sync_requires_unambiguous_ids_and_scope(body):
    with pytest.raises(ValidationError):
        ProfileSyncRequest.model_validate(body)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [
    {"confidence": True}, {"confidence": float("nan")}, {"all_scores": {}},
    {"confidence": 0.1}, {"margin": 0}, {"margin": None}, {"accepted": False},
    {"processing_seconds": float("inf")}, {"all_scores": {"A": True, "B": 0.1}},
    {"acceptance_thresholds": {"min_similarity": 0.99, "min_margin": 0}},
])
async def test_malformed_decisions_never_enrich_context(ha, backend, invalid):
    backend.train(training("AB"))
    runtime = bridge(ha, backend, media("AB"))
    await runtime.async_refresh_status()

    async def inconsistent(*args, **kwargs):
        return {**dict(accepted=True, user_id="A", candidate_user_id="A", confidence=0.94,
                       similarity=0.94, margin=0.92, all_scores={"A": 0.94, "B": 0.02}),
                **invalid}

    runtime._async_post = inconsistent
    assert await runtime.async_recognize(b"\\x01\\x00") is None


def test_profile_health_preserves_sample_numbers_after_reload(backend):
    backend.train(training("A", ["AAA="] + ["AQA="] * 4 + ["AgA="]))
    backend.train(training("B"))
    backend._load_embeddings()
    health = backend.profile_health(backend.profile_snapshot()).profiles[0]
    assert health.user_id == "A" and health.sample_count == 4
    assert [row.sample_index for row in health.sample_warnings] == [2, 3, 4, 5]
