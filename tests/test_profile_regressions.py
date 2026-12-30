"""Profile preservation and identity regressions. Backends use temporary storage."""
from __future__ import annotations

import base64
import importlib
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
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

    def embed(audio, timing=None):
        if audio.audio_data == "AAA=":
            raise InsufficientSpeechError("synthetic unusable sample")
        pcm = base64.b64decode(audio.audio_data)
        return np.array([0, 1] if pcm.startswith(b"\x02\x00") else [1, 0], dtype=np.float32)

    monkeypatch.setattr(model, "_embed_audio", embed)
    return model


@pytest.fixture
def ha(monkeypatch):
    client = _load_recognition_module(monkeypatch)
    lifecycle = importlib.import_module(client.__package__ + ".lifecycle")
    return client.SpeakerRecognition, lifecycle


def distinct_clips(signal, count):
    return [base64.b64encode(bytes((signal, 0, i, 0))).decode() for i in range(count)]


def training(users, clips=None):
    if clips is None:
        clips = distinct_clips(1, 5)
    return TrainingRequest(voice_samples=[
        {"user": u, "audio": {"audio_data": clip}} for u in users for clip in clips
    ])


def media(users, count=6):
    return [{"user": u, "samples": [
        {"media_content_id": f"media-source://{u}-{i}.wav"} for i in range(count)
    ]} for u in users]


async def wav(media_id):
    data = BytesIO()
    with wave.open(data, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        index = int(media_id.rsplit("-", 1)[1].split(".")[0])
        stream.writeframes(b"\x01\x00" * 15999 + index.to_bytes(2, "little"))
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
            backend.train(training("A", distinct_clips(2, 6)))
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
    request = training("A", ["AAA="] + distinct_clips(1, 3) + ["AgA="])
    preview = backend.enrollment_quality(request)
    assert [s.sample_index for s in preview.samples if s.outlier] == [5]
    assert backend.train(request).outlier_samples["A"] == [5]


def test_repeated_takes_do_not_create_a_profile(backend):
    request = training("A", ["AQA=", "AQ A=", "AQA="])
    preview = backend.enrollment_quality(request)
    assert preview.consistency is None
    assert [sample.duplicate_of for sample in preview.samples] == [None, 1, 1]
    with pytest.raises(ValueError, match="distinct"):
        backend.train(request)
    assert not backend.enrolled_users


def test_new_profile_keeps_original_ordinals_without_duplicate_votes(backend):
    first, second, third = distinct_clips(1, 3)
    request = versioned(["AAA=", first, first, second, third, "AgA=", second])
    result = backend.train(request)
    assert result.duplicate_samples == {"A": [3, 7]}
    assert result.failed_samples == {"A": [1]}
    assert result.outlier_samples == {"A": [6]}
    assert result.accepted_samples == {"A": 3}
    assert result.rejected_samples == {"A": 4}
    backend._load_embeddings()
    assert backend.train(request) == result
    assert backend._sample_numbers == {"A": (2, 4, 5)}
    assert len(backend._sample_embeddings["A"]) == 3


def test_duplicate_comparison_includes_sample_rate_and_is_per_person(backend):
    request = training("AB", ["AQA=", "AQA=", "AQA="])
    for i, sample in enumerate(request.voice_samples):
        sample.audio.sample_rate = (8000, 16000, 48000)[i % 3]
    result = backend.train(request)
    assert result.accepted_samples == {"A": 3, "B": 3}


@pytest.mark.parametrize("required", [1, 4])
def test_required_take_must_be_distinct_in_either_position(backend, required):
    clips = distinct_clips(1, 3)
    with pytest.raises(ValueError, match="Replacement"):
        backend.train(versioned([*clips, clips[0]], required=required))
    assert not backend.enrolled_users


@pytest.mark.parametrize("extra", ["AAA=", "AgA=", distinct_clips(1, 1)[0]])
def test_explicit_promotions_are_all_required(backend, extra):
    backend.train(versioned())
    request = versioned([*distinct_clips(1, 5), extra], op="2", previous="1" * 32)
    request.transaction.required_samples = [5, 6]
    with pytest.raises(ValueError, match="required"):
        backend.train(request)
    assert backend.profile_revisions == {"A": "1" * 32}


@pytest.mark.parametrize("required", [[True], [0], [1, 1], [6], ["1"]])
def test_required_positions_are_strict_unique_and_in_range(required):
    payload = versioned().model_dump()
    payload["transaction"]["required_samples"] = required
    with pytest.raises(ValidationError):
        TrainingRequest.model_validate(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("required", [[], [3, 5]])
async def test_clients_omit_unused_promotions_for_strict_legacy_servers(required):
    import json

    import httpx

    from speaker_recognition.client import SpeakerRecognitionClient, SyncSpeakerRecognitionClient

    request = versioned()
    request.transaction.required_samples = required
    expected = request.model_dump()
    if not required:
        del expected["transaction"]["required_samples"]

    def check(http_request):
        assert json.loads(http_request.content) == expected
        return httpx.Response(200, json={"status": "ok", "trained_users": ["A"], "count": 1})

    url = "http://localhost"
    with httpx.Client(base_url=url, transport=httpx.MockTransport(check)) as client:
        sdk = SyncSpeakerRecognitionClient(url)
        sdk._client = client
        sdk.train(request)
    async with httpx.AsyncClient(base_url=url, transport=httpx.MockTransport(check)) as client:
        sdk = SpeakerRecognitionClient(url)
        sdk._client = client
        await sdk.train(request)


def test_old_transaction_digest_remains_replayable(backend):
    import hashlib

    request = versioned()
    result = backend.train(request)
    legacy = request.model_dump_json(exclude={"transaction": {"required_samples"}})
    assert backend._receipts["A"][0] == hashlib.sha256(legacy.encode()).hexdigest()
    backend._load_embeddings()
    assert backend.train(request) == result
    request.transaction.required_samples = [1]
    with pytest.raises(RevisionConflict):
        backend.train(request)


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


def versioned(clips=None, *, op="1", previous=None, required=None):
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
        backend.train(versioned(distinct_clips(2, 5)))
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
        backend.train(versioned(distinct_clips(1, 4) + [clip], op="2", previous="1" * 32, required=5))
    assert path.read_bytes() == prior
    assert backend.profile_revisions == {"A": "1" * 32}
    result = backend.train(versioned(["AAA="] + distinct_clips(1, 4) + ["AgA="],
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
            backend.train(training("ABC", distinct_clips(2, 5)))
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
    assert await runtime.async_recognize(b"\x01\x00") is None


def test_profile_health_preserves_sample_numbers_after_reload(backend):
    backend.train(training("A", ["AAA="] + distinct_clips(1, 4) + ["AgA="]))
    backend.train(training("B"))
    backend._load_embeddings()
    health = backend.profile_health(backend.profile_snapshot()).profiles[0]
    assert health.user_id == "A" and health.sample_count == 4
    assert [row.sample_index for row in health.sample_warnings] == [2, 3, 4, 5]


def test_recovery_discards_only_known_uncommitted_scratch_files(backend, tmp_path):
    backend.train(training("A"))
    archive = backend._profile_path("A")
    abandoned = archive.with_suffix(".txn")
    journal = tmp_path / ".speaker-transaction.tmp"
    unrelated = tmp_path / "misc_profile.txn"
    for file in abandoned, journal, unrelated:
        file.write_bytes(b"partial")
    backend._load_embeddings()
    assert backend.enrolled_users == ["A"]
    assert unrelated.is_file()
    assert not abandoned.exists() and not journal.exists()


def test_interrupted_removal_never_revives_an_older_legacy_embedding(backend, tmp_path, monkeypatch):
    backend.train(training("A"))
    target = backend._profile_path("A")
    legacy = tmp_path / "A_embedding.npy"
    np.save(legacy, np.array([0, 1]))
    old = backend.profile_revisions
    unlink = Path.unlink

    def stop(path, *args, **kwargs):
        if path == target:
            raise OSError("filesystem interrupted")
        unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", stop)
        with pytest.raises(OSError):
            backend.sync_profiles(set(), old)
    backend._load_embeddings()
    assert backend.profile_revisions == old
    assert not legacy.exists()
    assert backend.sync_profiles(set(), old) == ["A"]
    backend._load_embeddings()
    assert not backend.is_trained


@pytest.mark.asyncio
async def test_shadow_media_read_cannot_cross_a_replacement_or_removal(ha, backend):
    client = bridge(ha, backend, media("A"))
    client.versioned = True
    client._shadow_engine_id = "experiment"
    client._revisions["A"] = "a" * 32
    client._enrolled_users.add("A")
    client.profiles.confirmed["A"] = {"row": client.voice_samples[0], "revision": "a" * 32}
    calls = []

    async def record(path, *args, **kwargs):
        calls.append(path)
        return {}

    async def replace(media_id):
        client.update_voice_samples([])
        client._revisions.clear()
        return await wav(media_id)

    client._async_post = record
    client._async_read_media = replace
    assert not await client.async_train_shadow({"A"})
    assert not calls


@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "attempts"), [
    ("retry", 2), ("always_busy", 3), ("removed", 1), ("load_error", 1),
])
async def test_only_retry_refused_shadow_writes_while_still_eligible(
    ha, backend, monkeypatch, scenario, attempts,
):
    module = importlib.import_module(ha[0].__module__)
    client = bridge(ha, backend, media("A"))
    del client._async_post  # exercise real HTTP error classification
    client._shadow_engine_id = "experiment"
    session = MagicMock()
    monkeypatch.setattr(module, "async_get_clientsession", lambda hass: session)
    refused = MagicMock(status=503, content_type="application/json")
    refused.json = AsyncMock(return_value={
        "detail": "Experimental shadow model unavailable" if scenario == "load_error"
        else {"code": "shadow_busy"},
    })
    refused.raise_for_status.side_effect = OSError("unavailable")
    ready = MagicMock(status=200)
    ready.json = AsyncMock(return_value={"trained_users": ["A"], "accepted_samples": {"A": 6}})
    session.post.return_value.__aenter__.side_effect = (
        [refused, ready] if scenario == "retry" else [refused] * 3
    )

    async def pause(delay):
        if scenario == "removed":
            client.update_voice_samples([])

    monkeypatch.setattr(module.asyncio, "sleep", pause)
    assert await client.async_train_shadow({"A"}) == (scenario == "retry")
    assert session.post.call_count == attempts
    assert client.shadow_enrolled_users == ({"A"} if scenario == "retry" else set())


@pytest.mark.asyncio
async def test_shadow_legacy_revision_and_cas_must_match_source(ha, backend):
    client = bridge(ha, backend, media("A"))
    client.versioned = True
    client._shadow_engine_id = "experiment"
    client._revisions["A"] = "a" * 64
    client._enrolled_users.add("A")
    client.profiles.confirmed["A"] = {"row": client.voice_samples[0], "revision": "a" * 64}
    requests = []

    async def post(path, payload, **kwargs):
        requests.append(path)
        if path == "/shadow/train":
            assert payload["source_revision"] == "a" * 64
            tx = ProfileTransaction.model_validate(payload["transaction"])
            assert tx.expected_revision is None
            return {"trained_users": ["A"], "accepted_samples": {"A": 6},
                    "profile_revisions": {"A": tx.operation_id}}
        assert payload["profile_revisions"] == client._shadow_revisions
        return {"engine_id": "experiment", "candidate_user_id": "A", "similarity": .8,
                "all_scores": {"A": .8}, "processing_seconds": .015}

    client._async_post = post
    assert await client.async_train_shadow({"A"})
    assert await client.async_shadow_recognize(b"abc") is not None
    client._shadow_revisions["A"] = "b" * 32  # unrelated copy
    assert not await client.async_train_shadow({"A"})
    assert await client.async_shadow_recognize(b"abc") is None
    assert requests == ["/shadow/train", "/shadow/recognize"]


@pytest.mark.asyncio
async def test_shadow_delete_retries_busy_writer_without_repeating_main_sync(ha, backend):
    client = bridge(ha, backend, [])
    client.versioned = True
    client._shadow_engine_id = "experiment"
    source = "a" * 32
    client._revisions["A"] = source
    client.profiles.confirmed["A"] = {"row": media("A")[0], "revision": source}
    client._enrolled_users.add("A")
    requests = []

    async def post(path, payload, **kwargs):
        requests.append(path)
        assert payload["remove_revisions"] == {"A": source}
        if len(requests) == 2:
            raise OSError("shadow busy")
        return {"enrolled_users": [], "removed_users": ["A"]}

    async def get(path):
        return {"shadow_profile_revisions": {"A": source} if len(requests) >= 2 else {}}

    client._async_post, client._async_get = post, get
    assert await client.async_sync_profiles()
    assert client.shadow_cleanup_pending
    assert await client.async_sync_profiles()
    assert not client.shadow_cleanup_pending
    assert await client.async_sync_profiles()
    assert requests == ["/profiles/sync", "/shadow/profiles/sync", "/shadow/profiles/sync"]


@pytest.mark.asyncio
async def test_incomplete_config_is_not_consent_to_remove_a_confirmed_profile(ha, backend):
    client = bridge(ha, backend, media("A"))
    state = client.profiles
    state.begin(client.voice_samples[0], None)
    state.finish("A", "a" * 32)

    class Store:
        async def async_load(self):
            return self.saved

        async def async_save(self, value):
            self.saved = value

    state.store = Store()
    await state.save()
    restored = bridge(ha, backend, []).profiles
    assert await restored.open(state.store, [], None) == media("A")
    assert not restored.removing


@pytest.mark.parametrize("user", [" ", " A", "A ", "\t"])
def test_training_rejects_ids_that_cannot_be_reconciled(user):
    with pytest.raises(ValidationError):
        training([user])


def test_misspelled_scope_cannot_downgrade_to_unconditional_write_or_lookup():
    with pytest.raises(ValidationError):
        TrainingRequest(voice_samples=training("A").voice_samples, transacton={})
    with pytest.raises(ValidationError):
        RecognitionRequest(audio={"audio_data": "AAA="}, profile_revision={"A": "1"})


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", [True, "1", 2, None])
async def test_unrecognized_profile_protocol_never_falls_back_to_unscoped_sync(ha, backend, protocol):
    runtime = bridge(ha, backend, media("A"))
    module = importlib.import_module(runtime.__class__.__module__)

    async def get(_):
        return {"trained": False, "enrolled_users": [], "profile_protocol": protocol}

    runtime._async_get = get
    with pytest.raises(module.RecognitionBackendUnavailable):
        await ha[1].async_initialize_recognition(runtime)
    assert not backend.enrolled_users


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [48, 49])
async def test_profile_count_limit_is_checked_per_user_before_reading_media(ha, backend, count):
    runtime = bridge(ha, backend, media("A", count))
    reads = []

    async def read(key):
        reads.append(key)
        return await wav(key)

    runtime._async_read_media = read
    assert await runtime.async_train({"A"}) == (count == 48)
    assert len(reads) == (48 if count == 48 else 0)
    if count > 48:
        assert "48 recordings" in runtime.training_error
        assert not runtime.profiles.pending


@pytest.mark.asyncio
@pytest.mark.parametrize("delta", [0, -1])
async def test_combined_training_budget_matches_exact_padded_base64_size(ha, backend, monkeypatch, delta):
    runtime = bridge(ha, backend, media("A", 3))
    module = importlib.import_module(runtime.__class__.__module__)
    # Three 32,000 byte clips, including one padding byte each. A request
    # right at this boundary must pass. One byte less must fail before POST.
    monkeypatch.setattr(module, "MAX_TRAINING_AUDIO_BYTES", 3 * 32001 + delta)
    assert await runtime.async_train({"A"}) == (delta == 0)
    if delta < 0:
        assert "64 MiB" in runtime.training_error
        assert not backend.enrolled_users


def test_empty_backend_signals_stale_versioned_roster_without_running_inference(backend):
    audio = {"audio_data": "AQA="}
    with pytest.raises(RevisionConflict):
        backend.recognize(RecognitionRequest(audio=audio, profile_revisions={"A": "a" * 32}))
    with pytest.raises(RuntimeError, match="Model not trained"):
        backend.recognize(RecognitionRequest(audio=audio))


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [
    {"engine_id": "unpaired"}, {"acceptance_thresholds": None},
    {"acceptance_thresholds": {"min_similarity": 0.1, "min_margin": 0.0}},
    {"processing_seconds": 10 ** 400},
])
async def test_versioned_recognition_binds_the_configured_engine_and_policy(ha, backend, override):
    backend.train(training("A"))
    runtime = bridge(ha, backend, media("A"))
    await runtime.async_refresh_status()
    runtime.versioned = True
    runtime._revisions = backend.profile_revisions
    post = runtime._async_post
    baseline = await runtime.async_recognize(b"\x01\x00")
    assert baseline and baseline.accepted and baseline.user_id == "A"

    async def altered(*args, **kwargs):
        return {**await post(*args, **kwargs), **override}

    runtime._async_post = altered
    assert await runtime.async_recognize(b"\x01\x00") is None


@pytest.mark.parametrize("failure", [
    {"failed_samples": None}, {"outlier_samples": {"A": "2"}},
    {"rejected_samples": {"A": -1}}, {"rejected_samples": {"A": True}},
    {"failed_samples": {"A": [0]}}, {"accepted_samples": {"A": 51}},
])
def test_training_diagnostics_reject_malformed_positions_or_counts(ha, failure):
    response = {"trained_users": ["A"], "accepted_samples": {"A": 3}, **failure}
    with pytest.raises(ValueError):
        ha[0]._validate_training_response(response, {"A"})


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["primary", "shadow"])
async def test_missing_ha_journal_cannot_claim_an_unpaired_campplus_profile(ha, backend, role):
    client = bridge(ha, backend, media("A"))
    shadow = role == "shadow"

    async def get(path):
        return {
            "profile_protocol": 1, "trained": True, "enrolled_users": ["A"],
            "engine_id": "resemblyzer" if shadow else "campplus",
            "profile_revisions": {"A": "a" * 32},
            "shadow_engine_id": "campplus" if shadow else None,
            "shadow_enrolled_users": ["A"] if shadow else [],
            "shadow_profile_revisions": {"A": "b" * 32} if shadow else {},
        }

    client._async_get, client._async_post = get, AsyncMock()
    await client.async_refresh_status()
    if shadow:
        # A legacy Resemblyzer profile can migrate, an unrelated CAM++ copy
        # must neither influence comparisons nor be replaced during training.
        assert await client._eligible_users() == {"A"}
        assert client.shadow_conflicts == {"A"}
        assert not client.profiles.confirmed["A"].get("shadow_owned")
        assert not await client.async_train_shadow({"A"})
        assert not await client.async_evaluation_users()
    else:
        assert client.conflicts == {"A"}
        assert not await client._eligible_users()
        assert not client.profiles.confirmed
    client._async_post.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("return_state", ["owned", "changed", "failed", "remove"])
async def test_switch_and_rollback_rebuild_only_unchanged_owned_profiles(ha, backend, return_state):
    """Use one persisted HA journal and independent versioned model directories."""
    class Store:
        saved = None

        async def async_load(self):
            return self.saved

        async def async_save(self, value):
            self.saved = value

    store = Store()
    rows = media("A")
    initial = "d" * 32
    profiles = {"resemblyzer": {"A": initial}, "campplus": {}}
    writes = []

    async def activate(engine, rows):
        client = bridge(ha, backend, rows)
        client.update_voice_samples(await client.profiles.open(store, rows, None))
        current = profiles[engine]

        async def get(_):
            return {"profile_protocol": 1, "engine_id": engine, "profile_revisions": dict(current),
                    "trained": bool(current), "enrolled_users": list(current)}

        async def post(path, payload, **kwargs):
            writes.append((engine, path))
            if path == "/profiles/sync":
                assert payload["remove_revisions"] == current
                current.clear()
                return {"enrolled_users": [], "removed_users": ["A"]}
            assert path == "/train"
            assert payload["transaction"]["expected_revision"] == current.get("A")
            if engine == "resemblyzer" and return_state == "failed":
                error = importlib.import_module(client.__class__.__module__).ClientError()
                error.status = 400
                raise error
            current["A"] = payload["transaction"]["operation_id"]
            return {"engine_id": engine, "trained_users": ["A"], "accepted_samples": {"A": 6},
                    "profile_revisions": dict(current)}

        client._async_get, client._async_post = get, post
        await ha[1].async_initialize_recognition(client)
        return client

    original = await activate("resemblyzer", rows)
    # Journals from before model selection have no engine ID.
    store.saved["confirmed"]["A"].pop("engine_id")
    upgraded = await activate("campplus", rows)
    assert upgraded.enrolled_users == {"A"}
    assert upgraded.revision_token("A") != original.revision_token("A")
    assert writes == [("campplus", "/train")]
    assert profiles["resemblyzer"]["A"] == initial
    await activate("campplus", rows)
    assert len(writes) == 1
    if return_state == "changed":
        profiles["resemblyzer"]["A"] = "b" * 32
    if return_state == "remove":
        upgraded.profiles.change = {"user": "A", "id": "c" * 32, "remove": "yes"}
        upgraded.update_voice_samples([])
        assert await upgraded.async_sync_profiles()
        assert profiles["campplus"] == {}
        assert store.saved["removing"]["A"]["other_primaries"] == {"resemblyzer": initial}
        await activate("resemblyzer", [])
        assert profiles["resemblyzer"] == {}
        assert not store.saved["removing"]["A"]["other_primaries"]
        return
    restored = await activate("resemblyzer", rows)
    if return_state == "changed":
        assert restored.conflicts == {"A"}
        assert not await restored._eligible_users() and len(writes) == 1
    elif return_state == "failed":
        assert "A" in restored.restore_failures
        assert not await restored._eligible_users() and restored.enrolled_users == set()
    else:
        assert restored.enrolled_users == {"A"} and not restored.conflicts
        assert profiles["resemblyzer"]["A"] != initial
        assert writes[-1] == ("resemblyzer", "/train")
        assert restored.profiles.confirmed["A"]["other_primaries"] == {"campplus": profiles["campplus"]["A"]}


def test_inactive_shadow_removal_retains_only_the_matching_engine_receipts(ha, backend):
    client = bridge(ha, backend, media("A"))
    state = client.profiles
    state.select_engines("resemblyzer", "ecapa_tdnn")
    state.confirmed["A"] = {"revision": "a" * 32, "row": media("A")[0],
                             "shadow_enabled": True, "shadow_owned": ["b" * 32]}
    state.select_engines("resemblyzer", "campplus")
    voice = state.confirmed["A"]
    assert voice["shadow_owned"] == []
    assert voice["other_shadows"] == {"ecapa_tdnn": ["a" * 32, "b" * 32]}
    voice["shadow_enabled"] = True
    state.removal("A", "a" * 32)
    removal = state.removing["A"]
    removal.update(complete=True, primary_complete=True)
    state.select_engines("resemblyzer", "ecapa_tdnn")
    assert not removal["complete"] and removal["primary_complete"]
    assert removal["shadow_owned"] == ["a" * 32, "b" * 32]
    assert not removal["other_shadows"]
