"""Real HA promotion, persistence and transactional retraining acceptance."""

import base64
from unittest.mock import patch

import pytest
from homeassistant.components import media_source

from custom_components.speaker_recognition.const import DOMAIN
from custom_components.speaker_recognition.enrollment import (
    async_stage_pcm_sample,
    async_setup_enrollment_drafts,
    staged_samples,
    _managed_media_path,
)
from custom_components.speaker_recognition.promotions import (
    pending_promotions,
    async_setup_promotions,
    async_reconcile_promotions,
)
from custom_components.speaker_recognition.telemetry import get_decision_history
from tests_real_ha.test_options_retraining_lifecycle import StatefulBackend, _main_entry


@pytest.fixture(name="promotion_environment")
async def _promotion_environment(hass, tmp_path, hass_ws_client):
    hass.config.media_dirs = {"local": str(tmp_path)}
    alice = await hass.auth.async_create_user("Alice")
    bob = await hass.auth.async_create_user("Bob")
    samples = []
    for user in (alice, bob):
        items = []
        for i in range(5):
            item = await async_stage_pcm_sample(
                hass, user.id, i, b"\x01\x00" * (16000 + i), 16000
            )
            items.append({"media_content_id": item["media_content_id"]})
        samples.append({"user": user.id, "samples": items})
    hass.data[DOMAIN]["enrollment_staged"] = {}
    backend = StatefulBackend({alice.id, bob.id})
    backend.versioned = True
    await backend.start()
    entry = _main_entry(backend.url, samples)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    client = await hass_ws_client(hass)
    history = get_decision_history(hass)

    sequence = 0

    def decision(feedback="missed_speaker", actual=None, audio=True, pcm=None):
        nonlocal sequence
        sequence += 1
        if audio:
            hass.data[DOMAIN].setdefault("utterance_audio", {})[sequence] = (
                pcm if pcm is not None else b"\x02\x00" * (16000 + sequence),
                16000,
            )
        ident = history.record_event(
            {
                "utterance_sequence": sequence,
                "candidate_user_id": bob.id,
                "user_id": bob.id,
                "accepted": True,
                "similarity": 0.8,
                "margin": 0.1,
            }
        )
        if feedback:
            history.add_feedback(ident, feedback, actual)
        return ident

    async def send(command, **values):
        await client.send_json_auto_id({"type": f"{DOMAIN}/{command}", **values})
        return await client.receive_json()

    async def resolve(_hass, media_id, _target):
        path = _managed_media_path(hass, media_id)
        return media_source.PlayMedia(
            url="/media/sample.wav", mime_type="audio/wav", path=path
        )

    with patch(
        "custom_components.speaker_recognition.recognition.media_source.async_resolve_media",
        side_effect=resolve,
    ):
        try:
            yield alice, bob, entry, backend, history, decision, send
        finally:
            await hass.async_block_till_done(wait_background_tasks=True)
            await backend.stop()
            await hass.async_block_till_done()


@pytest.mark.asyncio
async def test_wav_replacement_resumes_and_preserves_other_recordings(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    before = next(row for row in entry.options["voice_samples"] if row["user"] == alice.id)
    other = next(row for row in entry.options["voice_samples"] if row["user"] == bob.id)
    original = _managed_media_path(hass, before["samples"][1]["media_content_id"])
    wav = await hass.async_add_executor_job(original.read_bytes)
    staged = await send(
        "stage_sample", user_id=alice.id, sample_index=0, replacement_index=1,
        wav_base64=base64.b64encode(wav).decode("ascii"),
    )
    assert staged["success"]
    new_media_id = staged["result"]["media_content_id"]

    # Recreate the integration's Store and reload media references from storage.
    hass.data[DOMAIN].pop("enrollment_draft_store")
    hass.data[DOMAIN].pop("enrollment_staged")
    await async_setup_enrollment_drafts(hass)
    assert staged_samples(hass, alice.id)[0]["media_content_id"] == new_media_id
    status = await send("status")
    assert status["result"]["replacement_drafts"] == {alice.id: 1}
    result = await send("commit_enrollment", user_id=alice.id)
    assert result["success"]
    rows = {row["user"]: row for row in entry.options["voice_samples"]}
    assert rows[bob.id] == other
    expected = list(before["samples"])
    expected[1] = {"media_content_id": new_media_id}
    assert rows[alice.id]["samples"] == expected
    assert not staged_samples(hass, alice.id)
    path = _managed_media_path(hass, new_media_id)
    assert await hass.async_add_executor_job(path.is_file)


@pytest.mark.asyncio
async def test_promotion_persists_without_training_and_rejects_duplicates(
    hass, promotion_environment
):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    before = list(entry.options["voice_samples"])
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    pending = pending_promotions(hass, alice.id)
    assert len(pending) == 1
    assert not pending_promotions(
        hass, bob.id
    )  # Candidate was Bob; explicit actual was Alice.
    path = _managed_media_path(hass, pending[0]["media_content_id"])
    assert path.is_file()
    assert entry.options["voice_samples"] == before
    assert not any(name == "POST /train" for name, _ in backend.requests)
    hass.data[DOMAIN].pop("promotion_store")
    hass.data[DOMAIN].pop("promoted_samples")
    await async_setup_promotions(hass)
    assert pending_promotions(hass, alice.id) == pending
    assert not (await send("promote_decision", decision_id=ident))["success"]
    assert (await send("discard_promoted_samples", user_id=alice.id, decision_id=ident, confirm=True))["success"]
    assert not path.exists()
    assert not (await send("promote_decision", decision_id=ident))["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["no_feedback", "unknown", "expired", "unenrolled", "inactive"]
)
async def test_ineligible_promotion(hass, promotion_environment, case):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    actual = alice.id
    if case == "unenrolled":
        actual = (await hass.auth.async_create_user("Not enrolled")).id
    if case == "inactive":
        await hass.auth.async_deactivate_user(alice)
    ident = decision(
        feedback=None if case == "no_feedback" else "wrong_speaker",
        actual=None if case == "unknown" else actual,
        audio=case != "expired",
    )
    response = await send("promote_decision", decision_id=ident)
    assert not response["success"]
    assert pending_promotions(hass) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_promoted_retraining_transaction(hass, promotion_environment, fail):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    original = list(entry.options["voice_samples"])
    original_paths = [
        _managed_media_path(hass, item["media_content_id"])
        for row in original
        for item in row["samples"]
    ]
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    promoted_path = _managed_media_path(
        hass, pending_promotions(hass)[0]["media_content_id"]
    )
    backend.fail_training = fail
    response = await send("commit_enrollment", user_id=alice.id)
    await hass.async_block_till_done()
    assert response["success"] is not fail
    assert all(path.exists() for path in original_paths)
    assert promoted_path.exists()
    assert entry.options["voice_samples"][1] == original[1]
    assert backend.enrolled_users == {alice.id, bob.id}
    calls = [payload for name, payload in backend.requests if name == "POST /train"]
    assert len(calls) == 1
    assert {item["user"] for item in calls[0]["voice_samples"]} == {alice.id}
    assert len(calls[0]["voice_samples"]) == 6
    if fail:
        assert entry.options["voice_samples"] == original
        assert len(pending_promotions(hass)) == 1
    else:
        assert len(entry.options["voice_samples"][0]["samples"]) == 6
        assert pending_promotions(hass) == []
        assert not (await send("promote_decision", decision_id=ident))["success"]


@pytest.mark.asyncio
async def test_removed_user_pending_media_cleanup(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    assert (await send("promote_decision", decision_id=decision(actual=alice.id)))[
        "success"
    ]
    path = _managed_media_path(hass, pending_promotions(hass)[0]["media_content_id"])
    await async_reconcile_promotions(hass, [entry.options["voice_samples"][1]])
    assert not path.exists()
    assert pending_promotions(hass) == []

@pytest.mark.asyncio
async def test_promotion_bound_and_review_queue_unchanged(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    for i in range(7):
        response = await send("promote_decision", decision_id=decision(actual=alice.id))
        assert response["success"] is (i < 6)
    assert len(pending_promotions(hass)) == 6
    for _ in range(10):
        decision(actual=alice.id)
    assert len(history.review_audio_ids()) == 10
    assert len(pending_promotions(hass)) == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("command,values", [
    ("promote_decision", {"decision_id": "anything"}),
    ("discard_promoted_samples", {"user_id": "anything"}),
])
async def test_promotion_commands_require_admin(hass, promotion_environment, hass_ws_client, hass_read_only_access_token, command, values):
    client = await hass_ws_client(hass, hass_read_only_access_token)
    await client.send_json_auto_id({"type": f"{DOMAIN}/{command}", **values})
    assert (await client.receive_json())["error"]["code"] == "unauthorized"

@pytest.mark.asyncio
async def test_promoted_and_phrase_samples_share_advisory_preview(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment

    async def quality(path, payload, **kwargs):
        assert path == "/enrollment/quality"
        return {"samples": [{"sample_index": i + 1, "assessment": "insufficient_evidence"}
                            for i, _ in enumerate(payload["voice_samples"])]}

    with patch.object(entry.runtime_data, "_async_post", side_effect=quality):
        assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
        await hass.async_block_till_done()
        assert set(hass.data[DOMAIN]["enrollment_quality"][alice.id]["samples"]) == {6}
        await async_stage_pcm_sample(hass, alice.id, 0, b"\x03\x00" * 16000, 16000)
        await hass.async_block_till_done()
        assert set(hass.data[DOMAIN]["enrollment_quality"][alice.id]["samples"]) == {0, 6}
        preview = (await send("status"))["result"]["promotion_previews"][alice.id]
        assert (await send("discard_promoted_samples", user_id=alice.id, confirm=True,
                           confirmation=preview["confirmation"]))["success"]
        await hass.async_block_till_done()
        assert set(hass.data[DOMAIN]["enrollment_quality"][alice.id]["samples"]) == {0}


@pytest.mark.asyncio
async def test_removal_preview_expires_and_confirmed_removal_preserves_other_users(
    hass, promotion_environment
):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    before = (await send("status"))["result"]["removal_previews"][alice.id]
    assert before["managed"] == 5 and before["external"] == 0
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    pending = pending_promotions(hass, alice.id)[0]
    draft = await async_stage_pcm_sample(hass, alice.id, 0, b"\x03\x00" * 16000, 16000)
    paths = [_managed_media_path(hass, row["media_content_id"]) for row in [
        *entry.options["voice_samples"][0]["samples"], pending, draft
    ]]
    other = entry.options["voice_samples"][1]
    stale = await send("remove_profile", user_id=alice.id, confirmation=before["confirmation"])
    assert stale["error"]["code"] == "profile_changed"
    assert backend.enrolled_users == {alice.id, bob.id}
    await hass.auth.async_deactivate_user(alice)
    status = (await send("status"))["result"]
    assert alice.id not in status["backend_profiles"]
    assert status["inactive_profiles"][0]["id"] == alice.id
    assert alice.id not in await entry.runtime_data._eligible_users()
    preview = status["removal_previews"][alice.id]
    assert preview["drafts"] == preview["promoted"] == 1
    assert (await send("remove_profile", user_id=alice.id,
                       confirmation=preview["confirmation"]))["success"]
    assert entry.options["voice_samples"] == [other]
    assert backend.enrolled_users == {bob.id}
    assert not pending_promotions(hass, alice.id)
    assert not staged_samples(hass, alice.id)
    assert all(not path.exists() for path in paths)
    assert all(_managed_media_path(hass, row["media_content_id"]).is_file()
               for row in other["samples"])
    await hass.config_entries.async_reload(entry.entry_id)
    assert backend.enrolled_users == {bob.id}


@pytest.mark.asyncio
async def test_committed_clip_cannot_change_identity_silently(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    assert (await send("commit_enrollment", user_id=alice.id))["success"]
    result = await send("review_feedback", decision_id=ident,
                        feedback="missed_speaker", actual_user_id=bob.id)
    assert result["error"]["code"] == "promotion_conflict"
    assert "recording 6" in result["error"]["message"]
    assert history.decision(ident)["actual_user_id"] == alice.id


@pytest.mark.asyncio
async def test_revision_conflict_requires_fresh_confirmation(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    backend.revisions[alice.id] = "b" * 32
    assert await hass.config_entries.async_reload(entry.entry_id)
    status = (await send("status"))["result"]
    assert set(status["backend_profiles"]) == {bob.id}
    assert alice.id not in await entry.runtime_data._eligible_users()
    assert not (await send("commit_enrollment", user_id=alice.id, replace_backend="stale"))["success"]
    assert not any(name == "POST /train" for name, _ in backend.requests)
    result = await send("commit_enrollment", user_id=alice.id,
                        replace_backend=status["profile_conflicts"][alice.id])
    assert result["success"], result
    assert backend.revisions[alice.id] != "b" * 32
    assert not entry.runtime_data.conflicts
    assert alice.id in await entry.runtime_data._eligible_users()


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before_post", "after_commit", "before_save"])
async def test_interrupted_promotion_recovers_one_commit(hass, promotion_environment, when):
    from custom_components.speaker_recognition.profile_state import mark_change

    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    pending = pending_promotions(hass, alice.id)[0]
    old = entry.options["voice_samples"][0]
    changed = {**old, "samples": [*old["samples"], {k: v for k, v in pending.items() if k != "user"}]}
    options = mark_change({"voice_samples": [changed, entry.options["voice_samples"][1]]}, alice.id)
    state = entry.runtime_data.profiles
    state.change = options["profile_change"]
    assert await hass.config_entries.async_unload(entry.entry_id)
    if when != "before_save":
        hass.config_entries.async_update_entry(entry, options=options)
    if when != "before_post":
        item = state.begin(changed, backend.revisions[alice.id])
        await state.save()
        backend.revisions[alice.id] = item["id"]
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.options["voice_samples"][0] == changed
    assert not pending_promotions(hass)
    assert entry.runtime_data.profiles.confirmed[alice.id]["row"] == changed
    assert not entry.runtime_data.profiles.pending
    assert "profile_change" not in entry.options
    calls = [body for name, body in backend.requests if name == "POST /train"]
    assert len(calls) == int(when == "before_post")
    assert backend.revisions[alice.id] == options["profile_change"]["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt", ["pending", "confirmed", "legacy"])
async def test_offline_recovery_protects_training_media(hass, promotion_environment, receipt):
    """A crash can persist the new profile journal before HA flushes its options."""
    from homeassistant.config_entries import ConfigEntryState

    from custom_components.speaker_recognition.profile_state import mark_change
    from custom_components.speaker_recognition.recognition import RecognitionBackendUnavailable

    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    queued = pending_promotions(hass, alice.id)[0]
    samples = []
    for i in range(5):
        take = await async_stage_pcm_sample(hass, alice.id, i, bytes([10 + i, 0]) * 16000, 16000)
        samples.append({"media_content_id": take["media_content_id"]})
    samples.append({k: v for k, v in queued.items() if k != "user"})
    changed = {"user": alice.id, "samples": samples}
    paths = [_managed_media_path(hass, item["media_content_id"]) for item in samples]
    state = entry.runtime_data.profiles
    state.change = mark_change(dict(entry.options), alice.id)["profile_change"]
    assert await hass.config_entries.async_unload(entry.entry_id)
    item = state.begin(changed, backend.revisions[alice.id])
    backend.revisions[alice.id] = item["id"]
    if receipt != "pending":
        state.finish(alice.id, item["id"])
        if receipt == "legacy":
            state.confirmed[alice.id].pop("generation")
    await state.save()

    # Even before entry setup, a stale draft must not be disposable.
    result = await send("discard_staged_samples", user_id=alice.id)
    assert result["error"]["code"] == "discard_failed"
    with patch("custom_components.speaker_recognition.async_initialize_recognition",
               side_effect=RecognitionBackendUnavailable("offline")):
        assert not await hass.config_entries.async_setup(entry.entry_id)
    assert entry.state is ConfigEntryState.SETUP_RETRY
    assert changed not in entry.options["voice_samples"]
    status = (await send("status"))["result"]
    result = await send("discard_staged_samples", user_id=alice.id,
                        draft_confirmation=status["draft_confirmations"][alice.id])
    assert result["error"]["code"] == "discard_failed"
    with pytest.raises(ValueError, match="recovery"):
        await async_stage_pcm_sample(hass, alice.id, 0, bytes(32000), 16000)
    result = await send("discard_promoted_samples", user_id=alice.id, decision_id=ident, confirm=True)
    assert result["error"]["code"] == "discard_failed"
    assert (await send("delete_local_data", confirm=True))["error"]["code"] == "profile_busy"
    assert len(staged_samples(hass, alice.id)) == 5
    assert pending_promotions(hass, alice.id) == [queued]

    # A different voice can still record and delete, even during the outage.
    await async_stage_pcm_sample(hass, bob.id, 0, bytes(32000), 16000)
    assert (await send("discard_staged_samples", user_id=bob.id))["success"]
    assert await hass.config_entries.async_reload(entry.entry_id)
    assert changed in entry.options["voice_samples"]
    assert not pending_promotions(hass, alice.id)
    assert not staged_samples(hass, alice.id)
    assert not any(name == "POST /train" for name, _ in backend.requests)
    for path in paths:
        assert await hass.async_add_executor_job(path.is_file)
    await async_stage_pcm_sample(hass, alice.id, 0, bytes(32000), 16000)
    assert (await send("discard_staged_samples", user_id=alice.id))["success"]


@pytest.mark.asyncio
async def test_lost_reply_is_checked_against_backend_revision(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    runtime = entry.runtime_data
    original = runtime._async_post

    async def drop(path, payload, **kwargs):
        response = await original(path, payload, **kwargs)
        if path == "/train":
            raise OSError("the reply was lost")
        return response

    with patch.object(runtime, "_async_post", side_effect=drop):
        result = await send("commit_enrollment", user_id=alice.id)
    assert result["result"]["committed"], result
    assert entry.runtime_data.profiles.confirmed[alice.id]["revision"] == backend.revisions[alice.id]
    assert len(entry.options["voice_samples"][0]["samples"]) == 6
    assert not pending_promotions(hass)
    assert sum(name == "POST /train" for name, _ in backend.requests) == 1


@pytest.mark.asyncio
async def test_review_clear_never_removes_explicit_training_copy(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    pending = pending_promotions(hass, alice.id)
    assert (await send("clear_review_audio", confirm=True))["result"]["removed"] == 1
    assert history.review_audio_for_decision(ident) is None
    assert pending_promotions(hass, alice.id) == pending
    assert _managed_media_path(hass, pending[0]["media_content_id"]).is_file()
    assert (await send("commit_enrollment", user_id=alice.id))["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before_sync", "after_sync", "before_config_write"])
async def test_removal_recovers_local_files_and_unchanged_remote(hass, promotion_environment, when):
    from custom_components.speaker_recognition.profile_state import mark_change, fingerprint

    alice, bob, entry, backend, history, decision, send = promotion_environment
    old, retained = entry.options["voice_samples"]
    wavs = [_managed_media_path(hass, i["media_content_id"]) for i in old["samples"]]
    other = _managed_media_path(hass, retained["samples"][0]["media_content_id"])
    options = mark_change({"voice_samples": [retained]}, alice.id)
    change = options["profile_change"]
    change["remove"] = fingerprint(old)
    state = entry.runtime_data.profiles
    state.change = change
    assert await hass.config_entries.async_unload(entry.entry_id)
    if when != "before_config_write":
        hass.config_entries.async_update_entry(entry, options=options)
    if when != "before_sync":
        state.removal(alice.id, None)
        await state.save()
        backend.enrolled_users.remove(alice.id)
        backend.revisions.pop(alice.id)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    for path in wavs:
        assert not await hass.async_add_executor_job(path.exists)
    assert await hass.async_add_executor_job(other.exists)
    assert backend.enrolled_users == {bob.id}
    assert entry.options["voice_samples"] == [retained]
    assert not entry.runtime_data.profiles.cleanup
    status = (await send("status"))["result"]
    assert status["training_receipts"][change["id"]] == "removed"
    assert not any(name == "POST /train" for name, _ in backend.requests)


@pytest.mark.asyncio
async def test_removing_last_user_does_not_restore_it_on_reload(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    for user in (alice, bob):
        preview = (await send("status"))["result"]["removal_previews"][user.id]
        response = await send("remove_profile", user_id=user.id, confirmation=preview["confirmation"])
        assert response["result"]["removed"]
    assert not backend.enrolled_users
    assert not entry.options["voice_samples"]
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert not backend.enrolled_users and not entry.runtime_data.configured_users
    assert sum(name == "POST /profiles/sync" for name, _ in backend.requests) == 2


@pytest.mark.asyncio
async def test_panel_test_does_not_consume_a_live_trial(hass, promotion_environment):
    from custom_components.speaker_recognition import live_evaluation
    from custom_components.speaker_recognition.recognition import SpeakerRecognition

    alice, bob, entry, backend, history, decision, send = promotion_environment
    item = entry.options["voice_samples"][0]["samples"][0]
    wav = _managed_media_path(hass, item["media_content_id"])
    data = base64.b64encode(await hass.async_add_executor_job(wav.read_bytes)).decode()
    with patch.object(live_evaluation, "get_live_model_evaluation") as evaluation, patch.object(
        SpeakerRecognition, "async_recognize", return_value=None
    ) as recognize:
        result = await send("test_sample", wav_base64=data)
    assert result["result"]["available"] is False
    recognize.assert_awaited_once()
    evaluation.assert_not_called()


@pytest.mark.asyncio
async def test_panel_test_reports_busy_and_measured_scores_without_enrollment(
    hass, promotion_environment
):
    from aiohttp import ClientError

    alice, bob, entry, _backend, _history, _decision, send = promotion_environment
    wav = _managed_media_path(hass, entry.options["voice_samples"][0]["samples"][0]["media_content_id"])
    data = base64.b64encode(await hass.async_add_executor_job(wav.read_bytes)).decode()
    runtime = entry.runtime_data
    busy = ClientError("private backend response")
    busy.status = 503
    with patch.object(runtime, "_async_post", side_effect=busy):
        response = await send("test_sample", wav_base64=data)
    assert response["result"] == {"available": False, "recognition_reason": "queue_busy"}
    success = {
        "user_id": alice.id, "candidate_user_id": alice.id,
        "all_scores": {alice.id: .9, bob.id: .4}, "accepted": True, "confidence": .9,
        "similarity": .9, "margin": .5, "engine_id": runtime.engine_id,
        "acceptance_thresholds": runtime.acceptance_thresholds or runtime.backend_policy,
        "processing_seconds": .04, "queue_seconds": .003, "scoring_seconds": .001,
    }
    with patch.object(runtime, "_async_post", return_value=success):
        response = await send("test_sample", wav_base64=data)
    result = response["result"]
    assert result["available"] and result["user_id"] == alice.id
    assert result["profile_signature"] == runtime.profile_signature({alice.id, bob.id})
    assert result["backend_thresholds"] == success["acceptance_thresholds"]
    assert result["backend_processing_seconds"] == .04
    assert result["queue_seconds"] == .003
    assert not staged_samples(hass, alice.id)
    assert not pending_promotions(hass)


@pytest.mark.asyncio
@pytest.mark.parametrize("turn", ["current", "changed", "authenticated", "pending"])
async def test_conversation_checks_current_revision_before_applying_identity(
    hass, promotion_environment, turn
):
    from dataclasses import replace
    from custom_components.speaker_recognition.correlation import set_correlated_recognition
    from tests_real_ha.test_conversation_proxy_identity import (
        _proxy_entity, _input, _recognition, FakeSourceAgent,
    )

    alice, bob, entry, backend, history, decision, send = promotion_environment
    source = FakeSourceAgent()
    proxy = _proxy_entity(hass, entry)
    runtime = entry.runtime_data
    signature = runtime.profile_signature({alice.id, bob.id})
    set_correlated_recognition(replace(_recognition(alice.id), profile_signature=signature))
    if turn == "changed":
        runtime._revisions[alice.id] = "b" * 32
    if turn == "pending":
        runtime.profiles.begin(entry.options["voice_samples"][0], backend.revisions[alice.id])
    incoming = bob.id if turn == "authenticated" else None
    with patch(
        "custom_components.speaker_recognition.conversation.conversation.async_get_agent",
        return_value=source,
    ):
        await proxy.async_process(_input(user_id=incoming))
    assert source.received.context.user_id == (alice.id if turn == "current" else incoming)
    row = history.recent()[0]
    assert row["identity_applied"] is (True if turn == "current" else None)
    assert row["identity_blocked_reason"] == (
        "stale_profile" if turn in ("changed", "pending") else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_explicit_retrain_same_paths_runs_once(hass, promotion_environment, restart):
    """External media can change in place without a change to the selected paths."""
    from custom_components.speaker_recognition.profile_state import mark_change

    alice, bob, entry, backend, history, decision, send = promotion_environment
    options = mark_change(dict(entry.options), alice.id)
    operation = options["profile_change"]["id"]
    if restart:
        assert await hass.config_entries.async_unload(entry.entry_id)
    hass.config_entries.async_update_entry(entry, options=options)
    if restart:
        assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert backend.revisions[alice.id] == operation
    assert "profile_change" not in entry.options
    assert await hass.config_entries.async_reload(entry.entry_id)
    assert [body["transaction"]["operation_id"] for name, body in backend.requests
            if name == "POST /train"] == [operation]
    assert (await send("status"))["result"]["training_receipts"][operation] == "trained"


@pytest.mark.asyncio
async def test_reconfirm_supersedes_stale_pending_operation(hass, promotion_environment):
    """An interrupted update cannot keep replaying its old precondition after approval."""
    alice, bob, entry, backend, history, decision, send = promotion_environment
    state = entry.runtime_data.profiles
    old = state.begin(entry.options["voice_samples"][0], backend.revisions[alice.id])
    await state.save()
    backend.revisions[alice.id] = "e" * 32
    assert await hass.config_entries.async_reload(entry.entry_id)
    status = (await send("status"))["result"]
    assert set(status["backend_profiles"]) == {bob.id}
    reply = await send("commit_enrollment", user_id=alice.id,
                       replace_backend=status["profile_conflicts"][alice.id])
    assert reply["success"], reply
    calls = [body["transaction"] for name, body in backend.requests if name == "POST /train"]
    assert len(calls) == 1
    assert calls[0]["expected_revision"] == "e" * 32
    assert calls[0]["operation_id"] != old["id"]
    assert not entry.runtime_data.profiles.pending
    assert not entry.runtime_data.conflicts


@pytest.mark.asyncio
async def test_silent_store_failure_does_not_send_training(hass, promotion_environment):
    """HA Store may swallow a write error. Preserve the draft and active voice."""
    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    original = entry.options["voice_samples"][0]
    store = entry.runtime_data.profiles.store
    with patch.object(type(store), "async_save", return_value=None):
        response = await send("commit_enrollment", user_id=alice.id)
    assert response["error"]["code"] == "training_failed"
    assert "storage" in response["error"]["message"]
    assert not any(name == "POST /train" for name, _ in backend.requests)
    await hass.async_block_till_done()
    assert entry.options["voice_samples"][0] == original
    assert pending_promotions(hass, alice.id)
    assert (await send("commit_enrollment", user_id=alice.id))["success"]


@pytest.mark.asyncio
async def test_unwritten_retake_keeps_previous_draft_and_media(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    before = await async_stage_pcm_sample(hass, alice.id, 0, bytes(32000), 16000)
    state = hass.data[DOMAIN]
    store = state["enrollment_draft_store"]
    directory = _managed_media_path(hass, before["media_content_id"]).parent
    original_files = await hass.async_add_executor_job(lambda: set(directory.glob("*.wav")))
    with patch.object(type(store), "async_save", return_value=None):
        with pytest.raises(OSError, match="recording draft"):
            await async_stage_pcm_sample(hass, alice.id, 0, bytes(16000), 16000)
    state.pop("enrollment_draft_store")
    await async_setup_enrollment_drafts(hass)
    item = staged_samples(hass, alice.id)[0]
    assert item["media_content_id"] == before["media_content_id"]
    assert await hass.async_add_executor_job(_managed_media_path(hass, item["media_content_id"]).is_file)
    assert await hass.async_add_executor_job(lambda: set(directory.glob("*.wav"))) == original_files


@pytest.mark.asyncio
async def test_unwritten_promotion_is_recoverable(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    store = hass.data[DOMAIN]["promotion_store"]
    with patch.object(type(store), "async_save", return_value=None):
        result = await send("promote_decision", decision_id=ident)
    assert result["error"]["code"] == "promotion_failed"
    assert not pending_promotions(hass)
    assert (await send("promote_decision", decision_id=ident))["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["reject", "conflict", "lost_profile"])
async def test_restart_keeps_replacement_draft_until_confirmed(hass, promotion_environment, outcome):
    """Keep the original WAV even after the 24-hour orphan cleanup grace period."""
    import os
    from custom_components.speaker_recognition.profile_state import mark_change

    alice, bob, entry, backend, history, decision, send = promotion_environment
    original, other = entry.options["voice_samples"]
    media_id = original["samples"][2]["media_content_id"]
    path = _managed_media_path(hass, media_id)
    await hass.async_add_executor_job(os.utime, path, (1, 1))
    replacement = await async_stage_pcm_sample(
        hass, alice.id, 0, bytes(32000), 16000,
        replacement={"media_content_id": media_id, "index": 2},
    )
    desired = {**original, "samples": list(original["samples"])}
    desired["samples"][2] = {"media_content_id": replacement["media_content_id"]}
    options = mark_change({"voice_samples": [desired, other]}, alice.id, required_sample=3)
    state = entry.runtime_data.profiles
    state.change = options["profile_change"]
    state.begin(desired, backend.revisions[alice.id])
    await state.save()
    assert await hass.config_entries.async_unload(entry.entry_id)
    hass.config_entries.async_update_entry(entry, options=options)
    if outcome == "conflict":
        backend.revisions[alice.id] = "d" * 32
    else:
        backend.fail_training = True
        if outcome == "lost_profile":
            backend.revisions.pop(alice.id)
            backend.enrolled_users.remove(alice.id)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    status = (await send("status"))["result"]
    assert status["replacement_drafts"][alice.id] == 2
    assert await hass.async_add_executor_job(path.is_file)
    assert bob.id in status["backend_profiles"]
    if outcome == "conflict":
        assert alice.id in status["profile_conflicts"]
        assert not any(name == "POST /train" for name, _ in backend.requests)
    else:
        assert "rejected" in status["training_errors"][alice.id]
        assert status["training_status"]["state"] == "failed"
    if outcome == "reject":
        assert alice.id in status["backend_profiles"]
        assert entry.options["voice_samples"][0] == original
    else:
        assert alice.id not in status["backend_profiles"]
    # The pending draft must still target the original recording on retry.
    backend.fail_training = False
    confirmation = status["profile_conflicts"].get(alice.id)
    kwargs = {"replace_backend": confirmation} if confirmation else {}
    result = await send("commit_enrollment", user_id=alice.id, **kwargs)
    assert result["success"], result
    assert entry.options["voice_samples"][0] == desired
    assert not staged_samples(hass, alice.id)
    assert not await hass.async_add_executor_job(path.exists)
    assert backend.requests[-1][0] == "GET /health"


@pytest.mark.asyncio
async def test_deleted_account_with_only_a_draft_can_be_cleaned_up(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    former = await hass.auth.async_create_user("Former")
    staged = await async_stage_pcm_sample(hass, former.id, 0, bytes(32000), 16000)
    path = _managed_media_path(hass, staged["media_content_id"])
    await hass.auth.async_remove_user(former)
    status = (await send("status"))["result"]
    assert status["inactive_drafts"] == [{"id": former.id, "name": "Deleted account", "count": 1}]
    assert former.id not in status["removal_previews"]
    assert (await send("discard_staged_samples", user_id=former.id))["result"]["discarded"] == 1
    assert not await hass.async_add_executor_job(path.exists)
    assert not (await send("status"))["result"]["inactive_drafts"]
    assert not any(name.startswith("POST") for name, _ in backend.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["missing", "changed", "busy"])
async def test_live_roster_conflict_is_coalesced_without_blocking_assist(hass, promotion_environment, event):
    import asyncio
    from aiohttp import ClientResponseError

    alice, bob, entry, backend, history, decision, send = promotion_environment
    runtime = entry.runtime_data
    backend.requests.clear()
    if event == "missing":
        backend.enrolled_users.remove(alice.id)
        backend.revisions.pop(alice.id)
    elif event == "changed":
        backend.revisions[alice.id] = "c" * 32

    started = asyncio.Event()
    calls = 0

    async def stale(path, payload):
        nonlocal calls
        calls += 1
        if calls == 2:
            started.set()
        await asyncio.wait_for(started.wait(), timeout=1)
        raise ClientResponseError(None, (), status=503 if event == "busy" else 409)

    lock = hass.data[DOMAIN].setdefault("main_update_lock", asyncio.Lock())
    async with lock, asyncio.timeout(3):
        with patch.object(runtime, "_async_post", side_effect=stale):
            assert await asyncio.gather(runtime.async_recognize(bytes(64)),
                                        runtime.async_recognize(bytes(64))) == [None, None]
        assert not backend.requests
        if event != "busy":
            assert not await runtime._eligible_users()
    await hass.async_block_till_done()
    if event == "busy":
        assert not backend.requests
        assert entry.runtime_data is runtime
        assert alice.id in await runtime._eligible_users()
        return
    assert entry.runtime_data is not runtime
    assert sum(name == "GET /health" for name, _ in backend.requests) == 1
    calls = [body for name, body in backend.requests if name == "POST /train"]
    status = (await send("status"))["result"]
    assert bob.id in status["backend_profiles"]
    if event == "missing":
        assert len(calls) == 1
        assert calls[0]["transaction"]["expected_revision"] is None
        assert alice.id in status["backend_profiles"]
    else:
        assert not calls
        assert alice.id in status["profile_conflicts"]
        assert alice.id not in status["backend_profiles"]


@pytest.mark.asyncio
async def test_changed_remote_profile_gets_no_draft_preview_or_health_report(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    backend.revisions[alice.id] = "d" * 32
    assert await hass.config_entries.async_reload(entry.entry_id)
    runtime = entry.runtime_data
    with patch.object(runtime, "_async_post") as post:
        await async_stage_pcm_sample(hass, alice.id, 0, bytes(16000), 16000)
        await hass.async_block_till_done()
        post.assert_not_awaited()
    rows = [{"user_id": alice.id}, {"user_id": bob.id, "nearest_user_id": alice.id}]
    with patch.object(runtime, "_async_get", return_value={"profiles": rows}):
        result = await send("profile_health")
        assert result["success"], result
        profiles = result["result"]["profiles"]
        assert [row["user_id"] for row in profiles] == [bob.id]
        assert profiles[0]["nearest_user_id"] is None


@pytest.mark.asyncio
async def test_training_json_encoding_runs_outside_the_ha_loop(hass, promotion_environment, monkeypatch):
    import threading
    from custom_components.speaker_recognition import recognition
    from custom_components.speaker_recognition.profile_state import mark_change

    alice, bob, entry, backend, history, decision, send = promotion_environment
    thread = threading.get_ident()
    calls = []
    encode = recognition._training_json

    def checked(payload):
        calls.append(threading.get_ident())
        return encode(payload)

    monkeypatch.setattr(recognition, "_training_json", checked)
    options = mark_change(dict(entry.options), alice.id)
    hass.config_entries.async_update_entry(entry, options=options)
    await hass.async_block_till_done()
    assert len(calls) == 1 and calls[0] != thread
    assert backend.revisions[alice.id] == options["profile_change"]["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_original_label_stays_protected_until_replacement_is_confirmed(
    hass, hass_ws_client, promotion_environment, fail
):
    """Another panel can edit feedback while a replacement is awaiting HTTP."""
    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    assert (await send("commit_enrollment", user_id=alice.id))["success"]
    current = entry.runtime_data.profiles.confirmed[alice.id]["row"]["samples"]
    assert current[5]["decision_id"] == ident
    await async_stage_pcm_sample(
        hass, alice.id, 0, b"\x03\x00" * 16000, 16000,
        replacement={"index": 5, "media_content_id": current[5]["media_content_id"]},
    )
    other = await hass_ws_client(hass)
    runtime = entry.runtime_data
    original = runtime._async_post
    attempted = []

    async def relabel():
        await other.send_json_auto_id({
            "type": f"{DOMAIN}/review_feedback", "decision_id": ident,
            "feedback": "missed_speaker", "actual_user_id": bob.id,
        })
        return await other.receive_json()

    async def while_training(path, *args, **kwargs):
        if path == "/train":
            attempted.append(await relabel())
        return await original(path, *args, **kwargs)

    backend.fail_training = fail
    with patch.object(runtime, "_async_post", side_effect=while_training):
        result = await send("commit_enrollment", user_id=alice.id)
    await hass.async_block_till_done()
    assert result["success"] is not fail
    assert len(attempted) == 1
    assert attempted[0].get("error", {}).get("code") == "promotion_conflict"
    assert history.decision(ident)["actual_user_id"] == alice.id
    assert (await relabel())["success"] is not fail


@pytest.mark.asyncio
async def test_interrupted_local_only_removal_never_deletes_the_remote(hass, promotion_environment):
    """The preview only authorized local cleanup, even if an old revision reappears."""
    from custom_components.speaker_recognition.profile_state import mark_change, fingerprint

    alice, bob, entry, backend, history, decision, send = promotion_environment
    old, retained = entry.options["voice_samples"]
    original = backend.revisions[alice.id]
    backend.revisions[alice.id] = "c" * 32
    assert await hass.config_entries.async_reload(entry.entry_id)
    status = (await send("status"))["result"]
    assert not status["removal_previews"][alice.id]["paired"]
    options = mark_change({"voice_samples": [retained]}, alice.id)
    options["profile_change"].update(remove=fingerprint(old), local_only=True, cleanup=old)
    assert await hass.config_entries.async_unload(entry.entry_id)
    hass.config_entries.async_update_entry(entry, options=options)
    backend.revisions[alice.id] = original
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.runtime_data.configured_users == {bob.id}
    assert backend.enrolled_users == {alice.id, bob.id}
    assert not any(name == "POST /profiles/sync" for name, _ in backend.requests)
    for sample in old["samples"]:
        path = _managed_media_path(hass, sample["media_content_id"])
        assert not await hass.async_add_executor_job(path.exists)


@pytest.mark.asyncio
async def test_second_panel_cannot_switch_connection_mid_commit(
    hass, hass_ws_client, promotion_environment,
):
    """The notification listener and its waiter must refer to the same backend."""
    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    other = await hass_ws_client(hass)
    runtime = entry.runtime_data
    original = runtime._async_post
    attempted = []

    async def during_training(path, *args, **kwargs):
        if path == "/train":
            await other.send_json_auto_id({
                "type": f"{DOMAIN}/update_settings", "entry_id": entry.entry_id,
                "backend_url": backend.url + "/", "acceptance_thresholds": {
                    "min_similarity": .59, "min_margin": .10,
                },
            })
            attempted.append(await other.receive_json())
        return await original(path, *args, **kwargs)

    with patch.object(runtime, "_async_post", side_effect=during_training):
        response = await send("commit_enrollment", user_id=alice.id)
    await hass.async_block_till_done()
    assert attempted[0].get("error", {}).get("code") == "commit_in_progress"
    assert response["result"]["committed"]
    assert entry.runtime_data.profiles.confirmed[alice.id]["id"] == backend.revisions[alice.id]
    assert not hass.data[DOMAIN].get("enrollment_commit_waiters")
    assert (await send("update_settings", entry_id=entry.entry_id,
                       backend_url=backend.url))["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["commit_enrollment", "remove_profile"])
async def test_connection_change_before_listener_cannot_target_the_old_runtime(
    hass, promotion_environment, operation,
):
    """Simulate a just-saved URL or credential while the old entry is still loaded."""
    alice, bob, entry, backend, history, decision, send = promotion_environment
    if operation == "commit_enrollment":
        ident = decision(actual=alice.id)
        assert (await send("promote_decision", decision_id=ident))["success"]
        values = {}
    else:
        status = (await send("status"))["result"]
        values = {"confirmation": status["removal_previews"][alice.id]["confirmation"]}
    backend.requests.clear()
    with patch.object(entry.runtime_data, "_api_token", "obsolete"):
        result = await send(operation, user_id=alice.id, **values)
    assert result.get("error", {}).get("code") == "not_ready"
    assert not [path for path, _ in backend.requests if path.startswith("POST ")]
    assert not hass.data[DOMAIN].get("enrollment_commit_waiters")
    assert len(entry.options["voice_samples"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before_write", "after_write"])
async def test_cancelled_training_listener_releases_waiter_and_reconciles_once(
    hass, promotion_environment, when,
):
    """Cancel the actual config-entry listener with a live sidebar waiting."""
    import asyncio

    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    runtime = entry.runtime_data
    original = runtime._async_post
    interrupted = asyncio.Event()
    operation = None

    async def cancel(path, payload, **kwargs):
        nonlocal operation
        if path != "/train":
            return await original(path, payload, **kwargs)
        operation = payload["transaction"]["operation_id"]
        if when == "after_write":
            await original(path, payload, **kwargs)
        interrupted.set()
        raise asyncio.CancelledError

    with patch.object(runtime, "_async_post", side_effect=cancel):
        task = asyncio.create_task(send("commit_enrollment", user_id=alice.id))
        try:
            async with asyncio.timeout(5):
                await interrupted.wait()
                async with hass.data[DOMAIN]["main_update_lock"]:
                    waiters = hass.data[DOMAIN]["enrollment_commit_waiters"]
                    assert all(item.done() for item in waiters.values())
        finally:
            # Release a failed assertion without waiting for the UI's 30s poll.
            for waiter in list(hass.data[DOMAIN].get("enrollment_commit_waiters", {}).values()):
                if not waiter.done():
                    waiter.set_result(None)
            response = await task

    await hass.async_block_till_done()
    assert response["result"]["pending"]
    assert response["result"]["operation_id"] == operation
    assert entry.runtime_data is not runtime
    assert entry.runtime_data.profiles.confirmed[alice.id]["id"] == operation
    assert backend.revisions[alice.id] == operation
    assert sum(name == "POST /train" for name, _ in backend.requests) == 1
    assert not pending_promotions(hass)
    status = (await send("status"))["result"]
    assert status["training_receipts"][operation] == "trained"
    assert status["training_status"]["state"] == "ready"


@pytest.mark.asyncio
async def test_another_revision_during_reload_is_not_reported_as_active(
    hass, promotion_environment,
):
    """The backend acknowledged the POST but a different revision now wins."""
    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    runtime = entry.runtime_data
    original = runtime._async_post
    operation = None

    async def replace_after_commit(path, payload, **kwargs):
        nonlocal operation
        response = await original(path, payload, **kwargs)
        if path == "/train":
            operation = payload["transaction"]["operation_id"]
            backend.revisions[alice.id] = "c" * 32
        return response

    with patch.object(runtime, "_async_post", side_effect=replace_after_commit):
        result = await send("commit_enrollment", user_id=alice.id)
    status = (await send("status"))["result"]
    assert alice.id in status["profile_conflicts"]
    assert alice.id not in status["backend_profiles"]
    assert operation not in status["training_receipts"]
    assert not result["success"]
    assert "changed" in result["error"]["message"]
    assert status["training_status"]["state"] == "failed"
    assert status["training_status"]["operation_id"] == operation


@pytest.mark.asyncio
@pytest.mark.parametrize("final_action", ["update", "remove"])
@pytest.mark.parametrize("stale_marker", [False, True])
async def test_multiple_profile_edits_before_delayed_config_save(
    hass, promotion_environment, final_action, stale_marker
):
    """The journal can be several edits ahead of HA's on-disk options."""
    from custom_components.speaker_recognition.profile_state import mark_change

    alice, bob, entry, backend, history, decision, send = promotion_environment
    original = dict(entry.options)
    # Model an earlier native edit that reached HA's config store before
    # its listener ran, or the even earlier unmarked version of the row.
    first = mark_change(original, alice.id)
    hass.config_entries.async_update_entry(entry, options=first)
    await hass.async_block_till_done()
    for _ in range(2):
        ident = decision(actual=alice.id)
        assert (await send("promote_decision", decision_id=ident))["success"]
        assert (await send("commit_enrollment", user_id=alice.id))["success"]
    if final_action == "remove":
        preview = (await send("status"))["result"]["removal_previews"][alice.id]
        assert (await send("remove_profile", user_id=alice.id, confirmation=preview["confirmation"]))["success"]
    expected = dict(entry.options)
    revisions = dict(backend.revisions)
    assert await hass.config_entries.async_unload(entry.entry_id)
    hass.config_entries.async_update_entry(entry, options=first if stale_marker else original)
    backend.requests.clear()
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.options["voice_samples"] == expected["voice_samples"]
    assert entry.runtime_data.configured_users == set(revisions)
    assert backend.revisions == revisions
    assert not any(name == "POST /train" for name, _ in backend.requests)
    assert "profile_change" not in entry.options
    # A subsequent intentional enrollment must still be honored.
    change = mark_change(dict(entry.options), bob.id)
    hass.config_entries.async_update_entry(entry, options=change)
    await hass.async_block_till_done()
    assert backend.revisions[bob.id] == change["profile_change"]["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["discard", "remove", "retake", "offline"])
async def test_failed_audio_deletion_is_reported_and_retried_after_restart(
    hass, promotion_environment, operation
):
    """Locked draft and promoted WAVs must never become untracked files."""
    from pathlib import Path

    alice, bob, entry, backend, history, decision, send = promotion_environment
    before = await async_stage_pcm_sample(hass, alice.id, 0, bytes(32000), 16000)
    blocked = {_managed_media_path(hass, before["media_content_id"])}
    if operation != "retake":
        assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
        blocked.add(_managed_media_path(hass, pending_promotions(hass)[0]["media_content_id"]))
    original_unlink = Path.unlink

    def busy(path, *args, **kwargs):
        if path in blocked and operation != "offline":
            raise PermissionError("test file in use")
        return original_unlink(path, *args, **kwargs)

    with patch.object(Path, "unlink", busy):
        if operation in ("discard", "offline"):
            roots = hass.config.media_dirs
            if operation == "offline":
                hass.config.media_dirs = {}
            assert (await send("discard_staged_samples", user_id=alice.id))["success"]
            ident = pending_promotions(hass)[0]["decision_id"]
            assert (await send("discard_promoted_samples", user_id=alice.id,
                               decision_id=ident, confirm=True))["success"]
            hass.config.media_dirs = roots
        elif operation == "retake":
            fresh = await async_stage_pcm_sample(hass, alice.id, 0, bytes(16000), 16000)
        else:
            preview = (await send("status"))["result"]["removal_previews"][alice.id]
            assert (await send("remove_profile", user_id=alice.id, confirmation=preview["confirmation"]))["success"]
        status = (await send("status"))["result"]
        assert status["media_cleanup_pending"]
        assert not pending_promotions(hass, alice.id)
        assert bool(staged_samples(hass, alice.id)) == (operation == "retake")
        for path in blocked:
            assert await hass.async_add_executor_job(path.is_file)
    # Reload both private HA stores. The on-disk queue must be sufficient.
    for key in ("enrollment_draft_store", "promotion_store"):
        hass.data[DOMAIN].pop(key)
        hass.data[DOMAIN].pop(key + "_cleanup", None)
    await async_setup_enrollment_drafts(hass)
    await async_setup_promotions(hass)
    assert await hass.config_entries.async_reload(entry.entry_id)
    for path in blocked:
        assert not await hass.async_add_executor_job(path.exists)
    if operation == "retake":
        current = _managed_media_path(hass, fresh["media_content_id"])
        assert await hass.async_add_executor_job(current.is_file)
    assert not (await send("status"))["result"]["media_cleanup_pending"]
    assert bob.id in entry.runtime_data.enrolled_users


@pytest.mark.asyncio
async def test_failed_flush_removes_only_the_new_audio(hass, tmp_path):
    """The new file must not survive a failed flush or replace existing media."""
    from custom_components.speaker_recognition.enrollment import _write_wav

    path = tmp_path / "take.wav"
    with patch("os.fsync", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            await hass.async_add_executor_job(_write_wav, path, bytes(16000), 16000)
    assert not await hass.async_add_executor_job(path.exists)
    await hass.async_add_executor_job(path.write_bytes, b"prior take")
    with pytest.raises(FileExistsError):
        await hass.async_add_executor_job(_write_wav, path, bytes(16000), 16000)
    assert await hass.async_add_executor_job(path.read_bytes) == b"prior take"


@pytest.mark.asyncio
async def test_failed_promotion_never_deletes_an_existing_file(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    source = entry.options["voice_samples"][0]["samples"][0]["media_content_id"]
    path = _managed_media_path(hass, source)
    previous = await hass.async_add_executor_job(path.read_bytes)
    with patch("custom_components.speaker_recognition.promotions._sample_location",
               return_value=(path, source)):
        result = await send("promote_decision", decision_id=decision(actual=alice.id))
    assert result["error"]["code"] == "promotion_failed"
    assert not pending_promotions(hass)
    assert await hass.async_add_executor_job(path.read_bytes) == previous


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["promotion", "draft"])
async def test_saved_recording_survives_transient_verification_error(
    hass, promotion_environment, operation
):
    """One failed verification read must not undo an acknowledged disk write."""
    alice, bob, entry, backend, history, decision, send = promotion_environment
    data = hass.data[DOMAIN]
    key = "promotion_store" if operation == "promotion" else "enrollment_draft_store"
    store = data[key]
    original = type(store).async_load
    failed = False

    async def read(current):
        nonlocal failed
        if current is store and not failed:
            failed = True
            raise OSError("transient read failure")
        return await original(current)

    with patch.object(type(store), "async_load", read):
        if operation == "promotion":
            result = await send("promote_decision", decision_id=decision(actual=alice.id))
            assert result["success"]
        else:
            await async_stage_pcm_sample(hass, alice.id, 0, bytes(16000), 16000)
    assert failed
    data.pop(key)
    if operation == "promotion":
        await async_setup_promotions(hass)
        item = pending_promotions(hass, alice.id)[0]
    else:
        await async_setup_enrollment_drafts(hass)
        item = staged_samples(hass, alice.id)[0]
    assert await hass.async_add_executor_job(_managed_media_path(hass, item["media_content_id"]).is_file)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["profile", "draft", "retention"])
async def test_shutdown_cannot_acknowledge_unflushed_storage(
    hass, promotion_environment, operation
):
    """HA's stopping state queues saves in memory until the final write event."""
    from homeassistant.core import CoreState

    alice, bob, entry, backend, history, decision, send = promotion_environment
    profiles = entry.runtime_data.profiles
    before = await async_stage_pcm_sample(hass, alice.id, 0, bytes(32000), 16000)
    path = _managed_media_path(hass, before["media_content_id"])
    await hass.async_block_till_done(wait_background_tasks=True)
    state = hass.state
    try:
        hass.set_state(CoreState.stopping)
        if operation == "profile":
            profiles.begin(entry.options["voice_samples"][0], None)
            with pytest.raises(OSError, match="stopping"):
                await profiles.save()
        elif operation == "draft":
            with pytest.raises(OSError, match="stopping"):
                await async_stage_pcm_sample(hass, alice.id, 0, bytes(16000), 16000)
            assert staged_samples(hass, alice.id)[0]["media_content_id"] == before["media_content_id"]
            assert await hass.async_add_executor_job(path.is_file)
        else:
            with pytest.raises(OSError, match="stopping"):
                await history.async_set_retention(clear=True)
    finally:
        hass.set_state(state)


@pytest.mark.asyncio
async def test_offline_media_at_startup_preserves_drafts_and_promotions(
    hass, tmp_path, promotion_environment
):
    """Saving for a second person must not overwrite inaccessible recordings."""
    alice, bob, entry, backend, history, decision, send = promotion_environment
    before = await async_stage_pcm_sample(hass, alice.id, 0, bytes(16000), 16000)
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    promotion = pending_promotions(hass, alice.id)[0]

    async def restart_media():
        for key in ("enrollment_draft_store", "promotion_store"):
            hass.data[DOMAIN].pop(key)
        await async_setup_enrollment_drafts(hass)
        await async_setup_promotions(hass)
        assert await hass.config_entries.async_reload(entry.entry_id)
        return (await send("status"))["result"]

    roots = hass.config.media_dirs
    hass.config.media_dirs = {"other": str(tmp_path / "secondary")}
    offline = await restart_media()
    assert offline["staged"][alice.id] == [0]
    assert offline["unavailable_drafts"][alice.id] == [0]
    assert offline["unavailable_promotions"] == [alice.id]
    assert pending_promotions(hass, alice.id) == [promotion]
    assert (await send("commit_enrollment", user_id=alice.id))["error"]["code"] == "media_unavailable"
    await async_stage_pcm_sample(hass, bob.id, 0, bytes(16000), 16000)
    assert (await send("promote_decision", decision_id=decision(actual=bob.id)))["success"]
    hass.config.media_dirs = {**roots, **hass.config.media_dirs}
    restored = await restart_media()
    assert not restored["unavailable_drafts"]
    assert not restored["unavailable_promotions"]
    assert staged_samples(hass, alice.id)[0]["media_content_id"] == before["media_content_id"]
    assert pending_promotions(hass, alice.id) == [promotion]
    assert restored["staged"][bob.id] == [0]
    # A missing take can also be re-recorded or discarded after a reload.
    path = _managed_media_path(hass, before["media_content_id"])
    await hass.async_add_executor_job(path.unlink)
    assert await hass.config_entries.async_reload(entry.entry_id)
    assert (await send("status"))["result"]["unavailable_drafts"][alice.id] == [0]
    await async_stage_pcm_sample(hass, alice.id, 0, bytes(16000), 16000)
    assert not (await send("status"))["result"]["unavailable_drafts"]
