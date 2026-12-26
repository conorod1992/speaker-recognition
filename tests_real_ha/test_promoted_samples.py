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
                hass, user.id, i, b"\x01\x00" * 16000, 16000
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

    def decision(feedback="missed_speaker", actual=None, audio=True):
        sequence = len(history.recent(200)) + 1
        if audio:
            hass.data[DOMAIN].setdefault("utterance_audio", {})[sequence] = (
                b"\x02\x00" * 16000,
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
    assert (await send("discard_promoted_samples", user_id=alice.id))["success"]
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
        assert (await send("discard_promoted_samples", user_id=alice.id))["success"]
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
    assert history.recent()[0]["identity_applied"] is (
        None if turn == "authenticated" else turn == "current"
    )
