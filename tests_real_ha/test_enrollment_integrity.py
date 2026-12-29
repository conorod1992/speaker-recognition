"""Verify audio admission and per-decision recovery with real HA and synthetic WAVs."""
import asyncio
import base64
from io import BytesIO
from unittest.mock import patch
import wave

import pytest

from custom_components.speaker_recognition.const import DOMAIN
from custom_components.speaker_recognition.enrollment import (
    _managed_media_path, async_stage_pcm_sample, staged_samples,
)
from custom_components.speaker_recognition.promotions import (
    async_setup_promotions, pending_promotions,
)
from tests_real_ha.test_promoted_samples import _promotion_environment  # noqa: F401

pytestmark = pytest.mark.asyncio


def _wav(value, rate=16000, channels=1, frames=16000):
    output = BytesIO()
    with wave.open(output, "wb") as file:
        file.setparams((channels, 2, rate, 0, "NONE", ""))
        file.writeframes(bytes([value, 0]) * frames * channels)
    return base64.b64encode(output.getvalue()).decode("ascii")


@pytest.mark.parametrize("rate", [7999, 8000, 96000, 96001])
async def test_rate_limits_before_staging(hass, promotion_environment, rate):
    alice, _, _, _, _, _, send = promotion_environment
    result = await send(
        "stage_sample", user_id=alice.id, sample_index=1,
        wav_base64=_wav(9, rate=rate, frames=rate),
    )
    valid = 8000 <= rate <= 96000
    assert result["success"] is valid
    assert bool(staged_samples(hass, alice.id)) is valid
    if not valid:
        assert "96,000 Hz" in result["error"]["message"]


async def test_duplicates_compare_mono_and_rate_and_preserve_previous_take(hass, promotion_environment):
    alice, _, _, _, _, _, send = promotion_environment

    async def stage(index, wav):
        return await send("stage_sample", user_id=alice.id, sample_index=index, wav_base64=wav)

    assert (await stage(1, _wav(7)))["success"]
    # Retaking the same slot adds no voting weight.
    assert (await stage(1, _wav(7)))["success"]
    assert (await stage(2, _wav(7, rate=8000)))["success"]
    previous = staged_samples(hass, alice.id)[2]
    copy = await stage(2, _wav(7, channels=2))
    assert "Same audio as phrase 2" in copy["error"]["message"]
    assert staged_samples(hass, alice.id)[2] == previous
    assert len(hass.data[DOMAIN]["pending_take_keys"]) == 2
    assert (await send("discard_staged_samples", user_id=alice.id))["success"]
    assert not hass.data[DOMAIN]["pending_take_keys"]


async def test_replacement_does_not_duplicate_a_retained_recording(hass, promotion_environment):
    alice, _, _, _, _, _, send = promotion_environment
    response = await send(
        "stage_sample", user_id=alice.id, sample_index=0, replacement_index=0,
        wav_base64=_wav(1, frames=16003),
    )
    assert "Same audio as profile recording 4" in response["error"]["message"]
    assert not staged_samples(hass, alice.id)


async def test_reloaded_draft_identifies_old_duplicate_and_allows_retake(hass, promotion_environment):
    alice, _, entry, backend, _, _, send = promotion_environment
    for i in range(5):
        await async_stage_pcm_sample(hass, alice.id, i, bytes([10 + i, 0]) * 16000, 16000)
    await hass.async_block_till_done()
    # Simulate a copy staged before admission checks were introduced.
    old = staged_samples(hass, alice.id)[4]
    path = _managed_media_path(hass, old["media_content_id"])
    await hass.async_add_executor_job(path.write_bytes, base64.b64decode(_wav(10)))
    assert await hass.config_entries.async_reload(entry.entry_id)
    assert (await send("status"))["result"]["duplicate_drafts"] == {alice.id: [4]}
    response = await send("commit_enrollment", user_id=alice.id)
    assert response["error"]["code"] == "duplicate_sample"
    assert not any(name == "POST /train" for name, _ in backend.requests)
    await async_stage_pcm_sample(hass, alice.id, 4, bytes([14, 0]) * 16000, 16000)
    assert (await send("status"))["result"]["duplicate_drafts"] == {}
    assert (await send("commit_enrollment", user_id=alice.id))["success"]


async def test_promoted_copies_cannot_repeat_active_draft_or_queued_audio(hass, promotion_environment):
    alice, _, _, _, _, decision, send = promotion_environment

    async def promote(marker):
        ident = decision(actual=alice.id, pcm=bytes([marker, 0]) * 16000)
        return await send("promote_decision", decision_id=ident)

    await async_stage_pcm_sample(hass, alice.id, 0, bytes([8, 0]) * 16000, 16000)
    assert "profile recording 1" in (await promote(1))["error"]["message"]
    assert "phrase 1" in (await promote(8))["error"]["message"]
    assert (await promote(9))["success"]
    assert "queued recording 1" in (await promote(9))["error"]["message"]
    assert len(pending_promotions(hass, alice.id)) == 1


@pytest.mark.parametrize("reason", ["expired", "label_changed"])
async def test_discard_one_obsolete_copy_after_reload_keeps_fresh_copy_and_draft(
    hass, promotion_environment, reason
):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    stale = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=stale))["success"]
    initial = (await send("status"))["result"]["promotion_previews"][alice.id]
    assert initial["count"] == 1
    if reason == "expired":
        for _ in range(201):
            decision(feedback=None, audio=False)
        assert history.decision(stale) is None
    else:
        # A conflicting label restored from old data must still be rejected.
        history.add_feedback(stale, "missed_speaker", bob.id)
    fresh = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=fresh))["success"]
    await history.async_set_retention(clear=True)
    # A missing playback clip alone does not expire its confirmed training copy.
    assert not history.review_audio_ids()
    hass.data[DOMAIN].pop("promotion_store")
    hass.data[DOMAIN].pop("promoted_samples")
    await async_setup_promotions(hass)
    assert await hass.config_entries.async_reload(entry.entry_id)
    status = (await send("status"))["result"]
    stale_row, fresh_row = status["promoted_samples"]
    assert stale_row["reason"] == reason
    assert fresh_row["created_at"] and fresh_row["reason"] is None
    assert len(pending_promotions(hass, alice.id)) == 2
    assert (await send("commit_enrollment", user_id=alice.id))["error"]["code"] == "promotion_conflict"
    assert not any(name == "POST /train" for name, _ in backend.requests)
    assert not (await send("discard_promoted_samples", user_id=alice.id,
                           confirm=True, confirmation=initial["confirmation"]))["success"]
    assert not (await send("discard_promoted_samples", user_id=alice.id, decision_id=stale))["success"]
    assert not (await send("discard_promoted_samples", user_id=bob.id,
                           decision_id=stale, confirm=True))["success"]
    draft = await async_stage_pcm_sample(hass, alice.id, 0, bytes([9, 0]) * 16000, 16000)
    result = await send("discard_promoted_samples", user_id=alice.id, decision_id=stale, confirm=True)
    assert result["result"] == {"discarded": True, "count": 1, "remaining": 1}
    assert staged_samples(hass, alice.id)[0]["media_content_id"] == draft["media_content_id"]
    assert [row["decision_id"] for row in pending_promotions(hass)] == [fresh]
    for row, expected in ((stale_row, False), (fresh_row, True)):
        path = _managed_media_path(hass, row["media_content_id"])
        assert await hass.async_add_executor_job(path.exists) is expected
    assert (await send("discard_staged_samples", user_id=alice.id))["success"]
    assert (await send("commit_enrollment", user_id=alice.id))["success"]
    assert entry.options["voice_samples"][0]["samples"][-1]["decision_id"] == fresh


async def test_commit_confirms_latest_queue_and_requires_each_promoted_position(hass, promotion_environment):
    alice, _, entry, backend, _, decision, send = promotion_environment
    entry.runtime_data.supports_required_samples = True
    assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
    preview = (await send("status"))["result"]["promotion_previews"][alice.id]
    assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
    reply = await send("commit_enrollment", user_id=alice.id, promotion_confirmation=preview["confirmation"])
    assert reply["error"]["code"] == "profile_changed"
    assert not any(name == "POST /train" for name, _ in backend.requests)
    preview = (await send("status"))["result"]["promotion_previews"][alice.id]
    reply = await send("commit_enrollment", user_id=alice.id, promotion_confirmation=preview["confirmation"])
    assert reply["success"]
    payload, = [payload for name, payload in backend.requests if name == "POST /train"]
    assert payload["transaction"]["required_samples"] == [6, 7]


@pytest.mark.parametrize("reject", [False, True])
async def test_protocol_one_enforces_a_single_append_after_an_inconclusive_preview(
    hass, promotion_environment, reject,
):
    alice, _, entry, backend, _, decision, send = promotion_environment
    before = entry.options
    revision = backend.revisions[alice.id]
    runtime = entry.runtime_data
    assert runtime.versioned and not runtime.supports_required_samples
    post = runtime._async_post

    async def preview(path, payload, **kwargs):
        if path == "/enrollment/quality":
            # A clip previewed alone can still be an outlier in the full profile.
            return {"samples": [{"sample_index": 1, "assessment": "insufficient_evidence"}]}
        return await post(path, payload, **kwargs)

    with patch.object(runtime, "_async_post", side_effect=preview):
        assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
        queued = pending_promotions(hass, alice.id)
        backend.fail_training = reject
        reply = await send("commit_enrollment", user_id=alice.id)
    await hass.async_block_till_done()
    payload, = [payload for name, payload in backend.requests if name == "POST /train"]
    transaction = payload["transaction"]
    assert transaction["required_sample"] == 6 and "required_samples" not in transaction
    assert transaction["expected_revision"] == revision
    if reject:
        assert reply["error"]["code"] == "training_failed"
        assert "queued" in reply["error"]["message"]
        assert entry.options["voice_samples"] == before["voice_samples"]
        assert backend.revisions[alice.id] == revision
        assert pending_promotions(hass, alice.id) == queued
    else:
        assert reply["success"] and not pending_promotions(hass, alice.id)
        assert backend.revisions[alice.id] == transaction["operation_id"]


@pytest.mark.parametrize(("versioned", "count"), [(False, 1), (True, 2)])
async def test_unsupported_queued_commit_keeps_options_and_pending_media(
    hass, promotion_environment, versioned, count,
):
    alice, _, entry, backend, _, decision, send = promotion_environment
    before = entry.options
    for _ in range(count):
        assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
    queued = pending_promotions(hass, alice.id)
    entry.runtime_data.versioned = versioned
    reply = await send("commit_enrollment", user_id=alice.id)
    assert reply["error"]["code"] == "update_required"
    assert entry.options == before
    assert pending_promotions(hass, alice.id) == queued
    assert not any(name == "POST /train" for name, _ in backend.requests)


async def test_queued_training_rechecks_support_before_sending_saved_intent(
    hass, promotion_environment,
):
    alice, _, entry, backend, _, decision, send = promotion_environment
    before = entry.options
    runtime = entry.runtime_data
    runtime.supports_required_samples = True
    for _ in range(2):
        assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
    queued = pending_promotions(hass, alice.id)
    train = runtime.async_train

    async def lost_capability(users):
        assert runtime.profiles.change["required_samples"] == [6, 7]
        runtime.supports_required_samples = False
        return await train(users)

    with patch.object(runtime, "async_train", side_effect=lost_capability):
        reply = await send("commit_enrollment", user_id=alice.id)
    await hass.async_block_till_done()
    assert reply["error"]["code"] == "training_failed"
    assert "Update the backend" in reply["error"]["message"]
    assert not any(name == "POST /train" for name, _ in backend.requests)
    assert pending_promotions(hass, alice.id) == queued
    assert entry.options["voice_samples"] == before["voice_samples"]


async def test_pending_quality_cannot_race_promoted_training(hass, promotion_environment):
    alice, _, entry, backend, _, decision, send = promotion_environment
    started, release = asyncio.Event(), asyncio.Event()

    async def analyze(path, payload, **kwargs):
        assert path == "/enrollment/quality"
        started.set()
        await release.wait()
        return {"samples": [{"sample_index": 1, "assessment": "insufficient_speech"}]}

    with patch.object(entry.runtime_data, "_async_post", side_effect=analyze):
        assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
        await asyncio.wait_for(started.wait(), timeout=5)
        checking = hass.data[DOMAIN]["enrollment_quality_tasks"][alice.id]
        waiting = asyncio.Event()
        shield = asyncio.shield

        def watch(task):
            if task is checking:
                waiting.set()
            return shield(task)

        with patch.object(asyncio, "shield", side_effect=watch):
            task = asyncio.create_task(send("commit_enrollment", user_id=alice.id))
            try:
                await asyncio.wait_for(waiting.wait(), timeout=5)
                assert not task.done()
            finally:
                release.set()
            reply = await task
    assert reply["error"]["code"] == "promotion_conflict"
    assert not any(name == "POST /train" for name, _ in backend.requests)
    assert (await send("status"))["result"]["promoted_samples"][0]["reason"] == "insufficient_speech"


async def test_commit_rechecks_bytes_changed_since_admission(hass, promotion_environment):
    alice, _, entry, backend, _, decision, send = promotion_environment
    before = list(entry.options["voice_samples"])
    assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
    await hass.async_block_till_done()
    queued, = pending_promotions(hass)
    copy = _managed_media_path(hass, queued["media_content_id"])
    await hass.async_add_executor_job(copy.write_bytes, base64.b64decode(_wav(1)))
    result = await send("commit_enrollment", user_id=alice.id)
    assert "same audio" in result["error"]["message"]
    assert not any(name == "POST /train" for name, _ in backend.requests)
    assert entry.options["voice_samples"] == before
    assert pending_promotions(hass) == [queued]


@pytest.mark.parametrize("required", [False, True])
async def test_missing_preview_at_reload_checked_once_by_capable_backend(
    hass, promotion_environment, required
):
    alice, _, entry, backend, _, decision, send = promotion_environment
    assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
    await hass.async_block_till_done()
    assert await hass.config_entries.async_reload(entry.entry_id)
    runtime = entry.runtime_data
    runtime.supports_required_samples = required
    post = runtime._async_post
    checks = []

    async def verify(path, payload, **kwargs):
        if path == "/enrollment/quality":
            checks.append(path)
            return {"samples": [{"sample_index": 1, "assessment": "insufficient_speech"}]}
        return await post(path, payload, **kwargs)

    with patch.object(runtime, "_async_post", side_effect=verify):
        reply = await send("commit_enrollment", user_id=alice.id)
    training = [payload for name, payload in backend.requests if name == "POST /train"]
    if required:
        assert not checks and reply["success"]
        assert training[0]["transaction"]["required_samples"] == [6]
    else:
        assert checks == ["/enrollment/quality"] and not training
        assert reply["error"]["code"] == "promotion_conflict"


async def test_new_promotion_preserves_copy_until_config_is_confirmed(hass, promotion_environment):
    alice, bob, _, _, _, decision, send = promotion_environment
    first = decision(actual=alice.id)
    second = decision(actual=bob.id)
    assert (await send("promote_decision", decision_id=first))["success"]
    # Config options hide the first copy while its update is provisional.
    # A rejected update must leave that existing copy available for retry.
    with patch("custom_components.speaker_recognition.promotions._committed_ids", return_value={first}):
        assert not pending_promotions(hass)
        assert (await send("promote_decision", decision_id=second))["success"]
    assert [row["decision_id"] for row in pending_promotions(hass)] == [first, second]


async def test_recheck_queue_after_preview_even_when_first_request_was_confirmed(
    hass, promotion_environment,
):
    alice, _, entry, backend, _, decision, send = promotion_environment
    assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
    await hass.async_block_till_done()
    assert await hass.config_entries.async_reload(entry.entry_id)
    second = decision(actual=alice.id)
    seen = []

    async def analyze(path, payload, **kwargs):
        assert path == "/enrollment/quality"
        count = len(payload["voice_samples"])
        seen.append(count)
        if count == 1:
            from custom_components.speaker_recognition.promotions import async_promote_decision

            await async_promote_decision(hass, entry, second)
        return {"samples": [
            {"sample_index": index + 1, "assessment": "good"} for index in range(count)
        ]}

    with patch.object(entry.runtime_data, "_async_post", side_effect=analyze):
        preview = (await send("status"))["result"]["promotion_previews"][alice.id]
        reply = await send("commit_enrollment", user_id=alice.id, promotion_confirmation=preview["confirmation"])
    assert reply["error"]["code"] == "profile_changed"
    assert seen == [1, 2]
    assert len(pending_promotions(hass)) == 2
    assert not any(name == "POST /train" for name, _ in backend.requests)


@pytest.mark.parametrize("initially_empty", [True, False])
async def test_stale_commit_cannot_switch_between_replacement_and_append(
    hass, promotion_environment, initially_empty,
):
    alice, _, entry, backend, _, decision, send = promotion_environment
    before = list(entry.options["voice_samples"])
    assert (await send("promote_decision", decision_id=decision(actual=alice.id)))["success"]
    empty = (await send("status"))["result"]
    staged = await send(
        "stage_sample", user_id=alice.id, sample_index=0, replacement_index=1,
        wav_base64=_wav(9),
    )
    assert staged["success"]
    replacement = (await send("status"))["result"]
    if not initially_empty:
        discarded = await send(
            "discard_staged_samples", user_id=alice.id,
            draft_confirmation=replacement["draft_confirmations"][alice.id],
        )
        assert discarded["success"]
    stale = empty if initially_empty else replacement
    queue = stale["promotion_previews"][alice.id]["confirmation"]
    reply = await send(
        "commit_enrollment", user_id=alice.id, promotion_confirmation=queue,
        draft_confirmation=stale["draft_confirmations"][alice.id],
    )
    assert reply["error"]["code"] == "profile_changed"
    assert not any(name == "POST /train" for name, _ in backend.requests)
    assert entry.options["voice_samples"] == before
    assert bool(staged_samples(hass, alice.id)) is initially_empty
    assert len(pending_promotions(hass, alice.id)) == 1
    fresh = (await send("status"))["result"]["draft_confirmations"][alice.id]
    reply = await send(
        "commit_enrollment", user_id=alice.id, promotion_confirmation=queue,
        draft_confirmation=fresh,
    )
    assert reply["success"]
    assert bool(pending_promotions(hass, alice.id)) is initially_empty


async def test_draft_confirmation_changes_on_retake_and_profile_revision(hass, promotion_environment):
    alice, bob, entry, _, _, _, send = promotion_environment

    async def confirmations():
        return (await send("status"))["result"]["draft_confirmations"]

    await async_stage_pcm_sample(hass, alice.id, 0, bytes([9, 0]) * 16000, 16000)
    original = await confirmations()
    latest = await async_stage_pcm_sample(hass, alice.id, 0, bytes([10, 0]) * 16000, 16000)
    retaken = await confirmations()
    entry.runtime_data._revisions[alice.id] = "f" * 32
    changed = await confirmations()
    assert original[bob.id] == retaken[bob.id] == changed[bob.id]
    for stale in (original, retaken):
        reply = await send(
            "discard_staged_samples", user_id=alice.id, draft_confirmation=stale[alice.id],
        )
        assert reply["error"]["code"] == "profile_changed"
        assert staged_samples(hass, alice.id)[0]["media_content_id"] == latest["media_content_id"]
    # Inactive drafts still need a working cleanup path.
    await hass.auth.async_update_user(alice, is_active=False)
    token = (await confirmations())[alice.id]
    reply = await send("discard_staged_samples", user_id=alice.id, draft_confirmation=token)
    assert reply["result"]["discarded"] == 1


async def test_two_editors_cannot_overwrite_a_newer_take_during_a_prompt(hass, promotion_environment):
    from homeassistant.components.assist_satellite import AssistSatelliteEntityFeature
    from custom_components.speaker_recognition import enrollment

    alice, _, _, _, _, _, send = promotion_environment
    satellite = "assist_satellite.kitchen"
    capabilities = {"supported_features": int(AssistSatelliteEntityFeature.START_CONVERSATION)}
    hass.states.async_set(satellite, "idle", capabilities)
    prompted = []

    async def prompt(call):
        prompted.append(call.data["entity_id"])

    hass.services.async_register("assist_satellite", "start_conversation", prompt)
    original = (await send("status"))["result"]["draft_confirmations"][alice.id]
    slot = dict(user_id=alice.id, sample_index=1, draft_confirmation=original)
    result = await send("start_satellite_sample", satellite_id=satellite, **slot)
    assert result["success"]
    saved = await send("stage_sample", wav_base64=_wav(9), **slot)
    assert saved["success"]
    # A browser's late preview, and an in-flight reply to the older prompt,
    # must each respect the draft the user saw before recording.
    late = await send("stage_sample", wav_base64=_wav(10), **slot)
    assert late["error"]["code"] == "profile_changed"
    session = enrollment._satellite_sessions(hass)[satellite]
    session.claimed_utterance_sequence = 50
    session.source_verified = True
    with pytest.raises(enrollment.DraftChangedError):
        await enrollment.async_capture_claimed_satellite_sample(
            hass, session, 50, bytes([11, 0]) * 16000, 16000,
        )
    stale = await send("start_satellite_sample", satellite_id=satellite, **slot)
    assert stale["error"]["code"] == "profile_changed"
    assert prompted == [satellite]
    assert staged_samples(hass, alice.id)[1]["media_content_id"] == saved["result"]["media_content_id"]
