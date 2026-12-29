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
