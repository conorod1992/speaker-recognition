"""End-to-end regressions with HA, temporary media and synthetic audio."""
import asyncio
from unittest.mock import patch
import pytest

from custom_components.speaker_recognition import (
    async_migrate_entry, conversation, enrollment, stt,
)
from custom_components.speaker_recognition.promotions import pending_promotions
from tests_real_ha import test_concurrency_failure_isolation as assist
from tests_real_ha.test_migration_media_upgrade import _legacy_entry
from tests_real_ha.test_promoted_samples import _promotion_environment  # noqa: F401

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("module, key, source", [
    (stt, "stt_entity", assist.STT_SOURCE),
    (conversation, "conversation_entity", assist.CONVERSATION_SOURCE),
])
async def test_setup_after_options_only_migration(hass, module, key, source):
    assist._main_entry(hass)
    proxy = _legacy_entry(hass, data={}, options={key: source})
    assert await async_migrate_entry(hass, proxy)
    added = []
    await module.async_setup_entry(hass, proxy, added.extend)
    assert len(added) == 1


async def test_failed_enrollment_does_not_consume_next_command(hass, tmp_path):
    hass.config.media_dirs = {"local": str(tmp_path)}
    user = await hass.auth.async_create_user("Review test")
    main = assist._main_entry(hass)
    main.runtime_data = assist.MarkerRecognition({2: user.id})
    speech = assist._stt_entity(hass, main)
    chat = assist._conversation_entity(hass, main)
    agent = assist.RecordingConversationAgent()
    satellite = "assist_satellite.kitchen"
    hass.states.async_set(satellite, "listening")
    enrollment.start_satellite_session(hass, user.id, satellite, 0)
    with (
        patch.object(stt, "async_get_speech_to_text_entity",
                     side_effect=[assist.EarlyErrorSourceSTT(), assist.ConcurrentSourceSTT()]),
        patch.object(conversation.conversation, "async_get_agent", return_value=agent),
        patch("custom_components.speaker_recognition.enrollment_quality.schedule_quality_analysis"),
    ):
        failed = await speech.async_process_audio_stream(assist._metadata(), assist._stream(1))
        assert failed.result == assist.stt.SpeechResultState.ERROR
        assert not enrollment.staged_samples(hass, user.id)
        succeeded = await speech.async_process_audio_stream(assist._metadata(), assist._stream(2))
        assert succeeded.result == assist.stt.SpeechResultState.SUCCESS
        await chat.async_process(assist._conversation_input("turn on the light"))
    assert (len(agent.received), len(enrollment.staged_samples(hass, user.id))) == (1, 0)


async def test_corrected_label_cannot_train_original_user(hass, promotion_environment):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    ident = decision(actual=alice.id)
    assert (await send("promote_decision", decision_id=ident))["success"]
    corrected = await send("review_feedback", decision_id=ident,
                           feedback="missed_speaker", actual_user_id=bob.id)
    if not corrected["success"]:
        assert history.decision(ident)["actual_user_id"] == alice.id
        return
    assert history.decision(ident)["actual_user_id"] == bob.id
    if not pending_promotions(hass, alice.id):
        return
    await send("commit_enrollment", user_id=alice.id)
    assert not any(
        name == "POST /train" and len(payload["voice_samples"]) == 6
        and all(row["user"] == alice.id for row in payload["voice_samples"])
        for name, payload in backend.requests
    )


@pytest.mark.parametrize("source", ["same", "other", "rearmed", "expired"])
async def test_provisional_satellite_capture_requires_matching_turn(hass, tmp_path, source):
    hass.config.media_dirs = {"local": str(tmp_path)}
    user = await hass.auth.async_create_user("Review test")
    main = assist._main_entry(hass)
    main.runtime_data = assist.MarkerRecognition({1: user.id})
    speech = assist._stt_entity(hass, main)
    chat = assist._conversation_entity(hass, main)
    agent = assist.RecordingConversationAgent()
    satellite = "assist_satellite.kitchen"
    hass.states.async_set(satellite, "listening")
    first = enrollment.start_satellite_session(hass, user.id, satellite, 0)
    with (
        patch.object(stt, "async_get_speech_to_text_entity", return_value=assist.ConcurrentSourceSTT()),
        patch.object(conversation.conversation, "async_get_agent", return_value=agent),
        patch("custom_components.speaker_recognition.enrollment_quality.schedule_quality_analysis"),
    ):
        result = await speech.async_process_audio_stream(assist._metadata(), assist._stream(1))
        assert result.result == assist.stt.SpeechResultState.SUCCESS
        assert not enrollment.staged_samples(hass, user.id)
        turn = assist._conversation_input("turn on the light")
        if source == "other":
            from dataclasses import replace
            turn = replace(turn, satellite_id=None)
        if source == "rearmed":
            newer = enrollment.start_satellite_session(hass, user.id, satellite, 1)
        if source == "expired":
            enrollment._satellite_sessions(hass)[satellite].expires_at = 0
        await chat.async_process(turn)
    assert (first in enrollment.completed_satellite_capture_ids(hass)) == (source == "same")
    assert len(enrollment.staged_samples(hass, user.id)) == int(source == "same")
    assert len(agent.received) == int(source != "same")
    if source == "rearmed":
        assert enrollment._satellite_sessions(hass)[satellite].session_id == newer


async def test_cancelled_satellite_claim_cannot_be_reused(hass):
    main = assist._main_entry(hass)
    speech = assist._stt_entity(hass, main)
    satellite = "assist_satellite.kitchen"
    hass.states.async_set(satellite, "listening")
    ident = enrollment.start_satellite_session(hass, "alice", satellite, 0)
    with (
        patch.object(stt, "async_get_speech_to_text_entity", return_value=assist.ConcurrentSourceSTT()),
        patch.object(stt, "async_process_buffered_stream", side_effect=asyncio.CancelledError),
        pytest.raises(asyncio.CancelledError),
    ):
        await speech.async_process_audio_stream(assist._metadata(), assist._stream(1))
    assert ident in enrollment.failed_satellite_capture_ids(hass)
    assert not enrollment.claim_satellite_enrollment_turn(hass, 2)


async def test_unrelated_task_cannot_claim_active_satellite(hass):
    satellite = "assist_satellite.kitchen"
    hass.states.async_set(satellite, "listening")
    enrollment.start_satellite_session(hass, "alice", satellite, 0)

    async def other():
        return enrollment.claim_satellite_enrollment_turn(hass, 1)

    with patch.object(enrollment, "_satellite_pipeline_task", return_value=asyncio.current_task()):
        assert await asyncio.create_task(other()) is None
        session = enrollment.claim_satellite_enrollment_turn(hass, 2)
        assert session.source_verified
        assert session.claimed_utterance_sequence == 2


@pytest.mark.parametrize("event", ["cancel", "rearm", "deactivate"])
async def test_cancel_during_satellite_retake_preserves_previous_draft(
    hass, promotion_environment, event
):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    before = await enrollment.async_stage_pcm_sample(hass, alice.id, 0, bytes(16000), 16000)
    old = enrollment._managed_media_path(hass, before["media_content_id"])
    satellite = "assist_satellite.kitchen"
    hass.states.async_set(satellite, "listening")
    first = enrollment.start_satellite_session(hass, alice.id, satellite, 0)
    with patch.object(enrollment, "_satellite_pipeline_task", return_value=asyncio.current_task()):
        session = enrollment.claim_satellite_enrollment_turn(hass, 1)
    original = enrollment._save_drafts
    writes = 0

    async def interrupt(hass, drafts):
        nonlocal writes
        await original(hass, drafts)
        writes += 1
        if writes == 1:
            if event == "rearm":
                enrollment.start_satellite_session(hass, alice.id, satellite, 1)
            else:
                enrollment.cancel_satellite_session(hass, satellite, first)

    if event == "deactivate":
        await hass.auth.async_deactivate_user(alice)
        assert not await enrollment.async_capture_claimed_satellite_sample(
            hass, session, 1, bytes(32000), 16000,
        )
    else:
        with patch.object(enrollment, "_save_drafts", side_effect=interrupt):
            with pytest.raises(ValueError, match="cancelled or replaced"):
                await enrollment.async_capture_claimed_satellite_sample(
                    hass, session, 1, bytes(32000), 16000,
                )
        assert writes == 2
    assert first not in enrollment.completed_satellite_capture_ids(hass)
    assert first in enrollment.failed_satellite_capture_ids(hass)
    assert enrollment.staged_samples(hass, alice.id)[0]["media_content_id"] == before["media_content_id"]
    assert await hass.async_add_executor_job(old.is_file)
    assert len(await hass.async_add_executor_job(lambda: list(old.parent.glob("*.wav")))) == 6
    if event == "rearm":
        assert enrollment._satellite_sessions(hass)[satellite].sample_index == 1
