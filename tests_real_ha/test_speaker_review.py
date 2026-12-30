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


@pytest.mark.parametrize("source", ["same", "other", "browser", "rearmed", "expired"])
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
        if source in ("other", "browser"):
            from dataclasses import replace
            turn = replace(turn, satellite_id="assist_satellite.hall" if source == "other" else None)
        if source == "rearmed":
            newer = enrollment.start_satellite_session(hass, user.id, satellite, 1)
        if source == "expired":
            enrollment._satellite_sessions(hass)[satellite].expires_at = 0
        await chat.async_process(turn)
    assert (first in enrollment.completed_satellite_capture_ids(hass)) == (source == "same")
    assert len(enrollment.staged_samples(hass, user.id)) == int(source == "same")
    # Even an expired or superseded prompt is training speech from this room.
    assert len(agent.received) == int(source in ("other", "browser"))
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

    async def interrupt(hass, drafts, **kwargs):
        nonlocal writes
        await original(hass, drafts, **kwargs)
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


@pytest.mark.parametrize("event", ["no_stt", "offline", "removed", "timeout"])
async def test_unclaimed_prompt_never_attaches_to_the_next_listening_window(
    hass, promotion_environment, event, monkeypatch
):
    """The first Assist run can terminate before an STT provider is called."""
    from homeassistant.components.assist_satellite import AssistSatelliteEntityFeature

    alice, bob, entry, backend, history, decision, send = promotion_environment
    satellite = "assist_satellite.kitchen"
    capabilities = {"supported_features": int(AssistSatelliteEntityFeature.START_CONVERSATION)}
    hass.states.async_set(satellite, "idle", capabilities)

    async def prompt(call):
        assert call.data["entity_id"] == satellite
        # The announcement itself can return to idle before listening.
        hass.states.async_set(satellite, "responding", capabilities)
        hass.states.async_set(satellite, "idle", capabilities)

    hass.services.async_register("assist_satellite", "start_conversation", prompt)
    if event == "timeout":
        monkeypatch.setattr(enrollment, "_SESSION_TIMEOUT", 0)
    result = await send("start_satellite_sample", user_id=alice.id, sample_index=1,
                        satellite_id=satellite)
    assert result["success"], result
    ident = result["result"]["session_id"]
    await hass.async_block_till_done()
    if event != "timeout":
        assert ident not in enrollment.failed_satellite_capture_ids(hass)
        if event == "offline":
            hass.states.async_set(satellite, "unavailable")
        elif event == "removed":
            hass.states.async_remove(satellite)
        else:
            hass.states.async_set(satellite, "listening")
            hass.states.async_set(satellite, "idle")
        await hass.async_block_till_done()
    assert ident in enrollment.failed_satellite_capture_ids(hass)
    hass.states.async_set(satellite, "listening")
    assert enrollment.claim_satellite_enrollment_turn(hass, 2) is None
    assert not enrollment.staged_samples(hass, alice.id)


async def test_claimed_prompt_can_finish_in_conversation_after_listening_stops(
    hass, promotion_environment
):
    alice, bob, entry, backend, history, decision, send = promotion_environment
    satellite = "assist_satellite.kitchen"
    session = enrollment.start_satellite_session(hass, alice.id, satellite, 1)
    hass.states.async_set(satellite, "listening")
    claim = enrollment.claim_satellite_enrollment_turn(hass, 1)
    assert claim is not None
    assert not await enrollment.async_capture_claimed_satellite_sample(
        hass, claim, 1, bytes(16000), 16000
    )
    hass.states.async_set(satellite, "processing")
    await hass.async_block_till_done()
    assert await enrollment.async_capture_satellite_sample(hass, satellite, 1, session)
    assert session in enrollment.completed_satellite_capture_ids(hass)
    assert session not in enrollment.failed_satellite_capture_ids(hass)


async def test_busy_satellite_does_not_arm_over_an_existing_command(hass, promotion_environment):
    from homeassistant.components.assist_satellite import AssistSatelliteEntityFeature

    alice, bob, entry, backend, history, decision, send = promotion_environment
    satellite = "assist_satellite.kitchen"
    capabilities = {"supported_features": int(AssistSatelliteEntityFeature.START_CONVERSATION)}
    hass.states.async_set(satellite, "listening", capabilities)
    result = await send("start_satellite_sample", user_id=alice.id, sample_index=1,
                        satellite_id=satellite)
    assert result["error"]["code"] == "satellite_busy"
    assert enrollment.claim_satellite_enrollment_turn(hass, 1) is None


@pytest.mark.parametrize("mode", ["enroll_stt", "enroll_conversation", "assist"])
async def test_real_assist_satellite_task_handoff(hass, tmp_path, monkeypatch, mode):
    """Run HA's actual satellite pipeline, with only the microphone and STT provider simulated."""
    from homeassistant.components import assist_pipeline, assist_satellite
    from homeassistant.setup import async_setup_component
    from homeassistant.helpers.dispatcher import async_dispatcher_connect
    from custom_components.speaker_recognition.const import SIGNAL_SATELLITE_TURN

    from custom_components.speaker_recognition.telemetry import get_decision_history
    from tests_real_ha import test_conversation_proxy_streaming as pipeline_test

    hass.config.media_dirs = {"local": str(tmp_path)}
    await hass.auth.async_create_user("Owner")
    alice = await hass.auth.async_create_user("Alice")
    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "assist_pipeline", {})
    assert await async_setup_component(hass, "assist_satellite", {})
    assert await async_setup_component(hass, "speaker_recognition", {})
    received = []

    class Agent(pipeline_test.NonStreamingSource):
        async def _async_handle_message(self, user_input, chat_log):
            received.append(user_input.context.user_id)
            return await super()._async_handle_message(user_input, chat_log)

    proxy = await pipeline_test._setup_proxy(hass, Agent())
    main = proxy._main_entry
    main.runtime_data = assist.MarkerRecognition({1: alice.id})
    history = get_decision_history(hass)
    events = []

    class TestSatellite(assist_satellite.AssistSatelliteEntity):
        _attr_name = "Enrollment test"
        _attr_unique_id = "enrollment-test"

        def async_get_configuration(self):
            raise NotImplementedError

        async def async_set_configuration(self, config):
            raise NotImplementedError

        def on_pipeline_event(self, event):
            events.append(event)

    satellite = TestSatellite()
    satellite.entity_id = "assist_satellite.enrollment_test"
    await hass.data[assist_satellite.DATA_COMPONENT].async_add_entities([satellite])
    monkeypatch.setattr(satellite.platform, "config_entry", main)
    hass.states.async_set(assist.STT_SOURCE, "unknown")
    speech = assist._stt_entity(hass, main)
    speech.entity_id = "stt.enrollment_test"
    monkeypatch.setattr(stt, "async_get_speech_to_text_entity", lambda *_: assist.ConcurrentSourceSTT())
    await hass.data[assist.stt.DATA_COMPONENT].async_add_entities([speech])
    pipeline = assist_pipeline.Pipeline(
        conversation_engine=proxy.entity_id, conversation_language="*",
        language="en", name="Enrollment", stt_engine=speech.entity_id, stt_language="en-US",
        tts_engine=None, tts_language=None, tts_voice=None, wake_word_entity=None,
        wake_word_id=None, prefer_local_intents=False,
    )
    monkeypatch.setattr(assist_pipeline, "async_get_pipeline", lambda *args, **kwargs: pipeline)
    if mode != "assist":
        ident = enrollment.start_satellite_session(hass, alice.id, satellite.entity_id, 0)
    stage = assist_pipeline.PipelineStage
    turns = []
    unsub = async_dispatcher_connect(hass, SIGNAL_SATELLITE_TURN, lambda *args: turns.append(args))
    try:
        await satellite.async_accept_pipeline_from_satellite(
            assist._stream(1), end_stage=stage.STT if mode == "enroll_stt" else stage.INTENT
        )
        await hass.async_block_till_done()
    finally:
        unsub()
    assert not [event.data for event in events if event.type == "error"]
    assert any(event.type == "stt-end" for event in events)
    if mode == "assist":
        assert received == [alice.id]
        decisions = history.recent(10)
        assert len(decisions) == 1
        assert decisions[0]["identity_applied"] is True
        assert decisions[0]["satellite_id"] == satellite.entity_id
        assert turns == [(satellite.entity_id, decisions[0]["utterance_sequence"], "Alice")]
    else:
        assert not turns
        assert ident in enrollment.completed_satellite_capture_ids(hass)
        assert enrollment.staged_samples(hass, alice.id)[0]["media_content_id"]
        assert history.recent(10) == []
        assert not received


async def test_retake_speaks_the_original_phrase_when_unrecorded_slots_were_skipped(
    hass, promotion_environment,
):
    from homeassistant.components.assist_satellite import AssistSatelliteEntityFeature

    alice, bob, entry, backend, history, decision, send = promotion_environment
    # Slot two is the third phrase because the second phrase was skipped.
    for index in (0, 2, 3, 4, 5):
        await enrollment.async_stage_pcm_sample(
            hass, alice.id, index, b"\x04\x00" * (16000 + index), 16000,
        )
    assert (await send("commit_enrollment", user_id=alice.id))["success"]
    status = (await send("status"))["result"]
    clip = status["profile_clips"][alice.id][1]
    assert clip["phrase"] == enrollment.ENROLLMENT_PHRASES[2]

    satellite = "assist_satellite.kitchen"
    capabilities = {"supported_features": int(AssistSatelliteEntityFeature.START_CONVERSATION)}
    hass.states.async_set(satellite, "idle", capabilities)
    spoken = []

    async def prompt(call):
        spoken.append(call.data["start_message"])

    hass.services.async_register("assist_satellite", "start_conversation", prompt)
    result = await send("start_satellite_sample", user_id=alice.id, sample_index=0,
                        replacement_index=1, satellite_id=satellite)
    assert result["success"]
    assert (await send("cancel_satellite_sample", satellite_id=satellite,
                       session_id=result["result"]["session_id"]))["success"]
    assert len(spoken) == 1 and spoken[0].endswith(clip["phrase"])
    assert clip["prompt_index"] == 2
    assert not enrollment.staged_samples(hass, alice.id)
