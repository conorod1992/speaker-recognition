"""Verify that successful STT never turns a confirmed training phrase into a command."""

import asyncio
from dataclasses import replace
from unittest.mock import patch

import pytest

from custom_components.speaker_recognition import conversation, enrollment, stt
from custom_components.speaker_recognition.audio import DuplicateSampleError
from tests_real_ha import test_concurrency_failure_isolation as assist


@pytest.mark.asyncio
@pytest.mark.parametrize("verified", [True, False], ids=["stt", "conversation"])
@pytest.mark.parametrize("failure", ["offline", "short", "cancelled", "duplicate"])
async def test_failed_verified_capture_is_not_a_command(hass, tmp_path, failure, verified):
    hass.config.media_dirs = {"local": str(tmp_path)}
    user = await hass.auth.async_create_user("Review test")
    main = assist._main_entry(hass)
    main.runtime_data = assist.MarkerRecognition({1: user.id})
    speech = assist._stt_entity(hass, main)
    chat = assist._conversation_entity(hass, main)
    agent = assist.RecordingConversationAgent()
    satellite = "assist_satellite.kitchen"
    hass.states.async_set(satellite, "listening")
    enrollment.start_satellite_session(hass, user.id, satellite, 1)
    phrase = "Please turn on the hallway lamp before it gets dark."
    events = []
    hass.bus.async_listen("speaker_recognition_detected", events.append)

    class Source:
        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                if failure == "short":
                    break
            if failure == "cancelled":
                enrollment.cancel_satellite_session(hass, satellite)
            return stt.SpeechResult(text=phrase, result=stt.SpeechResultState.SUCCESS)

    error = (DuplicateSampleError("Same audio as phrase 2. Record this one again.")
             if failure == "duplicate" else OSError("test media offline"))
    with (
        patch.object(stt, "async_get_speech_to_text_entity", return_value=Source()),
        patch.object(conversation.conversation, "async_get_agent", return_value=agent),
        patch.object(enrollment, "_satellite_pipeline_task",
                     return_value=asyncio.current_task() if verified else None),
        patch.object(enrollment, "async_stage_pcm_sample", side_effect=error) as stage,
    ):
        result = await speech.async_process_audio_stream(assist._metadata(), assist._stream(1))
        assert result.result == stt.SpeechResultState.SUCCESS
        assert (result.text != phrase) is verified
        response = await chat.async_process(assist._conversation_input(result.text))
        reply = response.response.speech["plain"]["speech"]
        assert ("Same audio" if failure == "duplicate" else "not saved") in reply
        assert stage.await_count == int(failure in ("offline", "duplicate"))
        await hass.async_block_till_done()
        assert not agent.received and not events
        assert not hass.data[stt.DOMAIN].get("utterance_audio")
        # A later command with identical words must still run normally.
        following = await speech.async_process_audio_stream(assist._metadata(), assist._stream(1))
        assert following.text == phrase
        await chat.async_process(assist._conversation_input(following.text))
        assert [item.text for item in agent.received] == [phrase]


@pytest.mark.asyncio
async def test_two_listening_rooms_and_a_browser_keep_their_own_tasks(hass, monkeypatch):
    user = await hass.auth.async_create_user("Review test")
    main = assist._main_entry(hass)
    main.runtime_data = assist.MarkerRecognition({1: user.id})
    speech = assist._stt_entity(hass, main)
    chat = assist._conversation_entity(hass, main)
    agent = assist.RecordingConversationAgent()
    kitchen, hall = "assist_satellite.kitchen", "assist_satellite.hall"
    for index, room in enumerate((kitchen, hall)):
        hass.states.async_set(room, "listening")
        enrollment.start_satellite_session(hass, user.id, room, index)
    events = []
    hass.bus.async_listen("speaker_recognition_detected", events.append)
    ready = asyncio.Event()

    async def command(room):
        if room == hall:
            await ready.wait()
        transcription = await speech.async_process_audio_stream(assist._metadata(), assist._stream(1))
        incoming = replace(assist._conversation_input(transcription.text), satellite_id=room)
        await chat.async_process(incoming)
        return transcription.text

    hallway = asyncio.create_task(command(hall))
    tasks = {kitchen: asyncio.current_task(), hall: hallway}
    monkeypatch.setattr(enrollment, "_satellite_pipeline_task", lambda _, room: tasks.get(room))
    monkeypatch.setattr(stt, "async_get_speech_to_text_entity", lambda *_: assist.ConcurrentSourceSTT())
    monkeypatch.setattr(conversation.conversation, "async_get_agent", lambda *_: agent)
    monkeypatch.setattr(stt, "schedule_whisper_analysis", lambda *_: False)
    with patch.object(enrollment, "async_stage_pcm_sample", side_effect=OSError("offline")) as stage:
        try:
            assert await asyncio.create_task(command(None)) == "ok"
            assert set(enrollment._satellite_sessions(hass)) == {kitchen, hall}
            assert "not saved" in await command(kitchen)
            assert set(enrollment._satellite_sessions(hass)) == {hall}
        finally:
            ready.set()
            hallway_text = await hallway
        assert "not saved" in hallway_text
        assert stage.await_count == 2
    await hass.async_block_till_done()
    assert [item.satellite_id for item in agent.received] == [None]
    assert len(events) == 1


@pytest.mark.asyncio
async def test_multiple_rooms_without_task_binding_still_reject_ambiguous_prompt(hass):
    kitchen = "assist_satellite.kitchen"
    hass.states.async_set(kitchen, "listening")
    hass.states.async_set("assist_satellite.hall", "listening")
    session = enrollment.start_satellite_session(hass, "alice", kitchen, 0)
    assert enrollment.claim_satellite_enrollment_turn(hass, 1) is None
    assert session in enrollment.failed_satellite_capture_ids(hass)


@pytest.mark.asyncio
@pytest.mark.parametrize("early", [True, False])
async def test_failed_enrollment_transcription_does_not_consume_typed_command(hass, early):
    main = assist._main_entry(hass)
    speech = assist._stt_entity(hass, main)
    chat = assist._conversation_entity(hass, main)
    agent = assist.RecordingConversationAgent()
    satellite = "assist_satellite.kitchen"
    hass.states.async_set(satellite, "listening")
    enrollment.start_satellite_session(hass, "alice", satellite, 1)

    class Source:
        async def async_process_audio_stream(self, metadata, stream):
            async for _ in stream:
                if early:
                    return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
            return stt.SpeechResult(" ", stt.SpeechResultState.SUCCESS)

    with (
        patch.object(stt, "async_get_speech_to_text_entity", return_value=Source()),
        patch.object(conversation.conversation, "async_get_agent", return_value=agent),
        patch.object(enrollment, "_satellite_pipeline_task", return_value=asyncio.current_task()),
    ):
        await speech.async_process_audio_stream(assist._metadata(), assist._stream(1))
        await chat.async_process(assist._conversation_input("typed request"))
    assert [item.text for item in agent.received] == ["typed request"]
