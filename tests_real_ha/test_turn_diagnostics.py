"""Verify that late or unsuccessful recognition is distinguishable on the actual HA bus."""

import asyncio

from aiohttp import ClientError
import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.setup import async_setup_component

from custom_components.speaker_recognition import conversation, diagnostics, stt
from custom_components.speaker_recognition.const import DOMAIN
from custom_components.speaker_recognition.correlation import take_correlated_recognition
from custom_components.speaker_recognition.recognition import InsufficientSpeechError
from custom_components.speaker_recognition.runtime import LiveEvaluationSpeakerRecognition
from custom_components.speaker_recognition.telemetry import get_decision_history
from tests_real_ha import test_concurrency_failure_isolation as assist


pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize(("cause", "reason"), [
    (503, "queue_busy"), (409, "stale_revision"), ("slow", "request_timeout"),
    ("late", "post_stt_deadline"), ("silent", "insufficient_speech"),
    (401, "backend_unavailable"), ("bad", "invalid_response"), ("success", None),
    ("provider", "provider_failure"), ("empty", "provider_failure"),
])
async def test_reason_and_acknowledged_timing_survive_history_merge(hass, monkeypatch, cause, reason):
    assert await async_setup_component(hass, DOMAIN, {})
    user = await hass.auth.async_create_user("Review test")
    main = assist._main_entry(hass)
    main.mock_state(hass, ConfigEntryState.LOADED)
    runtime = LiveEvaluationSpeakerRecognition(hass, [{"user": user.id}])
    main.runtime_data = runtime
    runtime._trained = True
    runtime._enrolled_users = {user.id}
    speech = assist._stt_entity(hass, main)
    speech.entity_id = "stt.proxy"
    chat = assist._conversation_entity(hass, main)
    agent = assist.RecordingConversationAgent()
    satellite = "assist_satellite.kitchen"
    hass.states.async_set(satellite, "listening")
    diagnostics.start_live_test(hass, satellite)
    requested = asyncio.Event()
    response_policy = {"min_similarity": 0.62, "min_margin": 0.09}

    async def backend(path, payload):
        assert path == "/recognize"
        requested.set()
        if cause == "late":
            await asyncio.Future()
        if cause == "silent":
            raise InsufficientSpeechError
        if cause == "slow":
            raise asyncio.TimeoutError
        if cause == "bad":
            return {}
        if type(cause) is int:
            error = ClientError("private response body")
            error.status = cause
            raise error
        return {
            "user_id": user.id, "confidence": .95, "all_scores": {user.id: .95},
            "acceptance_thresholds": response_policy, "processing_seconds": .12,
            "queue_seconds": .02, "preprocessing_seconds": .01,
            "embedding_seconds": .08, "scoring_seconds": .01,
        }

    class Source(assist.ConcurrentSourceSTT):
        async def async_process_audio_stream(self, metadata, stream):
            result = await super().async_process_audio_stream(metadata, stream)
            await asyncio.wait_for(requested.wait(), 2)
            if cause == "provider":
                raise RuntimeError("private transcription")
            if cause == "empty":
                return stt.SpeechResult(" ", stt.SpeechResultState.SUCCESS)
            return result

    if cause == "late":
        speech._speaker_wait_ms = 0
    monkeypatch.setattr(runtime, "_async_post", backend)
    monkeypatch.setattr(stt, "async_get_speech_to_text_entity", lambda *_: Source())
    monkeypatch.setattr(stt, "schedule_whisper_analysis", lambda *_: False)
    monkeypatch.setattr(conversation.conversation, "async_get_agent", lambda *_: agent)
    events = []
    hass.bus.async_listen("speaker_recognition_detected", events.append)
    if cause == "provider":
        with pytest.raises(RuntimeError, match="private transcription"):
            await speech.async_process_audio_stream(assist._metadata(), assist._stream(1))
        assert take_correlated_recognition() is None
    else:
        result = await speech.async_process_audio_stream(assist._metadata(), assist._stream(1))
        if cause != "empty":
            await chat.async_process(assist._conversation_input(result.text))
            assert agent.received[0].context.user_id == (user.id if cause == "success" else None)
    await hass.async_block_till_done()
    assert len(events) == 1
    history = get_decision_history(hass)
    assert history.count == 1
    _, live = diagnostics.live_test_status(hass)
    response_policy["min_similarity"] = .1
    for data in (events[0].data, live, history.recent()[0]):
        assert data["recognition_reason"] == reason
        assert (data["recognition_status"] == "timeout") is (cause == "late")
        assert "private" not in repr(data)
        if cause == "success":
            assert data["backend_thresholds"] == {"min_similarity": .62, "min_margin": .09}
            assert data["queue_seconds"] == .02
            assert data["preprocessing_seconds"] == data["scoring_seconds"] == .01
            assert data["embedding_seconds"] == .08
        else:
            assert data["user_id"] is None
            assert data["backend_thresholds"] is None
            assert data["embedding_seconds"] is None


async def test_history_drops_unknown_diagnostic_values(hass):
    assert await async_setup_component(hass, DOMAIN, {})
    history = get_decision_history(hass)
    history.record_event({
        "recognition_reason": "private error",
        "queue_seconds": float("inf"),
        "embedding_seconds": -1,
        "backend_thresholds": {"min_similarity": .5, "min_margin": .1, "other": "private"},
    })
    row = history.recent()[0]
    assert "private" not in repr(row)
    assert row["queue_seconds"] is row["embedding_seconds"] is None
    assert row["backend_thresholds"] == {"min_similarity": .5, "min_margin": .1}
