"""Verify that late or unsuccessful recognition is distinguishable on the actual HA bus."""

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta
from time import perf_counter

from aiohttp import ClientError
import pytest
from homeassistant.config_entries import ConfigEntryState
from homeassistant.setup import async_setup_component

from custom_components.speaker_recognition import conversation, diagnostics, stt
from custom_components.speaker_recognition.const import DOMAIN
from custom_components.speaker_recognition.correlation import take_correlated_recognition
from custom_components.speaker_recognition.live_evaluation import LiveModelEvaluation, get_live_model_evaluation
from custom_components.speaker_recognition.profile_state import shadow_revision
from custom_components.speaker_recognition.recognition import InsufficientSpeechError
from custom_components.speaker_recognition.runtime import LiveEvaluationSpeakerRecognition
from custom_components.speaker_recognition.telemetry import get_decision_history
from tests_real_ha import test_concurrency_failure_isolation as assist


pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize(("cause", "reason"), [
    (503, "queue_busy"), (409, "stale_revision"), ("slow", "request_timeout"),
    ("late", "post_stt_deadline"), ("silent", "insufficient_speech"),
    (401, "backend_unavailable"), ("bad", "invalid_response"), ("success", None),
    ("provider", "provider_failure"), ("empty", "provider_failure"), ("signed_in", None),
])
async def test_reason_and_acknowledged_timing_survive_history_merge(hass, monkeypatch, cause, reason):
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.auth.async_create_user("Owner")
    user = await hass.auth.async_create_user("Review test")
    main = assist._main_entry(hass)
    main.mock_state(hass, ConfigEntryState.LOADED)
    runtime = LiveEvaluationSpeakerRecognition(hass, [{"user": user.id}])
    main.runtime_data = runtime
    runtime._trained = True
    runtime._enrolled_users = {user.id}
    evaluation = get_live_model_evaluation(hass)
    if cause in ("provider", "empty"):
        evaluation.start()
        runtime._shadow_engine_id = "ecapa_tdnn"
        runtime._shadow_enrolled_users = {user.id}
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
    original_timestamp = None
    if cause == "provider":
        with pytest.raises(RuntimeError, match="private transcription"):
            await speech.async_process_audio_stream(assist._metadata(), assist._stream(1))
        assert take_correlated_recognition() is None
    else:
        result = await speech.async_process_audio_stream(assist._metadata(), assist._stream(1))
        stt_only = diagnostics.live_test_status(hass)[1]
        assert stt_only["signed_in_context"] is None
        original_timestamp = stt_only["created_at"]
        if cause != "empty":
            incoming = assist._conversation_input(result.text)
            expected_identity = user.id if cause == "success" else None
            if cause == "signed_in":
                incoming = replace(incoming, context=conversation.Context(user_id="browser-user"))
                expected_identity = "browser-user"
            await chat.async_process(incoming)
            assert agent.received[0].context.user_id == expected_identity
    await hass.async_block_till_done()
    if cause in ("provider", "empty"):
        assert evaluation.status()["waiting_for_utterance"]
    assert len(events) == 1
    history = get_decision_history(hass)
    assert history.count == 1
    _, live = diagnostics.live_test_status(hass)
    assert datetime.fromisoformat(live["created_at"]).utcoffset() == timedelta(0)
    if original_timestamp:
        assert live["created_at"] == original_timestamp
    signed_in = None if cause in ("provider", "empty") else cause == "signed_in"
    assert live["signed_in_context"] is history.recent()[0]["signed_in_context"] is signed_in
    response_policy["min_similarity"] = .1
    for data in (events[0].data, live, history.recent()[0]):
        assert data["recognition_reason"] == reason
        assert (data["recognition_status"] == "timeout") is (cause == "late")
        assert "private" not in repr(data)
        if cause in ("success", "signed_in"):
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


async def test_live_trial_uses_exact_sequence_and_prep_overrun(hass):
    evaluation = LiveModelEvaluation(hass)
    evaluation.start()

    def begin(sequence):
        return evaluation.begin_pair(
            audio_data=b"same pcm", started_at=perf_counter(), utterance_sequence=sequence
        )

    abandoned = begin(1)
    evaluation.abandon_utterance(1)
    current = begin(2)
    assert current and current != abandoned
    evaluation.abandon_utterance(1)
    evaluation.record_authoritative_result(abandoned, None, call_seconds=.1)
    timing = dict(stt_seconds=.2, added_latency_seconds=.15, preparation_seconds=.05,
                  recognition_seconds=.15, utterance_sequence=2)
    assert not evaluation.attach_assist_timing(b"same pcm", dict(timing, utterance_sequence=1))
    assert not evaluation.attach_assist_timing(b"other pcm", timing)
    assert evaluation.attach_assist_timing(b"same pcm", timing)
    assert not evaluation.attach_assist_timing(b"same pcm", timing)
    assert "authoritative_error" not in evaluation._current

    # STT finished before preparation began. The active engine retains actual
    # pipeline delay and the simulated model still incurs the 50 ms overrun.
    active = {"call_seconds": .099}
    shadow = {"call_seconds": .120}
    timing["authoritative"] = active
    evaluation._apply_effective_latency(timing, active)
    evaluation._apply_effective_latency(timing, shadow)
    assert active["effective_added_latency_seconds"] == .15
    assert shadow["effective_added_latency_seconds"] == pytest.approx(.17)
    assert shadow["effective_added_latency_upper_bound"] is False
    timing["added_latency_seconds"] = 0.0
    evaluation._apply_effective_latency(timing, shadow)
    assert shadow["effective_added_latency_seconds"] == pytest.approx(.02)
    assert shadow["effective_added_latency_upper_bound"] is True


async def test_live_evaluation_rechecks_paired_profiles_before_labelling_and_on_poll(
    hass, hass_ws_client, monkeypatch,
):
    """Run a versioned Assist trial through the shadow observer and admin websocket."""
    assert await async_setup_component(hass, DOMAIN, {})
    user = await hass.auth.async_create_user("Review test")
    main = assist._main_entry(hass)
    main.mock_state(hass, ConfigEntryState.LOADED)
    runtime = LiveEvaluationSpeakerRecognition(hass, [{"user": user.id}])
    main.runtime_data = runtime
    runtime.versioned = runtime._trained = True
    runtime._enrolled_users = runtime._shadow_enrolled_users = {user.id}
    runtime._shadow_engine_id = "ecapa_tdnn"
    speech = assist._stt_entity(hass, main)
    speech.entity_id = "stt.proxy"

    def profile(revision):
        runtime._revisions = {user.id: revision}
        runtime._shadow_revisions = {user.id: shadow_revision(revision)}

    async def backend(path, payload, **kwargs):
        primary = path == "/recognize"
        assert payload["profile_revisions"] == (runtime._revisions if primary else runtime._shadow_revisions)
        return {
            "user_id": user.id, "candidate_user_id": user.id, "confidence": .95,
            "all_scores": {user.id: .95}, "similarity": .95, "margin": None,
            "accepted": True, "processing_seconds": .01,
            "engine_id": runtime.engine_id if primary else runtime.shadow_engine_id,
            "acceptance_thresholds": runtime.backend_policy,
        }

    async def stream():
        yield bytes(48000)  # 1.5 s, enough for two of the three experimental prefixes.

    client = await hass_ws_client(hass)

    async def call(command, *, success=True, **kwargs):
        await client.send_json_auto_id({"type": f"{DOMAIN}/evaluation_{command}", **kwargs})
        reply = await client.receive_json()
        assert reply["success"] is success, reply
        return reply.get("result")

    monkeypatch.setattr(runtime, "_async_post", backend)
    monkeypatch.setattr(stt, "async_get_speech_to_text_entity", lambda *_: assist.ConcurrentSourceSTT())
    monkeypatch.setattr(stt, "schedule_whisper_analysis", lambda *_: False)
    profile("revision1")
    await call("start")
    await speech.async_process_audio_stream(assist._metadata(), stream())
    await hass.async_block_till_done()
    pending = (await call("status"))["pending"]
    assert set(pending["shadow_prefixes"]) == {"1.0", "1.5"}
    assert "shadow_error" not in pending
    profile("revision2")
    assert (await call("status"))["pending"]["shadow_error"]
    await call("label", trial_id=pending["trial_id"], actual_user_id=user.id, success=False)
    profile("revision1")
    result = await call("label", trial_id=pending["trial_id"], actual_user_id=user.id)
    assert result["trial_count"] == 1
    assert result["shadow_prefixes"]["1.5"]["paired_full"]["trials"] == 1
    profile("revision2")
    stale = await call("status")
    assert stale["trial_count"] == 0
    assert stale["excluded_trial_count"] == stale["saved_trial_count"] == 1
    assert stale["authoritative"] is stale["shadow"] is None
    assert all(value is None for value in stale["shadow_prefixes"].values())


@pytest.mark.parametrize(("error", "retry"), [
    ("EngineLoadError", True), ("ValueError", False), ("PermissionError", False), (None, True),
])
async def test_setup_only_retries_transient_shadow_loading(hass, monkeypatch, error, retry):
    """Retry a missing optional profile on reload without blocking primary Assist."""
    user = await hass.auth.async_create_user("Optional engine")
    runtime = LiveEvaluationSpeakerRecognition(hass, [{"user": user.id, "samples": []}])
    scheduled = []

    async def health(path):
        assert path == "/health"
        return {
            "trained": True, "enrolled_users": [user.id],
            "shadow_engine_id": "ecapa_tdnn", "shadow_enrolled_users": [],
            "shadow_error": error,
        }

    monkeypatch.setattr(runtime, "_async_get", health)
    monkeypatch.setattr(runtime, "_schedule_shadow_training", scheduled.append)
    assert await runtime.async_refresh_status()
    assert runtime.enrolled_users == {user.id}
    assert scheduled == ([{user.id}] if retry else [])
