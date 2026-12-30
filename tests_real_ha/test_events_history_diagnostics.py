"""Real Home Assistant acceptance tests for events, history and diagnostics."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.speaker_recognition.const import (
    CONF_BACKEND_TOKEN,
    CONF_BACKEND_URL,
    CONF_ENTRY_TYPE,
    CONF_VOICE_SAMPLES,
    DOMAIN,
    ENTRY_TYPE_MAIN,
)
from custom_components.speaker_recognition.diagnostics import (
    async_get_config_entry_diagnostics,
    claim_live_test_turn,
    live_test_status,
    record_live_test_result,
    start_live_test,
)
from custom_components.speaker_recognition.correlation import CorrelatedRecognition
from custom_components.speaker_recognition.telemetry import get_decision_history


EVENT_TYPE = "speaker_recognition_detected"


async def _setup_integration(hass: HomeAssistant) -> None:
    assert await async_setup_component(hass, DOMAIN, {})
    await hass.async_block_till_done()


def _main_entry(
    hass: HomeAssistant,
    *,
    token: str = "super-secret-token",
    options: dict[str, Any] | None = None,
) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Speaker Recognition",
        data={
            CONF_ENTRY_TYPE: ENTRY_TYPE_MAIN,
            CONF_BACKEND_URL: "http://127.0.0.1:8099",
            CONF_BACKEND_TOKEN: token,
        },
        options={CONF_VOICE_SAMPLES: [], **(options or {})},
        unique_id=ENTRY_TYPE_MAIN,
        version=2,
        minor_version=0,
    )
    entry.add_to_hass(hass)
    return entry


def _event_data(sequence: int, *, entity_id: str = "stt.speaker_recognition") -> dict[str, Any]:
    return {
        "user_id": "alice",
        "candidate_user_id": "alice",
        "confidence": 0.94,
        "similarity": 0.88,
        "margin": 0.31,
        "accepted": True,
        "all_scores": {"alice": 0.88},
        "entity_id": entity_id,
        "utterance_sequence": sequence,
        "stt_seconds": 0.20,
        "recognition_seconds": 0.05,
        "preparation_seconds": 0.01,
        "added_latency_seconds": 0.03,
        "audio_seconds": 1.25,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("unrelated", [None, "assist_satellite.hall"])
async def test_live_test_requires_conversation_on_the_same_satellite_turn(hass, unrelated):
    satellite = "assist_satellite.kitchen"
    hass.states.async_set(satellite, "listening")
    session_id = start_live_test(hass, satellite)
    assert claim_live_test_turn(hass, 1)
    assert claim_live_test_turn(hass, 2)
    decision = CorrelatedRecognition(
        user_id="alice", candidate_user_id="alice", confidence=0.9, similarity=0.9,
        margin=None, accepted=True, all_scores={"alice": 0.9},
        stt_entity_id="stt.speaker_recognition", utterance_sequence=1,
    )
    assert record_live_test_result(hass, None, decision, threshold=0, identity_eligible=True)
    session, result = live_test_status(hass)
    assert session.session_id == session_id
    assert result["conversation_checked"] is False
    assert result["identity_applied"] is False
    assert result["source_confirmed"] is False
    assert result["satellite_id"] is None
    assert not record_live_test_result(
        hass, unrelated, decision, threshold=0, identity_eligible=True,
        conversation_checked=True, identity_applied=True,
    )
    assert live_test_status(hass)[1] is None
    assert not record_live_test_result(
        hass, satellite, decision, threshold=0, identity_eligible=True,
        conversation_checked=True, identity_applied=True,
    )
    assert record_live_test_result(
        hass, satellite, replace(decision, utterance_sequence=2, profile_signature="verified"), threshold=0,
        identity_eligible=True, conversation_checked=True, identity_applied=True,
    )
    session, result = live_test_status(hass)
    assert session is None
    assert result["conversation_checked"] is True
    assert result["profile_signature"] == "verified"
    assert result["identity_applied"] is True
    assert result["source_confirmed"] is True
    assert result["satellite_id"] == satellite


@pytest.mark.asyncio
async def test_live_test_rejects_pre_arm_stt_and_requires_pipeline_owner(hass, monkeypatch):
    from custom_components.speaker_recognition import diagnostics

    satellite = "assist_satellite.kitchen"
    hass.states.async_set(satellite, "listening")
    hass.data.setdefault(DOMAIN, {})["utterance_sequence"] = 2
    start_live_test(hass, satellite)
    assert not claim_live_test_turn(hass, 2)
    decision = CorrelatedRecognition(
        user_id="alice", candidate_user_id="alice", confidence=0.9, similarity=0.9,
        margin=None, accepted=True, all_scores={"alice": 0.9},
        stt_entity_id="stt.proxy", utterance_sequence=2,
    )
    assert not record_live_test_result(
        hass, satellite, decision, threshold=0, identity_eligible=True, conversation_checked=True,
    )
    owner = asyncio.current_task()
    monkeypatch.setattr(diagnostics, "_satellite_pipeline_task", lambda *_: owner)

    async def claim(sequence, pipeline=None):
        return claim_live_test_turn(hass, sequence, pipeline_task=pipeline)

    assert not await asyncio.create_task(claim(3))
    assert await asyncio.create_task(claim(4, owner))
    diagnostics.discard_live_test_turn(hass, 4)
    assert await asyncio.create_task(claim(5, owner))
    assert record_live_test_result(
        hass, None, replace(decision, utterance_sequence=5), threshold=0, identity_eligible=True,
    )
    session, result = live_test_status(hass)
    assert session is not None
    assert result["source_confirmed"] is True and result["satellite_id"] == satellite
    assert not result["conversation_checked"]


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["decision_feedback", "review_feedback"])
async def test_feedback_rejects_same_speaker_and_accepts_guest(hass, hass_ws_client, command):
    await _setup_integration(hass)
    user = await hass.auth.async_create_user("Alice")
    history = get_decision_history(hass)
    assert history is not None
    decision_id = history.record_event({
        **_event_data(5), "user_id": user.id, "candidate_user_id": user.id,
        "all_scores": {user.id: 0.88},
    })
    client = await hass_ws_client(hass)
    message = {
        "type": f"{DOMAIN}/{command}", "decision_id": decision_id, "feedback": "wrong_speaker",
    }
    await client.send_json_auto_id({**message, "actual_user_id": user.id})
    response = await client.receive_json()
    assert response["error"]["code"] == "same_speaker"
    assert history.labelled() == []

    await client.send_json_auto_id({**message, "actual_user_id": None})
    assert (await client.receive_json())["success"]
    assert history.labelled()[0]["actual_user_id"] is None


@pytest.mark.asyncio
async def test_real_bus_event_records_one_authoritative_decision(
    hass: HomeAssistant,
) -> None:
    """A genuine HA bus event creates one history record and duplicate turn events dedupe."""
    await _setup_integration(hass)
    history = get_decision_history(hass)
    assert history is not None

    data = _event_data(1)
    hass.bus.async_fire(EVENT_TYPE, data)
    hass.bus.async_fire(EVENT_TYPE, data)
    await hass.async_block_till_done()

    records = history.recent(25)
    assert len(records) == 1
    assert records[0]["utterance_sequence"] == 1
    assert records[0]["stt_entity_id"] == "stt.speaker_recognition"
    assert records[0]["accepted"] is True


@pytest.mark.asyncio
async def test_calibration_exclusion_is_consumed_exactly_once(
    hass: HomeAssistant,
) -> None:
    """An excluded calibration turn is skipped once, then the sequence can be recorded normally."""
    await _setup_integration(hass)
    history = get_decision_history(hass)
    assert history is not None
    hass.data[DOMAIN].setdefault("calibration_excluded_utterances", set()).add(7)

    hass.bus.async_fire(EVENT_TYPE, _event_data(7))
    await hass.async_block_till_done()
    assert history.recent(25) == []
    assert 7 not in hass.data[DOMAIN]["calibration_excluded_utterances"]

    hass.bus.async_fire(EVENT_TYPE, _event_data(7))
    await hass.async_block_till_done()
    assert [item["utterance_sequence"] for item in history.recent(25)] == [7]


@pytest.mark.asyncio
async def test_repeated_component_setup_does_not_duplicate_event_listener(
    hass: HomeAssistant,
) -> None:
    """Repeated HA setup cannot record a single later event more than once."""
    await _setup_integration(hass)
    await _setup_integration(hass)
    history = get_decision_history(hass)
    assert history is not None

    hass.bus.async_fire(EVENT_TYPE, _event_data(10))
    await hass.async_block_till_done()

    assert [item["utterance_sequence"] for item in history.recent(25)] == [10]


@pytest.mark.asyncio
async def test_bus_event_history_preserves_newest_first_turn_order(
    hass: HomeAssistant,
) -> None:
    """Independent STT turns are persisted in order and exposed newest first."""
    await _setup_integration(hass)
    history = get_decision_history(hass)
    assert history is not None

    hass.bus.async_fire(EVENT_TYPE, _event_data(20))
    hass.bus.async_fire(EVENT_TYPE, _event_data(21))
    await hass.async_block_till_done()

    assert [item["utterance_sequence"] for item in history.recent(25)] == [21, 20]


@pytest.mark.asyncio
async def test_decision_history_loads_persisted_records_on_real_ha_setup(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
) -> None:
    """Existing decision history is restored from HA storage during integration setup."""
    persisted = {
        "decision_id": "persisted-decision",
        "created_at": "2026-09-14T20:00:00+00:00",
        "utterance_sequence": 33,
        "stt_entity_id": "stt.persisted",
        "accepted": True,
    }
    hass_storage[f"{DOMAIN}.decision_history"] = {
        "version": 1,
        "minor_version": 1,
        "key": f"{DOMAIN}.decision_history",
        "data": {"records": [persisted]},
    }

    await _setup_integration(hass)
    history = get_decision_history(hass)
    assert history is not None

    assert history.recent(25) == [persisted]


@pytest.mark.asyncio
async def test_malformed_persisted_history_is_filtered_without_breaking_setup(
    hass: HomeAssistant,
    hass_storage: dict[str, Any],
) -> None:
    """Malformed stored items are ignored while valid dictionary records survive."""
    valid = {"decision_id": "valid", "utterance_sequence": 44}
    hass_storage[f"{DOMAIN}.decision_history"] = {
        "version": 1,
        "minor_version": 1,
        "key": f"{DOMAIN}.decision_history",
        "data": {"records": [None, "bad", 123, valid]},
    }

    await _setup_integration(hass)
    history = get_decision_history(hass)
    assert history is not None

    assert history.recent(25) == [valid]


@pytest.mark.asyncio
async def test_config_entry_diagnostics_are_available_and_redact_tokens(
    hass: HomeAssistant,
) -> None:
    """HA config-entry diagnostics exist and never expose backend credentials."""
    secret = "backend-token-that-must-not-leak"
    entry = _main_entry(hass, token=secret, options={
        CONF_BACKEND_TOKEN: secret,
        CONF_VOICE_SAMPLES: [{
            "user": "private-user", "samples": [{"media_content_id": "private-media"}],
        }],
        "pending_enrollment": "private-pending-user",
        "backend_token_url": "http://private-backend.local",
        "profile_change": {"user_id": "private-changed-user"},
        "speaker_note_template": "private-household-name",
    })
    legacy = await async_get_config_entry_diagnostics(hass, entry)
    assert secret not in str(legacy)
    assert "private-" not in str(legacy)
    await _setup_integration(hass)

    hass.bus.async_fire(EVENT_TYPE, _event_data(50))
    await hass.async_block_till_done()
    diagnostics = await async_get_config_entry_diagnostics(hass, entry)

    assert diagnostics["entry"]["entry_id"] == entry.entry_id
    assert diagnostics["runtime"]["decision_history_count"] == 1
    assert diagnostics["entry"]["data"][CONF_BACKEND_TOKEN] != secret
    assert CONF_BACKEND_TOKEN not in diagnostics["entry"]["options"]
    assert entry.data[CONF_BACKEND_TOKEN] == ""  # stale origin
    assert secret not in str(diagnostics)
    assert "private-" not in str(diagnostics)
    assert "127.0.0.1" not in str(diagnostics)
    assert diagnostics["entry"]["data"][CONF_ENTRY_TYPE] == ENTRY_TYPE_MAIN


@pytest.mark.asyncio
async def test_config_entry_diagnostics_remain_useful_while_backend_is_offline(
    hass: HomeAssistant,
) -> None:
    """Diagnostics are generated from HA state without contacting the recognition backend."""
    entry = _main_entry(hass)
    await _setup_integration(hass)

    diagnostics = await async_get_config_entry_diagnostics(hass, entry)

    assert diagnostics["entry"]["state"] == entry.state.value
    assert diagnostics["runtime"]["loaded"] is False
    assert diagnostics["runtime"]["decision_history_count"] == 0

@pytest.mark.asyncio
async def test_joint_calibration_recalculates_stale_recommendation_from_stored_history(
    hass, hass_ws_client, hass_storage,
):
    from unittest.mock import AsyncMock
    from custom_components.speaker_recognition.recognition import SpeakerRecognition

    entry = _main_entry(hass)
    runtime = SpeakerRecognition(hass, [])
    runtime._enrolled_users = {"alice", "bob"}
    runtime._eligible_users = AsyncMock(return_value=runtime.enrolled_users)
    runtime._revisions = {"alice": "a1", "bob": "b1"}
    signature = runtime.profile_signature(runtime.enrolled_users)
    resident_records = [dict(
        decision_id=str(i), feedback="missed_speaker", actual_user_id="alice",
        created_at=f"2026-11-{1 if i < 9 else 2:02d}T12:00:00+00:00",
        candidate_user_id="alice", similarity=0.8, margin=0.02, profile_signature=signature,
        all_scores={"alice": .8, "bob": .78},
        user_id=None, accepted=False, identity_eligible=False,
    ) for i in range(15)]
    guest_records = [dict(
        decision_id=f"guest-{i}", feedback="wrong_speaker", actual_user_id=None,
        created_at="2026-11-02T12:00:00+00:00",
        candidate_user_id="alice", similarity=0.3, margin=0.02, profile_signature=signature,
        all_scores={"alice": .3, "bob": .28},
        user_id=None, accepted=False, identity_eligible=False,
    ) for i in range(3)]
    hass_storage[f"{DOMAIN}.decision_history"] = {
        "version": 1, "minor_version": 1, "key": f"{DOMAIN}.decision_history",
        "data": {"records": resident_records + guest_records},
    }
    await _setup_integration(hass)
    entry.runtime_data = runtime
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({"type": f"{DOMAIN}/calibration_analysis"})
    analysis = (await client.receive_json())["result"]["backend"]["analysis"]
    assert analysis["recommended_policy"] == {"min_similarity": 0.55, "min_margin": 0.02}
    await client.send_json_auto_id({"type": f"{DOMAIN}/apply_recommended_backend_thresholds", "entry_id": entry.entry_id})
    applied = await client.receive_json()
    assert applied["success"]
    assert entry.options["acceptance_thresholds"] == analysis["recommended_policy"]
    history = get_decision_history(hass)
    for item in resident_records[9:]:
        assert history.add_feedback(item["decision_id"], "wrong_speaker", None)
    await client.send_json_auto_id({"type": f"{DOMAIN}/apply_recommended_backend_thresholds", "entry_id": entry.entry_id})
    response = await client.receive_json()
    assert response["error"]["code"] == "insufficient_evidence"
    # Corrections invalidated the comparison. A stale action cannot save it.
    assert entry.options["acceptance_thresholds"] == analysis["recommended_policy"]
    assert "min_confidence" not in entry.options


@pytest.mark.asyncio
async def test_joint_calibration_apply_requires_evidence_and_admin(
    hass, hass_ws_client, hass_read_only_access_token,
):
    entry = _main_entry(hass)
    await _setup_integration(hass)
    message = {"type": f"{DOMAIN}/apply_recommended_backend_thresholds", "entry_id": entry.entry_id}
    client = await hass_ws_client(hass)
    await client.send_json_auto_id(message)
    assert (await client.receive_json())["error"]["code"] == "insufficient_evidence"
    readonly = await hass_ws_client(hass, hass_read_only_access_token)
    await readonly.send_json_auto_id(message)
    assert (await readonly.receive_json())["error"]["code"] == "unauthorized"
    assert "acceptance_thresholds" not in entry.options
