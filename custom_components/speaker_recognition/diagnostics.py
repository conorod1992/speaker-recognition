"""Live speaker-recognition diagnostics for real Assist satellite turns."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import time
from typing import Any
from uuid import uuid4

from homeassistant.components.diagnostics import async_redact_data
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from .const import (
    CONF_BACKEND_TOKEN,
    CONF_BACKEND_URL,
    CONF_CONVERSATION_ENTITY,
    CONF_PENDING_ENROLLMENT,
    CONF_SAMPLE,
    CONF_SAMPLES,
    CONF_SPEAKER_NOTE_TEMPLATE,
    CONF_STT_ENTITY,
    CONF_USER,
    CONF_VOICE_SAMPLES,
    DOMAIN,
)
from .correlation import CorrelatedRecognition
from .telemetry import get_decision_history
from .whisper import WhisperDetection, detect_whisper

_PRIVATE_FIELDS = {
    CONF_BACKEND_TOKEN, CONF_BACKEND_URL, "backend_token_url",
    CONF_VOICE_SAMPLES, CONF_PENDING_ENROLLMENT, CONF_USER, "user_id",
    CONF_SAMPLES, CONF_SAMPLE, "media_content_id", "profile_change",
    CONF_SPEAKER_NOTE_TEMPLATE, CONF_CONVERSATION_ENTITY, CONF_STT_ENTITY,
}
_LIVE_TEST_TIMEOUT = 90.0
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class LiveTestSession:
    """One expected normal Assist turn from a selected satellite."""

    session_id: str
    satellite_id: str
    expires_at: float
    expected_user_id: str | None = None
    claimed_utterance_sequence: int | None = None


def _domain_data(hass: HomeAssistant) -> dict[str, Any]:
    """Return integration runtime data."""
    return hass.data.setdefault(DOMAIN, {})


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: ConfigEntry
) -> dict[str, Any]:
    """Return privacy-safe diagnostics for a Speaker Recognition config entry."""
    history = get_decision_history(hass)
    recent = history.recent(25) if history is not None else []
    return {
        "entry": {
            "entry_id": entry.entry_id,
            "state": entry.state.value,
            "data": async_redact_data(dict(entry.data), _PRIVATE_FIELDS),
            "options": async_redact_data(dict(entry.options), _PRIVATE_FIELDS),
        },
        "runtime": {
            "loaded": getattr(entry, "runtime_data", None) is not None,
            "decision_history_count": len(recent),
        },
    }


def start_live_test(
    hass: HomeAssistant, satellite_id: str, expected_user_id: str | None = None
) -> str:
    """Arm a one-turn live recognition test for a selected satellite."""
    session_id = uuid4().hex
    data = _domain_data(hass)
    data["live_test_session"] = LiveTestSession(
        session_id=session_id,
        satellite_id=satellite_id,
        expires_at=time.monotonic() + _LIVE_TEST_TIMEOUT,
        expected_user_id=expected_user_id,
    )
    data.pop("live_test_result", None)
    return session_id


def live_test_status(
    hass: HomeAssistant,
) -> tuple[LiveTestSession | None, dict[str, Any] | None]:
    """Return the active live-test session and latest result, pruning expiry."""
    data = _domain_data(hass)
    session = data.get("live_test_session")
    if isinstance(session, LiveTestSession) and time.monotonic() > session.expires_at:
        data.pop("live_test_session", None)
        session = None
    if not isinstance(session, LiveTestSession):
        session = None

    result = data.get("live_test_result")
    return session, result if isinstance(result, dict) else None


def _is_unambiguous_listening_satellite(
    hass: HomeAssistant, satellite_id: str
) -> bool:
    """Return whether exactly one Assist Satellite is listening and it is selected."""
    listening = [
        state.entity_id
        for state in hass.states.async_all("assist_satellite")
        if state.state == "listening"
    ]
    return listening == [satellite_id]


def claim_live_test_turn(hass: HomeAssistant, utterance_sequence: int) -> bool:
    """Claim the armed live test when its selected satellite unambiguously enters STT."""
    data = _domain_data(hass)
    session = data.get("live_test_session")
    if not isinstance(session, LiveTestSession):
        return False
    if time.monotonic() > session.expires_at:
        data.pop("live_test_session", None)
        return False
    if session.claimed_utterance_sequence is not None:
        return False
    if not _is_unambiguous_listening_satellite(hass, session.satellite_id):
        return False

    data["live_test_session"] = replace(
        session, claimed_utterance_sequence=utterance_sequence
    )
    return True


def schedule_whisper_analysis(
    hass: HomeAssistant, sequence: int, entity_id: str | None, pcm: bytes, rate: int
) -> bool:
    """Run at most one optional analysis at a time, outside the Assist wait."""
    data = _domain_data(hass)
    current = data.get("whisper_task")
    if current is not None and not current.done():
        return False

    async def analyze() -> None:
        try:
            detection = await hass.async_add_executor_job(
                detect_whisper, pcm[:rate * 2 * 30], rate
            )
        except Exception:
            _LOGGER.exception("Whisper analysis failed for Assist turn %s", sequence)
            detection = WhisperDetection(False, 0.0, False)
        fields = {
            "whispering": detection.whispering,
            "whisper_score": detection.score,
            "whisper_available": detection.available,
            "whisper_pending": False,
            "whisper_diagnostics": detection.diagnostics() if detection.available else {},
        }
        results = data.setdefault("whisper_results", {})
        results[sequence] = fields
        while len(results) > 8:
            results.pop(next(iter(results)))
        live_result = data.get("live_test_result")
        if live_result is not None and live_result["utterance_sequence"] == sequence:
            live_result.update(fields)
        hass.bus.async_fire("speaker_recognition_whisper_detected", {
            "entity_id": entity_id, "utterance_sequence": sequence, **fields,
        })

    data["whisper_task"] = hass.async_create_background_task(
        analyze(), "Speaker Recognition whisper analysis"
    )
    return True


def record_live_test_result(
    hass: HomeAssistant,
    satellite_id: str | None,
    recognition: CorrelatedRecognition,
    *,
    threshold: float,
    identity_eligible: bool,
    conversation_checked: bool = False,
    identity_applied: bool = False,
) -> bool:
    """Store one correlated decision when it matches the armed live test."""
    data = _domain_data(hass)
    session = data.get("live_test_session")
    if not isinstance(session, LiveTestSession):
        return False
    if time.monotonic() > session.expires_at:
        data.pop("live_test_session", None)
        return False

    claimed_match = (
        session.claimed_utterance_sequence is not None
        and session.claimed_utterance_sequence == recognition.utterance_sequence
    )
    if session.claimed_utterance_sequence is not None and not claimed_match:
        return False
    if satellite_id is not None:
        if satellite_id != session.satellite_id:
            return False
    elif not claimed_match:
        return False

    data["live_test_result"] = {
        "session_id": session.session_id,
        "satellite_id": session.satellite_id,
        "user_id": recognition.user_id,
        "candidate_user_id": recognition.candidate_user_id,
        "confidence": recognition.confidence,
        "similarity": recognition.similarity,
        "margin": recognition.margin,
        "accepted": recognition.accepted,
        "all_scores": recognition.all_scores,
        "threshold": threshold,
        "identity_eligible": identity_eligible,
        "conversation_checked": conversation_checked,
        "identity_applied": identity_applied,
        "expected_user_id": session.expected_user_id,
        "recognition_status": recognition.recognition_status,
        "whispering": recognition.whispering,
        "whisper_score": recognition.whisper_score,
        "whisper_available": recognition.whisper_available,
        "whisper_pending": recognition.whisper_pending,
        "whisper_diagnostics": {},
        "stt_seconds": recognition.stt_seconds,
        "recognition_seconds": recognition.recognition_seconds,
        "preparation_seconds": recognition.preparation_seconds,
        "added_latency_seconds": recognition.added_latency_seconds,
        "audio_seconds": recognition.audio_seconds,
        "utterance_sequence": recognition.utterance_sequence,
        "stt_entity_id": recognition.stt_entity_id,
    }
    data["live_test_result"].update(
        data.get("whisper_results", {}).get(recognition.utterance_sequence, {})
    )
    if conversation_checked:
        data.pop("live_test_session", None)
    return True
