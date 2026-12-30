"""Live speaker-recognition diagnostics for real Assist satellite turns."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, replace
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
from .enrollment import _satellite_pipeline_task
from .telemetry import get_decision_history
from .whisper import WhisperDetection, detect_whisper

_PRIVATE_FIELDS = {
    CONF_BACKEND_TOKEN, CONF_BACKEND_URL, "backend_token_url",
    CONF_VOICE_SAMPLES, CONF_PENDING_ENROLLMENT, CONF_USER, "user_id",
    CONF_SAMPLES, CONF_SAMPLE, "media_content_id", "profile_change",
    CONF_SPEAKER_NOTE_TEMPLATE, CONF_CONVERSATION_ENTITY, CONF_STT_ENTITY, "source_registry",
}
_LIVE_TEST_TIMEOUT = 90.0
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class LiveTestSession:
    """One expected normal Assist turn from a selected satellite."""

    session_id: str
    satellite_id: str
    expires_at: float
    armed_after: int
    expected_user_id: str | None = None
    provisional_sequences: tuple[int, ...] = ()
    verified_sequence: int | None = None


def _domain_data(hass: HomeAssistant) -> dict[str, Any]:
    """Return integration runtime data."""
    return hass.data.setdefault(DOMAIN, {})


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: ConfigEntry
) -> dict[str, Any]:
    """Return privacy-safe diagnostics for a Speaker Recognition config entry."""
    history = get_decision_history(hass)
    return {
        "entry": {
            "entry_id": entry.entry_id,
            "state": entry.state.value,
            "data": async_redact_data(dict(entry.data), _PRIVATE_FIELDS),
            "options": async_redact_data(dict(entry.options), _PRIVATE_FIELDS),
        },
        "runtime": {
            "loaded": getattr(entry, "runtime_data", None) is not None,
            "decision_history_count": history.count if history is not None else 0,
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
        armed_after=data.get("utterance_sequence", 0),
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


def claim_live_test_turn(
    hass: HomeAssistant, utterance_sequence: int, *, pipeline_task: asyncio.Task | None = None
) -> bool:
    """Prefer exact pipeline ownership. Listening state alone is only a hint."""
    data = _domain_data(hass)
    session = data.get("live_test_session")
    if not isinstance(session, LiveTestSession):
        return False
    if time.monotonic() > session.expires_at:
        data.pop("live_test_session", None)
        return False
    if utterance_sequence <= session.armed_after or session.verified_sequence is not None:
        return False
    task = _satellite_pipeline_task(hass, session.satellite_id)
    if task is not None:
        if task is not (pipeline_task or asyncio.current_task()):
            return False
        data["live_test_session"] = replace(
            session, verified_sequence=utterance_sequence, provisional_sequences=(),
        )
        data.pop("live_test_result", None)
    else:
        state = hass.states.get(session.satellite_id)
        if state is None or state.state != "listening":
            return False
        # A browser can begin STT at the same time. Allow either turn to
        # provide the matching satellite ID without blocking the other one.
        data["live_test_session"] = replace(
            session, provisional_sequences=(*session.provisional_sequences[-7:], utterance_sequence)
        )
    return True


def discard_live_test_turn(hass: HomeAssistant, sequence: int) -> None:
    """Release a failed or unrelated claim without touching other candidates."""
    data = _domain_data(hass)
    session = data.get("live_test_session")
    if not isinstance(session, LiveTestSession):
        return
    data["live_test_session"] = replace(
        session,
        verified_sequence=None if session.verified_sequence == sequence else session.verified_sequence,
        provisional_sequences=tuple(s for s in session.provisional_sequences if s != sequence),
    )
    previous = data.get("live_test_result")
    if previous and previous.get("utterance_sequence") == sequence:
        data.pop("live_test_result", None)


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
    conversation_entry_id: str | None = None,
    identity_applied: bool = False,
    identity_policy: str | None = None,
    identity_blocked_reason: str | None = None,
    signed_in_context: bool | None = None,
) -> bool:
    """Store one correlated decision when it matches the armed live test."""
    data = _domain_data(hass)
    session = data.get("live_test_session")
    if not isinstance(session, LiveTestSession):
        return False
    if time.monotonic() > session.expires_at:
        data.pop("live_test_session", None)
        return False

    sequence = recognition.utterance_sequence
    verified = sequence == session.verified_sequence
    if sequence <= session.armed_after or not (verified or sequence in session.provisional_sequences):
        return False
    if ((satellite_id is not None and satellite_id != session.satellite_id)
            or (conversation_checked and satellite_id is None and not verified)):
        discard_live_test_turn(hass, sequence)
        return False

    confirmed = verified or (conversation_checked and satellite_id == session.satellite_id)

    data["live_test_result"] = {
        "session_id": session.session_id,
        "created_at": recognition.created_at,
        "profile_signature": recognition.profile_signature,
        "satellite_id": session.satellite_id if confirmed else None,
        "source_confirmed": confirmed,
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
        "conversation_entry_id": conversation_entry_id,
        "identity_applied": identity_applied,
        "identity_policy": identity_policy,
        "identity_blocked_reason": identity_blocked_reason,
        "signed_in_context": signed_in_context if conversation_checked else None,
        "expected_user_id": session.expected_user_id,
        "recognition_status": recognition.recognition_status,
        "backend_processing_seconds": recognition.backend_processing_seconds,
        **asdict(recognition.diagnostics),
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
