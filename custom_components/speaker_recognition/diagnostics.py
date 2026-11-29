"""Live speaker-recognition diagnostics for real Assist satellite turns."""

from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Any
from uuid import uuid4

from homeassistant.components.diagnostics import async_redact_data
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from .const import CONF_BACKEND_TOKEN, DOMAIN
from .correlation import CorrelatedRecognition
from .telemetry import get_decision_history
from .whisper import cached_detection

_LIVE_TEST_TIMEOUT = 90.0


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
            "title": entry.title,
            "state": entry.state.value,
            "data": async_redact_data(dict(entry.data), {CONF_BACKEND_TOKEN}),
            "options": async_redact_data(dict(entry.options), {CONF_BACKEND_TOKEN}),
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


def _whisper_diagnostics(
    data: dict[str, Any], recognition: CorrelatedRecognition
) -> dict[str, float]:
    """Return component features from the exact whisper analysis, without raw audio."""
    audio_cache = data.get("utterance_audio")
    if not isinstance(audio_cache, dict):
        return {}

    cached_audio = audio_cache.get(recognition.utterance_sequence)
    if (
        not isinstance(cached_audio, tuple)
        or len(cached_audio) != 2
        or not isinstance(cached_audio[0], bytes)
        or not isinstance(cached_audio[1], int)
    ):
        return {}

    detection = cached_detection(cached_audio[0], cached_audio[1])
    return detection.diagnostics() if detection is not None else {}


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
        "whisper_diagnostics": _whisper_diagnostics(data, recognition),
        "stt_seconds": recognition.stt_seconds,
        "recognition_seconds": recognition.recognition_seconds,
        "preparation_seconds": recognition.preparation_seconds,
        "added_latency_seconds": recognition.added_latency_seconds,
        "audio_seconds": recognition.audio_seconds,
        "utterance_sequence": recognition.utterance_sequence,
        "stt_entity_id": recognition.stt_entity_id,
    }
    if conversation_checked:
        data.pop("live_test_session", None)
    return True
