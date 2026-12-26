"""Task-local correlation between STT recognition and conversation processing."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class CorrelatedRecognition:
    """Speaker and speech-style decision produced by one specific Assist STT turn."""

    user_id: str | None
    candidate_user_id: str
    confidence: float
    similarity: float
    margin: float | None
    accepted: bool
    all_scores: dict[str, float]
    stt_entity_id: str | None
    utterance_sequence: int
    engine_id: str = "resemblyzer"
    backend_processing_seconds: float = 0.0
    whispering: bool = False
    whisper_score: float = 0.0
    whisper_available: bool = False
    stt_seconds: float = 0.0
    recognition_seconds: float = 0.0
    preparation_seconds: float = 0.0
    added_latency_seconds: float = 0.0
    audio_seconds: float | None = None
    timed_out: bool = False
    insufficient_speech: bool = False
    whisper_pending: bool = False
    enrollment_session_id: str | None = None
    profile_signature: str | None = None

    @property
    def recognition_status(self) -> str:
        """Distinguish an evaluated utterance from an unavailable result."""
        if self.timed_out:
            return "timeout"
        if self.insufficient_speech:
            return "insufficient_speech"
        return "evaluated" if self.candidate_user_id else "unavailable"


_current_recognition: ContextVar[CorrelatedRecognition | None] = ContextVar(
    "speaker_recognition_current_turn", default=None
)


def clear_correlated_recognition() -> None:
    """Clear any recognition decision inherited by the current task."""
    _current_recognition.set(None)


def set_correlated_recognition(result: CorrelatedRecognition) -> None:
    """Attach a recognition decision to the current Assist pipeline task."""
    _current_recognition.set(result)


def take_correlated_recognition() -> CorrelatedRecognition | None:
    """Consume the recognition decision attached to the current Assist task."""
    result = _current_recognition.get()
    _current_recognition.set(None)
    return result
