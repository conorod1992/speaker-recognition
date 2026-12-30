"""Task-local correlation between STT recognition and conversation processing."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from weakref import ReferenceType, ref


RECOGNITION_REASONS = frozenset({
    "backend_unavailable", "insufficient_speech", "invalid_response", "no_profiles",
    "post_stt_deadline", "provider_failure", "queue_busy", "request_timeout",
    "stale_revision", "unsupported_audio",
})


@dataclass
class RecognitionDiagnostics:
    """Optional metadata for one call. Never include request text or error bodies."""

    recognition_reason: str | None = None
    backend_thresholds: dict[str, float] | None = None
    queue_seconds: float | None = None
    preprocessing_seconds: float | None = None
    embedding_seconds: float | None = None
    scoring_seconds: float | None = None

    @classmethod
    def from_values(cls, values: dict) -> RecognitionDiagnostics:
        """Only copy bounded numeric metadata from a service response or bus event."""
        def seconds(name: str) -> float | None:
            value = values.get(name)
            return float(value) if type(value) in (float, int) and 0 <= value < 86400 else None

        thresholds = None
        limits = values.get("backend_thresholds")
        if isinstance(limits, dict):
            minimum, margin = limits.get("min_similarity"), limits.get("min_margin")
            if (type(minimum) in (float, int) and 0 <= minimum <= 1
                    and type(margin) in (float, int) and 0 <= margin <= 2):
                thresholds = {"min_similarity": float(minimum), "min_margin": float(margin)}
        reason = values.get("recognition_reason")
        return cls(
            recognition_reason=reason if isinstance(reason, str) and reason in RECOGNITION_REASONS else None,
            backend_thresholds=thresholds,
            queue_seconds=seconds("queue_seconds"),
            preprocessing_seconds=seconds("preprocessing_seconds"),
            embedding_seconds=seconds("embedding_seconds"),
            scoring_seconds=seconds("scoring_seconds"),
        )


@dataclass(frozen=True)
class EnrollmentTurn:
    """Keep the capture outcome with its utterance even after the session expires."""

    session_id: str
    satellite_id: str
    captured: bool | None  # None until the Conversation source is confirmed.
    retry_message: str | None = None

    @property
    def reply(self) -> str:
        if self.captured:
            return "Voice sample recorded."
        return self.retry_message or "Voice sample not saved. Please try recording it again."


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
    enrollment: EnrollmentTurn | None = None
    profile_signature: str | None = None
    diagnostics: RecognitionDiagnostics = field(default_factory=RecognitionDiagnostics)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def recognition_status(self) -> str:
        """Distinguish an evaluated utterance from an unavailable result."""
        if self.timed_out:
            return "timeout"
        if self.insufficient_speech:
            return "insufficient_speech"
        return "evaluated" if self.candidate_user_id else "unavailable"


@dataclass
class AssistTurn:
    """A single STT invocation prepared by one Assist pipeline task."""

    owner: ReferenceType[asyncio.Task]
    provider: object
    metadata: object
    claimed: bool = False
    decision: CorrelatedRecognition | None = None


@dataclass
class _DirectTurn:
    """Unprepared callers can only hand a decision back to their own task."""

    owner: ReferenceType[asyncio.Task] | None
    decision: CorrelatedRecognition | None


def _task() -> asyncio.Task | None:
    try:
        return asyncio.current_task()
    except RuntimeError:
        # Also support a synchronous caller outside an event loop.
        return None


_current_recognition: ContextVar[_DirectTurn | AssistTurn | None] = ContextVar(
    "speaker_recognition_current_turn", default=None
)


def prepare_assist_turn(provider: object, metadata: object) -> None:
    """HA asks for audio processing in the pipeline before it dispatches STT.

    Some Core versions run transcription in a child task, which inherits
    context values but cannot set a ContextVar in its parent. Share one
    request-specific object. No global, transcript or time-based lookup.
    """
    if (owner := asyncio.current_task()) is not None:
        _current_recognition.set(AssistTurn(ref(owner), provider, metadata))


def begin_stt_turn(provider: object, metadata: object) -> AssistTurn | None:
    """Claim the exact preparation once, or use ordinary task-local handoff."""
    turn = _current_recognition.get()
    clear_correlated_recognition()
    if (not isinstance(turn, AssistTurn) or turn.claimed or turn.provider is not provider
            or turn.metadata is not metadata):
        return None
    owner = turn.owner()
    if owner is None or owner.done():
        return None
    turn.claimed = True
    return turn


def clear_correlated_recognition() -> None:
    """Clear any recognition decision inherited by the current task."""
    _current_recognition.set(None)


def set_correlated_recognition(
    result: CorrelatedRecognition, turn: AssistTurn | None = None
) -> None:
    """Return one decision to the originating pipeline, including from child STT."""
    if turn is None:
        owner = _task()
        _current_recognition.set(_DirectTurn(ref(owner) if owner else None, result))
        return
    turn.decision = result
    if turn.owner() is asyncio.current_task():
        _current_recognition.set(turn)


def take_correlated_recognition() -> CorrelatedRecognition | None:
    """Only the calling pipeline can consume its decision, exactly once."""
    result = _current_recognition.get()
    clear_correlated_recognition()
    if result is None:
        return None
    caller = _task()
    if result.owner is None:
        if caller is not None:
            return None
    elif caller is None or result.owner() is not caller:
        return None
    decision, result.decision = result.decision, None
    return decision
