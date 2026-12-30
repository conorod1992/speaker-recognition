"""Persist lightweight speaker-recognition decisions for calibration."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.event import async_track_point_in_utc_time
from homeassistant.util import dt as dt_util
from homeassistant.helpers.storage import Store

from .const import DOMAIN
from .correlation import CorrelatedRecognition, RecognitionDiagnostics

_STORAGE_VERSION = 1
_STORAGE_KEY = f"{DOMAIN}.decision_history"
_AUDIO_STORAGE_VERSION = 1
_AUDIO_STORAGE_KEY = f"{DOMAIN}.decision_review_audio"
_MAX_DECISIONS = 200
_REVIEW_PAGE_SIZE = 10
_MAX_REVIEW_AUDIO = 10
_MAX_REVIEW_AUDIO_SECONDS = 30
_MAX_PENDING_SHADOW = 20
_SAVE_DELAY = 5


@dataclass
class DecisionRecord:
    """One audio-free recognition decision and optional user feedback."""

    decision_id: str
    created_at: str
    satellite_id: str | None
    user_id: str | None
    candidate_user_id: str
    confidence: float
    similarity: float
    margin: float | None
    accepted: bool
    identity_eligible: bool
    threshold: float
    all_scores: dict[str, float]
    stt_seconds: float
    recognition_seconds: float
    preparation_seconds: float
    added_latency_seconds: float
    audio_seconds: float | None
    utterance_sequence: int | None
    stt_entity_id: str | None
    recognition_status: str = "evaluated"
    recognition_reason: str | None = None
    backend_thresholds: dict[str, float] | None = None
    queue_seconds: float | None = None
    preprocessing_seconds: float | None = None
    embedding_seconds: float | None = None
    scoring_seconds: float | None = None
    engine_id: str = "resemblyzer"
    profile_signature: str | None = None
    conversation_entry_id: str | None = None
    identity_applied: bool | None = None
    identity_policy: str | None = None
    identity_blocked_reason: str | None = None
    signed_in_context: bool | None = None
    backend_processing_seconds: float = 0.0
    feedback: str | None = None
    actual_user_id: str | None = None
    shadow_engine_id: str | None = None
    shadow_profile_signature: str | None = None
    shadow_candidate_user_id: str | None = None
    shadow_similarity: float | None = None
    shadow_margin: float | None = None
    shadow_all_scores: dict[str, float] | None = None
    shadow_processing_seconds: float | None = None


@dataclass(frozen=True)
class ReviewRetention:
    """Count-bounded by default, with optional automatic expiry or opt-out."""

    enabled: bool = True
    max_clips: int = _MAX_REVIEW_AUDIO
    max_days: int = 0

    @classmethod
    def load(cls, values) -> ReviewRetention:
        if not isinstance(values, dict):
            return cls()
        count = values.get("max_clips", _MAX_REVIEW_AUDIO)
        days = values.get("max_days", 0)
        return cls(
            enabled=values.get("enabled", True) is True,
            max_clips=count if type(count) is int and 1 <= count <= _MAX_REVIEW_AUDIO else _MAX_REVIEW_AUDIO,
            max_days=days if type(days) is int and 0 <= days <= 3650 else 0,
        )


def _dismissed_ids(records: list) -> set[str]:
    """Collect valid dismissal markers even if other rows are damaged."""
    return {
        row["decision_id"] for row in records
        if isinstance(row, dict) and row.get("review_dismissed")
        and isinstance(row.get("decision_id"), str)
    }


class DecisionHistory:
    """Bounded persistent recognition history plus a tiny playable review queue."""

    def __init__(self, hass: HomeAssistant) -> None:
        self._hass = hass
        self.revision = 0
        self._review_listeners: set[Callable[[], None]] = set()
        self._notify_pending = False
        self._store = Store[dict[str, Any]](
            hass, _STORAGE_VERSION, _STORAGE_KEY, private=True, atomic_writes=True,
            serialize_in_event_loop=False,
        )
        self._retention = ReviewRetention()
        self._privacy_lock = asyncio.Lock()
        self._cancel_expiry = None
        self._cleared_through = -1
        self._deleted_through = -1
        self._audio_store = Store[dict[str, Any]](
            hass, _AUDIO_STORAGE_VERSION, _AUDIO_STORAGE_KEY, private=True, atomic_writes=True,
            serialize_in_event_loop=False,
        )
        self._records: list[dict[str, Any]] = []
        # A single reversible edit per retained decision. Never persist old
        # labels, expose them in history, or carry undo across cleanup/restart.
        self._feedback_edits: dict[str, tuple[str, str | None, str | None]] = {}
        self._review_audio: list[dict[str, Any]] = []
        self._pending_shadow: dict[tuple[int, str | None], dict[str, Any]] = {}

    async def async_load(self) -> None:
        """Load persisted history and the independently bounded review clips."""
        self._feedback_edits.clear()
        data = await self._store.async_load()
        records = data.get("records", []) if isinstance(data, dict) else []
        if isinstance(records, list):
            self._records = [item for item in records if isinstance(item, dict)][
                -_MAX_DECISIONS:
            ]

        # Older panels could submit feedback after dismissal. Keep timing
        # observations but never use such labels as ground truth.
        for item in self._records:
            if item.get("review_dismissed"):
                item.pop("feedback", None)
                item.pop("actual_user_id", None)

        # STT sequences are process-local, while decisions survive restart. Start
        # beyond every retained turn so new scores/audio cannot inherit old labels.
        domain_data = self._hass.data.setdefault(DOMAIN, {})
        domain_data["utterance_sequence"] = max(
            [int(domain_data.get("utterance_sequence", 0))]
            + [
                item["utterance_sequence"]
                for item in self._records
                if type(item.get("utterance_sequence")) is int
            ]
        )

        audio_data = await self._audio_store.async_load()
        clips = audio_data.get("clips", []) if isinstance(audio_data, dict) else []
        if isinstance(audio_data, dict):
            self._retention = ReviewRetention.load(audio_data.get("retention"))
        dates = {row["decision_id"]: row.get("created_at") for row in self._records
                 if isinstance(row.get("decision_id"), str)}
        # A crash can leave audio one write behind dismissal or history
        # eviction. No playable clip may outlive its review decision.
        dismissed = _dismissed_ids(self._records)
        if isinstance(clips, list):
            valid: list[dict[str, Any]] = []
            for item in clips:
                if not isinstance(item, dict):
                    continue
                decision_id = item.get("decision_id")
                pcm_base64 = item.get("pcm_base64")
                sample_rate = item.get("sample_rate")
                if (
                    isinstance(decision_id, str)
                    and decision_id
                    and decision_id in dates
                    and decision_id not in dismissed
                    and isinstance(pcm_base64, str)
                    and pcm_base64
                    and isinstance(sample_rate, int)
                    and sample_rate > 0
                ):
                    valid.append(
                        {
                            "decision_id": decision_id,
                            "created_at": item.get("created_at") or dates.get(decision_id),
                            "pcm_base64": pcm_base64,
                            "sample_rate": sample_rate,
                        }
                    )
            self._review_audio = valid[-_MAX_REVIEW_AUDIO:]
        if self._prune_audio() or (isinstance(clips, list) and len(clips) != len(self._review_audio)):
            await self._audio_store.async_save(self._audio_payload())
        self._schedule_expiry()
        self._hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STOP, self._stop_expiry)

    def _history_payload(self) -> dict:
        """Detach mutable decision fields before off-loop serialization."""
        return {"records": [dict(row) for row in self._records[-_MAX_DECISIONS:]]}

    @callback
    def async_subscribe_reviews(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Invalidate open review pages without sending decision or audio data."""
        self._review_listeners.add(listener)
        return lambda: self._review_listeners.discard(listener)

    def _reviews_changed(self) -> None:
        if self._review_listeners and not self._notify_pending:
            self._notify_pending = True
            self._hass.loop.call_soon(self._notify_reviews)

    @callback
    def _notify_reviews(self) -> None:
        self._notify_pending = False
        for listener in tuple(self._review_listeners):
            listener()

    def _schedule_save(self) -> None:
        """Coalesce persistence so ordinary Assist use does not write every turn."""
        self.revision += 1
        self._reviews_changed()
        self._store.async_delay_save(self._history_payload, _SAVE_DELAY)

    def _schedule_audio_save(self) -> None:
        """Persist only the small rolling playable-audio queue."""
        self._reviews_changed()
        snapshot = self._audio_payload()
        self._audio_store.async_delay_save(lambda: snapshot, _SAVE_DELAY)
        self._schedule_expiry()

    def _audio_payload(self) -> dict:
        return {"clips": list(self._review_audio), "retention": asdict(self._retention)}

    async def _save_retention(self) -> None:
        """Verify the requested removal. HA Store logs some write failures."""
        if self._hass.is_stopping:
            raise OSError("Home Assistant is stopping. Check audio settings after startup.")
        payload = self._audio_payload()
        await self._audio_store.async_save(payload)
        # A new turn may have queued a delayed save on the writer. Reading
        # through it would verify that in-memory copy instead of the disk.
        stored = await Store(self._hass, _AUDIO_STORAGE_VERSION, _AUDIO_STORAGE_KEY).async_load()
        # A new turn may have arrived while saving. Only previously removed
        # recordings and a different policy would violate this operation.
        allowed = {clip["decision_id"] for clip in payload["clips"] + self._review_audio}
        if (not isinstance(stored, dict) or stored.get("retention") != payload["retention"]
                or not isinstance(stored.get("clips"), list)
                or any(not isinstance(clip, dict) or clip.get("decision_id") not in allowed
                       for clip in stored["clips"])):
            raise OSError("Unverified review audio settings")

    def _expires_at(self, clip: dict) -> datetime:
        try:
            created = datetime.fromisoformat(clip["created_at"])
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            return created + timedelta(days=self._retention.max_days)
        except (KeyError, TypeError, ValueError, OverflowError):
            return datetime.min.replace(tzinfo=timezone.utc)

    def _prune_audio(self) -> bool:
        """A missing timestamp cannot establish that a clip is within an age limit."""
        before = len(self._review_audio)
        if not self._retention.enabled:
            self._review_audio.clear()
        elif self._retention.max_days:
            now = dt_util.utcnow()
            self._review_audio = [clip for clip in self._review_audio if self._expires_at(clip) > now]
        self._review_audio = self._review_audio[-self._retention.max_clips:]
        return before != len(self._review_audio)

    @callback
    def _stop_expiry(self, _event=None) -> None:
        if self._cancel_expiry is not None:
            self._cancel_expiry()
            self._cancel_expiry = None

    def _schedule_expiry(self) -> None:
        self._stop_expiry()
        if self._retention.max_days and self._review_audio:
            expires = min(self._expires_at(clip) for clip in self._review_audio)
            self._cancel_expiry = async_track_point_in_utc_time(
                self._hass, self._async_expire, expires
            )

    async def _async_expire(self, _now) -> None:
        async with self._privacy_lock:
            self._cancel_expiry = None
            if self._prune_audio():
                self._reviews_changed()
                try:
                    await self._save_retention()
                except OSError:
                    self._schedule_audio_save()
            self._schedule_expiry()

    def _check_expiry(self) -> None:
        if self._prune_audio():
            self._schedule_audio_save()

    def retention_settings(self) -> dict:
        self._check_expiry()
        return {**asdict(self._retention), "retained": len(self._review_audio)}

    async def async_set_retention(self, policy: ReviewRetention | None = None, *, clear=False) -> dict:
        """Persist the policy and remaining clips together before acknowledging."""
        async with self._privacy_lock:
            before = len(self._review_audio)
            was_disabled = not self._retention.enabled
            if policy is not None:
                # An expiry callback can run late after the host resumes.
                self._prune_audio()
                self._retention = policy
            domain = self._hass.data.setdefault(DOMAIN, {})
            if clear or not self._retention.enabled or was_disabled:
                # A late STT event or Conversation enrichment cannot put back
                # a clip the administrator just cleared.
                self._cleared_through = max(
                    self._cleared_through, domain.get("utterance_sequence", 0),
                    *(row["utterance_sequence"] for row in self._records
                      if type(row.get("utterance_sequence")) is int),
                )
                domain.get("utterance_audio", {}).clear()
                self._review_audio.clear()
            self._prune_audio()
            removed = before - len(self._review_audio)
            self._schedule_expiry()
            try:
                # Saving a policy can flush clips before the usual delayed
                # history write. Keep their review decisions across restart.
                if policy is not None and self._review_audio:
                    await self._store.async_save(self._history_payload())
                await self._save_retention()
            except OSError:
                # A failed enable must not restart collection. A failed
                # clear/disable still takes effect in memory immediately.
                if was_disabled and self._retention.enabled:
                    self._retention = ReviewRetention(
                        enabled=False, max_days=self._retention.max_days,
                        max_clips=self._retention.max_clips,
                    )
                    self._review_audio.clear()
                self._schedule_audio_save()
                raise
            self._reviews_changed()
            return {**self.retention_settings(), "removed": removed}

    async def async_delete_local_history(self) -> None:
        """Disable playback storage and forget all turns up to the cleanup boundary."""
        await self.async_set_retention(ReviewRetention(enabled=False), clear=True)
        async with self._privacy_lock:
            self._deleted_through = max(
                self._cleared_through, self._hass.data[DOMAIN].get("utterance_sequence", 0)
            )
            self._pending_shadow.clear()
            self._feedback_edits.clear()
            self._records.clear()
            self.revision += 1
            self._reviews_changed()
            await self._store.async_save({"records": []})
            saved = await Store(self._hass, _STORAGE_VERSION, _STORAGE_KEY).async_load()
            if saved != {"records": []}:
                raise OSError("History deletion could not be verified")

    @staticmethod
    def _turn_matches(
        item: dict[str, Any], utterance_sequence: int | None, stt_entity_id: str | None
    ) -> bool:
        """Return whether a stored record represents the same STT turn."""
        if utterance_sequence is None:
            return False
        return (
            item.get("utterance_sequence") == utterance_sequence
            and item.get("stt_entity_id") == stt_entity_id
        )

    def _find_turn(
        self, utterance_sequence: int | None, stt_entity_id: str | None
    ) -> dict[str, Any] | None:
        """Find an already-recorded STT turn, newest first."""
        for item in reversed(self._records):
            if self._turn_matches(item, utterance_sequence, stt_entity_id):
                return item
        return None

    @staticmethod
    def _shadow_fields(data: dict[str, Any]) -> dict[str, Any] | None:
        """Validate and normalize one audio-free shadow result."""
        engine_id = data.get("engine_id")
        candidate = data.get("candidate_user_id")
        similarity = data.get("similarity")
        margin = data.get("margin")
        scores = data.get("all_scores")
        processing_seconds = data.get("processing_seconds")
        if (
            not isinstance(engine_id, str)
            or not engine_id
            or not isinstance(candidate, str)
            or not isinstance(similarity, (int, float))
            or margin is not None and not isinstance(margin, (int, float))
            or not isinstance(scores, dict)
            or not isinstance(processing_seconds, (int, float))
        ):
            return None
        return {
            "shadow_engine_id": engine_id,
            "shadow_profile_signature": data.get("profile_signature"),
            "shadow_candidate_user_id": candidate,
            "shadow_similarity": float(similarity),
            "shadow_margin": float(margin) if margin is not None else None,
            "shadow_all_scores": {
                str(user): float(score)
                for user, score in scores.items()
                if isinstance(score, (int, float))
            },
            "shadow_processing_seconds": float(processing_seconds),
        }

    def _apply_pending_shadow(self, item: dict[str, Any]) -> None:
        """Attach a shadow result that happened to finish before the main record."""
        sequence = item.get("utterance_sequence")
        stt_entity_id = item.get("stt_entity_id")
        if not isinstance(sequence, int):
            return
        pending = self._pending_shadow.pop((sequence, stt_entity_id), None)
        if pending is not None:
            item.update(pending)

    def _capture_review_audio(self, item: dict[str, Any]) -> None:
        """Copy this turn's cached PCM into the ten-item review queue."""
        decision_id = item.get("decision_id")
        sequence = item.get("utterance_sequence")
        if (not self._retention.enabled or not isinstance(decision_id, str)
                or type(sequence) is not int or sequence <= self._cleared_through
                or item.get("review_dismissed")):
            return
        if any(clip.get("decision_id") == decision_id for clip in self._review_audio):
            return

        cache = self._hass.data.get(DOMAIN, {}).get("utterance_audio")
        if not isinstance(cache, dict):
            return
        cached = cache.get(sequence)
        if (
            not isinstance(cached, tuple)
            or len(cached) != 2
            or not isinstance(cached[0], bytes)
            or not isinstance(cached[1], int)
            or cached[1] <= 0
        ):
            return
        pcm_audio, sample_rate = cached
        max_bytes = sample_rate * 2 * _MAX_REVIEW_AUDIO_SECONDS
        bounded_pcm = pcm_audio[:max_bytes]
        if not bounded_pcm:
            return

        self._review_audio.append(
            {
                "decision_id": decision_id,
                "created_at": item.get("created_at"),
                "pcm_base64": base64.b64encode(bounded_pcm).decode("ascii"),
                "sample_rate": sample_rate,
            }
        )
        self._prune_audio()
        self._schedule_audio_save()

    def _append(self, record: DecisionRecord) -> str:
        """Append and persist a bounded metadata record and recent review clip."""
        item = asdict(record)
        sequence = item.get("utterance_sequence")
        if type(sequence) is int and sequence <= self._deleted_through:
            return record.decision_id
        self._apply_pending_shadow(item)
        self._records.append(item)
        if len(self._records) > _MAX_DECISIONS:
            evicted = self._records.pop(0).get("decision_id")
            self._feedback_edits.pop(evicted, None)
            # Many consecutive turns can have no playable audio. The clip
            # count alone does not guarantee its decision is still visible.
            if any(clip["decision_id"] == evicted for clip in self._review_audio):
                self._review_audio = [
                    clip for clip in self._review_audio if clip["decision_id"] != evicted
                ]
                self._schedule_audio_save()
        self._schedule_save()
        self._capture_review_audio(item)
        return record.decision_id

    def record_event(self, data: dict[str, Any]) -> str | None:
        """Record a normal STT recognition event even without a Conversation proxy."""
        sequence = data.get("utterance_sequence")
        stt_entity_id = data.get("entity_id")
        if not isinstance(sequence, int):
            sequence = None
        if not isinstance(stt_entity_id, str):
            stt_entity_id = None

        existing = self._find_turn(sequence, stt_entity_id)
        if existing is not None:
            self._apply_pending_shadow(existing)
            self._capture_review_audio(existing)
            decision_id = existing.get("decision_id")
            return decision_id if isinstance(decision_id, str) else None

        candidate = data.get("candidate_user_id")
        if not isinstance(candidate, str):
            candidate = ""
        user_id = data.get("user_id")
        if not isinstance(user_id, str):
            user_id = None
        margin = data.get("margin")
        if not isinstance(margin, (int, float)):
            margin = None
        all_scores = data.get("all_scores")
        if not isinstance(all_scores, dict):
            all_scores = {}
        engine_id = data.get("engine_id")
        if not isinstance(engine_id, str) or not engine_id:
            engine_id = "resemblyzer"

        record = DecisionRecord(
            decision_id=uuid4().hex,
            created_at=datetime.now(timezone.utc).isoformat(),
            satellite_id=None,
            user_id=user_id,
            candidate_user_id=candidate,
            confidence=float(data.get("confidence", 0.0) or 0.0),
            similarity=float(data.get("similarity", 0.0) or 0.0),
            margin=float(margin) if margin is not None else None,
            accepted=bool(data.get("accepted")),
            identity_eligible=False,
            threshold=0.0,
            all_scores={
                str(user): float(score)
                for user, score in all_scores.items()
                if isinstance(score, (int, float))
            },
            stt_seconds=float(data.get("stt_seconds", 0.0) or 0.0),
            recognition_seconds=float(data.get("recognition_seconds", 0.0) or 0.0),
            preparation_seconds=float(data.get("preparation_seconds", 0.0) or 0.0),
            added_latency_seconds=float(data.get("added_latency_seconds", 0.0) or 0.0),
            audio_seconds=(
                float(data["audio_seconds"])
                if isinstance(data.get("audio_seconds"), (int, float))
                else None
            ),
            utterance_sequence=sequence,
            stt_entity_id=stt_entity_id,
            engine_id=engine_id,
            profile_signature=data.get("profile_signature"),
            recognition_status=(
                data.get("recognition_status", "evaluated")
                if data.get("recognition_status", "evaluated") in (
                    "evaluated", "timeout", "insufficient_speech"
                )
                else "unavailable"
            ),
            backend_processing_seconds=float(
                data.get("backend_processing_seconds", 0.0) or 0.0
            ),
            **asdict(RecognitionDiagnostics.from_values(data)),
        )
        return self._append(record)

    def record_shadow_event(self, data: dict[str, Any]) -> bool:
        """Enrich one matching decision with non-authoritative shadow scores."""
        sequence = data.get("utterance_sequence")
        stt_entity_id = data.get("entity_id")
        if not isinstance(sequence, int) or sequence <= self._deleted_through:
            return False
        if not isinstance(stt_entity_id, str):
            stt_entity_id = None
        fields = self._shadow_fields(data)
        if fields is None:
            return False

        existing = self._find_turn(sequence, stt_entity_id)
        if existing is not None:
            existing.update(fields)
            self._schedule_save()
            return True

        self._pending_shadow[(sequence, stt_entity_id)] = fields
        while len(self._pending_shadow) > _MAX_PENDING_SHADOW:
            self._pending_shadow.pop(next(iter(self._pending_shadow)))
        return True

    def record(
        self,
        recognition: CorrelatedRecognition,
        satellite_id: str | None,
        *,
        threshold: float,
        identity_eligible: bool,
        conversation_entry_id: str | None = None,
        identity_applied: bool | None = None,
        identity_policy: str | None = None,
        identity_blocked_reason: str | None = None,
        signed_in_context: bool | None = None,
    ) -> str:
        """Record or enrich a recognition decision without inlining audio."""
        existing = self._find_turn(
            recognition.utterance_sequence, recognition.stt_entity_id
        )
        if existing is not None:
            existing.update(
                {
                    "satellite_id": satellite_id,
                    "profile_signature": recognition.profile_signature,
                    "conversation_entry_id": conversation_entry_id,
                    "identity_applied": identity_applied,
                    "identity_policy": identity_policy,
                    "identity_blocked_reason": identity_blocked_reason,
                    "signed_in_context": signed_in_context,
                    "user_id": recognition.user_id,
                    "candidate_user_id": recognition.candidate_user_id,
                    "confidence": recognition.confidence,
                    "similarity": recognition.similarity,
                    "margin": recognition.margin,
                    "accepted": recognition.accepted,
                    "recognition_status": recognition.recognition_status,
                    **asdict(recognition.diagnostics),
                    "identity_eligible": identity_eligible,
                    "threshold": threshold,
                    "all_scores": dict(recognition.all_scores),
                    "engine_id": recognition.engine_id,
                    "backend_processing_seconds": (
                        recognition.backend_processing_seconds
                        if recognition.backend_processing_seconds > 0
                        else float(
                            existing.get("backend_processing_seconds", 0.0) or 0.0
                        )
                    ),
                    "stt_seconds": recognition.stt_seconds,
                    "recognition_seconds": recognition.recognition_seconds,
                    "preparation_seconds": recognition.preparation_seconds,
                    "added_latency_seconds": recognition.added_latency_seconds,
                    "audio_seconds": recognition.audio_seconds,
                }
            )
            self._apply_pending_shadow(existing)
            self._capture_review_audio(existing)
            self._schedule_save()
            decision_id = existing.get("decision_id")
            if isinstance(decision_id, str):
                return decision_id

        record = DecisionRecord(
            decision_id=uuid4().hex,
            created_at=datetime.now(timezone.utc).isoformat(),
            satellite_id=satellite_id,
            profile_signature=recognition.profile_signature,
            conversation_entry_id=conversation_entry_id,
            identity_applied=identity_applied,
            identity_policy=identity_policy,
            identity_blocked_reason=identity_blocked_reason,
            signed_in_context=signed_in_context,
            user_id=recognition.user_id,
            candidate_user_id=recognition.candidate_user_id,
            confidence=recognition.confidence,
            similarity=recognition.similarity,
            margin=recognition.margin,
            accepted=recognition.accepted,
            identity_eligible=identity_eligible,
            threshold=threshold,
            all_scores=dict(recognition.all_scores),
            stt_seconds=recognition.stt_seconds,
            recognition_seconds=recognition.recognition_seconds,
            preparation_seconds=recognition.preparation_seconds,
            added_latency_seconds=recognition.added_latency_seconds,
            audio_seconds=recognition.audio_seconds,
            utterance_sequence=recognition.utterance_sequence,
            stt_entity_id=recognition.stt_entity_id,
            recognition_status=recognition.recognition_status,
            **asdict(recognition.diagnostics),
            engine_id=recognition.engine_id,
            backend_processing_seconds=recognition.backend_processing_seconds,
        )
        return self._append(record)

    def mark_promoted(self, decision_id: str, user_id: str) -> None:
        """Remember an explicit promotion without keeping its review audio alive."""
        for record in self._records:
            if record.get("decision_id") == decision_id:
                record["promoted_user_id"] = user_id
                self._schedule_save()
                return

    @property
    def count(self) -> int:
        """Count retained decisions without copying their private fields."""
        return len(self._records)

    def decision_ids(self) -> list[str | None]:
        """Identify the exact history shown in a local cleanup preview."""
        return [row.get("decision_id") for row in self._records]

    def recent(self, limit: int = 25) -> list[dict[str, Any]]:
        """Return newest decisions first."""
        return [dict(item) for item in reversed(self._records[-limit:])]

    def review_recent(self, limit: int = _REVIEW_PAGE_SIZE) -> list[dict[str, Any]]:
        """Return the newest undismissed decisions for older callers."""
        return self.review_page("all", None)["decisions"][:max(0, limit)]

    def review_page(self, scope: str, after: str | None) -> dict[str, Any]:
        """Page by decision ID so a fresh Assist turn cannot shift an offset."""
        audio_ids = set(self.review_audio_ids())
        pending_ids: list[str] = []
        reviewed_ids: list[str] = []
        found = after is None
        result: list[dict[str, Any]] = []
        next_cursor = None
        retained_turns = []
        for item in reversed(self._records):
            key = item.get("decision_id")
            anchor = key == after and after is not None
            if anchor:
                found = True
            if item.get("review_dismissed") or not isinstance(key, str) or not key:
                continue
            if key in audio_ids and type(item.get("utterance_sequence")) is int:
                retained_turns.append(item["utterance_sequence"])
            if item.get("feedback"):
                reviewed_ids.append(key)
                if scope == "pending":
                    continue
            else:
                pending_ids.append(key)
                if scope == "reviewed":
                    continue
            if not found or anchor:
                continue
            if len(result) == _REVIEW_PAGE_SIZE:
                next_cursor = result[-1]["decision_id"]
                continue
            copy = dict(item)
            copy["has_audio"] = key in audio_ids
            result.append(copy)
        return {
            "decisions": result, "pending_count": len(pending_ids), "reviewed_count": len(reviewed_ids),
            "pending_ids": pending_ids, "reviewed_ids": reviewed_ids,
            "retained_ids": sorted(audio_ids),
            "next_cursor": next_cursor, "cursor_valid": found, "retained_turns": retained_turns,
            "retention": self.retention_settings(), "max_items": _REVIEW_PAGE_SIZE,
            "feedback_count": sum(1 for item in result if item.get("feedback")),
        }

    async def dismiss_review(self, decision_id: str) -> bool:
        """Hide one unlabelled decision, including its retained recording."""
        return bool(await self._async_dismiss({decision_id}, single=True))

    async def dismiss_pending_reviews(self, ids: set[str] | None = None) -> int:
        """Limit removal to the confirmed page when the caller supplied IDs."""
        return await self._async_dismiss(ids)

    async def _async_dismiss(self, targets: set[str] | None, *, single: bool = False) -> int:
        async with self._privacy_lock:
            if self._hass.is_stopping:
                raise OSError("Home Assistant is stopping")
            dismissed = set()
            count = 0
            for item in self._records:
                key = item.get("decision_id")
                if not isinstance(key, str) or item.get("feedback"):
                    continue
                if targets is not None and key not in targets:
                    continue
                if not item.get("review_dismissed"):
                    count += 1
                item["review_dismissed"] = True
                dismissed.add(key)
            if not dismissed:
                return 0
            self._review_audio = [
                clip for clip in self._review_audio if clip["decision_id"] not in dismissed
            ]
            self._schedule_expiry()
            self.revision += 1
            self._reviews_changed()
            # Make the dismissal durable first so restart can finish the
            # deletion if we are interrupted before the audio write.
            try:
                await self._store.async_save(self._history_payload())
                saved = await Store(self._hass, _STORAGE_VERSION, _STORAGE_KEY).async_load()
                rows = saved.get("records") if isinstance(saved, dict) else None
                if not isinstance(rows, list) or not dismissed.issubset(_dismissed_ids(rows)):
                    raise OSError("Could not verify review dismissal")
                await self._save_retention()
            except (OSError, asyncio.CancelledError):
                self._schedule_save()
                self._schedule_audio_save()
                raise
            # A single-item retry is idempotent. Bulk responses report only
            # newly dismissed decisions, even if a previous save was retried.
            return 1 if single else count

    def review_audio_ids(self) -> list[str]:
        """Return decision IDs whose bounded PCM clip is still retained."""
        self._check_expiry()
        return [
            str(clip["decision_id"])
            for clip in self._review_audio
            if isinstance(clip.get("decision_id"), str)
        ]

    def review_audio_for_turn(
        self, sequence: int, entity_id: str | None,
    ) -> dict[str, Any] | None:
        """Resolve a live test through the same retention gate as normal replay."""
        record = self._find_turn(sequence, entity_id)
        decision = record.get("decision_id") if record else None
        return self.review_audio_for_decision(decision) if isinstance(decision, str) else None

    def review_audio_for_decision(self, decision_id: str) -> dict[str, Any] | None:
        """Return one retained PCM clip without exposing it through normal history."""
        self._check_expiry()
        for clip in reversed(self._review_audio):
            if clip.get("decision_id") == decision_id:
                return {
                    "pcm_base64": clip["pcm_base64"],
                    "sample_rate": clip["sample_rate"],
                    "expires_at": self._expires_at(clip).isoformat() if self._retention.max_days else None,
                }
        return None

    def calibration_snapshot(self) -> list[dict[str, Any]]:
        """Detach mutable metadata from the worker. No review audio goes with it."""
        return [dict(row, **{
            key: dict(row[key]) for key in ("all_scores", "shadow_all_scores", "backend_thresholds")
            if isinstance(row.get(key), dict)
        }) for row in self._records]

    def labelled(self) -> list[dict[str, Any]]:
        """Return all explicitly labelled decisions in chronological order."""
        return [dict(item) for item in self._records if item.get("feedback")]

    def decision(self, decision_id: str) -> dict[str, Any] | None:
        """Look up the stored decision before applying a review label."""
        for item in reversed(self._records):
            if item.get("decision_id") == decision_id:
                return dict(item)
        return None

    def add_feedback(
        self, decision_id: str, feedback: str, actual_user_id: str | None
    ) -> str | None:
        """Attach explicit feedback to one persisted decision."""
        for item in reversed(self._records):
            if item.get("decision_id") == decision_id:
                if item.get("review_dismissed"):
                    return None
                edit_id = uuid4().hex
                self._feedback_edits[decision_id] = (
                    edit_id, item.get("feedback"), item.get("actual_user_id")
                )
                item["feedback"] = feedback
                item["actual_user_id"] = actual_user_id
                self._schedule_save()
                return edit_id
        return None

    def undo_feedback(self, decision_id: str, edit_id: str) -> bool:
        """Restore only the last edit to this decision, at most once."""
        edit = self._feedback_edits.get(decision_id)
        if edit is None or edit[0] != edit_id:
            return False
        for item in self._records:
            if item.get("decision_id") == decision_id and not item.get("review_dismissed"):
                item["feedback"], item["actual_user_id"] = edit[1:]
                del self._feedback_edits[decision_id]
                self._schedule_save()
                return True
        return False


def get_decision_history(hass: HomeAssistant) -> DecisionHistory | None:
    """Return the initialized history manager."""
    value = hass.data.get(DOMAIN, {}).get("decision_history")
    return value if isinstance(value, DecisionHistory) else None


async def async_setup_decision_history(hass: HomeAssistant) -> DecisionHistory:
    """Initialize persistent decision history once per HA process."""
    domain_data = hass.data.setdefault(DOMAIN, {})
    existing = domain_data.get("decision_history")
    if isinstance(existing, DecisionHistory):
        return existing

    history = DecisionHistory(hass)
    await history.async_load()
    domain_data["decision_history"] = history

    # Kept separate to avoid importing WebSocket plumbing into the history module at
    # import time while still letting the review-audio API share this initialized store.
    from .review_audio_websocket import async_register_review_audio_websocket

    async_register_review_audio_websocket(hass)
    return history
