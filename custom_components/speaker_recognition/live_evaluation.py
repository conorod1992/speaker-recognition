"""Dedicated live A/B evaluation for speaker embedding engines."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from time import perf_counter
from typing import Any
from uuid import uuid4

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store

from .const import DOMAIN
from .correlation import RecognitionDiagnostics
from .live_evaluation_analysis import EvaluationScope, analyze_live_evaluation
from .recognition import (
    RecognitionResult,
    ShadowRecognitionResult,
    SpeakerRecognition,
)

_STORAGE_VERSION = 1
_STORAGE_KEY = f"{DOMAIN}.live_model_evaluation"
_SAVE_DELAY = 1
_CURRENT_TIMEOUT_SECONDS = 60.0
PREFIX_DURATIONS_SECONDS = (1.0, 1.5, 2.0)


def _domain_data(hass: HomeAssistant) -> dict[str, Any]:
    return hass.data.setdefault(DOMAIN, {})


def _audio_key(audio_data: bytes) -> str:
    return hashlib.sha256(audio_data).hexdigest()


def _prefix_pcm(audio_data: bytes, sample_rate: int, seconds: float) -> bytes | None:
    """Return exactly the requested leading mono PCM16 duration when available."""
    required = int(round(sample_rate * seconds)) * 2
    if sample_rate <= 0 or required <= 0 or len(audio_data) < required:
        return None
    return audio_data[:required]


def _shadow_payload(
    result: ShadowRecognitionResult, *, call_seconds: float
) -> dict[str, Any]:
    return {
        "engine_id": result.engine_id,
        "profile_signature": result.profile_signature,
        "latency_kind": "projected",
        "candidate_user_id": result.candidate_user_id,
        "similarity": result.similarity,
        "margin": result.margin,
        "all_scores": dict(result.all_scores),
        "backend_processing_seconds": result.processing_seconds,
        "call_seconds": max(0.0, call_seconds),
    }


class LiveModelEvaluation:
    """Collect explicitly labelled paired engine trials until the user clears them."""

    def __init__(self, hass: HomeAssistant) -> None:
        self.hass = hass
        self._store = Store[dict[str, Any]](hass, _STORAGE_VERSION, _STORAGE_KEY)
        self._records: list[dict[str, Any]] = []
        self.running = False
        self.pending: dict[str, Any] | None = None
        self._current: dict[str, Any] | None = None
        self._analysis_revision = 0
        self._analysis_cache: dict[str, Any] | None = None
        self._analysis_scope: EvaluationScope | None = None
        self._analysis_lock = asyncio.Lock()

    async def async_load(self) -> None:
        data = await self._store.async_load()
        records = data.get("records", []) if isinstance(data, dict) else []
        if isinstance(records, list):
            self._records = [dict(item) for item in records if isinstance(item, dict)]
        self._analysis_revision += 1
        self._analysis_cache = None

    def _schedule_save(self) -> None:
        self._analysis_revision += 1
        self._analysis_cache = None
        self._store.async_delay_save(lambda: {"records": self._records}, _SAVE_DELAY)

    async def async_analysis(self, scope: EvaluationScope | None = None) -> dict[str, Any]:
        """Coalesce polls and calculate each changed snapshot outside HA's loop."""
        async with self._analysis_lock:
            while self._analysis_cache is None or self._analysis_scope != scope:
                revision = self._analysis_revision
                args = () if scope is None else (scope,)
                result = await self.hass.async_add_executor_job(
                    analyze_live_evaluation, deepcopy(self._records), *args
                )
                if revision == self._analysis_revision:
                    self._analysis_cache = result
                    self._analysis_scope = scope
            return deepcopy(self._analysis_cache)

    @property
    def records(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._records]

    def cleanup_snapshot(self) -> tuple[list[str | None], str | None, str | None]:
        """Identify saved and unfinished trials without copying model scores."""
        return (
            [row.get("trial_id") for row in self._records],
            (self.pending or {}).get("trial_id"),
            (self._current or {}).get("trial_id"),
        )

    def _prune_stale_current(self) -> None:
        current = self._current
        if not isinstance(current, dict):
            return
        started = current.get("_pair_started_at")
        if (
            isinstance(started, (int, float))
            and perf_counter() - started > _CURRENT_TIMEOUT_SECONDS
        ):
            self._current = None

    def start(self) -> None:
        self.running = True

    def stop(self) -> None:
        self.running = False

    def clear(self) -> None:
        self._records.clear()
        self._schedule_save()

    async def async_delete_local_history(self) -> None:
        """Forget unfinished pairs as well as persisted comparisons."""
        self.stop()
        self.pending = self._current = None
        self.clear()
        await self._store.async_save({"records": []})
        saved = await Store(self.hass, _STORAGE_VERSION, _STORAGE_KEY).async_load()
        if saved != {"records": []}:
            raise OSError("Evaluation deletion could not be verified")

    def begin_pair(
        self,
        *,
        audio_data: bytes,
        started_at: float,
        utterance_sequence: int,
    ) -> str | None:
        """Arm one live trial at the authoritative model-call start."""
        self._prune_stale_current()
        excluded = _domain_data(self.hass).get("calibration_excluded_utterances")
        if (
            not self.running
            or self.pending is not None
            or self._current is not None
            or isinstance(excluded, set)
            and bool(excluded)
        ):
            return None

        key = uuid4().hex
        self._current = {
            "trial_id": key,
            "utterance_sequence": utterance_sequence,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "_audio_key": _audio_key(audio_data),
            "_pair_started_at": started_at,
        }
        return key

    def abandon_utterance(self, sequence: int) -> None:
        """A failed or cancelled STT turn will never supply timing or audio."""
        if self._current is not None and self._current["utterance_sequence"] == sequence:
            self._current = None

    def _current_for_key(self, key: str) -> dict[str, Any] | None:
        self._prune_stale_current()
        current = self._current
        if not isinstance(current, dict) or current.get("trial_id") != key:
            return None
        return current

    def record_authoritative_result(
        self,
        key: str,
        result: RecognitionResult | None,
        *,
        call_seconds: float,
    ) -> None:
        current = self._current_for_key(key)
        if current is None:
            return
        if result is None:
            current["authoritative_error"] = "Active engine returned no score"
        else:
            current["authoritative"] = {
                "engine_id": result.engine_id,
                "profile_signature": result.profile_signature,
                "latency_kind": "measured",
                "candidate_user_id": result.candidate_user_id,
                "similarity": result.similarity,
                "margin": result.margin,
                "accepted": result.accepted,
                "user_id": result.user_id,
                "all_scores": dict(result.all_scores),
                "backend_processing_seconds": result.processing_seconds,
                "call_seconds": max(0.0, call_seconds),
            }
        self._maybe_finalize(key)

    def start_shadow_scoring(
        self,
        recognition: SpeakerRecognition,
        *,
        pcm_audio: bytes,
        sample_rate: int,
    ) -> bool:
        """Score full and early ECAPA views after Assist without CPU interference."""
        current = self._current
        if (current is None or not current.get("_timing_attached") or current.get("_shadow_started")
                or current["_audio_key"] != _audio_key(pcm_audio)):
            return False
        key = current["trial_id"]
        current["_shadow_started"] = True

        async def _score(audio: bytes) -> tuple[ShadowRecognitionResult | None, float]:
            started = perf_counter()
            result = await recognition.async_shadow_recognize(
                audio, sample_rate=sample_rate
            )
            return result, max(0.0, perf_counter() - started)

        async def _run() -> None:
            try:
                full, full_call_seconds = await _score(pcm_audio)
                if full is None:
                    self._record_shadow_failure(
                        key, "Experimental engine returned no full-utterance score"
                    )
                    return

                prefixes: dict[str, dict[str, Any]] = {}
                prefix_errors: dict[str, str] = {}
                for duration in PREFIX_DURATIONS_SECONDS:
                    prefix = _prefix_pcm(pcm_audio, sample_rate, duration)
                    if prefix is None:
                        continue
                    result, call_seconds = await _score(prefix)
                    prefix_key = f"{duration:.1f}"
                    if result is None:
                        prefix_errors[prefix_key] = "Experimental engine returned no score"
                        continue
                    prefixes[prefix_key] = _shadow_payload(
                        result, call_seconds=call_seconds
                    )

                self._record_shadow_bundle(
                    key,
                    full=_shadow_payload(full, call_seconds=full_call_seconds),
                    prefixes=prefixes,
                    prefix_errors=prefix_errors,
                )
            except Exception as error:  # Experimental work must never affect Assist.
                self._record_shadow_failure(key, str(error))

        self.hass.async_create_task(
            _run(), "Speaker Recognition live model evaluation shadow scores"
        )
        return True

    def _record_shadow_failure(self, key: str, message: str) -> None:
        current = self._current_for_key(key)
        if current is None:
            return
        current["shadow_error"] = message
        current["_shadow_complete"] = True
        self._maybe_finalize(key)

    def _record_shadow_bundle(
        self,
        key: str,
        *,
        full: dict[str, Any],
        prefixes: dict[str, dict[str, Any]],
        prefix_errors: dict[str, str],
    ) -> None:
        current = self._current_for_key(key)
        if current is None:
            return
        current["shadow"] = full
        current["shadow_prefixes"] = prefixes
        if prefix_errors:
            current["shadow_prefix_errors"] = prefix_errors
        current["_shadow_complete"] = True
        self._maybe_finalize(key)

    def attach_assist_timing(self, pcm_audio: bytes, event_data: dict[str, Any]) -> bool:
        """Bind the paired model calls to the exact Assist turn and STT timing."""
        self._prune_stale_current()
        current = self._current
        sequence = event_data.get("utterance_sequence")
        if (current is None or current.get("_timing_attached")
                or current["utterance_sequence"] != sequence
                or current["_audio_key"] != _audio_key(pcm_audio)):
            return False
        key = current["trial_id"]
        entity_id = event_data.get("entity_id")
        current["stt_entity_id"] = entity_id if isinstance(entity_id, str) else None
        for name in (
            "stt_seconds",
            "recognition_seconds",
            "preparation_seconds",
            "added_latency_seconds",
            "audio_seconds",
        ):
            value = event_data.get(name)
            current[name] = float(value) if isinstance(value, (int, float)) else None
        current["_timing_attached"] = True
        self._maybe_finalize(key)
        return True

    @staticmethod
    def _apply_effective_latency(current: dict[str, Any], engine: dict[str, Any]) -> None:
        """Estimate post-EOF model latency from the real parallel STT turn."""
        call_seconds = engine.get("call_seconds")
        recognition_seconds = current.get("recognition_seconds")
        preparation_seconds = current.get("preparation_seconds")
        pipeline_added = current.get("added_latency_seconds")
        if not all(
            isinstance(value, (int, float))
            for value in (
                call_seconds,
                recognition_seconds,
                preparation_seconds,
                pipeline_added,
            )
        ):
            return

        if engine is current.get("authoritative"):
            engine["effective_added_latency_seconds"] = pipeline_added
            engine["effective_added_latency_upper_bound"] = False
            return

        post_prepare_analysis = max(0.0, recognition_seconds - preparation_seconds)
        if pipeline_added > 0:
            # Negative remaining time is the preparation that ran after STT.
            remaining_stt = post_prepare_analysis - pipeline_added
            engine["effective_added_latency_seconds"] = max(
                0.0, call_seconds - remaining_stt
            )
            engine["effective_added_latency_upper_bound"] = False
            return

        minimum_remaining_stt = post_prepare_analysis
        upper_bound = max(0.0, call_seconds - minimum_remaining_stt)
        engine["effective_added_latency_seconds"] = upper_bound
        engine["effective_added_latency_upper_bound"] = upper_bound > 0

    @staticmethod
    def _apply_prefix_latency(
        current: dict[str, Any], engine: dict[str, Any], prefix_seconds: float
    ) -> None:
        """Project latency if inference had started when this prefix became available."""
        call_seconds = engine.get("call_seconds")
        stt_seconds = current.get("stt_seconds")
        if not isinstance(call_seconds, (int, float)) or not isinstance(
            stt_seconds, (int, float)
        ):
            return
        engine["prefix_seconds"] = prefix_seconds
        engine["effective_added_latency_seconds"] = max(
            0.0, prefix_seconds + call_seconds - stt_seconds
        )
        engine["effective_added_latency_upper_bound"] = False
        engine["projected_early_start"] = True

    def _maybe_finalize(self, key: str) -> None:
        current = self._current_for_key(key)
        if current is None or not current.get("_timing_attached"):
            return
        if "authoritative" not in current and "authoritative_error" not in current:
            return
        if not current.get("_shadow_complete"):
            return
        if "shadow" not in current and "shadow_error" not in current:
            return

        authoritative = current.get("authoritative")
        if isinstance(authoritative, dict):
            self._apply_effective_latency(current, authoritative)
        shadow = current.get("shadow")
        if isinstance(shadow, dict):
            self._apply_effective_latency(current, shadow)
        prefixes = current.get("shadow_prefixes")
        if isinstance(prefixes, dict):
            for prefix_key, engine in prefixes.items():
                if not isinstance(engine, dict):
                    continue
                try:
                    prefix_seconds = float(prefix_key)
                except (TypeError, ValueError):
                    continue
                self._apply_prefix_latency(current, engine, prefix_seconds)

        current.pop("_audio_key", None)
        current.pop("_pair_started_at", None)
        current.pop("_timing_attached", None)
        current.pop("_shadow_started", None)
        current.pop("_shadow_complete", None)
        self.pending = current
        self._current = None

    def label_pending(self, actual_user_id: str | None) -> dict[str, Any] | None:
        """Persist explicit ground truth for one completed paired turn."""
        if (
            not isinstance(self.pending, dict)
            or "authoritative" not in self.pending
            or "shadow" not in self.pending
        ):
            return None
        record = dict(self.pending)
        record["actual_user_id"] = actual_user_id
        self._records.append(record)
        self.pending = None
        self._schedule_save()
        return dict(record)

    def discard_pending(self) -> bool:
        if self.pending is None:
            return False
        self.pending = None
        return True

    def status(self) -> dict[str, Any]:
        self._prune_stale_current()
        return {
            "running": self.running,
            "waiting_for_utterance": self.running
            and self.pending is None
            and self._current is None,
            "scoring": self._current is not None,
            "pending": dict(self.pending) if isinstance(self.pending, dict) else None,
            "saved_trial_count": len(self._records),
        }


class LiveEvaluationSpeakerRecognition(SpeakerRecognition):
    """SpeakerRecognition runtime that timestamps opt-in A/B trials."""

    async def async_recognize(
        self, audio_data: bytes, sample_rate: int = 16000, *,
        diagnostics: RecognitionDiagnostics | None = None,
        utterance_sequence: int | None = None,
    ) -> RecognitionResult | None:
        evaluation = get_live_model_evaluation(self.hass)
        started = perf_counter()
        key = (
            evaluation.begin_pair(
                audio_data=audio_data,
                started_at=started,
                utterance_sequence=utterance_sequence,
            )
            if evaluation is not None and utterance_sequence is not None and self.shadow_ready
            else None
        )
        result = None
        try:
            result = await super().async_recognize(
                audio_data, sample_rate=sample_rate, diagnostics=diagnostics
            )
        finally:
            if key is not None and evaluation is not None:
                evaluation.record_authoritative_result(
                    key, result, call_seconds=perf_counter() - started
                )
        return result

    async def async_test_recognize(
        self, audio_data: bytes, sample_rate: int = 16000, *,
        diagnostics: RecognitionDiagnostics | None = None,
    ) -> RecognitionResult | None:
        """A panel recording is not an Assist turn or a live evaluation."""
        return await super().async_recognize(
            audio_data, sample_rate=sample_rate, diagnostics=diagnostics
        )


async def async_setup_live_model_evaluation(hass: HomeAssistant) -> LiveModelEvaluation:
    data = _domain_data(hass)
    existing = data.get("live_model_evaluation")
    if isinstance(existing, LiveModelEvaluation):
        return existing
    evaluation = LiveModelEvaluation(hass)
    await evaluation.async_load()
    data["live_model_evaluation"] = evaluation
    return evaluation


def get_live_model_evaluation(hass: HomeAssistant) -> LiveModelEvaluation | None:
    value = _domain_data(hass).get("live_model_evaluation")
    return value if isinstance(value, LiveModelEvaluation) else None
