"""Explicit, bounded staging of labelled Assist audio as managed enrollment media."""

from __future__ import annotations

import asyncio
import base64
from typing import Any

from homeassistant.helpers.storage import Store

from .calibration import _actual_user_for_engine_trial, contradictory_feedback
from .const import DOMAIN
from .enrollment import (
    ENROLLMENT_PHRASES, _delete_paths, _sample_location, _write_wav,
    async_check_new_take, async_journal_protection, async_retry_deletions, async_save_recordings,
    enrollment_draft_lock, pending_deletions, prune_take_keys,
)
from .profile_state import fingerprint, managed_reference, profile_update_busy
from .telemetry import get_decision_history

MAX_PROMOTED_PER_USER = 6
MAX_PENDING_PROMOTIONS = 24


def confirmed_user(record: dict[str, Any]) -> str | None:
    """A label, never the raw candidate, supplies the target identity."""
    if contradictory_feedback(record) or record.get("feedback") not in ("correct", "wrong_speaker", "missed_speaker"):
        return None
    return _actual_user_for_engine_trial(record)


def promotion_lock(hass):
    return hass.data.setdefault(DOMAIN, {}).setdefault("promotion_lock", asyncio.Lock())


def pending_promotions(hass, user_id: str | None = None) -> list[dict]:
    rows = hass.data.get(DOMAIN, {}).get("promoted_samples", [])
    configured = [
        sample
        for entry in hass.config_entries.async_entries(DOMAIN)
        for sample in entry.options.get("voice_samples", [])
    ]
    committed = _committed_ids(configured)
    return [
        dict(row)
        for row in rows
        if row["decision_id"] not in committed
        and (user_id is None or row["user"] == user_id)
    ]


def promotion_target(hass, decision_id: str) -> tuple[str, int | None] | None:
    """Find the still-referenced copy, even while a commit is in progress."""
    for entry in hass.config_entries.async_entries(DOMAIN):
        # The options can already contain a replacement even though the
        # backend still has the original, which a rejection would restore.
        runtime = getattr(entry, "runtime_data", None)
        state = getattr(runtime, "profiles", None)
        profiles = list(entry.options.get("voice_samples", []))
        if state is not None:
            profiles.extend(item["row"] for item in state.confirmed.values())
            profiles.extend(item["row"] for item in state.pending.values())
        for profile in profiles:
            for index, item in enumerate(_items(profile)):
                if isinstance(item, dict) and item.get("decision_id") == decision_id:
                    return profile["user"], index
    for row in pending_promotions(hass):
        if row["decision_id"] == decision_id:
            return row["user"], None
    return None


def validate_promoted_labels(hass, promoted: list[dict], user: str) -> bool:
    """A pending copy cannot override a corrected or missing label."""
    history = get_decision_history(hass)
    return all(
        history is not None
        and (record := history.decision(item["decision_id"])) is not None
        and confirmed_user(record) == user
        for item in promoted
    )


def promotion_preview(rows: list[dict]) -> dict:
    """Bind the bulk action to exactly the copies shown in the confirmation."""
    return {"count": len(rows), "confirmation": fingerprint({"pending": rows})}


def describe_promotions(hass, rows: list[dict], duplicate_ids: set[str]) -> list[dict]:
    """Annotate pending copies on demand. Never extend review metadata retention."""
    history = get_decision_history(hass)
    data = hass.data[DOMAIN]
    missing = data.get("unavailable_recordings", set())
    counts = {}
    described = []
    for row in rows:
        user = row["user"]
        index = counts.get(user, len(ENROLLMENT_PHRASES))
        counts[user] = index + 1
        samples = data.get("enrollment_quality", {}).get(user, {}).get("samples", {})
        record = history.decision(row["decision_id"]) if history else None
        reason = None
        if not record:
            reason = "expired"
        elif confirmed_user(record) != user:
            reason = "label_changed"
        elif row["media_content_id"] in missing:
            reason = "missing"
        elif row["decision_id"] in duplicate_ids or samples.get(index, {}).get("duplicate"):
            reason = "duplicate"
        elif samples.get(index, {}).get("assessment") == "insufficient_speech":
            reason = "insufficient_speech"
        described.append({
            **row, "reason": reason,
            **{name: (record or {}).get(name) for name in ("created_at", "satellite_id", "stt_entity_id")},
        })
    return described


async def async_setup_promotions(hass) -> None:
    data = hass.data.setdefault(DOMAIN, {})
    if "promotion_store" in data:
        return
    store = Store(hass, 1, f"{DOMAIN}.promoted_samples", private=True, atomic_writes=True)
    saved = await store.async_load()
    rows = saved.get("samples", []) if isinstance(saved, dict) else []
    rows = rows if isinstance(rows, list) else []
    data["promoted_samples"] = _valid_promotions(rows)
    data["promotion_store"] = store
    data["promotion_store_cleanup"] = pending_deletions(saved)


def _valid_promotions(rows):
    """Keep well-formed references across a temporary media outage."""
    return [
        row
        for row in rows
        if isinstance(row, dict)
        and all(
            isinstance(row.get(key), str) and row[key]
            for key in ("user", "decision_id", "media_content_id")
        )
        and managed_reference(row["media_content_id"])
    ][:MAX_PENDING_PROMOTIONS]


async def _save(hass, rows, *, discard=(), new_path=None) -> None:
    data = hass.data[DOMAIN]
    store = data["promotion_store"]
    retained = {row["media_content_id"] for row in rows}
    pending = (data.get("promotion_store_cleanup", set()) | set(discard)) - retained
    payload = {"samples": rows, "pending_delete": sorted(pending)}
    await async_save_recordings(hass, store, payload, "training queue", new_path)
    data["promoted_samples"] = rows
    data["promotion_store_cleanup"] = pending
    prune_take_keys(hass)


def _items(row):
    samples = row.get("samples", [])
    return samples if isinstance(samples, list) else [samples]


def _committed_ids(samples) -> set[str]:
    return {
        item["decision_id"]
        for user in samples
        for item in _items(user)
        if isinstance(item, dict) and isinstance(item.get("decision_id"), str)
    }


async def async_reconcile_promotions(hass, samples) -> None:
    """Consume committed staging references; discard removed users' pending media."""
    if "promotion_store" not in hass.data.get(DOMAIN, {}):
        return
    async with promotion_lock(hass):
        users = {row.get("user") for row in samples}
        committed = _committed_ids(samples)
        rows = list(hass.data[DOMAIN].get("promoted_samples", []))
        retained = [
            row
            for row in rows
            if row["user"] in users and row["decision_id"] not in committed
        ]
        removed = {
            row["media_content_id"] for row in rows
            if row["user"] not in users and row["decision_id"] not in committed
        }
        if retained != rows:
            await _save(hass, retained, discard=removed)
        await async_retry_deletions(hass, "promotion_store")


async def async_promote_decision(hass, entry, decision_id: str) -> dict:
    """Copy retained audio after explicit confirmation, without touching the profile."""
    async with promotion_lock(hass), enrollment_draft_lock(hass):
        if profile_update_busy(hass.data[DOMAIN]):
            raise ValueError("Training is in progress; try again after it finishes")
        history = get_decision_history(hass)
        record = (
            next(
                (
                    row
                    for row in history.labelled()
                    if row.get("decision_id") == decision_id
                ),
                None,
            )
            if history
            else None
        )
        target = confirmed_user(record) if record else None
        user = await hass.auth.async_get_user(target) if target else None
        runtime = getattr(entry, "runtime_data", None)
        if (
            not user
            or user.system_generated
            or not user.is_active
            or runtime is None
            or target in getattr(runtime, "conflicts", set())
            or target not in runtime.enrolled_users
            or target not in runtime.configured_users
        ):
            raise ValueError(
                "Explicit ground truth for an active enrolled Home Assistant user is required"
            )
        samples = entry.options.get("voice_samples", [])
        pending = pending_promotions(hass)
        committed = _committed_ids(samples)
        if (
            record.get("promoted_user_id")
            or decision_id in committed
            or any(row["decision_id"] == decision_id for row in pending)
        ):
            raise ValueError("This decision has already been promoted")
        total = sum(row["user"] == target for row in pending) + sum(
            item.get("source") == "assist"
            for row in samples
            if row.get("user") == target
            for item in _items(row)
            if isinstance(item, dict)
        )
        # Pending options may still roll back. Only reconciliation may consume
        # a copy that is temporarily hidden by the provisional configuration.
        stored = list(hass.data[DOMAIN].get("promoted_samples", []))
        if total >= MAX_PROMOTED_PER_USER or len(stored) >= MAX_PENDING_PROMOTIONS:
            raise ValueError("The bounded promoted-sample limit has been reached")
        clip = history.review_audio_for_decision(decision_id)
        if clip is None:
            raise ValueError("The retained audio has expired")
        pcm = base64.b64decode(clip["pcm_base64"], validate=True)
        rate = clip["sample_rate"]
        if type(rate) is not int:
            raise ValueError("Invalid retained PCM audio")
        key = await async_check_new_take(hass, target, pcm, rate)
        path, media_id = _sample_location(hass, target, len(ENROLLMENT_PHRASES) + total)
        await hass.async_add_executor_job(_write_wav, path, pcm, rate)
        try:
            # Recheck after disk I/O: a simultaneous user/profile removal must not
            # leave a new staged recording assigned to an ineligible profile.
            user = await hass.auth.async_get_user(target)
            if (profile_update_busy(hass.data[DOMAIN])
                    or getattr(entry, "runtime_data", None) is not runtime
                    or entry.options.get("voice_samples", []) != samples):
                raise ValueError("The profile changed during promotion. Refresh and retry.")
            if (
                not user
                or not user.is_active
                or user.system_generated
                or not any(
                    row.get("user") == target
                    for row in entry.options.get("voice_samples", [])
                )
            ):
                raise ValueError("The target user is no longer enrolled")
            latest = next(
                (
                    row
                    for row in history.labelled()
                    if row.get("decision_id") == decision_id
                ),
                None,
            )
            if latest is None or confirmed_user(latest) != target:
                raise ValueError("The clip label changed while it was being promoted")
            item = {
                "user": target,
                "decision_id": decision_id,
                "media_content_id": media_id,
                "source": "assist",
            }
        except (Exception, asyncio.CancelledError):
            await hass.async_add_executor_job(_delete_paths, [path])
            raise
        await _save(hass, stored + [item], new_path=path)
        hass.data[DOMAIN].setdefault("pending_take_keys", {})[media_id] = key
        history.mark_promoted(decision_id, target)
        from .enrollment_quality import schedule_quality_analysis

        schedule_quality_analysis(hass, target)
        return item


async def async_clear_promotions_locked(hass) -> None:
    """Discard pending training copies under the caller's promotion lock."""
    await _save(hass, [], discard=[row["media_content_id"] for row in pending_promotions(hass)])
    await async_retry_deletions(hass, "promotion_store")


async def async_discard_promotions(
    hass, user_id: str, *, decision_id: str | None, confirmation: str | None,
) -> dict:
    async with promotion_lock(hass):
        (await async_journal_protection(hass)).check_edit(user_id)
        if profile_update_busy(hass.data[DOMAIN]):
            raise ValueError("Training is in progress")
        rows = list(hass.data[DOMAIN].get("promoted_samples", []))
        pending = pending_promotions(hass, user_id)
        if decision_id is not None:
            discarded = [row for row in pending if row["decision_id"] == decision_id]
            if len(discarded) != 1:
                raise ValueError("This recording is no longer pending. Refresh and try again.")
        elif not pending or promotion_preview(pending)["confirmation"] != confirmation:
            raise ValueError("Review the current queued recordings before discarding them.")
        else:
            discarded = pending
        await _save(
            hass, [row for row in rows if row not in discarded],
            discard=[row["media_content_id"] for row in discarded],
        )
        await async_retry_deletions(hass, "promotion_store")
        from .enrollment_quality import schedule_quality_analysis

        schedule_quality_analysis(hass, user_id)
        return {"discarded": True, "count": len(discarded), "remaining": len(pending) - len(discarded)}
