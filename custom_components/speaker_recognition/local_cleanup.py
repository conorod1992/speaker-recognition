"""Explicit cleanup of local review and uncommitted training data."""

from __future__ import annotations

import asyncio
from pathlib import Path
import re

import voluptuous as vol
from homeassistant.components import websocket_api
from homeassistant.helpers.storage import Store

from .const import CONF_ENTRY_TYPE, CONF_PENDING_ENROLLMENT, DOMAIN, ENTRY_TYPE_MAIN
from .enrollment import async_clear_drafts_locked, enrollment_draft_lock
from .enrollment_quality import async_cancel_quality_analysis
from .live_evaluation import get_live_model_evaluation
from .profile_state import fingerprint, profile_update_busy
from .promotions import async_clear_promotions_locked, promotion_lock
from .telemetry import get_decision_history

# Only HA-generated config entry ids (legacy UUID hex or ULID) qualify.
_JOURNAL = re.compile(r"speaker_recognition\.profiles\.([0-9a-f]{32}|[0-9A-HJKMNP-TV-Z]{26})")


def _journal_keys(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        return {}
    return {
        match[1]: path.name
        for path in directory.iterdir()
        if (match := _JOURNAL.fullmatch(path.name))
        and not path.is_symlink() and path.is_file()
    }


async def _recovery_pending(hass) -> bool:
    """HA may still have pre-transaction options after an interrupted write."""
    for entry in hass.config_entries.async_entries(DOMAIN):
        if entry.data.get(CONF_ENTRY_TYPE, ENTRY_TYPE_MAIN) != ENTRY_TYPE_MAIN:
            continue
        saved = await Store(hass, 1, f"{DOMAIN}.profiles.{entry.entry_id}").async_load()
        if saved and (
            saved.get("pending")
            or any(
                item.get("generation", 0) > entry.options.get("profile_generation", 0)
                for section in ("confirmed", "removing")
                for item in saved.get(section, {}).values()
            )
        ):
            return True
    return False


async def _remove_obsolete_journals(hass):
    directory = Path(hass.config.path(".storage"))
    keys = await hass.async_add_executor_job(_journal_keys, directory)
    for entry_id, key in keys.items():
        if hass.config_entries.async_get_entry(entry_id) is not None:
            continue
        store = Store(hass, 1, key)
        await store.async_remove()
        if await store.async_load() is not None:
            raise OSError("Journal removal could not be verified")


def cleanup_preview(hass) -> tuple[dict[str, int], str]:
    """Bind the impact counts to the specific local data about to be erased."""
    data = hass.data[DOMAIN]
    history = get_decision_history(hass)
    evaluation = get_live_model_evaluation(hass)
    trials, pending, current = evaluation.cleanup_snapshot() if evaluation else ([], None, None)
    items = {
        "decisions": history.decision_ids() if history else [],
        "clips": history.review_audio_ids() if history else [],
        "drafts": sorted(
            sample["media_content_id"]
            for samples in data.get("enrollment_staged", {}).values()
            for sample in samples.values()
        ),
        "queued": [
            (row["decision_id"], row["media_content_id"])
            for row in data.get("promoted_samples", [])
        ],
        "comparisons": trials,
    }
    return {name: len(rows) for name, rows in items.items()}, fingerprint({
        **items, "history_revision": history.revision if history else None,
        "pending": pending, "current": current,
    })


@websocket_api.websocket_command({
    vol.Required("type"): f"{DOMAIN}/delete_local_data",
    vol.Required("confirm"): bool,
    vol.Optional("expected_counts"): {str: int},
    vol.Optional("confirmation"): str,
})
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_delete_local_data(hass, connection, msg):
    """Clear local history without requesting backend changes or deleting active WAVs."""
    if msg["confirm"] is not True:
        connection.send_error(msg["id"], "confirmation_required", "Confirm local data deletion.")
        return
    domain = hass.data[DOMAIN]
    history = get_decision_history(hass)
    evaluation = get_live_model_evaluation(hass)
    if not history or not evaluation or hass.is_stopping:
        connection.send_error(msg["id"], "unavailable", "Wait for Home Assistant to be ready.")
        return
    main_lock = domain.setdefault("main_update_lock", asyncio.Lock())
    if profile_update_busy(domain) or any(
        entry.options.get("profile_change") or entry.options.get(CONF_PENDING_ENROLLMENT)
        for entry in hass.config_entries.async_entries(DOMAIN)
    ):
        connection.send_error(msg["id"], "profile_busy", "Finish profile updates before cleanup.")
        return
    try:
        async with main_lock, promotion_lock(hass), enrollment_draft_lock(hass):
            if await _recovery_pending(hass):
                connection.send_error(msg["id"], "profile_busy", "Finish profile recovery before cleanup.")
                return
            counts, confirmation = cleanup_preview(hass)
            if (msg.get("expected_counts", counts) != counts
                    or msg.get("confirmation", confirmation) != confirmation):
                connection.send_error(msg["id"], "data_changed", "Local data changed. Review it before deleting.")
                return
            await async_cancel_quality_analysis(hass)
            await async_clear_drafts_locked(hass)
            await async_clear_promotions_locked(hass)
            whisper = domain.pop("whisper_task", None)
            if whisper and not whisper.done():
                whisper.cancel()
            for key in ("whisper_results", "live_test_session", "live_test_result", "calibration_cache",
                        "failed_satellite_captures", "unavailable_recordings"):
                domain.pop(key, None)
            await history.async_delete_local_history()
            await evaluation.async_delete_local_history()
            await _remove_obsolete_journals(hass)
            if domain.get("promotion_store_cleanup") or domain.get("enrollment_draft_store_cleanup"):
                raise OSError("Recordings still awaiting deletion")
    except OSError:
        connection.send_error(
            msg["id"], "cleanup_incomplete",
            "Some data may already be deleted. Check storage and media access, then retry.",
        )
        return
    connection.send_result(msg["id"], {"deleted": True})
