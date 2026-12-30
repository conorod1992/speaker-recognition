"""The Speaker Recognition integration."""

from __future__ import annotations

import asyncio
from datetime import timedelta
import logging

from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.const import Platform
from homeassistant.core import Event, HomeAssistant, callback
from homeassistant.exceptions import ConfigEntryNotReady
from homeassistant.helpers.typing import ConfigType
from homeassistant.helpers.storage import Store
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.event import async_call_later, async_track_time_interval

from .const import (
    CONF_BACKEND_TOKEN,
    CONF_CONVERSATION_ENTITY,
    CONF_ENTRY_TYPE,
    CONF_PENDING_ENROLLMENT,
    CONF_STT_ENTITY,
    CONF_VOICE_SAMPLES,
    DOMAIN,
    ENTRY_TYPE_CONVERSATION,
    ENTRY_TYPE_MAIN,
    ENTRY_TYPE_STT,
    effective_backend_token,
    effective_backend_url,
    explicit_identity_policy,
    save_backend_connection,
    threshold_option,
)
from .enrollment import (
    async_check_pending_recordings,
    async_cleanup_managed_samples,
    async_cleanup_orphaned_samples,
    async_consume_committed_drafts,
    async_discard_staged_samples,
    async_setup_enrollment_drafts,
    committed_draft_user,
)
from .frontend import async_register_frontend
from .lifecycle import (
    EnrollmentUpdateFailed,
    ProfileReconciliationFailed,
    async_apply_enrollment_update,
    async_initialize_recognition,
)
from .live_evaluation import async_setup_live_model_evaluation
from .proxy import (
    bind_proxy_source,
    effective_proxy_source,
    proxy_unique_id,
    sync_proxy_unique_id,
    validate_proxy_source,
)
from .profile_state import TrainingPending
from .recognition import ProfileRecoveryRequired, RecognitionBackendUnavailable, SpeakerRecognition
from .runtime import LiveEvaluationSpeakerRecognition
from .shadow_evaluation import async_setup_shadow_evaluation
from .shadow_websocket import async_register_shadow_websocket
from .telemetry import async_setup_decision_history
from .promotions import async_setup_promotions, async_reconcile_promotions
from .websocket import async_register_websocket_commands

_LOGGER = logging.getLogger(__name__)

SpeakerRecognitionConfigEntry = ConfigEntry[SpeakerRecognition]


def _voice_permissions_issue(hass, entry, required):
    """Keep the upgrade notice scoped to the proxy awaiting a decision."""
    issue_id = f"voice_permissions_{entry.entry_id}"
    if required:
        ir.async_create_issue(
            hass, DOMAIN, issue_id, is_fixable=False, severity=ir.IssueSeverity.WARNING,
            translation_key="voice_permissions",
            translation_placeholders={"proxy": entry.title, "entry_id": entry.entry_id},
        )
    else:
        ir.async_delete_issue(hass, DOMAIN, issue_id)


def _backend_issue(hass, entry, unavailable):
    """Report a sustained outage without recording addresses or user identities."""
    issue_id = f"backend_unavailable_{entry.entry_id}"
    if unavailable:
        ir.async_create_issue(
            hass, DOMAIN, issue_id, is_fixable=False, severity=ir.IssueSeverity.WARNING,
            translation_key="backend_unavailable",
        )
    else:
        hass.data.get(DOMAIN, {}).get("startup_failures", {}).pop(entry.entry_id, None)
        ir.async_delete_issue(hass, DOMAIN, issue_id)


def _recovery_issue(hass, entry, required):
    """A journal failure requires explicit consent, not connectivity retries."""
    issue_id = f"profile_recovery_{entry.entry_id}"
    if required:
        ir.async_create_issue(
            hass, DOMAIN, issue_id, is_fixable=True, severity=ir.IssueSeverity.ERROR,
            translation_key="profile_recovery", data={"entry_id": entry.entry_id},
        )
    else:
        ir.async_delete_issue(hass, DOMAIN, issue_id)


def _monitor_backend(hass, entry, runtime):
    """Use read-only health requests. Never mutate the profile roster here."""
    failures = 0

    async def check(_now):
        nonlocal failures
        if entry.state is not ConfigEntryState.LOADED:
            return
        error = await runtime.async_backend_setup_error()
        if entry.state is not ConfigEntryState.LOADED or getattr(entry, "runtime_data", None) is not runtime:
            return
        if not error:
            recovery = getattr(runtime, "recovery_required", False)
            _recovery_issue(hass, entry, recovery)
            if recovery:
                runtime.backend_unavailable = True
                failures = 0
                _backend_issue(hass, entry, False)
                return
        failures = failures + 1 if error else 0
        if failures == 1:
            return
        if bool(error) != getattr(runtime, "backend_unavailable", False):
            runtime.backend_unavailable = bool(error)
            _backend_issue(hass, entry, bool(error))

    _backend_issue(hass, entry, False)
    _recovery_issue(hass, entry, False)
    entry.async_on_unload(async_track_time_interval(hass, check, timedelta(minutes=1)))


def _get_main_entry(hass: HomeAssistant) -> ConfigEntry | None:
    """Get the main config entry."""
    entries = hass.config_entries.async_entries(__name__.rsplit(".", maxsplit=1)[-1])
    for entry in entries:
        if entry.data.get(CONF_ENTRY_TYPE) == ENTRY_TYPE_MAIN:
            return entry
    return None


def _training_status(change, state, message) -> dict:
    intent = change or {}
    return {
        "state": state, "message": message,
        "user_id": intent.get("user"), "operation_id": intent.get("id"),
    }


def _resolve_enrollment_commits(
    hass: HomeAssistant, user_ids: set[str], succeeded: bool | None
) -> None:
    """Resolve sidebar enrollment commits after backend training finishes."""
    waiters = hass.data.get(DOMAIN, {}).get("enrollment_commit_waiters")
    if not isinstance(waiters, dict):
        return
    for user_id in user_ids:
        completion = waiters.get(user_id)
        if completion is not None and not completion.done():
            completion.set_result(succeeded)


def _prepare_proxy_entry(
    hass: HomeAssistant, entry: ConfigEntry, entry_type: str
) -> bool:
    """Validate a persisted proxy source and synchronize its unique ID."""
    bind_proxy_source(hass, entry, entry_type)
    source = effective_proxy_source(entry, entry_type)
    if source is None:
        _LOGGER.error("Speaker Recognition proxy %s has no configured source", entry.entry_id)
        return False

    source_error = validate_proxy_source(
        hass,
        entry_type,
        source,
        exclude_entry_id=entry.entry_id,
    )
    if source_error is not None:
        _LOGGER.error(
            "Refusing unsafe Speaker Recognition proxy source %s for entry %s: %s",
            source,
            entry.entry_id,
            source_error,
        )
        return False

    if not sync_proxy_unique_id(hass, entry, entry_type):
        _LOGGER.error(
            "Could not synchronize Speaker Recognition proxy unique ID for %s",
            entry.entry_id,
        )
        return False
    return True


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Set up shared frontend, calibration storage and WebSocket resources."""
    await async_register_frontend(hass)
    history = await async_setup_decision_history(hass)
    await async_setup_promotions(hass)
    await async_setup_enrollment_drafts(hass)
    await async_setup_live_model_evaluation(hass)
    domain_data = hass.data.setdefault(DOMAIN, {})

    # The observer takes its reference before history releases transient PCM.
    async_setup_shadow_evaluation(hass, history)

    if "decision_history_event_unsub" not in domain_data:

        @callback
        def _record_stt_decision(event: Event) -> None:
            """Persist STT recognition even when no Conversation proxy is used."""
            sequence = event.data.get("utterance_sequence")
            excluded = domain_data.setdefault("calibration_excluded_utterances", set())
            try:
                if isinstance(sequence, int) and sequence in excluded:
                    excluded.discard(sequence)
                    return
                history.record_event(dict(event.data))
            finally:
                # The shadow observer already took its reference. All replays
                # must use the single review copy subject to the user's limits.
                if isinstance(sequence, int):
                    domain_data.get("utterance_audio", {}).pop(sequence, None)

        domain_data["decision_history_event_unsub"] = hass.bus.async_listen(
            "speaker_recognition_detected", _record_stt_decision
        )
    async_register_websocket_commands(hass)
    async_register_shadow_websocket(hass)
    return True


async def async_migrate_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Migrate legacy Speaker Recognition config entries to the current schema."""
    if entry.version == 2:
        return True
    if entry.version != 1:
        _LOGGER.error(
            "Cannot migrate Speaker Recognition config entry %s from version %s",
            entry.entry_id,
            entry.version,
        )
        return False

    data = dict(entry.data)
    entry_type = data.get(CONF_ENTRY_TYPE)
    if entry_type not in {ENTRY_TYPE_MAIN, ENTRY_TYPE_STT, ENTRY_TYPE_CONVERSATION}:
        if CONF_STT_ENTITY in data or CONF_STT_ENTITY in entry.options:
            entry_type = ENTRY_TYPE_STT
        elif CONF_CONVERSATION_ENTITY in data or CONF_CONVERSATION_ENTITY in entry.options:
            entry_type = ENTRY_TYPE_CONVERSATION
        else:
            entry_type = ENTRY_TYPE_MAIN
        data[CONF_ENTRY_TYPE] = entry_type

    unique_id = entry.unique_id
    if entry_type == ENTRY_TYPE_MAIN:
        unique_id = ENTRY_TYPE_MAIN
    elif entry_type == ENTRY_TYPE_STT:
        source = entry.options.get(CONF_STT_ENTITY, data.get(CONF_STT_ENTITY))
        if isinstance(source, str):
            unique_id = proxy_unique_id(ENTRY_TYPE_STT, source)
    elif entry_type == ENTRY_TYPE_CONVERSATION:
        source = entry.options.get(
            CONF_CONVERSATION_ENTITY, data.get(CONF_CONVERSATION_ENTITY)
        )
        if isinstance(source, str):
            unique_id = proxy_unique_id(ENTRY_TYPE_CONVERSATION, source)

    hass.config_entries.async_update_entry(
        entry,
        data=data,
        unique_id=unique_id,
        version=2,
        minor_version=0,
    )
    return True


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Speaker Recognition from a config entry."""
    entry_type = entry.data.get(CONF_ENTRY_TYPE, ENTRY_TYPE_MAIN)
    if entry_type == ENTRY_TYPE_MAIN:
        return await async_setup_main_entry(hass, entry)
    if entry_type == ENTRY_TYPE_STT:
        return await async_setup_stt_entry(hass, entry)
    return await async_setup_conversation_entry(hass, entry)


async def async_setup_main_entry(
    hass: HomeAssistant, entry: SpeakerRecognitionConfigEntry
) -> bool:
    """Set up main config entry."""
    if CONF_BACKEND_TOKEN in entry.options:
        save_backend_connection(hass, entry, entry.options)
    await async_check_pending_recordings(hass)
    backend_url = effective_backend_url(entry.data, entry.options)
    backend_token = effective_backend_token(entry.data, entry.options)
    voice_samples = entry.options.get(CONF_VOICE_SAMPLES, [])
    recognition = LiveEvaluationSpeakerRecognition(
        hass, voice_samples, backend_url, backend_token
    )

    domain = hass.data.setdefault(DOMAIN, {})
    journal = Store(hass, 1, f"{DOMAIN}.profiles.{entry.entry_id}", private=True, atomic_writes=True)
    voice_samples = await recognition.profiles.open(
        journal, list(voice_samples), entry.options.get("profile_change"),
        entry.options.get("profile_generation", 0),
    )
    recognition.update_voice_samples(voice_samples)

    pending_user_value = entry.options.get(CONF_PENDING_ENROLLMENT)
    pending_user = pending_user_value if isinstance(pending_user_value, str) else None
    # HA can restart after saving new config references but before training finishes.
    if pending_user is None:
        pending_user = committed_draft_user(hass, voice_samples)
    if pending_user and not recognition.profiles.change and not recognition.profiles.initialized:
        recognition.profiles.change = {"user": pending_user}
    try:
        pending_succeeded = await async_initialize_recognition(recognition, pending_user)
        recognition.acceptance_thresholds = entry.options.get(threshold_option(recognition.engine_id))
    except ProfileRecoveryRequired as error:
        _backend_issue(hass, entry, False)
        _recovery_issue(hass, entry, True)
        domain["training_status"] = _training_status(
            {}, "failed", "Voice profiles are paused. Open Home Assistant Repairs to recover them."
        )
        domain["training_status"]["restore_entry_id"] = entry.entry_id
        raise ConfigEntryNotReady("Speaker Recognition needs profile recovery") from error
    except (RecognitionBackendUnavailable, ProfileReconciliationFailed, TrainingPending, OSError) as error:
        if isinstance(error, RecognitionBackendUnavailable):
            # Setup retries create new runtime objects. Debounce in HA memory,
            # scoped to this entry and destination, just like the live monitor.
            failures = domain.setdefault("startup_failures", {})
            previous, count = failures.get(entry.entry_id, (None, 0))
            destination = recognition.profiles.backend
            if previous is not None and previous != destination:
                _backend_issue(hass, entry, False)
            count = count + 1 if previous == destination else 1
            failures[entry.entry_id] = (destination, count)
            if count >= 2:
                _backend_issue(hass, entry, True)
        else:
            _backend_issue(hass, entry, False)
        domain["training_status"] = _training_status(
            recognition.profiles.change, "retrying", recognition.training_error or
            "Waiting for profile reconciliation. Home Assistant will retry automatically.",
        )
        raise ConfigEntryNotReady(
            "Speaker Recognition profiles are not ready"
        ) from error

    voice_samples = recognition.voice_samples
    if recognition.restore_errors:
        failed_user = recognition.profiles.change.get("user")
        if failed_user not in recognition.restore_errors:
            failed_user = next(iter(recognition.restore_errors))
        intent = recognition.profiles.change
        domain["training_status"] = _training_status(
            intent if intent.get("user") == failed_user else {"user": failed_user},
            "failed", recognition.restore_errors[failed_user],
        )
        domain["training_status"]["restore_entry_id"] = entry.entry_id
    else:
        previous = domain.get("training_status", {})
        if previous.get("restore_entry_id"):
            # Never turn an unrelated failed edit into a successful operation.
            domain.pop("training_status", None)
    updated_options = dict(entry.options)
    if recognition.profiles.generation:
        updated_options["profile_generation"] = recognition.profiles.generation
    # A rejected or superseded edit is no longer an in-flight operation.
    # Its independent draft remains available for an explicit new attempt.
    if (pending_succeeded or pending_user not in recognition.configured_users
            or (pending_user in recognition.profiles.confirmed and (
                pending_user in recognition.conflicts or pending_user in recognition.restore_errors
            ))):
        updated_options.pop(CONF_PENDING_ENROLLMENT, None)
        updated_options.pop("profile_change", None)
    if voice_samples != entry.options.get(CONF_VOICE_SAMPLES, []):
        updated_options[CONF_VOICE_SAMPLES] = voice_samples
    if updated_options != entry.options:
        hass.config_entries.async_update_entry(entry, options=updated_options)
    progress = domain.get("training_status", {})
    if progress.get("state") == "retrying":
        user = progress.get("user_id")
        operation = progress.get("operation_id")
        if user in recognition.conflicts or (operation and operation not in recognition.operation_receipts()):
            domain["training_status"] = _training_status(
                {"user": user, "id": progress.get("operation_id")}, "failed",
                "The backend profile changed. Review it before retrying.",
            )
        else:
            domain["training_status"] = _training_status(
                recognition.profiles.change, "ready", "Profile reconciliation finished."
            )
    # A configured reference may represent an unconfirmed update. Protect
    # both the current draft and the last confirmed WAVs through recovery.
    committed = _confirmed_rows(recognition, voice_samples)
    retained = [*voice_samples, *committed]
    try:
        await async_reconcile_promotions(hass, committed)
        await async_consume_committed_drafts(hass, committed)
        await _async_cleanup_replaced_media(hass, recognition, retained)
        for user in recognition.profiles.removing.keys() - recognition.configured_users:
            item = recognition.profiles.removing[user]
            if not item.get("cleaned"):
                await async_discard_staged_samples(hass, user, removing=True)
                item["cleaned"] = True
        await recognition.profiles.save()
    except OSError:
        _LOGGER.warning("Unable to reconcile promoted sample metadata; will retry on reload")
    try:
        await async_cleanup_orphaned_samples(hass, retained)
    except OSError:
        _LOGGER.warning("Abandoned enrollment recordings could not be cleaned")
    entry.runtime_data = recognition

    async def reconcile_changed_roster() -> None:
        lock = domain.setdefault("main_update_lock", asyncio.Lock())
        async with lock:
            if (getattr(entry, "runtime_data", None) is not recognition
                    or entry.state is not ConfigEntryState.LOADED):
                return
            domain["training_status"] = _training_status(
                {}, "retrying", "The backend profile list changed. Checking saved recordings."
            )
            # ConfigEntryNotReady on a busy/offline backend uses HA's retry backoff.
            await hass.config_entries.async_reload(entry.entry_id)

    @callback
    def schedule_reconciliation() -> None:
        hass.async_create_task(
            reconcile_changed_roster(), "Reconcile changed speaker profiles"
        )

    recognition.on_revision_conflict = schedule_reconciliation
    _monitor_backend(hass, entry, recognition)
    await hass.config_entries.async_forward_entry_setups(entry, [Platform.SENSOR])
    if recognition.shadow_cleanup_pending:
        _schedule_shadow_cleanup(hass, entry, recognition)
    entry.async_on_unload(entry.add_update_listener(async_update_main_listener))
    return True


def _schedule_shadow_cleanup(hass, entry, runtime, delay: int = 30) -> None:
    """Retry experimental cleanup without reloading authoritative recognition."""
    async def retry(_):
        lock = hass.data[DOMAIN].setdefault("main_update_lock", asyncio.Lock())
        async with lock:
            if getattr(entry, "runtime_data", None) is not runtime:
                return
            try:
                await runtime.async_sync_profiles()
            except OSError:
                runtime.shadow_cleanup_pending = True
            if runtime.shadow_cleanup_pending:
                _schedule_shadow_cleanup(hass, entry, runtime, min(900, delay * 2))

    entry.async_on_unload(async_call_later(hass, delay, retry))


async def async_setup_stt_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up STT proxy entry."""
    main_entry = _get_main_entry(hass)
    if main_entry is None:
        raise ConfigEntryNotReady("Waiting for the Speaker Recognition main entry")
    if not _prepare_proxy_entry(hass, entry, ENTRY_TYPE_STT):
        return False
    await hass.config_entries.async_forward_entry_setups(entry, [Platform.STT])
    entry.async_on_unload(entry.add_update_listener(async_update_stt_listener))
    return True


async def async_setup_conversation_entry(
    hass: HomeAssistant, entry: ConfigEntry
) -> bool:
    """Set up Conversation proxy entry."""
    main_entry = _get_main_entry(hass)
    if main_entry is None:
        raise ConfigEntryNotReady("Waiting for the Speaker Recognition main entry")
    if not _prepare_proxy_entry(hass, entry, ENTRY_TYPE_CONVERSATION):
        return False
    await hass.config_entries.async_forward_entry_setups(entry, [Platform.CONVERSATION])
    _voice_permissions_issue(hass, entry, explicit_identity_policy(entry.data, entry.options) is None)
    entry.async_on_unload(entry.add_update_listener(async_update_conversation_listener))
    return True


async def async_remove_entry(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Remove a pending repair even when initial setup never completed."""
    _voice_permissions_issue(hass, entry, False)
    _backend_issue(hass, entry, False)
    _recovery_issue(hass, entry, False)


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry."""
    entry_type = entry.data.get(CONF_ENTRY_TYPE, ENTRY_TYPE_MAIN)
    if entry_type == ENTRY_TYPE_MAIN:
        from .enrollment_quality import async_cancel_quality_analysis

        _backend_issue(hass, entry, False)
        _recovery_issue(hass, entry, False)
        await async_cancel_quality_analysis(hass)
        return await hass.config_entries.async_unload_platforms(entry, [Platform.SENSOR])
    platforms = [Platform.STT] if entry_type == ENTRY_TYPE_STT else [Platform.CONVERSATION]
    unloaded = await hass.config_entries.async_unload_platforms(entry, platforms)
    if unloaded and entry_type == ENTRY_TYPE_CONVERSATION:
        _voice_permissions_issue(hass, entry, False)
    return unloaded


async def async_update_main_listener(
    hass: HomeAssistant, entry: SpeakerRecognitionConfigEntry
) -> None:
    """Handle main config options update."""
    domain = hass.data.setdefault(DOMAIN, {})
    lock = domain.setdefault("main_update_lock", asyncio.Lock())
    async with lock:
        intent = entry.options.get("profile_change") or {}
        user = intent.get("user")
        try:
            await _async_update_main_entry(hass, entry)
        except (asyncio.CancelledError, Exception):
            # The POST may already be durable. Re-read its revision before
            # retrying. During shutdown the same journal is read at startup.
            if user:
                domain["training_status"] = _training_status(
                    intent, "retrying", "The update was interrupted. Checking the saved profile."
                )
                if not hass.is_stopping and entry.state is ConfigEntryState.LOADED:
                    hass.config_entries.async_schedule_reload(entry.entry_id)
            raise
        finally:
            # Wake a still-connected panel even on cancellation, exceptions
            # or a reload before training. Only a verified commit can say True.
            if user:
                _resolve_enrollment_commits(hass, {user}, None)


async def _async_update_main_entry(
    hass: HomeAssistant, entry: SpeakerRecognitionConfigEntry
) -> None:
    """Apply one serialized update, reading the latest options after acquiring the lock."""
    voice_samples = entry.options.get(CONF_VOICE_SAMPLES, [])
    recognition = getattr(entry, "runtime_data", None)
    if recognition is None:
        await hass.config_entries.async_reload(entry.entry_id)
        return
    previous_samples = list(recognition.voice_samples)
    domain = hass.data.setdefault(DOMAIN, {})
    if isinstance(recognition, SpeakerRecognition):
        if not recognition.matches_connection(
            effective_backend_url(entry.data, entry.options),
            effective_backend_token(entry.data, entry.options),
        ):
            await hass.config_entries.async_reload(entry.entry_id)
            return
        recognition.profiles.change = entry.options.get("profile_change", {})
    requested_change = entry.options.get("profile_change")
    if previous_samples != voice_samples or requested_change:
        domain["training_status"] = _training_status(requested_change, "training", "Updating voice profiles…")
    try:
        changed_users = await async_apply_enrollment_update(
            recognition, voice_samples
        )
    except (TrainingPending, OSError):
        domain["training_status"] = _training_status(
            requested_change, "retrying", "Checking training status. Keep the recordings until this finishes."
        )
        try:
            if not hass.is_stopping:
                await hass.config_entries.async_reload(entry.entry_id)
        finally:
            _resolve_enrollment_commits(hass, {row["user"] for row in [*previous_samples, *voice_samples]}, None)
        return
    except EnrollmentUpdateFailed as error:
        domain["training_status"] = _training_status(
            requested_change, "failed", getattr(recognition, "training_error", None) or
            "Training failed. Check the recordings and try again.",
        )
        updated_options = dict(entry.options)
        # Another options flow may have saved during training. Restore only the
        # failed users whose requested samples have not since been replaced.
        latest = list(updated_options.get(CONF_VOICE_SAMPLES, []))
        requested = {row.get("user"): row for row in voice_samples}
        previous = {row.get("user"): row for row in error.previous_samples}
        for user_id in error.changed_users:
            current = next((row for row in latest if row.get("user") == user_id), None)
            if current != requested.get(user_id):
                continue
            if user_id in previous:
                latest = [
                    previous[user_id] if row.get("user") == user_id else row
                    for row in latest
                ]
            else:
                latest = [row for row in latest if row.get("user") != user_id]
        updated_options[CONF_VOICE_SAMPLES] = latest
        if requested_change and updated_options.get("profile_change") == requested_change:
            updated_options.pop("profile_change", None)
        hass.config_entries.async_update_entry(entry, options=updated_options)
        _resolve_enrollment_commits(hass, error.changed_users, False)
        _resolve_enrollment_commits(hass, error.committed_users, True)
        return

    if changed_users:
        try:
            # The journal also covers a crash before this listener can run.
            committed = _confirmed_rows(recognition, voice_samples)
            if isinstance(recognition, SpeakerRecognition):
                await _async_cleanup_replaced_media(hass, recognition, [*voice_samples, *committed])
                await recognition.profiles.save()
            else:
                await async_cleanup_managed_samples(
                    hass, previous_samples, changed_users, retained_samples=voice_samples
                )
            await async_reconcile_promotions(hass, committed)
            await async_consume_committed_drafts(hass, committed)
        except OSError:
            _LOGGER.warning("Enrollment draft metadata cleanup deferred until reload")

    reloaded = False
    try:
        if not hass.is_stopping:
            reloaded = await hass.config_entries.async_reload(entry.entry_id)
        if changed_users and reloaded:
            # A different writer can supersede an acknowledged POST while
            # HA reloads. Check exactly the same receipt as the polling UI.
            current = getattr(entry, "runtime_data", None)
            if requested_change and isinstance(current, SpeakerRecognition):
                expected = "removed" if requested_change.get("remove") else "trained"
                if current.operation_receipts().get(requested_change.get("id")) != expected:
                    domain["training_status"] = _training_status(
                        requested_change, "failed",
                        "The backend profile changed during the update. Review its current status.",
                    )
                    _resolve_enrollment_commits(hass, {requested_change["user"]}, False)
                    return
            domain["training_status"] = _training_status(
                requested_change, "ready", "Voice profiles updated."
            )
    finally:
        # Training has committed, even if availability delays the new runtime.
        # Keep sidebar transactions excluded until the reload has finished.
        _resolve_enrollment_commits(hass, changed_users, True if reloaded else None)


def _confirmed_rows(recognition, configured):
    """Only a confirmed training receipt can consume a draft or pending clip."""
    if not isinstance(recognition, SpeakerRecognition):
        return configured
    return [
        recognition.profiles.confirmed.get(row["user"], {}).get(
            "row", {"user": row["user"], "samples": []}
        )
        for row in configured
    ]


async def _async_cleanup_replaced_media(hass, recognition, retained):
    """Retry superseded integration-owned WAV deletion until it succeeds."""
    rows = recognition.profiles.cleanup
    if rows and await async_cleanup_managed_samples(
        hass, rows, {row["user"] for row in rows}, retained_samples=retained
    ):
        rows.clear()


async def async_update_stt_listener(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Handle STT proxy options update."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_update_conversation_listener(
    hass: HomeAssistant, entry: ConfigEntry
) -> None:
    """Handle Conversation proxy entry."""
    await hass.config_entries.async_reload(entry.entry_id)
