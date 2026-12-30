"""WebSocket API for interactive speaker enrollment and diagnostics."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import voluptuous as vol

from homeassistant.components import websocket_api
from homeassistant.components.assist_satellite import AssistSatelliteEntityFeature
from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.core import HomeAssistant, callback

from .audio import MAX_LOCAL_WAV_BYTES, decode_wav
from .calibration_runtime import CalibrationChanged, async_calibration
from .const import (
    CONF_ENTRY_TYPE,
    CONF_MIN_CONFIDENCE,
    CONF_SAMPLES,
    CONF_USER,
    CONF_VOICE_SAMPLES,
    DEFAULT_MIN_CONFIDENCE,
    DOMAIN,
    ENTRY_TYPE_CONVERSATION,
    ENTRY_TYPE_MAIN,
    effective_backend_token,
    effective_backend_url,
    threshold_option,
)
from .correlation import RecognitionDiagnostics
from .diagnostics import live_test_status, start_live_test
from .enrollment import (
    async_discard_staged_samples,
    DraftChangedError,
    ENROLLMENT_PHRASES,
    MIN_ENROLLMENT_SAMPLES,
    async_stage_pcm_sample,
    cancel_satellite_session,
    completed_satellite_capture_ids,
    failed_satellite_capture_ids,
    enrollment_draft_lock,
    pending_duplicates,
    profile_recordings,
    staged_samples,
    start_satellite_session,
)
from .review_audio_websocket import async_save_decision_feedback
from .telemetry import get_decision_history
from .profile_state import fingerprint, managed_reference, mark_change, profile_update_busy
from .promotions import (
    async_discard_promotions, async_promote_decision, pending_promotions,
    describe_promotions, promotion_lock, promotion_preview, validate_promoted_labels,
)
from .recognition import InsufficientSpeechError, SpeakerRecognition

_FEEDBACK_VALUES = ("correct", "wrong_speaker", "missed_speaker")
_ENROLLMENT_SAMPLE_INDEX = vol.All(
    int, vol.Range(min=0, max=len(ENROLLMENT_PHRASES) - 1)
)
_WAV_BASE64 = vol.All(str, vol.Length(max=4 * ((MAX_LOCAL_WAV_BYTES + 2) // 3)))
_REPLACEMENT_INDEX = vol.All(int, vol.Range(min=0))


def _main_entry(hass: HomeAssistant) -> ConfigEntry | None:
    for entry in hass.config_entries.async_entries(DOMAIN):
        if entry.data.get(CONF_ENTRY_TYPE) == ENTRY_TYPE_MAIN:
            return entry
    return None


def _conversation_entries(hass: HomeAssistant) -> list[ConfigEntry]:
    """Return configured Speaker Recognition Conversation proxy entries."""
    return [
        entry
        for entry in hass.config_entries.async_entries(DOMAIN)
        if entry.data.get(CONF_ENTRY_TYPE) == ENTRY_TYPE_CONVERSATION
    ]


def _conversation_threshold(entry: ConfigEntry) -> float:
    """Return the effective HA confidence threshold for one proxy entry."""
    value = entry.options.get(
        CONF_MIN_CONFIDENCE,
        entry.data.get(CONF_MIN_CONFIDENCE, DEFAULT_MIN_CONFIDENCE),
    )
    return float(value)


def _replace_user_samples(
    existing: list[dict[str, Any]],
    user_id: str,
    indexed_samples: list[tuple[int, dict[str, str]]],
) -> list[dict[str, Any]]:
    """Replace one user's samples while preserving their exact phrase indexes."""
    retained = [item for item in existing if item.get(CONF_USER) != user_id]
    retained.append(
        {
            CONF_USER: user_id,
            CONF_SAMPLES: [sample for _, sample in indexed_samples],
            "sample_metadata": [
                {
                    "sample_index": sample_index,
                    "phrase": ENROLLMENT_PHRASES[sample_index],
                }
                for sample_index, _ in indexed_samples
            ],
        }
    )
    return retained


def _recording_phrase(profile: dict, index: int) -> tuple[str | None, int]:
    """Only speak our enrollment prompts, even for imported or promoted media."""
    metadata = profile.get("sample_metadata")
    item = metadata[index] if isinstance(metadata, list) and index < len(metadata) else None
    phrase = item.get("phrase") if isinstance(item, dict) else None
    if phrase in ENROLLMENT_PHRASES:
        return phrase, ENROLLMENT_PHRASES.index(phrase)
    return None, index % len(ENROLLMENT_PHRASES)


def _replacement_target(
    entry: ConfigEntry | None, msg: dict[str, Any],
) -> tuple[dict | None, int]:
    index = msg.get("replacement_index")
    if index is None:
        return None, msg["sample_index"]
    if type(index) is not int or msg["sample_index"] != 0:
        raise ValueError("Choose one recording to replace")
    profiles = entry.options.get(CONF_VOICE_SAMPLES, []) if entry else []
    profile = next((row for row in profiles if row.get(CONF_USER) == msg["user_id"]), {})
    recordings = profile_recordings(profile)
    if index >= len(recordings) or not isinstance(recordings[index], dict):
        raise ValueError("The selected profile recording is no longer available")
    media_id = recordings[index].get("media_content_id")
    if not isinstance(media_id, str):
        raise ValueError("The selected profile recording is no longer available")
    _, prompt_index = _recording_phrase(profile, index)
    return {"index": index, "media_content_id": media_id}, prompt_index


def _draft_guard(hass, msg: dict[str, Any]) -> Callable[[], bool] | None:
    """Check a panel snapshot under the draft lock, even after a satellite prompt."""
    expected = msg.get("draft_confirmation")
    if expected is None:  # Older panel
        return None
    user = msg["user_id"]
    return lambda: expected == _draft_confirmation(hass, _main_entry(hass), user)


def _draft_confirmation(hass, entry, user_id: str, profiles: dict | None = None) -> str:
    """Bind an action to the original profile and the exact reviewed draft.

    An empty draft authorizes an append or rebuild. Slot zero containing a
    replacement instead targets one recording and leaves queued clips alone.
    """
    runtime = getattr(entry, "runtime_data", None)
    if profiles is None:
        rows = entry.options.get(CONF_VOICE_SAMPLES, []) if entry else []
        profile = next((row for row in rows if isinstance(row, dict) and row.get(CONF_USER) == user_id), None)
    else:
        profile = profiles.get(user_id)
    return fingerprint({
        "entry": entry.entry_id if entry else None,
        "user": user_id,
        "profile": profile,
        "revision": runtime.revision_token(user_id) if isinstance(runtime, SpeakerRecognition) else None,
        "draft": staged_samples(hass, user_id),
    })


@websocket_api.websocket_command({vol.Required("type"): f"{DOMAIN}/status"})
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_status(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Return enrollment choices and lightweight profile diagnostics."""
    entry = _main_entry(hass)
    configured: list[str] = []
    if entry is not None:
        configured = [
            item[CONF_USER]
            for item in entry.options.get(CONF_VOICE_SAMPLES, [])
            if isinstance(item, dict) and isinstance(item.get(CONF_USER), str)
        ]

    runtime = getattr(entry, "runtime_data", None)
    remote = set(getattr(runtime, "enrolled_users", set()))
    conflicts = set(getattr(runtime, "conflicts", set()))

    auth_users = await hass.auth.async_get_users()
    users = [
        {"id": user.id, "name": user.name or user.id}
        for user in auth_users
        if user.is_active and not user.system_generated
    ]
    active = {user["id"] for user in users}
    backend_profiles = sorted((set(configured) & remote & active) - conflicts
                              - set(getattr(runtime, "restore_failures", set())))
    receipts = {}
    profile_signature = None
    if isinstance(runtime, SpeakerRecognition) and entry.state is ConfigEntryState.LOADED:
        receipts = runtime.operation_receipts(active)
        backend_profiles = sorted(set(backend_profiles) & await runtime._eligible_users())
        profile_signature = runtime.profile_signature(set(backend_profiles))
    conflicts |= (active & remote) - set(configured)
    names = {user.id: user.name for user in auth_users if not user.system_generated}
    inactive = [{"id": user, "name": names.get(user) or "Deleted account"}
                for user in sorted(set(configured) - active)]

    satellites = []
    enrollment_satellites = []
    start_conversation_feature = int(AssistSatelliteEntityFeature.START_CONVERSATION)
    for state in hass.states.async_all("assist_satellite"):
        satellite = {
            "entity_id": state.entity_id,
            "name": state.name,
            "available": state.state not in ("unavailable", "unknown"),
        }
        satellites.append(satellite)
        supported = int(state.attributes.get("supported_features", 0) or 0)
        if supported & start_conversation_feature:
            enrollment_satellites.append(satellite)

    staged: dict[str, list[int]] = {}
    unavailable_drafts = {}
    replacement_drafts = {}
    profile_clips = {}
    profile_rows = {}
    domain_data = hass.data.setdefault(DOMAIN, {})
    unavailable = domain_data.get("unavailable_recordings", set())
    promoted = pending_promotions(hass)
    duplicates = {}
    duplicate_ids = set()
    previews = {}
    for user_id in set(domain_data.get("enrollment_staged", {})) | {row["user"] for row in promoted}:
        pending = [row for row in promoted if row["user"] == user_id]
        slots, repeated = pending_duplicates(hass, user_id, pending)
        if slots:
            duplicates[user_id] = slots
        duplicate_ids.update(repeated)
        if pending:
            previews[user_id] = promotion_preview(pending)
    for user_id, values in domain_data.get("enrollment_staged", {}).items():
        if isinstance(values, dict):
            staged[user_id] = sorted(int(index) for index in values)
            missing = [i for i in staged[user_id] if values[i].get("media_content_id") in unavailable]
            if missing:
                unavailable_drafts[user_id] = missing
            replacement = values.get(0, {}).get("replacement")
            if replacement is not None:
                replacement_drafts[user_id] = replacement["index"]
    for profile in entry.options.get(CONF_VOICE_SAMPLES, []) if entry else []:
        if not isinstance(profile, dict) or not isinstance(profile.get(CONF_USER), str):
            continue
        profile_rows[profile[CONF_USER]] = profile
        clips = []
        for index, item in enumerate(profile_recordings(profile)):
            if not isinstance(item, dict) or not isinstance(item.get("media_content_id"), str):
                continue
            phrase, prompt_index = _recording_phrase(profile, index)
            clips.append({
                "index": index, "promoted": item.get("source") == "assist",
                "phrase": phrase, "prompt_index": prompt_index,
            })
        profile_clips[profile[CONF_USER]] = clips

    live_session, live_result = live_test_status(hass)
    connection.send_result(
        msg["id"],
        {
            "configured": entry is not None,
            "users": users,
            "enrolled_users": configured,
            "backend_unavailable": bool(getattr(runtime, "backend_unavailable", False)),
            "backend_loaded": runtime is not None and entry.state is ConfigEntryState.LOADED,
            "backend_profiles": backend_profiles,
            "profile_signature": profile_signature,
            "versioned_profiles": bool(getattr(runtime, "versioned", False)),
            "training_status": domain_data.get("training_status", {}),
            "training_receipts": receipts,
            "training_details": getattr(runtime, "training_details", {}),
            "restore_failures": sorted(getattr(runtime, "restore_failures", set())),
            "training_errors": getattr(runtime, "restore_errors", {}),
            "shadow_cleanup_deferred": any(
                item.get("other_shadows") or (
                    not getattr(runtime, "shadow_engine_id", None)
                    and not item.get("complete") and item.get("shadow_owned")
                )
                for item in getattr(getattr(runtime, "profiles", None), "removing", {}).values()
            ),
            "primary_cleanup_deferred": any(
                item.get("other_primaries")
                for item in getattr(getattr(runtime, "profiles", None), "removing", {}).values()
            ),
            "inactive_profiles": inactive,
            "inactive_drafts": [
                {"id": user, "name": names.get(user) or "Deleted account", "count": len(staged[user])}
                for user in sorted(staged.keys() - active - set(configured)) if staged[user]
            ],
            "unmanaged_count": len(remote - set(configured)),
            "invalid_profile_count": getattr(runtime, "invalid_profile_count", 0),
            "shadow_cleanup_pending": getattr(runtime, "shadow_cleanup_pending", False),
            "shadow_conflict_count": len(getattr(runtime, "shadow_conflicts", set())),
            "media_cleanup_pending": bool(
                getattr(getattr(runtime, "profiles", None), "cleanup", [])
                or domain_data.get("enrollment_draft_store_cleanup")
                or domain_data.get("promotion_store_cleanup")
            ),
            "changed_remote_count": sum(
                bool(item.get("changed_remote"))
                for item in getattr(getattr(runtime, "profiles", None), "removing", {}).values()
            ),
            "profile_conflicts": {
                user: runtime.revision_token(user) for user in conflicts
                if callable(getattr(runtime, "revision_token", None))
            },
            "removal_previews": {
                row[CONF_USER]: _removal_preview(hass, runtime, row)
                for row in (entry.options.get(CONF_VOICE_SAMPLES, []) if entry else [])
                if callable(getattr(runtime, "revision_token", None))
            },
            "phrases": list(ENROLLMENT_PHRASES),
            "minimum_samples": MIN_ENROLLMENT_SAMPLES,
            "satellites": satellites,
            "enrollment_satellites": enrollment_satellites,
            "staged": staged,
            "draft_confirmations": {
                user: _draft_confirmation(hass, entry, user, profile_rows)
                for user in active | staged.keys()
            },
            "replacement_drafts": replacement_drafts,
            "profile_clips": profile_clips,
            "enrollment_quality": domain_data.get("enrollment_quality", {}),
            "promoted_samples": describe_promotions(hass, promoted, duplicate_ids),
            "promotion_previews": previews,
            "duplicate_drafts": duplicates,
            "unavailable_drafts": unavailable_drafts,
            "unavailable_promotions": sorted({
                row["user"] for row in promoted if row["media_content_id"] in unavailable
            }),
            "profile_promoted_counts": {
                row.get("user"): sum(isinstance(item, dict) and item.get("source") == "assist"
                                     for item in (row.get("samples", []) if isinstance(row.get("samples", []), list) else [row.get("samples")]))
                for row in (entry.options.get(CONF_VOICE_SAMPLES, []) if entry else [])
            },
            "completed_satellite_captures": completed_satellite_capture_ids(hass),
            "failed_satellite_captures": failed_satellite_capture_ids(hass),
            "live_test_active": (
                {
                    "session_id": live_session.session_id,
                    "satellite_id": live_session.satellite_id,
                }
                if live_session is not None
                else None
            ),
            "live_test_result": live_result,
            "microphone_secure_context_required": True,
        },
    )


@websocket_api.websocket_command({vol.Required("type"): f"{DOMAIN}/profile_health"})
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_profile_health(hass, connection, msg):
    entry = _main_entry(hass)
    runtime = getattr(entry, "runtime_data", None) if entry else None
    if not isinstance(runtime, SpeakerRecognition) or entry.state is not ConfigEntryState.LOADED:
        connection.send_result(msg["id"], {"available": False, "profiles": []})
        return
    try:
        # Compare the same roster that can actually participate in recognition.
        # Removing a disallowed nearest neighbour after ranking loses the runner-up.
        eligible = (await runtime._eligible_users() & runtime.enrolled_users) - runtime.restore_failures
        signature = runtime.profile_signature(eligible)
        if not eligible:
            payload = {"profiles": []}
        elif runtime.scoped_diagnostics:
            revisions = {user: runtime._revisions[user] for user in eligible}
            payload = await runtime._async_post(
                "/profiles/diagnostics", {"profile_revisions": revisions}, timeout_seconds=10
            )
            if payload.get("profile_revisions") != revisions:
                raise ValueError("Stale profile diagnostics")
        else:
            payload = await runtime._async_get("/profiles/diagnostics")
        rows = payload.get("profiles")
        if not isinstance(rows, list):
            raise ValueError("Invalid profile diagnostics")
        users = {user.id: user.name or user.id for user in await hass.auth.async_get_users()
                 if user.is_active and not user.system_generated}
        current = (await runtime._eligible_users() & runtime.enrolled_users) - runtime.restore_failures
        if (getattr(entry, "runtime_data", None) is not runtime
                or entry.state is not ConfigEntryState.LOADED
                or current != eligible or not eligible <= users.keys()
                or runtime.profile_signature(current) != signature
                or entry.options.get(CONF_VOICE_SAMPLES, []) != runtime.voice_samples
                or profile_update_busy(hass.data[DOMAIN])):
            raise ValueError("Profiles changed during diagnostics")
        profiles = {row[CONF_USER]: row for row in runtime.voice_samples}
        result = []
        for row in rows:
            if not isinstance(row, dict) or row.get("user_id") not in eligible:
                continue
            item = dict(row)
            item["user_name"] = users[item["user_id"]]
            competitor = item.get("nearest_user_id")
            item["nearest_user_name"] = users.get(competitor) if competitor in eligible else None
            if competitor is not None and competitor not in eligible:
                item.update(nearest_user_id=None, nearest_similarity=None, separation=None,
                            low_separation=False, comparison_unavailable=True)
            user_id = item["user_id"]
            recordings = profile_recordings(profiles[user_id])
            receipt = runtime.profiles.confirmed.get(user_id, {})
            item["sample_warnings"] = []
            for warning in row.get("sample_warnings", []):
                if not isinstance(warning, dict) or warning.get("competing_user_id") not in eligible:
                    continue
                number = warning.get("sample_index")
                # Old archives can only number retained samples after omissions.
                # Never turn such an ordinal into a destructive replacement target.
                mapped = (runtime.scoped_diagnostics and item.get("original_sample_numbers") is True
                          and receipt.get("id") == runtime._revisions[user_id]
                          and receipt.get("row") == profiles[user_id]
                          and type(number) is int and 1 <= number <= len(recordings))
                item["sample_warnings"].append(dict(
                    warning, competing_user_name=users[warning["competing_user_id"]],
                    recording_index=number - 1 if mapped else None,
                ))
            result.append(item)
    except Exception:
        connection.send_result(msg["id"], {"available": False, "profiles": []})
        return
    connection.send_result(msg["id"], {
        "available": True, "profiles": result, "profile_signature": signature,
    })


@websocket_api.websocket_command({vol.Required("type"): f"{DOMAIN}/decision_history"})
@websocket_api.require_admin
@callback
def websocket_decision_history(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Return recent audio-free decisions for calibration."""
    history = get_decision_history(hass)
    if history is None:
        connection.send_result(msg["id"], {"decisions": []})
        return
    decisions = history.recent(25)
    connection.send_result(
        msg["id"],
        {
            "decisions": decisions,
            "feedback_count": sum(1 for item in decisions if item.get("feedback")),
        },
    )


@websocket_api.websocket_command({vol.Required("type"): f"{DOMAIN}/calibration_analysis"})
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_calibration_analysis(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Return evidence-based threshold guidance for each Conversation proxy."""
    try:
        result = await async_calibration(hass)
    except CalibrationChanged:
        connection.send_error(msg["id"], "evidence_changed", "Evidence changed. Refresh the analysis.")
        return
    connection.send_result(msg["id"], result)


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/apply_recommended_threshold",
        vol.Required("entry_id"): str,
        vol.Optional("analysis_id"): str,
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_apply_recommended_threshold(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Apply the current server-side recommendation to one Conversation proxy."""
    entry = next(
        (
            candidate
            for candidate in _conversation_entries(hass)
            if candidate.entry_id == msg["entry_id"]
        ),
        None,
    )
    if entry is None:
        connection.send_error(
            msg["id"], "unknown_conversation_entry", "Conversation proxy was not found"
        )
        return

    history = get_decision_history(hass)
    if history is None:
        connection.send_error(msg["id"], "history_unavailable", "History is unavailable")
        return

    current_threshold = _conversation_threshold(entry)
    try:
        result = await async_calibration(hass, applying=True, analysis_id=msg.get("analysis_id"))
        analysis = next(row["analysis"] for row in result["conversation_entries"]
                        if row["entry_id"] == entry.entry_id)
        if entry not in _conversation_entries(hass) or analysis["current_threshold"] != current_threshold:
            raise CalibrationChanged
    except (CalibrationChanged, StopIteration):
        connection.send_error(msg["id"], "evidence_changed", "Evidence changed. Review the latest recommendation.")
        return
    recommendation = analysis.get("recommended_threshold")
    if not analysis.get("ready") or not isinstance(recommendation, (int, float)):
        connection.send_error(
            msg["id"],
            "insufficient_evidence",
            "There is no validated threshold recommendation to apply",
        )
        return

    options = dict(entry.options)
    options[CONF_MIN_CONFIDENCE] = float(recommendation)
    hass.config_entries.async_update_entry(entry, options=options)
    connection.send_result(
        msg["id"],
        {
            "applied": True,
            "previous_threshold": current_threshold,
            "new_threshold": float(recommendation),
        },
    )


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/apply_recommended_backend_thresholds",
        vol.Required("entry_id"): str,
        vol.Optional("analysis_id"): str,
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_apply_recommended_backend_thresholds(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Recalculate from current persisted evidence; never accept client thresholds."""
    entry = _main_entry(hass)
    if entry is None or entry.entry_id != msg["entry_id"]:
        connection.send_error(msg["id"], "unknown_entry", "Main config entry was not found")
        return
    try:
        result = await async_calibration(hass, applying=True, analysis_id=msg.get("analysis_id"))
        if _main_entry(hass) is not entry or not result["backend"]:
            raise CalibrationChanged
    except CalibrationChanged:
        connection.send_error(msg["id"], "evidence_changed", "Evidence changed. Review the latest recommendation.")
        return
    analysis = result["backend"]["analysis"]
    policy = analysis["current_policy"]
    recommendation = analysis["recommended_policy"]
    if not analysis["ready"] or recommendation is None:
        connection.send_error(msg["id"], "insufficient_evidence", "There is no validated threshold recommendation to apply")
        return
    engine = getattr(getattr(entry, "runtime_data", None), "engine_id", "resemblyzer")
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, threshold_option(engine): recommendation}
    )
    connection.send_result(msg["id"], {"applied": True, "previous_policy": policy, "new_policy": recommendation})


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/decision_feedback",
        vol.Required("decision_id"): str,
        vol.Required("feedback"): vol.In(_FEEDBACK_VALUES),
        vol.Optional("actual_user_id"): vol.Any(str, None),
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_decision_feedback(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Attach explicit ground-truth feedback to a recent decision."""
    await async_save_decision_feedback(hass, connection, msg)


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/stage_sample",
        vol.Required("user_id"): str,
        vol.Required("sample_index"): _ENROLLMENT_SAMPLE_INDEX,
        vol.Required("wav_base64"): _WAV_BASE64,
        vol.Optional("replacement_index"): _REPLACEMENT_INDEX,
        vol.Optional("draft_confirmation"): str,
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_stage_sample(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Validate and stage a WAV sample recorded in the browser or imported."""
    try:
        replacement, _ = _replacement_target(_main_entry(hass), msg)
        wav_data = base64.b64decode(msg["wav_base64"], validate=True)
        if len(wav_data) > MAX_LOCAL_WAV_BYTES:
            raise ValueError("WAV file exceeds the 16 MiB upload limit")
        pcm_data, sample_rate = await hass.async_add_executor_job(decode_wav, wav_data)
        user = await hass.auth.async_get_user(msg["user_id"])
        if not user or user.system_generated or not user.is_active:
            connection.send_error(msg["id"], "unknown_user", "Choose an active Home Assistant user")
            return
        quality = await async_stage_pcm_sample(
            hass,
            msg["user_id"],
            msg["sample_index"],
            pcm_data,
            sample_rate,
            replacement=replacement,
            is_current=_draft_guard(hass, msg),
        )
    except DraftChangedError as err:
        connection.send_error(msg["id"], "profile_changed", str(err))
        return
    except (ValueError, TypeError, OSError) as err:
        connection.send_error(msg["id"], "invalid_sample", str(err))
        return
    connection.send_result(msg["id"], quality)


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/start_satellite_sample",
        vol.Required("user_id"): str,
        vol.Required("satellite_id"): str,
        vol.Required("sample_index"): _ENROLLMENT_SAMPLE_INDEX,
        vol.Optional("replacement_index"): _REPLACEMENT_INDEX,
        vol.Optional("draft_confirmation"): str,
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_start_satellite_sample(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Prompt one compatible satellite and bind its next Assist turn to enrollment."""
    satellite_id = msg["satellite_id"]
    state = hass.states.get(satellite_id)
    feature = int(AssistSatelliteEntityFeature.START_CONVERSATION)
    if (
        state is None
        or not satellite_id.startswith("assist_satellite.")
        or state.state in ("unknown", "unavailable")
        or not int(state.attributes.get("supported_features", 0) or 0) & feature
    ):
        connection.send_error(
            msg["id"],
            "unsupported_satellite",
            "Satellite cannot start conversations",
        )
        return

    user = await hass.auth.async_get_user(msg["user_id"])
    if not user or user.system_generated or not user.is_active:
        connection.send_error(msg["id"], "unknown_user", "Choose an active Home Assistant user")
        return
    state = hass.states.get(satellite_id)
    if state is None or state.state != "idle":
        connection.send_error(msg["id"], "satellite_busy", "Wait for the satellite to be idle and try again.")
        return
    sample_index = msg["sample_index"]
    guard = _draft_guard(hass, msg)
    if guard is not None and not guard():
        connection.send_error(msg["id"], "profile_changed", "Recordings changed. Refresh before recording.")
        return
    try:
        replacement, prompt_index = _replacement_target(_main_entry(hass), msg)
        staged = staged_samples(hass, msg["user_id"])
        if any(sample.get("replacement") != replacement for sample in staged.values()):
            raise ValueError("Finish or discard this voice's current draft before starting another")
    except ValueError as err:
        connection.send_error(msg["id"], "invalid_sample", str(err))
        return
    session_id = start_satellite_session(
        hass, msg["user_id"], satellite_id, sample_index, replacement, is_current=guard
    )
    phrase = ENROLLMENT_PHRASES[prompt_index]
    try:
        await hass.services.async_call(
            "assist_satellite",
            "start_conversation",
            {
                "entity_id": satellite_id,
                "start_message": f"Speaker enrollment. Please say: {phrase}",
                "extra_system_prompt": (
                    "This is a speaker enrollment capture. Do not perform actions from "
                    "the spoken enrollment phrase."
                ),
                "preannounce": True,
            },
            blocking=True,
        )
    except asyncio.CancelledError:
        cancel_satellite_session(hass, satellite_id, session_id)
        raise
    except Exception as err:  # Home Assistant may surface platform-specific service errors.
        cancel_satellite_session(hass, satellite_id, session_id)
        connection.send_error(msg["id"], "satellite_error", str(err))
        return
    connection.send_result(msg["id"], {"started": True, "session_id": session_id})


@websocket_api.websocket_command({
    vol.Required("type"): f"{DOMAIN}/cancel_satellite_sample",
    vol.Required("satellite_id"): str,
    vol.Required("session_id"): str,
})
@websocket_api.require_admin
@callback
def websocket_cancel_satellite_sample(hass, connection, msg):
    """Cancel only the requested prompt, even if a newer one is already armed."""
    cancel_satellite_session(hass, msg["satellite_id"], msg["session_id"])
    connection.send_result(msg["id"], {
        "captured": msg["session_id"] in completed_satellite_capture_ids(hass),
    })


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/start_live_test",
        vol.Required("satellite_id"): str,
        vol.Optional("expected_user_id"): str,
    }
)
@websocket_api.require_admin
@callback
def websocket_start_live_test(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Arm one normal Assist turn from a selected satellite for diagnostics."""
    satellite_id = msg["satellite_id"]
    state = hass.states.get(satellite_id)
    if state is None or not satellite_id.startswith("assist_satellite."):
        connection.send_error(
            msg["id"], "unknown_satellite", "Assist satellite was not found"
        )
        return
    if state.state in ("unavailable", "unknown"):
        connection.send_error(
            msg["id"], "satellite_unavailable", "Assist satellite is unavailable"
        )
        return

    expected_user_id = msg.get("expected_user_id")
    if expected_user_id is not None:
        runtime = getattr(_main_entry(hass), "runtime_data", None)
        if (
            expected_user_id not in getattr(runtime, "configured_users", set())
            or expected_user_id not in getattr(runtime, "enrolled_users", set())
        ):
            connection.send_error(msg["id"], "profile_unavailable", "Choose an active voice profile")
            return
    session_id = start_live_test(hass, satellite_id, expected_user_id)
    connection.send_result(msg["id"], {"started": True, "session_id": session_id})


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/commit_enrollment",
        vol.Optional("replace_backend"): str,
        vol.Optional("promotion_confirmation"): str,
        vol.Optional("draft_confirmation"): str,
        vol.Required("user_id"): str,
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_commit_enrollment(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Commit staged samples through the transactional config-entry update path."""
    entry = _main_entry(hass)
    if entry is None:
        connection.send_error(
            msg["id"], "not_configured", "Set up Speaker Recognition first"
        )
        return

    # Do not let a click during preview sneak a known unusable take into training.
    # Re-read the entire queue and its labels after the await. The backend still
    # validates the exact audio ultimately submitted, including on legacy drafts.
    user_id = msg["user_id"]
    draft = _draft_confirmation(hass, entry, user_id)
    if msg.get("draft_confirmation", draft) != draft:
        connection.send_error(msg["id"], "profile_changed", "Recordings changed. Refresh before training.")
        return
    previous_runtime = getattr(entry, "runtime_data", None)
    previous_queue = pending_promotions(hass, user_id)
    if (previous_queue and not staged_samples(hass, user_id).get(0, {}).get("replacement")
            and previous_runtime is not None and entry.state is ConfigEntryState.LOADED
            and not previous_runtime.supports_required_samples
            and user_id not in hass.data[DOMAIN].get("enrollment_quality", {})
            and validate_promoted_labels(hass, previous_queue, user_id)):
        # A reload or discarded draft drops advisory results. Recover an
        # actionable warning once for older backends. Training still has to
        # enforce every required position on the final recording set.
        from .enrollment_quality import schedule_quality_analysis

        schedule_quality_analysis(hass, user_id)
    task = hass.data[DOMAIN].get("enrollment_quality_tasks", {}).get(user_id)
    if task and not task.done():
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=20)
        except asyncio.TimeoutError:
            connection.send_error(msg["id"], "not_ready", "The recording check is still running. Retry shortly.")
            return
        except asyncio.CancelledError:
            if not task.cancelled():
                raise
            connection.send_error(msg["id"], "not_ready", "Profile analysis changed. Refresh and retry.")
            return
    user = await hass.auth.async_get_user(user_id)
    if not user or user.system_generated or not user.is_active:
        connection.send_error(msg["id"], "unknown_user", "Choose an active Home Assistant user")
        return
    if promotion_lock(hass).locked():
        connection.send_error(msg["id"], "promotion_in_progress", "A promotion is being saved")
        return
    promoted = pending_promotions(hass, user_id)
    confirmation = promotion_preview(promoted)["confirmation"] if promoted else ""
    if (entry is not _main_entry(hass) or previous_runtime is not getattr(entry, "runtime_data", None)
            or draft != _draft_confirmation(hass, entry, user_id)
            or previous_queue != promoted or msg.get("promotion_confirmation", confirmation) != confirmation):
        connection.send_error(msg["id"], "profile_changed", "Recordings changed. Refresh before training.")
        return
    existing = list(entry.options.get(CONF_VOICE_SAMPLES, []))
    previous = next((row for row in existing if row.get(CONF_USER) == msg["user_id"]), None)
    staged = staged_samples(hass, msg["user_id"])
    ordered = [(index, staged[index]) for index in sorted(staged)]
    single_replacement = staged.get(0, {}).get("replacement")
    missing = hass.data[DOMAIN].get("unavailable_recordings", set())
    if (any(item["media_content_id"] in missing for item in staged.values())
            or (not single_replacement and any(item["media_content_id"] in missing for item in promoted))):
        connection.send_error(
            msg["id"], "media_unavailable",
            "A pending recording is unavailable. Restore media access and reload, or retake or discard it.",
        )
        return
    rebuilding = bool(msg.get("replace_backend") and previous and not ordered)
    if not rebuilding and not single_replacement and len(ordered) < MIN_ENROLLMENT_SAMPLES and not (promoted and previous and not ordered):
        connection.send_error(
            msg["id"],
            "too_few_samples",
            f"At least {MIN_ENROLLMENT_SAMPLES} samples are required",
        )
        return

    domain_data = hass.data.setdefault(DOMAIN, {})
    if enrollment_draft_lock(hass).locked() or profile_update_busy(domain_data):
        connection.send_error(
            msg["id"], "commit_in_progress", "Another enrollment is being committed; try again after it finishes"
        )
        return

    runtime = getattr(entry, "runtime_data", None)
    if runtime is None or entry.state is not ConfigEntryState.LOADED:
        connection.send_error(msg["id"], "not_ready", "Wait for the backend to reconnect. Your draft is saved.")
        return
    conflict = user_id in runtime.conflicts or (user_id in runtime.enrolled_users and previous is None)
    if (conflict or msg.get("replace_backend")) and (
        not conflict or msg.get("replace_backend") != runtime.revision_token(user_id)
    ):
        connection.send_error(msg["id"], "profile_changed", "Check the backend profile before replacing it.")
        return
    if not single_replacement and not validate_promoted_labels(hass, promoted, user_id):
        connection.send_error(msg["id"], "promotion_conflict", "A pending label changed or expired. Discard just that copy and retry.")
        return
    if not single_replacement and promoted and not runtime.can_require_recordings(len(promoted)):
        connection.send_error(
            msg["id"], "update_required",
            "Update the backend to validate all queued recordings. Your queue is saved.",
        )
        return
    preview = domain_data.get("enrollment_quality", {}).get(user_id, {})
    if preview.get("state") == "analyzing":
        connection.send_error(msg["id"], "not_ready", "Wait for the latest recording check, then retry.")
        return
    quality = preview.get("samples", {})
    duplicates, duplicate_ids = pending_duplicates(hass, user_id, promoted)
    if duplicates or any(quality.get(index, {}).get("duplicate") for index, _ in ordered):
        connection.send_error(msg["id"], "duplicate_sample", "Record a fresh take for each repeated phrase.")
        return
    if not single_replacement and any(
        row["reason"] for row in describe_promotions(hass, promoted, duplicate_ids)
    ):
        connection.send_error(msg["id"], "promotion_conflict", "Check the flagged queued recording before training.")
        return
    if any(quality.get(index, {}).get("assessment") == "insufficient_speech" for index, _ in ordered):
        connection.send_error(msg["id"], "insufficient_speech", "Re-record samples with no usable speech before training")
        return
    if single_replacement:
        if not runtime.versioned:
            connection.send_error(msg["id"], "update_required", "Update the backend for safe recording replacement.")
            return
        recordings = list(profile_recordings(previous or {}))
        index = single_replacement["index"]
        if (
            index >= len(recordings)
            or not isinstance(recordings[index], dict)
            or recordings[index].get("media_content_id") != single_replacement["media_content_id"]
        ):
            connection.send_error(msg["id"], "profile_changed", "The profile changed. Discard the replacement and select a recording again.")
            return
        recordings[index] = {"media_content_id": staged[0]["media_content_id"]}
        replacement = [
            {**row, CONF_SAMPLES: recordings} if row is previous else row for row in existing
        ]
        promoted = []
    else:
        replacement = _replace_user_samples(existing, user_id, ordered) if ordered else [dict(row) for row in existing]

    options = mark_change(
        dict(entry.options), user_id,
        required_sample=single_replacement["index"] + 1 if single_replacement else None,
        replace_backend=msg.get("replace_backend"),
    )
    for row in replacement:
        if row.get(CONF_USER) == user_id:
            base_samples = row.get(CONF_SAMPLES, [])
            base_samples = base_samples if isinstance(base_samples, list) else [base_samples]
            if promoted:
                options["profile_change"]["required_samples"] = list(
                    range(len(base_samples) + 1, len(base_samples) + len(promoted) + 1)
                )
            row[CONF_SAMPLES] = list(base_samples) + [
                {key: value for key, value in item.items() if key != "user"} for item in promoted
            ]
    options[CONF_VOICE_SAMPLES] = replacement
    await _commit_change(hass, connection, msg, entry, options, {
        "committed": True, "samples": len(ordered) + len(promoted)
    })


async def _commit_change(hass, connection, msg, entry, options, success):
    """Keep the transaction locked until the listener finishes, even on disconnect."""
    domain = hass.data[DOMAIN]
    waiters = domain.setdefault("enrollment_commit_waiters", {})
    user_id = msg["user_id"]
    runtime = entry.runtime_data
    # Guard the gap after a native edit and before HA runs its update listener.
    if (not runtime.matches_connection(
            effective_backend_url(entry.data, entry.options),
            effective_backend_token(entry.data, entry.options),
        ) or runtime.voice_samples != entry.options.get(CONF_VOICE_SAMPLES, [])):
        connection.send_error(msg["id"], "not_ready", "Settings changed. Wait for the backend to reload.")
        return
    completion = hass.loop.create_future()
    waiters[user_id] = completion

    def release(_):
        if waiters.get(user_id) is completion:
            waiters.pop(user_id, None)

    completion.add_done_callback(release)
    domain["training_status"] = {
        "state": "training", "message": "Updating voice profiles…", "user_id": user_id,
        "operation_id": options["profile_change"]["id"],
    }
    if not hass.config_entries.async_update_entry(entry, options=options):
        completion.cancel()
        domain["training_status"] = {
            **domain["training_status"], "state": "failed",
            "message": "The profile changed. Refresh and try again.",
        }
        connection.send_error(msg["id"], "profile_changed", "Refresh the profile and try again.")
        return
    try:
        # A long job can outlive a sidebar connection. Status remains pollable.
        succeeded = await asyncio.wait_for(asyncio.shield(completion), timeout=30)
    except asyncio.TimeoutError:
        succeeded = None
    if succeeded is None:
        connection.send_result(msg["id"], {
            "pending": True, "committed": False, "operation_id": options["profile_change"]["id"],
        })
    elif succeeded:
        connection.send_result(msg["id"], {
            **success, "details": runtime.training_details.get(user_id, {}),
        })
    else:
        connection.send_error(msg["id"], "training_failed", domain["training_status"]["message"])


def _removal_preview(hass, runtime, row):
    user = row[CONF_USER]
    recordings = profile_recordings(row)
    managed = sum(
        isinstance(item, dict) and managed_reference(item.get("media_content_id"))
        for item in recordings
    )
    staged = staged_samples(hass, user)
    promoted = pending_promotions(hass, user)
    return {
        "confirmation": fingerprint({
            "profile": row, "revision": runtime.revision_token(user),
            "staged": staged, "promoted": promoted,
        }),
        "managed": managed, "external": len(recordings) - managed,
        "drafts": len(staged), "promoted": len(promoted),
        "paired": user in runtime.profiles.confirmed and user not in runtime.conflicts,
    }


@websocket_api.websocket_command({
    vol.Required("type"): f"{DOMAIN}/remove_profile",
    vol.Required("user_id"): str,
    vol.Required("confirmation"): str,
})
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_remove_profile(hass, connection, msg):
    """Explicitly remove a profile, including deleted or disabled HA users."""
    entry = _main_entry(hass)
    runtime = getattr(entry, "runtime_data", None)
    if runtime is None or entry.state is not ConfigEntryState.LOADED:
        connection.send_error(msg["id"], "not_ready", "Wait for the backend to reconnect.")
        return
    domain = hass.data[DOMAIN]
    if (promotion_lock(hass).locked() or enrollment_draft_lock(hass).locked()
            or profile_update_busy(domain)):
        connection.send_error(msg["id"], "commit_in_progress", "Wait for the current update to finish.")
        return
    user = msg["user_id"]
    profiles = entry.options.get(CONF_VOICE_SAMPLES, [])
    row = next((r for r in profiles if r.get(CONF_USER) == user), None)
    if row is None or _removal_preview(hass, runtime, row)["confirmation"] != msg["confirmation"]:
        connection.send_error(msg["id"], "profile_changed", "Review the latest recordings before removing this profile.")
        return
    options = mark_change(dict(entry.options), user)
    options["profile_change"]["remove"] = fingerprint(row)
    if user not in runtime.profiles.confirmed or user in runtime.conflicts:
        options["profile_change"].update(local_only=True, cleanup=row)
    options[CONF_VOICE_SAMPLES] = [r for r in profiles if r.get(CONF_USER) != user]
    await _commit_change(hass, connection, msg, entry, options, {"removed": True})


@websocket_api.websocket_command({vol.Required("type"): f"{DOMAIN}/promote_decision", vol.Required("decision_id"): str})
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_promote_decision(hass, connection, msg):
    entry = _main_entry(hass)
    if entry is None:
        connection.send_error(msg["id"], "not_configured", "Set up Speaker Recognition first")
        return
    try:
        item = await async_promote_decision(hass, entry, msg["decision_id"])
    except (ValueError, OSError) as error:
        connection.send_error(msg["id"], "promotion_failed", str(error))
        return
    connection.send_result(msg["id"], {"staged": True, "user_id": item["user"]})


@websocket_api.websocket_command({
    vol.Required("type"): f"{DOMAIN}/discard_promoted_samples",
    vol.Required("user_id"): str,
    vol.Optional("decision_id"): str,
    vol.Optional("confirmation"): str,
    vol.Optional("confirm"): bool,
})
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_discard_promoted_samples(hass, connection, msg):
    if msg.get("confirm") is not True:
        connection.send_error(msg["id"], "confirmation_required", "Confirm which training copies to discard.")
        return
    try:
        result = await async_discard_promotions(
            hass, msg["user_id"], decision_id=msg.get("decision_id"), confirmation=msg.get("confirmation"),
        )
    except (ValueError, OSError) as error:
        connection.send_error(msg["id"], "discard_failed", str(error))
        return
    connection.send_result(msg["id"], result)


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/test_sample",
        vol.Required("wav_base64"): _WAV_BASE64,
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_test_sample(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Run an arbitrary browser recording through the current profile decision."""
    entry = _main_entry(hass)
    if getattr(entry, "runtime_data", None) is None:
        connection.send_error(
            msg["id"], "not_ready", "Speaker Recognition is not ready"
        )
        return
    try:
        wav_data = base64.b64decode(msg["wav_base64"], validate=True)
        if len(wav_data) > MAX_LOCAL_WAV_BYTES:
            raise ValueError("WAV file exceeds the 16 MiB upload limit")
        pcm_data, sample_rate = await hass.async_add_executor_job(decode_wav, wav_data)
        diagnostics = RecognitionDiagnostics()
        result = await entry.runtime_data.async_test_recognize(
            pcm_data, sample_rate, diagnostics=diagnostics
        )
    except InsufficientSpeechError as err:
        connection.send_error(msg["id"], "insufficient_speech", str(err))
        return
    except (ValueError, TypeError) as err:
        connection.send_error(msg["id"], "invalid_sample", str(err))
        return
    if result is None:
        connection.send_result(
            msg["id"], {"available": False, "recognition_reason": diagnostics.recognition_reason}
        )
        return
    connection.send_result(
        msg["id"],
        {
            "available": True,
            **asdict(diagnostics),
            "profile_signature": result.profile_signature,
            "backend_processing_seconds": result.processing_seconds,
            "user_id": result.user_id,
            "candidate_user_id": result.candidate_user_id,
            "similarity": result.similarity,
            "margin": result.margin,
            "accepted": result.accepted,
            "all_scores": result.all_scores,
        },
    )


@websocket_api.websocket_command({
    vol.Required("type"): f"{DOMAIN}/discard_staged_samples",
    vol.Required("user_id"): str,
    vol.Optional("draft_confirmation"): str,
})
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_discard_staged_samples(hass, connection, msg):
    """Allow explicit cleanup of unfinished recordings."""
    waiters = hass.data.get(DOMAIN, {}).get("enrollment_commit_waiters", {})
    if any(not waiter.done() for waiter in waiters.values()):
        connection.send_error(msg["id"], "commit_in_progress", "Enrollment is being saved")
        return

    try:
        count = await async_discard_staged_samples(
            hass, msg["user_id"], is_current=_draft_guard(hass, msg)
        )
    except DraftChangedError as err:
        connection.send_error(msg["id"], "profile_changed", str(err))
        return
    except (ValueError, OSError) as err:
        connection.send_error(msg["id"], "discard_failed", str(err))
        return
    connection.send_result(msg["id"], {"discarded": count})


def async_register_websocket_commands(hass: HomeAssistant) -> None:
    """Register all Speaker Recognition frontend commands once."""
    websocket_api.async_register_command(hass, websocket_status)
    websocket_api.async_register_command(hass, websocket_profile_health)
    websocket_api.async_register_command(hass, websocket_decision_history)
    websocket_api.async_register_command(hass, websocket_calibration_analysis)
    websocket_api.async_register_command(hass, websocket_apply_recommended_backend_thresholds)
    websocket_api.async_register_command(hass, websocket_apply_recommended_threshold)
    websocket_api.async_register_command(hass, websocket_decision_feedback)
    websocket_api.async_register_command(hass, websocket_stage_sample)
    websocket_api.async_register_command(hass, websocket_start_satellite_sample)
    websocket_api.async_register_command(hass, websocket_cancel_satellite_sample)
    websocket_api.async_register_command(hass, websocket_start_live_test)
    websocket_api.async_register_command(hass, websocket_commit_enrollment)
    websocket_api.async_register_command(hass, websocket_remove_profile)
    websocket_api.async_register_command(hass, websocket_discard_staged_samples)
    websocket_api.async_register_command(hass, websocket_promote_decision)
    websocket_api.async_register_command(hass, websocket_discard_promoted_samples)
    websocket_api.async_register_command(hass, websocket_test_sample)
