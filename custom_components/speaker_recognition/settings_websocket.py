"""WebSocket API for Speaker Recognition frontend settings."""

from __future__ import annotations

from typing import Any
import math

import voluptuous as vol

from homeassistant.components import websocket_api
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback

from .const import (
    CONF_BACKEND_URL,
    CONF_CONVERSATION_ENTITY,
    CONF_ENTRY_TYPE,
    CONF_IDENTITY_POLICY,
    CONF_MIN_CONFIDENCE,
    CONF_SPEAKER_NOTE_ENABLED,
    CONF_STT_ENTITY,
    CONF_SPEAKER_WAIT_MS,
    CONF_USE_BASIC_DSP,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_SPEAKER_NOTE_ENABLED,
    DOMAIN,
    ENTRY_TYPE_CONVERSATION,
    ENTRY_TYPE_MAIN,
    ENTRY_TYPE_STT,
    IDENTITY_POLICIES,
    MAX_SPEAKER_WAIT_MS,
    backend_options,
    backend_origin,
    effective_backend_url,
    effective_identity_policy,
    explicit_identity_policy,
    save_backend_connection,
    effective_speaker_wait_ms,
    effective_use_basic_dsp,
    threshold_option,
)
from .profile_state import profile_update_busy
from .local_cleanup import cleanup_preview
from .proxy import validate_proxy_source
from .telemetry import get_decision_history


def _entries(hass: HomeAssistant) -> list[ConfigEntry]:
    return hass.config_entries.async_entries(DOMAIN)


def _find_entry(hass: HomeAssistant, entry_id: str) -> ConfigEntry | None:
    return next((entry for entry in _entries(hass) if entry.entry_id == entry_id), None)


def _available_proxy_sources(
    hass: HomeAssistant,
    entry_type: str,
    *,
    exclude_entry_id: str,
    current: str | None,
) -> list[str]:
    """Return valid source entities, excluding Speaker Recognition proxies."""
    prefix = "stt." if entry_type == ENTRY_TYPE_STT else "conversation."
    candidates = {
        state.entity_id
        for state in hass.states.async_all()
        if state.entity_id.startswith(prefix)
        and validate_proxy_source(
            hass,
            entry_type,
            state.entity_id,
            exclude_entry_id=exclude_entry_id,
        )
        is None
    }
    if (
        isinstance(current, str)
        and current.startswith(prefix)
        and validate_proxy_source(
            hass,
            entry_type,
            current,
            exclude_entry_id=exclude_entry_id,
        )
        is None
    ):
        candidates.add(current)
    return sorted(candidates)


def _conversation_threshold(entry: ConfigEntry) -> float:
    value = entry.options.get(
        CONF_MIN_CONFIDENCE,
        entry.data.get(CONF_MIN_CONFIDENCE, DEFAULT_MIN_CONFIDENCE),
    )
    return float(value)


def _primary_engine(entry: ConfigEntry) -> str:
    return getattr(getattr(entry, "runtime_data", None), "engine_id", "resemblyzer")


def _editable_settings(entry: ConfigEntry) -> dict[str, Any]:
    """Return only the public fields that may be edited on a single form."""
    kind = entry.data.get(CONF_ENTRY_TYPE, ENTRY_TYPE_MAIN)
    if kind == ENTRY_TYPE_MAIN:
        defaults = getattr(getattr(entry, "runtime_data", None), "backend_policy", None)
        return {
            CONF_BACKEND_URL: effective_backend_url(entry.data, entry.options),
            "acceptance_thresholds": entry.options.get(
                threshold_option(_primary_engine(entry)),
                defaults or {"min_similarity": 0.55, "min_margin": 0.05},
            ),
        }
    if kind == ENTRY_TYPE_STT:
        return {
            CONF_STT_ENTITY: entry.options.get(CONF_STT_ENTITY, entry.data.get(CONF_STT_ENTITY)),
            CONF_USE_BASIC_DSP: effective_use_basic_dsp(entry.data, entry.options),
            CONF_SPEAKER_WAIT_MS: effective_speaker_wait_ms(entry.options),
        }
    if kind == ENTRY_TYPE_CONVERSATION:
        return {
            CONF_CONVERSATION_ENTITY: entry.options.get(
                CONF_CONVERSATION_ENTITY, entry.data.get(CONF_CONVERSATION_ENTITY)
            ),
            CONF_MIN_CONFIDENCE: _conversation_threshold(entry),
            CONF_IDENTITY_POLICY: effective_identity_policy(entry.data, entry.options),
            CONF_SPEAKER_NOTE_ENABLED: bool(entry.options.get(
                CONF_SPEAKER_NOTE_ENABLED,
                entry.data.get(CONF_SPEAKER_NOTE_ENABLED, DEFAULT_SPEAKER_NOTE_ENABLED),
            )),
            "identity_policy_needs_review": explicit_identity_policy(entry.data, entry.options) is None,
        }
    return {}


def _validate_proxy_setting(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
    entry: ConfigEntry,
    entry_type: str,
    source_entity_id: object,
) -> str | None:
    """Validate a frontend-edited proxy source through the shared safety rules."""
    if not isinstance(source_entity_id, str):
        error = (
            "not_stt_entity"
            if entry_type == ENTRY_TYPE_STT
            else "not_conversation_entity"
        )
    else:
        error = validate_proxy_source(
            hass,
            entry_type,
            source_entity_id,
            exclude_entry_id=entry.entry_id,
        )
    if error is None:
        return source_entity_id

    messages = {
        "not_stt_entity": "Choose a valid STT entity",
        "not_conversation_entity": "Choose a valid Conversation entity",
        "speaker_recognition_proxy_source": (
            "Choose the original provider, not a Speaker Recognition proxy"
        ),
        "proxy_source_already_wrapped": (
            "That provider is already wrapped by another Speaker Recognition proxy"
        ),
    }
    connection.send_error(msg["id"], error, messages.get(error, "Invalid proxy source"))
    return None


@websocket_api.websocket_command({vol.Required("type"): f"{DOMAIN}/settings"})
@websocket_api.require_admin
@callback
def websocket_settings(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Return all user-facing configuration already supported by the integration."""
    main: dict[str, Any] | None = None
    stt_entries: list[dict[str, Any]] = []
    conversation_entries: list[dict[str, Any]] = []

    for entry in _entries(hass):
        entry_type = entry.data.get(CONF_ENTRY_TYPE, ENTRY_TYPE_MAIN)
        fields = _editable_settings(entry)
        row = {"entry_id": entry.entry_id, "title": entry.title, **fields}
        if entry_type == ENTRY_TYPE_MAIN:
            main = {**row, "engine_id": _primary_engine(entry)}
        elif entry_type == ENTRY_TYPE_STT:
            stt_entity = fields[CONF_STT_ENTITY]
            stt_entries.append(
                {
                    **row,
                    "stt_options": _available_proxy_sources(
                        hass,
                        ENTRY_TYPE_STT,
                        exclude_entry_id=entry.entry_id,
                        current=stt_entity if isinstance(stt_entity, str) else None,
                    ),
                }
            )
        elif entry_type == ENTRY_TYPE_CONVERSATION:
            conversation_entity = fields[CONF_CONVERSATION_ENTITY]
            conversation_entries.append(
                {
                    **row,
                    "conversation_options": _available_proxy_sources(
                        hass,
                        ENTRY_TYPE_CONVERSATION,
                        exclude_entry_id=entry.entry_id,
                        current=(
                            conversation_entity
                            if isinstance(conversation_entity, str)
                            else None
                        ),
                    ),
                }
            )

    history = get_decision_history(hass)
    counts, confirmation = cleanup_preview(hass)
    connection.send_result(
        msg["id"],
        {
            "main": main,
            "review_audio": history.retention_settings() if history else None,
            "local_data": counts,
            "local_data_confirmation": confirmation,
            "stt_entries": stt_entries,
            "conversation_entries": conversation_entries,
        },
    )


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/update_settings",
        vol.Required("entry_id"): str,
        vol.Optional("expected"): {str: object},
        vol.Optional("backend_url"): str,
        vol.Optional("engine_id"): str,
        vol.Optional("acceptance_thresholds"): {
            vol.Required("min_similarity"): vol.All(vol.Coerce(float), vol.Range(min=0.0, max=1.0)),
            vol.Required("min_margin"): vol.All(vol.Coerce(float), vol.Range(min=0.0, max=1.0)),
        },
        vol.Optional("stt_entity"): str,
        vol.Optional("use_basic_dsp"): bool,
        vol.Optional(CONF_SPEAKER_WAIT_MS): vol.All(int, vol.Range(min=0, max=MAX_SPEAKER_WAIT_MS)),
        vol.Optional("conversation_entity"): str,
        vol.Optional(CONF_IDENTITY_POLICY): vol.In(IDENTITY_POLICIES),
        vol.Optional(CONF_SPEAKER_NOTE_ENABLED): bool,
        vol.Optional("min_confidence"): vol.All(
            vol.Coerce(float), vol.Range(min=0.0, max=1.0)
        ),
    }
)
@websocket_api.require_admin
@callback
def websocket_update_settings(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Persist user-facing settings for one Speaker Recognition config entry."""
    entry = _find_entry(hass, msg["entry_id"])
    if entry is None:
        connection.send_error(msg["id"], "unknown_entry", "Config entry was not found")
        return

    entry_type = entry.data.get(CONF_ENTRY_TYPE, ENTRY_TYPE_MAIN)
    if entry_type != ENTRY_TYPE_CONVERSATION and (
        CONF_IDENTITY_POLICY in msg or CONF_SPEAKER_NOTE_ENABLED in msg
    ):
        connection.send_error(msg["id"], "invalid_entry", "Voice permissions and notes require a Conversation proxy.")
        return
    options = dict(entry.options)
    fields = _editable_settings(entry)
    # Native options and calibration can change while a browser has an open
    # form. Only compare the public fields the user actually edited.
    if "expected" in msg and msg["expected"] != {
        key: value for key, value in fields.items() if key in msg
    }:
        connection.send_error(msg["id"], "settings_changed", "Settings changed. Review the current values.")
        return
    if fields and fields.keys().isdisjoint(msg):
        connection.send_error(msg["id"], "empty_update", "No settings to update.")
        return

    if entry_type == ENTRY_TYPE_MAIN:
        if profile_update_busy(hass.data.get(DOMAIN, {})):
            connection.send_error(
                msg["id"], "commit_in_progress", "Wait for the profile update before changing backend settings."
            )
            return
        backend_url = msg.get(CONF_BACKEND_URL, fields[CONF_BACKEND_URL])
        if not isinstance(backend_url, str) or backend_origin(backend_url.strip()) is None:
            connection.send_error(
                msg["id"], "invalid_backend_url", "Enter an HTTP or HTTPS base URL without credentials, query or fragment."
            )
            return
        if CONF_BACKEND_URL in msg:
            options = backend_options(entry.data, options, backend_url.strip())
        policy = msg.get("acceptance_thresholds")
        if policy is not None:
            engine = _primary_engine(entry)
            if msg.get("engine_id", "resemblyzer") != engine:
                connection.send_error(
                    msg["id"], "settings_changed", "Model changed. Review the current thresholds."
                )
                return
            if not all(math.isfinite(value) for value in policy.values()):
                connection.send_error(msg["id"], "invalid_threshold", "Thresholds must be finite")
                return
            options[threshold_option(engine)] = dict(policy)

    elif entry_type == ENTRY_TYPE_STT:
        stt_entity = _validate_proxy_setting(
            hass,
            connection,
            msg,
            entry,
            ENTRY_TYPE_STT,
            msg.get("stt_entity", fields[CONF_STT_ENTITY]),
        )
        if stt_entity is None:
            return
        if CONF_STT_ENTITY in msg:
            options[CONF_STT_ENTITY] = stt_entity
        if CONF_USE_BASIC_DSP in msg:
            options[CONF_USE_BASIC_DSP] = msg[CONF_USE_BASIC_DSP]
        if CONF_SPEAKER_WAIT_MS in msg:
            options[CONF_SPEAKER_WAIT_MS] = msg[CONF_SPEAKER_WAIT_MS]

    elif entry_type == ENTRY_TYPE_CONVERSATION:
        conversation_entity = _validate_proxy_setting(
            hass,
            connection,
            msg,
            entry,
            ENTRY_TYPE_CONVERSATION,
            msg.get("conversation_entity", fields[CONF_CONVERSATION_ENTITY]),
        )
        if conversation_entity is None:
            return
        if CONF_CONVERSATION_ENTITY in msg:
            options[CONF_CONVERSATION_ENTITY] = conversation_entity
        if CONF_IDENTITY_POLICY in msg:
            options[CONF_IDENTITY_POLICY] = msg[CONF_IDENTITY_POLICY]
        if CONF_SPEAKER_NOTE_ENABLED in msg:
            options[CONF_SPEAKER_NOTE_ENABLED] = msg[CONF_SPEAKER_NOTE_ENABLED]
        if CONF_MIN_CONFIDENCE in msg:
            threshold = msg[CONF_MIN_CONFIDENCE]
            if not math.isfinite(threshold):
                connection.send_error(msg["id"], "invalid_threshold", "Use a finite threshold.")
                return
            options[CONF_MIN_CONFIDENCE] = float(threshold)

    else:
        connection.send_error(
            msg["id"], "unsupported_entry", "This config entry cannot be edited here"
        )
        return

    if entry_type == ENTRY_TYPE_MAIN and CONF_BACKEND_URL in msg:
        save_backend_connection(hass, entry, options)
    else:
        hass.config_entries.async_update_entry(entry, options=options)
    connection.send_result(msg["id"], {"saved": True, "values": _editable_settings(entry)})


def async_register_settings_websocket(hass: HomeAssistant) -> None:
    """Register frontend settings commands."""
    websocket_api.async_register_command(hass, websocket_settings)
    websocket_api.async_register_command(hass, websocket_update_settings)
