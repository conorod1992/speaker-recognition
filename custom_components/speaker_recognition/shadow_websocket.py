"""WebSocket diagnostics for experimental speaker-engine comparison."""

from __future__ import annotations

from typing import Any

import voluptuous as vol

from homeassistant.components import websocket_api
from homeassistant.core import HomeAssistant

from .calibration import analyze_engine_comparison
from .const import CONF_ENTRY_TYPE, DOMAIN, ENTRY_TYPE_MAIN
from .live_evaluation import get_live_model_evaluation
from .live_evaluation_analysis import EvaluationScope, analyze_live_evaluation, matches_scope
from .recognition import SpeakerRecognition
from .shadow_evaluation import _main_recognition
from .telemetry import get_decision_history


def _shadow_status(hass: HomeAssistant) -> dict[str, Any]:
    """Return live experimental-engine readiness for the comparison UI."""
    for entry in hass.config_entries.async_entries(DOMAIN):
        if entry.data.get(CONF_ENTRY_TYPE) != ENTRY_TYPE_MAIN:
            continue
        recognition = getattr(entry, "runtime_data", None)
        if not isinstance(recognition, SpeakerRecognition):
            return {
                "configured": True,
                "enabled": False,
                "primary_engine_id": None,
                "engine_id": None,
                "ready": False,
                "configured_users": [],
                "enrolled_users": [],
            }
        return {
            "configured": True,
            "enabled": recognition.shadow_engine_id is not None,
            "primary_engine_id": recognition.engine_id,
            "engine_id": recognition.shadow_engine_id,
            "ready": recognition.shadow_ready,
            "configured_users": sorted(recognition.configured_users),
            "enrolled_users": sorted(recognition.shadow_enrolled_users),
        }
    return {
        "configured": False,
        "enabled": False,
        "primary_engine_id": None,
        "engine_id": None,
        "ready": False,
        "configured_users": [],
        "enrolled_users": [],
    }


async def _live_scope(hass: HomeAssistant) -> EvaluationScope:
    runtime = _main_recognition(hass)
    if runtime is not None and (users := await runtime.async_evaluation_users()):
        return EvaluationScope(
            runtime.engine_id, runtime.shadow_engine_id or "",
            runtime.profile_signature(users), frozenset(users),
        )
    return EvaluationScope("", "", "", frozenset())


async def _live_status(hass: HomeAssistant) -> dict[str, Any]:
    evaluation = get_live_model_evaluation(hass)
    scope = await _live_scope(hass)
    result = await evaluation.async_analysis(scope) if evaluation is not None else analyze_live_evaluation([])
    if (scope != await _live_scope(hass)
            or (evaluation and evaluation.status()["saved_trial_count"] != result["saved_trial_count"])):
        # A profile was replaced or disabled while the analysis worker ran.
        # The next poll will compute the new scope.
        result = analyze_live_evaluation([])
        scope = EvaluationScope("", "", "", frozenset())
    result["shadow_status"] = _shadow_status(hass)
    result["shadow_status"]["ready"] = bool(scope.users)
    result["shadow_status"]["configured_users"] = sorted(scope.users)
    if evaluation is None:
        result.update(
            {
                "running": False,
                "waiting_for_utterance": False,
                "scoring": False,
                "pending": None,
                "trial_count": 0,
            }
        )
    else:
        result.update(evaluation.status())
        result["excluded_trial_count"] = result["saved_trial_count"] - result["trial_count"]
        pending = result["pending"]
        if pending and not matches_scope(pending, scope):
            pending.setdefault("shadow_error", "No paired scores for the current profiles. Discard and retry.")
    return result


@websocket_api.websocket_command(
    {vol.Required("type"): f"{DOMAIN}/shadow_comparison"}
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_shadow_comparison(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Retain the legacy history-based comparison endpoint for compatibility."""
    history = get_decision_history(hass)
    records = history.labelled() if history is not None else []
    result = await hass.async_add_executor_job(analyze_engine_comparison, records)
    result["shadow_status"] = _shadow_status(hass)
    connection.send_result(msg["id"], result)


@websocket_api.websocket_command(
    {vol.Required("type"): f"{DOMAIN}/evaluation_status"}
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_evaluation_status(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Return dedicated live A/B state and explicitly labelled aggregate metrics."""
    connection.send_result(msg["id"], await _live_status(hass))


@websocket_api.websocket_command(
    {vol.Required("type"): f"{DOMAIN}/evaluation_start"}
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_evaluation_start(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Arm continuous one-at-a-time live evaluation."""
    if not (await _live_scope(hass)).users:
        connection.send_error(
            msg["id"],
            "shadow_not_ready",
            "The experimental shadow profile is not ready",
        )
        return
    evaluation = get_live_model_evaluation(hass)
    if evaluation is None:
        connection.send_error(
            msg["id"], "evaluation_unavailable", "Live evaluation is unavailable"
        )
        return
    evaluation.start()
    connection.send_result(msg["id"], await _live_status(hass))


@websocket_api.websocket_command(
    {vol.Required("type"): f"{DOMAIN}/evaluation_stop"}
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_evaluation_stop(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    evaluation = get_live_model_evaluation(hass)
    if evaluation is not None:
        evaluation.stop()
    connection.send_result(msg["id"], await _live_status(hass))


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/evaluation_label",
        vol.Required("trial_id"): str,
        vol.Required("actual_user_id"): vol.Any(str, None),
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_evaluation_label(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Attach independent ground truth to the pending paired turn."""
    actual_user_id = msg["actual_user_id"]
    scope = await _live_scope(hass)
    if actual_user_id is not None and actual_user_id not in scope.users:
        connection.send_error(
            msg["id"], "unknown_user", "Ground truth must be an enrolled speaker or unknown"
        )
        return
    evaluation = get_live_model_evaluation(hass)
    # Compare after the last await. Another panel may already have labelled
    # the displayed trial and the next speaker may have finished talking.
    if (evaluation is None or not evaluation.pending
            or evaluation.pending.get("trial_id") != msg["trial_id"]
            or not matches_scope(evaluation.pending, scope)
            or evaluation.label_pending(actual_user_id) is None):
        connection.send_error(
            msg["id"], "no_pending_trial", "This trial is no longer available to label. Refresh evaluation."
        )
        return
    connection.send_result(msg["id"], await _live_status(hass))


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/evaluation_discard",
        vol.Required("trial_id"): str,
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_evaluation_discard(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    evaluation = get_live_model_evaluation(hass)
    if (evaluation is None or not evaluation.pending
            or evaluation.pending.get("trial_id") != msg["trial_id"]
            or not evaluation.discard_pending()):
        connection.send_error(
            msg["id"], "no_pending_trial", "This trial is no longer available to discard. Refresh evaluation."
        )
        return
    connection.send_result(msg["id"], await _live_status(hass))


@websocket_api.websocket_command(
    {vol.Required("type"): f"{DOMAIN}/evaluation_clear"}
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_evaluation_clear(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Clear only saved A/B results; a pending unlabelled trial is left intact."""
    evaluation = get_live_model_evaluation(hass)
    if evaluation is not None:
        evaluation.clear()
    connection.send_result(msg["id"], await _live_status(hass))


def async_register_shadow_websocket(hass: HomeAssistant) -> None:
    """Register experimental comparison commands."""
    websocket_api.async_register_command(hass, websocket_shadow_comparison)
    websocket_api.async_register_command(hass, websocket_evaluation_status)
    websocket_api.async_register_command(hass, websocket_evaluation_start)
    websocket_api.async_register_command(hass, websocket_evaluation_stop)
    websocket_api.async_register_command(hass, websocket_evaluation_label)
    websocket_api.async_register_command(hass, websocket_evaluation_discard)
    websocket_api.async_register_command(hass, websocket_evaluation_clear)
