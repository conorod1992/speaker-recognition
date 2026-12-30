"""WebSocket helpers for the bounded calibration review queue."""

from __future__ import annotations

from typing import Any

import voluptuous as vol

from homeassistant.components import websocket_api
from homeassistant.core import HomeAssistant, callback

from .const import DOMAIN
from .promotions import confirmed_user, promotion_lock, promotion_target
from .telemetry import ReviewRetention, get_decision_history

_FEEDBACK_VALUES = ("correct", "wrong_speaker", "missed_speaker")


@websocket_api.websocket_command({vol.Required("type"): f"{DOMAIN}/subscribe_reviews"})
@websocket_api.require_admin
@callback
def websocket_subscribe_reviews(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Notify subscribers to refresh via the normal admin-only page command."""
    history = get_decision_history(hass)
    if history is None:
        connection.send_error(msg["id"], "history_unavailable", "History is unavailable")
        return
    subscription = msg["id"]

    @callback
    def changed() -> None:
        if connection.user and connection.user.is_admin and connection.user.is_active:
            connection.send_message(websocket_api.event_message(subscription, {}))

    connection.subscriptions[subscription] = history.async_subscribe_reviews(changed)
    connection.send_result(subscription)


@websocket_api.websocket_command({
    vol.Required("type"): f"{DOMAIN}/review_decisions",
    vol.Optional("scope", default="all"): vol.In(("pending", "reviewed", "all")),
    vol.Optional("after"): vol.All(str, vol.Length(min=1, max=128)),
})
@websocket_api.require_admin
@callback
def websocket_review_decisions(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Return up to ten decisions after filtering, independently of audio retention."""
    history = get_decision_history(hass)
    if history is None:
        connection.send_error(msg["id"], "history_unavailable", "History is unavailable")
        return
    connection.send_result(msg["id"], history.review_page(msg["scope"], msg.get("after")))


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/decision_audio",
        vol.Required("decision_id"): str,
    }
)
@websocket_api.require_admin
@callback
def websocket_decision_audio(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Return one retained mono PCM16 review clip on demand."""
    history = get_decision_history(hass)
    if history is None:
        connection.send_error(msg["id"], "history_unavailable", "History is unavailable")
        return
    clip = history.review_audio_for_decision(msg["decision_id"])
    if clip is None:
        connection.send_error(
            msg["id"],
            "audio_expired",
            "This review clip is no longer available",
        )
        return
    connection.send_result(msg["id"], clip)


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/review_feedback",
        vol.Required("decision_id"): str,
        vol.Required("feedback"): vol.In(_FEEDBACK_VALUES),
        vol.Optional("actual_user_id"): vol.Any(str, None),
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_review_feedback(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Save review feedback, including an explicit not-enrolled actual speaker."""
    await async_save_decision_feedback(hass, connection, msg)


async def async_save_decision_feedback(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Enforce the same ground-truth rules on both feedback commands."""
    history = get_decision_history(hass)
    if history is None:
        connection.send_error(msg["id"], "history_unavailable", "History is unavailable")
        return

    feedback = msg["feedback"]
    actual_user_id = msg.get("actual_user_id")

    if (
        feedback == "missed_speaker" and not actual_user_id
        or feedback == "wrong_speaker" and (
            "actual_user_id" not in msg or actual_user_id == ""
        )
    ):
        connection.send_error(
            msg["id"], "actual_user_required", "Choose who actually spoke"
        )
        return

    if isinstance(actual_user_id, str):
        auth_users = await hass.auth.async_get_users()
        valid_users = {user.id for user in auth_users if user.is_active and not user.system_generated}
        if actual_user_id not in valid_users:
            connection.send_error(
                msg["id"], "unknown_user", "The selected Home Assistant user was not found"
            )
            return

    async with promotion_lock(hass):
        _save_feedback(hass, history, connection, msg, feedback, actual_user_id)


def _save_feedback(hass, history, connection, msg, feedback, actual_user_id):
    decision = history.decision(msg["decision_id"])
    if decision and decision.get("review_dismissed"):
        connection.send_error(
            msg["id"], "decision_dismissed", "This review was dismissed. Refresh the list."
        )
        return
    if decision and feedback == "correct":
        if decision.get("accepted") and decision.get("user_id") and not decision.get("identity_eligible"):
            if actual_user_id != decision["user_id"]:
                connection.send_error(msg["id"], "confirm_speaker", "Refresh and confirm the recognised speaker.")
                return
        else:
            actual_user_id = None
    if decision and (target := promotion_target(hass, msg["decision_id"])):
        proposed = {**decision, "feedback": feedback, "actual_user_id": actual_user_id}
        if confirmed_user(proposed) != target[0]:
            message = (
                "Discard the pending training clip before changing its speaker."
                if target[1] is None else
                f"Replace recording {target[1] + 1} in the trained profile before changing its speaker."
            )
            connection.send_error(msg["id"], "promotion_conflict", message)
            return
    if decision is not None and feedback == "wrong_speaker" and (
        actual_user_id is not None and actual_user_id == decision.get("user_id")
    ):
        connection.send_error(
            msg["id"], "same_speaker", "Choose a voice other than the recognised speaker"
        )
        return

    edit_id = history.add_feedback(msg["decision_id"], feedback, actual_user_id)
    if not edit_id:
        connection.send_error(msg["id"], "unknown_decision", "Decision was not found")
        return
    connection.send_result(msg["id"], {"saved": True, "edit_id": edit_id})


@websocket_api.websocket_command({
    vol.Required("type"): f"{DOMAIN}/review_undo_feedback",
    vol.Required("decision_id"): str,
    vol.Required("edit_id"): str,
})
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_undo_feedback(hass, connection, msg):
    """Never undo over another admin's edit or change a promoted label."""
    async with promotion_lock(hass):
        history = get_decision_history(hass)
        key = msg["decision_id"]
        if promotion_target(hass, key):
            connection.send_error(msg["id"], "promotion_conflict", "This recording is in use for training.")
        elif not history or not history.undo_feedback(key, msg["edit_id"]):
            connection.send_error(msg["id"], "feedback_changed", "This review changed. Refresh the list.")
        else:
            connection.send_result(msg["id"], {"undone": True})



@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/review_dismiss",
        vol.Required("decision_id"): str,
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_review_dismiss(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Dismiss one unlabelled decision from the user-facing review queue."""
    history = get_decision_history(hass)
    if history is None:
        connection.send_error(msg["id"], "history_unavailable", "History is unavailable")
        return
    try:
        async with promotion_lock(hass):
            dismissed = await history.dismiss_review(msg["decision_id"])
    except OSError:
        connection.send_error(msg["id"], "save_failed", "Could not verify removal. Check storage and retry.")
        return
    if not dismissed:
        connection.send_error(
            msg["id"],
            "decision_not_dismissible",
            "This recognition result is unavailable or has already been reviewed",
        )
        return
    connection.send_result(msg["id"], {"dismissed": True})


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/review_dismiss_all",
        vol.Optional("decision_ids"): vol.All([str], vol.Length(min=1, max=10)),
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_review_dismiss_all(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Dismiss the confirmed page. Older clients explicitly request the full queue."""
    history = get_decision_history(hass)
    if history is None:
        connection.send_error(msg["id"], "history_unavailable", "History is unavailable")
        return
    try:
        async with promotion_lock(hass):
            ids = set(msg["decision_ids"]) if "decision_ids" in msg else None
            count = await history.dismiss_pending_reviews(ids)
    except OSError:
        connection.send_error(msg["id"], "save_failed", "Could not verify removal. Check storage and retry.")
        return
    connection.send_result(msg["id"], {"dismissed": count})


@websocket_api.websocket_command({
    vol.Required("type"): f"{DOMAIN}/configure_review_audio",
    vol.Optional("expected"): {
        vol.Required("enabled"): bool,
        vol.Required("max_clips"): int,
        vol.Required("max_days"): int,
    },
    vol.Required("enabled"): bool,
    vol.Required("max_clips"): vol.All(int, vol.Range(min=1, max=10)),
    vol.Required("max_days"): vol.All(int, vol.Range(min=0, max=3650)),
})
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_configure_review_audio(hass, connection, msg):
    """Update retention independently of profile settings and backend reloads."""
    if type(msg["max_clips"]) is not int or type(msg["max_days"]) is not int:
        connection.send_error(msg["id"], "invalid_retention", "Use whole numbers for days and recordings.")
        return
    await _update_retention(hass, connection, msg, ReviewRetention.load(msg))


@websocket_api.websocket_command({
    vol.Required("type"): f"{DOMAIN}/clear_review_audio",
    vol.Required("confirm"): bool,
})
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_clear_review_audio(hass, connection, msg):
    """Erase all retained clips, including reviewed results."""
    if msg["confirm"] is not True:
        connection.send_error(msg["id"], "confirmation_required", "Confirm clearing all review audio.")
        return
    await _update_retention(hass, connection, msg, None)


async def _update_retention(hass, connection, msg, policy):
    history = get_decision_history(hass)
    if history is None:
        connection.send_error(msg["id"], "history_unavailable", "History is unavailable")
        return
    try:
        # A concurrent promotion must finish copying before the clear can return.
        async with promotion_lock(hass):
            if "expected" in msg:
                current = history.retention_settings()
                if any(current[key] != value for key, value in msg["expected"].items()):
                    connection.send_error(
                        msg["id"], "settings_changed",
                        "Review audio settings changed. Check the latest policy and try again.",
                    )
                    return
            settings = await history.async_set_retention(policy, clear=policy is None)
    except OSError:
        connection.send_error(msg["id"], "save_failed", "Could not persist audio settings. Check storage and retry.")
        return
    connection.send_result(msg["id"], settings)


def async_register_review_audio_websocket(hass: HomeAssistant) -> None:
    """Register the bounded review queue, playback and simpler feedback commands."""
    data = hass.data.setdefault(DOMAIN, {})
    if data.get("review_audio_websocket_registered"):
        return
    from .local_cleanup import websocket_delete_local_data

    websocket_api.async_register_command(hass, websocket_delete_local_data)
    websocket_api.async_register_command(hass, websocket_configure_review_audio)
    websocket_api.async_register_command(hass, websocket_clear_review_audio)
    websocket_api.async_register_command(hass, websocket_subscribe_reviews)
    websocket_api.async_register_command(hass, websocket_review_decisions)
    websocket_api.async_register_command(hass, websocket_decision_audio)
    websocket_api.async_register_command(hass, websocket_review_feedback)
    websocket_api.async_register_command(hass, websocket_undo_feedback)
    websocket_api.async_register_command(hass, websocket_review_dismiss)
    websocket_api.async_register_command(hass, websocket_review_dismiss_all)
    data["review_audio_websocket_registered"] = True
