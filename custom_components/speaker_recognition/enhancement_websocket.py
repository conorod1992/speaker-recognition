"""Home Assistant WebSocket adapter for speech enhancement previews."""

from __future__ import annotations

import base64
from time import perf_counter
from typing import Any

import voluptuous as vol

from homeassistant.components import websocket_api
from homeassistant.core import HomeAssistant

from .const import DOMAIN
from .enhancement import build_comparison_preview, enhance_speech_pcm
from .enhancement_metrics import audio_quality_metrics
from .telemetry import get_decision_history


def _preview(clip: dict[str, Any]) -> dict[str, Any]:
    """Decode, enhance, encode and measure the same retained clip off the loop."""
    pcm = base64.b64decode(clip["pcm_base64"], validate=True)
    rate = clip["sample_rate"]
    started = perf_counter()
    basic = enhance_speech_pcm(pcm, rate)
    result = build_comparison_preview(pcm, basic, rate, perf_counter() - started)
    result["comparison_metrics"] = {
        "original": audio_quality_metrics(pcm, rate),
        "basic": audio_quality_metrics(basic, rate),
    }
    return result


@websocket_api.websocket_command(
    {
        vol.Required("type"): f"{DOMAIN}/enhancement_preview",
        vol.Required("utterance_sequence"): int,
    }
)
@websocket_api.require_admin
@websocket_api.async_response
async def websocket_enhancement_preview(
    hass: HomeAssistant,
    connection: websocket_api.ActiveConnection,
    msg: dict[str, Any],
) -> None:
    """Return temporary original/basic DSP comparison audio."""
    sequence = int(msg["utterance_sequence"])
    domain_data = hass.data.setdefault(DOMAIN, {})
    live_result = domain_data.get("live_test_result")
    if (
        not isinstance(live_result, dict)
        or live_result.get("utterance_sequence") != sequence
    ):
        connection.send_error(
            msg["id"],
            "not_live_test_audio",
            "Audio preview is only available for the latest live satellite test",
        )
        return

    history = get_decision_history(hass)
    entity = live_result.get("stt_entity_id")
    clip = history.review_audio_for_turn(sequence, entity) if history else None
    if history is None or clip is None:
        connection.send_error(
            msg["id"], "audio_unavailable", "No review audio was retained for this test"
        )
        return

    try:
        result = await hass.async_add_executor_job(_preview, clip)
    except ValueError:
        connection.send_error(msg["id"], "audio_unavailable", "Invalid review audio")
        return
    if (domain_data.get("live_test_result") is not live_result
            or history.review_audio_for_turn(sequence, entity) != clip):
        connection.send_error(
            msg["id"], "audio_unavailable", "The live-test audio is no longer available"
        )
        return
    connection.send_result(msg["id"], {**result, "expires_at": clip.get("expires_at")})


def async_register_enhancement_websocket(hass: HomeAssistant) -> None:
    """Register the basic DSP enhancement preview command."""
    websocket_api.async_register_command(hass, websocket_enhancement_preview)
