"""Runtime speaker recognition health validation."""

from __future__ import annotations

from typing import Any

from .live_evaluation import (
    LiveEvaluationSpeakerRecognition as _LiveEvaluationSpeakerRecognition,
)


class LiveEvaluationSpeakerRecognition(_LiveEvaluationSpeakerRecognition):
    """Validate authoritative encoder readiness on backend health reads."""

    async def _eligible_users(self) -> set[str]:
        eligible = await super()._eligible_users()
        return {user.id for user in await self.hass.auth.async_get_users()
                if user.id in eligible and user.is_active and not user.system_generated}

    async def _async_read_media(self, media_content_id: str) -> bytes:
        from homeassistant.exceptions import HomeAssistantError

        try:
            return await super()._async_read_media(media_content_id)
        except HomeAssistantError as error:
            raise ValueError("Enrollment media is unavailable") from error

    async def _async_training_payload(self, user_ids):
        users = {u.id for u in await self.hass.auth.async_get_users()
                 if u.is_active and not u.system_generated}
        if user_ids and not user_ids <= users:
            raise ValueError("A speaker account is unavailable")
        return await super()._async_training_payload(user_ids)

    async def _async_get(self, path: str) -> dict[str, Any]:
        """Reject health responses that cannot perform authoritative inference."""
        response = await super()._async_get(path)
        if path != "/health":
            return response

        encoder_ready = response.get("encoder_ready")
        if not isinstance(encoder_ready, bool):
            raise ValueError(
                "Speaker Recognition health response omitted encoder readiness"
            )
        if not encoder_ready:
            warmup_error = response.get("warmup_error")
            detail = (
                warmup_error
                if isinstance(warmup_error, str) and warmup_error
                else "encoder warm-up did not complete"
            )
            raise ValueError(f"Speaker Recognition encoder is not ready: {detail}")
        return response
