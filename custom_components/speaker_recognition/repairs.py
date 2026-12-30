"""Administrator-confirmed recovery of a damaged primary profile journal."""

from __future__ import annotations

import asyncio
import hashlib
import re

from aiohttp import ClientError
import voluptuous as vol

from homeassistant.components.repairs import RepairsFlow
from homeassistant.config_entries import ConfigEntryState
from homeassistant.helpers.storage import Store

from .const import (
    CONF_ENTRY_TYPE, CONF_VOICE_SAMPLES, DOMAIN, ENTRY_TYPE_MAIN,
    effective_backend_token, effective_backend_url,
)
from .profile_state import fingerprint, profile_update_busy
from .recognition import MIN_PROFILE_SAMPLES, SpeakerRecognition, duplicate_positions


class _CannotRecover(Exception):
    """Keep the original data when consent or recovery prerequisites change."""


def _check_audio(samples):
    if len(samples) - len(duplicate_positions(samples)) < MIN_PROFILE_SAMPLES:
        raise _CannotRecover("media")
    # Avoid serializing a second copy of an entire multi-recording request.
    return [
        (sample["audio"]["sample_rate"], hashlib.sha256(
            sample["audio"]["audio_data"].encode("ascii")
        ).hexdigest())
        for sample in samples
    ]


class ProfileRecoveryFlow(RepairsFlow):
    """Review the saved media and storage snapshot before authorizing a rebuild."""

    def __init__(self, entry_id):
        self.entry_id = entry_id
        self._confirmation = None

    async def _inspect(self):
        entry = self.hass.config_entries.async_get_entry(self.entry_id)
        if (entry is None or entry.domain != DOMAIN
                or entry.data.get(CONF_ENTRY_TYPE) != ENTRY_TYPE_MAIN
                or entry.state not in (ConfigEntryState.LOADED, ConfigEntryState.SETUP_RETRY)):
            raise _CannotRecover("changed")
        options, data = entry.options, entry.data
        url = effective_backend_url(data, options)
        token = effective_backend_token(data, options)
        runtime = SpeakerRecognition(self.hass, [], url, token)
        health = await runtime._async_get("/health")
        recovery_token = health.get("profile_recovery_token")
        count = health.get("profile_recovery_files")
        if (health.get("profile_recovery_required") is not True
                or health.get("profile_protocol") != 1
                or health.get("trained") is not False or health.get("enrolled_users") != []
                or health.get("profile_revisions") != {}
                or health.get("profiles_busy") or health.get("encoder_ready") is not True
                or health.get("profile_recovery_error") != "invalid_journal"
                or not isinstance(recovery_token, str) or not re.fullmatch("[a-f0-9]{32}", recovery_token)
                or type(count) is not int or count < 1):
            raise _CannotRecover("storage")
        # Use the same HA journal as startup. A more recent saved receipt may
        # have superseded the delayed config entry write before a restart.
        journal = Store(self.hass, 1, f"{DOMAIN}.profiles.{entry.entry_id}", private=True, atomic_writes=True)
        rows = await runtime.profiles.open(
            journal, list(options.get(CONF_VOICE_SAMPLES, [])), options.get("profile_change"),
            options.get("profile_generation", 0),
        )
        runtime.update_voice_samples(rows)
        if runtime.profiles.switched or runtime.profiles.unpaired or len(rows) != len(runtime.configured_users):
            raise _CannotRecover("changed")
        audio = {}
        try:
            for user in sorted(runtime.configured_users):
                samples, _ = await runtime._async_training_payload({user})
                audio[user] = await self.hass.async_add_executor_job(_check_audio, samples)
                del samples
        except (ValueError, OSError) as error:
            raise _CannotRecover("media") from error
        if (entry is not self.hass.config_entries.async_get_entry(self.entry_id)
                or entry.options is not options or entry.data is not data):
            raise _CannotRecover("changed")
        snapshot = fingerprint({
            "url": url, "token": token, "rows": rows, "media": audio, "files": count,
            "engine": health.get("engine_id"), "snapshot": recovery_token,
            "change": runtime.profiles.change, "generation": runtime.profiles.generation,
        })
        return runtime, snapshot, recovery_token, count

    async def async_step_init(self, user_input=None):
        # The flow manager can supply issue metadata to init. This must never
        # count as consent, even for an installation with no saved recordings.
        try:
            runtime, self._confirmation, _, count = await self._inspect()
        except _CannotRecover as error:
            return self.async_abort(reason=str(error))
        except (ClientError, OSError, ValueError, TimeoutError):
            return self.async_abort(reason="storage")
        self._details = {"profiles": str(len(runtime.configured_users)), "files": str(count)}
        return await self.async_step_confirm()

    async def async_step_confirm(self, user_input=None):
        if not user_input or user_input.get("confirm") is not True:
            return self.async_show_form(
                step_id="confirm", description_placeholders=self._details,
                data_schema=vol.Schema({vol.Required("confirm", default=False): bool}),
                errors={"base": "confirmation"} if user_input is not None else {},
            )
        domain = self.hass.data[DOMAIN]
        if profile_update_busy(domain):
            return self.async_abort(reason="changed")
        try:
            async with domain.setdefault("main_update_lock", asyncio.Lock()):
                runtime, current, token, count = await self._inspect()
                if current != self._confirmation:
                    return self.async_abort(reason="changed")
                result = await runtime._async_post("/profiles/recover", {
                    "confirm": True, "recovery_token": token,
                })
                if result.get("preserved_files") != count:
                    return self.async_abort(reason="storage")
                # The ordinary versioned setup path rebuilds missing profiles
                # individually and resumes after interruption from HA storage.
                reloaded = await self.hass.config_entries.async_reload(self.entry_id)
                entry = self.hass.config_entries.async_get_entry(self.entry_id)
                if (not reloaded or not entry
                        or not runtime.configured_users <= entry.runtime_data.enrolled_users
                        or entry.runtime_data.conflicts):
                    return self.async_abort(reason="incomplete")
        except _CannotRecover as error:
            return self.async_abort(reason=str(error))
        except (ClientError, OSError, ValueError, TimeoutError):
            return self.async_abort(reason="storage")
        return self.async_create_entry(data={})


async def async_create_fix_flow(hass, issue_id, data):
    """Only HA's admin-only Repairs UI can start the destructive confirmation."""
    entry_id = (data or {}).get("entry_id")
    if not entry_id or issue_id != f"profile_recovery_{entry_id}":
        raise ValueError("Unknown Speaker Recognition repair")
    return ProfileRecoveryFlow(entry_id)
