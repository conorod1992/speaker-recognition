"""Acceptance tests bridging real Home Assistant to the real add-on container."""

from __future__ import annotations

import os
import base64
from pathlib import Path
import wave
from unittest.mock import patch

import pytest
from homeassistant.components import media_source
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.speaker_recognition.const import (
    CONF_BACKEND_TOKEN,
    CONF_BACKEND_URL,
    CONF_ENTRY_TYPE,
    CONF_SAMPLES,
    CONF_USER,
    CONF_VOICE_SAMPLES,
    DOMAIN,
    ENTRY_TYPE_MAIN,
    threshold_option,
)

REAL_ADDON_URL = os.environ.get("SPEAKER_RECOGNITION_REAL_ADDON_URL")
REAL_ADDON_TOKEN = os.environ.get("SPEAKER_RECOGNITION_REAL_ADDON_TOKEN", "")
REAL_ADDON_AUDIO_DIR = os.environ.get("SPEAKER_RECOGNITION_REAL_ADDON_AUDIO_DIR")
REAL_ADDON_ENGINE = os.environ.get("SPEAKER_RECOGNITION_REAL_ADDON_ENGINE", "resemblyzer")
REAL_ADDON_SHADOW = os.environ.get("SPEAKER_RECOGNITION_REAL_ADDON_SHADOW")

pytestmark = pytest.mark.skipif(
    not REAL_ADDON_URL or not REAL_ADDON_AUDIO_DIR,
    reason="real add-on acceptance environment is not configured",
)


def _audio_dir() -> Path:
    assert REAL_ADDON_AUDIO_DIR is not None
    return Path(REAL_ADDON_AUDIO_DIR)


def _media_item(name: str) -> dict[str, str]:
    return {
        "media_content_id": f"media-source://media_source/local/{name}",
        "media_content_type": "audio/wav",
    }


def _main_entry(
    user_id: str,
    *,
    token: str | None = None,
) -> MockConfigEntry:
    assert REAL_ADDON_URL is not None
    samples = [_media_item(f"train-{index}.wav") for index in range(1, 4)]
    return MockConfigEntry(
        domain=DOMAIN,
        title="Speaker Recognition",
        data={
            CONF_ENTRY_TYPE: ENTRY_TYPE_MAIN,
            CONF_BACKEND_URL: REAL_ADDON_URL,
            CONF_BACKEND_TOKEN: REAL_ADDON_TOKEN if token is None else token,
        },
        options={
            CONF_VOICE_SAMPLES: [
                {
                    CONF_USER: user_id,
                    CONF_SAMPLES: samples,
                    "sample_metadata": [
                        {"phrase": f"real-addon-{index}"} for index in range(1, 4)
                    ],
                }
            ]
        },
        unique_id=ENTRY_TYPE_MAIN,
        version=2,
        minor_version=0,
    )


def _resolve_media(_hass: HomeAssistant, media_id: str, _target: object) -> media_source.PlayMedia:
    name = media_id.rsplit("/", 1)[-1]
    path = _audio_dir() / name
    assert path.is_file(), f"missing real add-on audio fixture: {path}"
    return media_source.PlayMedia(
        url=f"/media/{name}",
        mime_type="audio/wav",
        path=path,
    )


def _pcm_from_wav(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        sample_rate = wav_file.getframerate()
        return wav_file.readframes(wav_file.getnframes()), sample_rate


@pytest.mark.asyncio
async def test_real_ha_main_entry_trains_recognizes_and_reconciles_real_addon(
    hass: HomeAssistant,
) -> None:
    """HA setup and recognition cross the genuine integration/add-on HTTP boundary."""
    user = await hass.auth.async_create_user("Real Add-on Alice")
    entry = _main_entry(user.id)
    entry.add_to_hass(hass)

    with patch(
        "custom_components.speaker_recognition.recognition.media_source.async_resolve_media",
        side_effect=_resolve_media,
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done(wait_background_tasks=True)

    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.enrolled_users == {user.id}

    pcm, sample_rate = _pcm_from_wav(_audio_dir() / "recognize.wav")
    result = await entry.runtime_data.async_recognize(pcm, sample_rate=sample_rate)
    assert result is not None
    assert result.accepted is True
    assert result.user_id == user.id
    assert result.candidate_user_id == user.id
    assert result.engine_id == REAL_ADDON_ENGINE
    assert result.confidence > 0.0
    if REAL_ADDON_SHADOW:
        assert await entry.runtime_data.async_evaluation_users() == {user.id}
        shadow = await entry.runtime_data.async_shadow_recognize(pcm, sample_rate=sample_rate)
        assert shadow and shadow.engine_id == REAL_ADDON_SHADOW
        assert shadow.candidate_user_id == user.id
        assert shadow.profile_signature == result.profile_signature
        assert not hasattr(shadow, "accepted")
    preview = await entry.runtime_data._async_post("/enrollment/quality", {
        "voice_samples": [{"user": user.id, "audio": {
            "audio_data": base64.b64encode(pcm).decode("ascii"), "sample_rate": sample_rate,
        }}],
    })
    assert preview["engine_id"] == REAL_ADDON_ENGINE
    assert preview["samples"][0]["assessment"] == "insufficient_evidence"
    assert preview["samples"][0]["profile_similarity"] is not None
    assert (await entry.runtime_data._async_get("/health"))["enrolled_users"] == [user.id]

    diagnostics = await entry.runtime_data._async_get("/profiles/diagnostics")
    profile = diagnostics["profiles"][0]
    assert profile["user_id"] == user.id
    assert profile["nearest_user_id"] is None and profile["separation"] is None
    assert profile["internal_consistency"] is not None
    assert profile["sample_count"] >= 3

    # Simulate a backend restoring an empty volume while HA stays online.
    # The affected turn is anonymous. Its 409 triggers one background reload.
    revision = entry.runtime_data.profiles.confirmed[user.id]["revision"]
    await entry.runtime_data._async_post("/profiles/sync", {
        "desired_users": [], "remove_revisions": {user.id: revision},
    })
    with patch(
        "custom_components.speaker_recognition.recognition.media_source.async_resolve_media",
        side_effect=_resolve_media,
    ):
        assert await entry.runtime_data.async_recognize(pcm, sample_rate=sample_rate) is None
        await hass.async_block_till_done(wait_background_tasks=True)
    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.profiles.confirmed[user.id]["revision"] != revision
    recovered = await entry.runtime_data.async_recognize(pcm, sample_rate=sample_rate)
    assert recovered and recovered.user_id == user.id

    # A persisted HA policy is applied and acknowledged by the actual backend,
    # including after the HA runtime is replaced. No extra inference is needed.
    policy = {"min_similarity": 1.0, "min_margin": 0.0}
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, threshold_option(REAL_ADDON_ENGINE): policy}
    )
    await hass.async_block_till_done(wait_background_tasks=True)
    strict = await entry.runtime_data.async_recognize(pcm, sample_rate=sample_rate)
    assert strict is not None
    assert strict.accepted == (strict.similarity >= 1.0)
    assert entry.runtime_data.acceptance_thresholds == policy
    health = await entry.runtime_data._async_get("/health")
    assert health["supports_acceptance_thresholds"] is True
    minimum = {"resemblyzer": 0.55, "campplus": 0.45}[REAL_ADDON_ENGINE]
    assert health["acceptance_thresholds"] == {"min_similarity": minimum, "min_margin": 0.05}

    # Exercise HA's real update-listener path against the real add-on: removing the
    # configured user must delete the backend profile and reload a clean runtime.
    hass.config_entries.async_update_entry(entry, options={CONF_VOICE_SAMPLES: []})
    await hass.async_block_till_done(wait_background_tasks=True)

    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.enrolled_users == set()
    assert entry.runtime_data.configured_users == set()
    if REAL_ADDON_SHADOW:
        assert not (await entry.runtime_data._async_get("/health"))["shadow_enrolled_users"]


@pytest.mark.asyncio
async def test_real_ha_wrong_addon_token_fails_setup_closed(hass: HomeAssistant) -> None:
    """A real add-on 401 never leaves the HA main entry partially loaded."""
    user = await hass.auth.async_create_user("Wrong Token User")
    entry = _main_entry(user.id, token="definitely-wrong-token")
    entry.add_to_hass(hass)

    assert not await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.SETUP_RETRY


@pytest.mark.asyncio
async def test_real_ha_panel_replaces_and_removes_recording_on_real_addon(
    hass: HomeAssistant, hass_ws_client, tmp_path: Path,
) -> None:
    """Exercise the administrator actions across the complete HA and model boundary."""
    from io import BytesIO

    from custom_components.speaker_recognition.enrollment import _managed_media_path

    hass.config.media_dirs = {"local": str(tmp_path)}
    user = await hass.auth.async_create_user("Replacement test")
    entry = _main_entry(user.id)
    entry.add_to_hass(hass)

    async def resolve(_hass, media_id, target):
        owned = await hass.async_add_executor_job(_managed_media_path, hass, media_id)
        if owned is None:
            return await hass.async_add_executor_job(_resolve_media, hass, media_id, target)
        return media_source.PlayMedia(url=f"/media/{owned.name}", mime_type="audio/wav", path=owned)

    async def send(command, **values):
        await client.send_json_auto_id({"type": f"{DOMAIN}/{command}", **values})
        response = await client.receive_json()
        assert response["success"], response.get("error")
        return response["result"]

    async def stage(wav_bytes):
        staged = await send(
            "stage_sample", user_id=user.id, sample_index=0, replacement_index=1,
            wav_base64=base64.b64encode(wav_bytes).decode("ascii"),
        )
        await hass.async_block_till_done(wait_background_tasks=True)
        return await hass.async_add_executor_job(
            _managed_media_path, hass, staged["media_content_id"]
        )

    with patch(
        "custom_components.speaker_recognition.recognition.media_source.async_resolve_media",
        side_effect=resolve,
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done(wait_background_tasks=True)
        client = await hass_ws_client(hass)
        before = (await entry.runtime_data._async_get("/health"))["profile_revisions"]
        old = entry.options[CONF_VOICE_SAMPLES][0][CONF_SAMPLES][1]
        source = _audio_dir() / "train-2.wav"
        wav_bytes = await hass.async_add_executor_job(source.read_bytes)
        silent = BytesIO()
        with wave.open(silent, "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(b"\x00\x00" * 16000)
        rejected = await stage(silent.getvalue())
        await client.send_json_auto_id({"type": f"{DOMAIN}/commit_enrollment", "user_id": user.id})
        error = await client.receive_json()
        assert error["error"]["code"] in ("insufficient_speech", "training_failed")
        assert entry.options[CONF_VOICE_SAMPLES][0][CONF_SAMPLES][1] == old
        assert (await entry.runtime_data._async_get("/health"))["profile_revisions"] == before
        assert await hass.async_add_executor_job(rejected.is_file)
        assert (await send("status"))["replacement_drafts"][user.id] == 1

        # A fresh take for the same slot must replace only the rejected draft.
        valid = await stage(wav_bytes)
        assert not await hass.async_add_executor_job(rejected.exists)
        result = await send("commit_enrollment", user_id=user.id)
        assert result["committed"] and result["details"]["accepted"] == 3
        assert await hass.async_add_executor_job(valid.is_file)
        assert await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done(wait_background_tasks=True)
        current = (await entry.runtime_data._async_get("/health"))["profile_revisions"]
        assert current[user.id] != before[user.id]
        status = await send("status")
        assert status["training_receipts"][current[user.id]] == "trained"
        assert not status["replacement_drafts"]
        preview = status["removal_previews"][user.id]
        assert preview["paired"] and preview["managed"] == 1 and preview["external"] == 2
        removed = await send("remove_profile", user_id=user.id, confirmation=preview["confirmation"])
        assert removed["removed"]
        await hass.async_block_till_done(wait_background_tasks=True)
        assert not await hass.async_add_executor_job(valid.exists)
        assert await hass.async_add_executor_job(source.read_bytes) == wav_bytes
        assert user.id not in (await entry.runtime_data._async_get("/health"))["profile_revisions"]
        assert await hass.auth.async_get_user(user.id) is not None
