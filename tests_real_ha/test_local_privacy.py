"""Exercise privacy transitions through the real HA command handlers."""

import os
from datetime import timedelta
from unittest.mock import patch

import pytest
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from custom_components.speaker_recognition.const import DOMAIN
from custom_components.speaker_recognition.enrollment import (
    async_cleanup_managed_samples,
    async_cleanup_orphaned_samples,
    async_retry_deletions,
    async_setup_enrollment_drafts,
    async_stage_pcm_sample,
    staged_samples,
)
from custom_components.speaker_recognition.live_evaluation import LiveModelEvaluation
from custom_components.speaker_recognition.local_cleanup import _journal_keys
from custom_components.speaker_recognition.telemetry import DecisionHistory, get_decision_history
from tests_real_ha.test_events_history_diagnostics import _main_entry
from tests_real_ha.test_review_retention import _call, _decision, _setup_integration

pytestmark = pytest.mark.asyncio


async def test_delayed_expiry_before_relaxing_policy(hass, hass_ws_client):
    await _setup_integration(hass)
    history = get_decision_history(hass)
    client = await hass_ws_client(hass)
    _decision(hass, history, 1)
    settings = dict(enabled=True, max_clips=10)
    assert (await _call(client, "configure_review_audio", **settings, max_days=1))["success"]
    later = dt_util.utcnow() + timedelta(days=2)
    with patch.object(dt_util, "utcnow", return_value=later):
        assert (await _call(client, "configure_review_audio", **settings, max_days=0))["success"]
        restored = DecisionHistory(hass)
        await restored.async_load()
        assert not restored.review_audio_ids()


async def test_cleanup_guards_and_retry(hass, hass_ws_client, hass_read_only_access_token):
    await _setup_integration(hass)
    client = await hass_ws_client(hass)
    readonly = await hass_ws_client(hass, access_token=hass_read_only_access_token)
    history = get_decision_history(hass)
    ident = _decision(hass, history, 1)
    command = "delete_local_data"
    assert (await _call(readonly, command, confirm=True))["error"]["code"] == "unauthorized"
    assert (await _call(client, command, confirm=False))["error"]["code"] == "confirmation_required"
    entry = _main_entry(hass, options={"profile_change": {"user": "alice"}})
    assert (await _call(client, command, confirm=True))["error"]["code"] == "profile_busy"
    assert history.review_audio_ids() == [ident]
    hass.config_entries.async_update_entry(entry, options={})
    journal = Store(hass, 1, f"{DOMAIN}.profiles.{entry.entry_id}")
    await journal.async_save({"pending": {"alice": {"generation": 2}}})
    assert (await _call(client, command, confirm=True))["error"]["code"] == "profile_busy"
    await journal.async_save({"confirmed": {"alice": {"generation": 2}}})
    assert (await _call(client, command, confirm=True))["error"]["code"] == "profile_busy"
    assert history.review_audio_ids() == [ident]
    await journal.async_save({"confirmed": {}})
    with patch.object(history, "_save_retention", side_effect=OSError):
        assert (await _call(client, command, confirm=True))["error"]["code"] == "cleanup_incomplete"
    obsolete = "b" * 32
    keys = {key: f"{DOMAIN}.profiles.{key}" for key in [obsolete, entry.entry_id]}
    old = Store(hass, 1, keys[obsolete])
    await old.async_save({"generation": 1})
    with patch("custom_components.speaker_recognition.local_cleanup._journal_keys", return_value=keys):
        assert (await _call(client, command, confirm=True))["success"]
    assert await journal.async_load() == {"confirmed": {}}
    assert await old.async_load() is None


@pytest.mark.parametrize("section", ["pending", "confirmed"])
async def test_journal_media_survives_stale_deletion_queue(hass, tmp_path, section):
    """Interrupted cleanup must not unlink a newly trained WAV via a media alias."""
    hass.config.media_dirs = {"local": str(tmp_path), "alias": str(tmp_path)}
    await _setup_integration(hass)
    entry = _main_entry(hass)
    sample = await async_stage_pcm_sample(hass, "alice", 0, bytes(32000), 16000)
    media = sample["media_content_id"]
    path = next(tmp_path.rglob("*.wav"))
    await hass.async_add_executor_job(os.utime, path, (1, 1))
    journal = Store(hass, 1, f"{DOMAIN}.profiles.{entry.entry_id}")
    row = {"user": "alice", "samples": [{"media_content_id": media.replace("/local/", "/alias/")}]}
    await journal.async_save({section: {"alice": {"generation": 1, "row": row}}})
    key = "enrollment_draft_store"
    await hass.data[DOMAIN].pop(key).async_save({"drafts": {}, "pending_delete": [media]})
    await async_setup_enrollment_drafts(hass)
    assert not staged_samples(hass, "alice")
    assert hass.data[DOMAIN][key + "_cleanup"] == {media}
    await async_retry_deletions(hass, key)
    assert not hass.data[DOMAIN][key + "_cleanup"]
    assert await hass.async_add_executor_job(path.is_file)
    old = {"user": "alice", "samples": [{"media_content_id": media}]}
    assert await async_cleanup_managed_samples(hass, [old], {"alice"})
    await async_cleanup_orphaned_samples(hass, [])
    assert await hass.async_add_executor_job(path.is_file)
    await journal.async_save({})
    await async_cleanup_orphaned_samples(hass, [])
    assert not await hass.async_add_executor_job(path.exists)


@pytest.mark.parametrize("source", ["local", "alias", "nested"])
async def test_cleanup_survives_reload_and_protects_active_samples(
    hass, hass_ws_client, tmp_path, source
):
    hass.config.media_dirs = {
        "local": str(tmp_path),
        "alias": str(tmp_path),
        "nested": str(tmp_path / "speaker_recognition_enrollment"),
    }
    await _setup_integration(hass)
    client = await hass_ws_client(hass)
    history = get_decision_history(hass)
    ident = _decision(hass, history, 1)
    history.add_feedback(ident, "correct", None)
    evaluation = hass.data[DOMAIN]["live_model_evaluation"]
    evaluation._records.append({"actual_user_id": "alice"})
    evaluation._schedule_save()
    for i in range(2):
        await async_stage_pcm_sample(hass, "alice", i, b"\x01\x00" * (16000 + i), 16000)
    active = staged_samples(hass, "alice")[0]["media_content_id"]
    original = active
    if source == "nested":
        active = active.replace("/local/speaker_recognition_enrollment/", "/nested/")
    elif source == "alias":
        active = active.replace("/local/", "/alias/")
    profile = {"user": "alice", "samples": [{"media_content_id": active}]}
    entry = _main_entry(hass, options={"voice_samples": [profile]})
    unrelated = tmp_path / "other.wav"
    await hass.async_add_executor_job(unrelated.write_bytes, b"unrelated")
    assert (await _call(client, "delete_local_data", confirm=True))["success"]
    assert entry.options["voice_samples"] == [profile]
    assert not staged_samples(hass, "alice")
    assert {p.name for p in tmp_path.rglob("*.wav")} == {"other.wav", active.split("/")[-1]}
    # The same reference must survive replacement cleanup and the next startup sweep.
    wav = next(tmp_path.rglob(active.split("/")[-1]))
    await hass.async_add_executor_job(os.utime, wav, (1, 1))
    old = {"user": "alice", "samples": [{"media_content_id": original}]}
    assert await async_cleanup_managed_samples(hass, [old], {"alice"})
    assert await hass.async_add_executor_job(wav.exists)
    await async_cleanup_orphaned_samples(hass, [profile])
    assert await hass.async_add_executor_job(wav.exists)
    _decision(hass, history, 1)
    assert not history.calibration_snapshot()
    restored = DecisionHistory(hass)
    await restored.async_load()
    assert not restored.review_audio_ids()
    assert not restored.retention_settings()["enabled"]
    assert not restored.calibration_snapshot()
    comparisons = LiveModelEvaluation(hass)
    await comparisons.async_load()
    assert not comparisons.records
    _decision(hass, history, 2)
    assert len(history.calibration_snapshot()) == 1
    assert not history.review_audio_ids()


async def test_journal_selection(tmp_path):
    ident = "a" * 32
    key = f"{DOMAIN}.profiles.{ident}"
    for name in (key, key + ".bak", "other.profiles." + ident, "unrelated"):
        (tmp_path / name).touch()
    assert _journal_keys(tmp_path) == {ident: key}
