"""Shared helpers for interactive speaker enrollment."""

from __future__ import annotations

from array import array
import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import secrets
import sys
import time
import wave

from homeassistant.components import assist_satellite
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.helpers.storage import Store

from .audio import (
    DuplicateSampleError, decode_persisted_training_wav, read_bounded_wav,
    take_key, validate_enrollment_pcm,
)
from .const import CONF_ENTRY_TYPE, CONF_SAMPLES, CONF_VOICE_SAMPLES, DOMAIN, ENTRY_TYPE_MAIN
from .profile_state import ENROLLMENT_DIRECTORY, managed_recording_name, managed_reference

ENROLLMENT_PHRASES = (
    "The morning light is warm across the kitchen table.",
    "The hallway lamp casts a soft glow after dark.",
    "My favorite music sounds best on a quiet afternoon.",
    "A small bird landed beside the open garden gate.",
    "Tomorrow I will remember to water all the plants.",
    "Home should feel comfortable, calm, and welcoming.",
)
MIN_ENROLLMENT_SAMPLES = 5
_SESSION_TIMEOUT = 90.0
_COMPLETION_TTL = 120.0


@dataclass
class SatelliteEnrollmentSession:
    """One expected satellite utterance for enrollment."""

    session_id: str
    user_id: str
    satellite_id: str
    sample_index: int
    expires_at: float
    claimed_utterance_sequence: int | None = None
    source_verified: bool = False
    awaiting_conversation: tuple[bytes, int] | None = None
    expiry: asyncio.TimerHandle | None = None
    unsubscribe: Callable[[], None] | None = None
    replacement: dict | None = None
    is_current: Callable[[], bool] | None = None


def _domain_data(hass: HomeAssistant) -> dict:
    return hass.data.setdefault(DOMAIN, {})


def enrollment_draft_lock(hass: HomeAssistant) -> asyncio.Lock:
    """Serialize changes to the shared draft store."""
    return _domain_data(hass).setdefault("enrollment_draft_lock", asyncio.Lock())


def staged_samples(hass: HomeAssistant, user_id: str) -> dict[int, dict]:
    """Return staged enrollment samples for a user."""
    return _domain_data(hass).get("enrollment_staged", {}).get(user_id, {})


def profile_recordings(profile: dict) -> list:
    """Read recordings from both legacy and current enrollment options."""
    samples = profile.get(CONF_SAMPLES, [])
    return samples if isinstance(samples, list) else [samples]


def _configured_media_ids(profiles: list[dict]) -> set[str]:
    return {
        sample["media_content_id"]
        for profile in profiles
        for sample in profile_recordings(profile)
        if isinstance(sample, dict) and isinstance(sample.get("media_content_id"), str)
    }


def _active_media_ids(hass: HomeAssistant) -> set[str]:
    return _configured_media_ids([
        profile for entry in hass.config_entries.async_entries(DOMAIN)
        for profile in entry.options.get(CONF_VOICE_SAMPLES, [])
    ])


def committed_draft_user(hass: HomeAssistant, profiles: list[dict]) -> str | None:
    """Find an in-flight draft whose media references already reached config storage."""
    committed = _configured_media_ids(profiles)
    return next((user_id for user_id, drafts in _domain_data(hass).get("enrollment_staged", {}).items()
                 if any(sample["media_content_id"] in committed for sample in drafts.values())), None)


async def _load_drafts(hass: HomeAssistant) -> None:
    """Load valid draft references while holding the store lock."""
    data = _domain_data(hass)
    if "enrollment_draft_store" in data:
        return
    store = Store(hass, 1, f"{DOMAIN}.enrollment_drafts", private=True, atomic_writes=True)
    saved = await store.async_load()
    rows = saved.get("drafts", {}) if isinstance(saved, dict) else {}
    drafts = {}
    for user_id, samples in (rows.items() if isinstance(rows, dict) else ()):
        if not isinstance(samples, dict):
            continue
        valid = {}
        for index, sample in samples.items():
            if str(index) not in {str(i) for i in range(len(ENROLLMENT_PHRASES))} or not isinstance(sample, dict):
                continue
            media_id = sample.get("media_content_id")
            if not managed_reference(media_id):
                continue
            replacement = sample.get("replacement")
            if replacement is not None and (
                not isinstance(replacement, dict)
                or type(replacement.get("index")) is not int
                or replacement["index"] < 0
                or not isinstance(replacement.get("media_content_id"), str)
            ):
                continue
            # Media mounts can be absent at boot. Keep the reference even
            # while unavailable so the next user's save cannot erase it.
            valid[int(index)] = sample
        if valid:
            drafts[user_id] = valid
    data["enrollment_staged"] = drafts
    data["enrollment_draft_store"] = store
    data["enrollment_draft_store_cleanup"] = pending_deletions(saved)


async def async_setup_enrollment_drafts(hass: HomeAssistant) -> None:
    """Restore drafts before the panel or orphan cleanup uses them."""
    async with enrollment_draft_lock(hass):
        await _load_drafts(hass)


def _wav_key(data: bytes) -> tuple[int, bytes]:
    return take_key(*decode_persisted_training_wav(data))


def _inspect_recordings(hass, media_ids: set[str]) -> tuple[set[str], dict]:
    """Rebuild in-memory take keys, including drafts saved by older versions."""
    missing = set()
    keys = {}
    for media_id in media_ids:
        try:
            path = _managed_media_path(hass, media_id)
            if path is not None and path.is_file():
                keys[media_id] = _wav_key(read_bounded_wav(path))
                continue
        except (OSError, RuntimeError, ValueError):
            pass
        missing.add(media_id)
    return missing, keys


def _pending_ids(data: dict) -> set[str]:
    return {row["media_content_id"] for row in data.get("promoted_samples", [])} | {
        sample["media_content_id"]
        for drafts in data.get("enrollment_staged", {}).values()
        for sample in drafts.values()
    }


def prune_take_keys(hass: HomeAssistant) -> None:
    """Forget temporary keys when the corresponding drafts or copies leave the queue."""
    data = _domain_data(hass)
    keys = data.get("pending_take_keys", {})
    for media_id in keys.keys() - _pending_ids(data):
        keys.pop(media_id)


async def async_check_pending_recordings(hass: HomeAssistant) -> None:
    """Check media on setup and reload, never on every status poll."""
    data = _domain_data(hass)
    media_ids = _pending_ids(data)
    missing, keys = await hass.async_add_executor_job(_inspect_recordings, hass, media_ids)
    # A new take can arrive while a backend reload is reading existing files.
    old = data.get("pending_take_keys", {})
    data["pending_take_keys"] = {**{k: v for k, v in old.items() if k not in media_ids}, **keys}
    data["unavailable_recordings"] = missing
    prune_take_keys(hass)


def pending_duplicates(hass, user_id, promoted) -> tuple[list[int], set[str]]:
    """Return repeated phrase slots and queued decisions in the proposed order."""
    keys = _domain_data(hass).get("pending_take_keys", {})
    seen = set()

    def repeated(item):
        key = keys.get(item["media_content_id"])
        if key is None:
            return False
        if key in seen:
            return True
        seen.add(key)
        return False

    drafts = sorted(staged_samples(hass, user_id).items())
    slots = [index for index, item in drafts if repeated(item)]
    decisions = {item["decision_id"] for item in promoted if repeated(item)}
    return slots, decisions


async def async_check_new_take(
    hass, user_id, pcm_data, sample_rate, *, sample_index=None, replacement=None,
) -> tuple[int, bytes]:
    """Check the proposed recording under the draft lock, excluding the slot being retaken."""
    from .promotions import pending_promotions

    validate_enrollment_pcm(pcm_data, sample_rate)
    key = await hass.async_add_executor_job(take_key, pcm_data, sample_rate)
    keys = _domain_data(hass).get("pending_take_keys", {})
    for index, item in staged_samples(hass, user_id).items():
        if index != sample_index and keys.get(item["media_content_id"]) == key:
            raise DuplicateSampleError(f"Same audio as phrase {index + 1}. Record this one again.")
    for index, item in enumerate(pending_promotions(hass, user_id), 1):
        if keys.get(item["media_content_id"]) == key:
            raise DuplicateSampleError(f"Same audio as queued recording {index}. Choose a different take.")
    if sample_index is not None and replacement is None:
        # A full set supersedes the active set. Reusing an old take once is fine.
        return key

    # An append or single replacement keeps the remaining profile recordings.
    for entry in hass.config_entries.async_entries(DOMAIN):
        runtime = getattr(entry, "runtime_data", None)
        if not hasattr(runtime, "_async_read_media"):
            continue
        for row in entry.options.get(CONF_VOICE_SAMPLES, []):
            if row.get("user") != user_id:
                continue
            for index, item in enumerate(profile_recordings(row)):
                if replacement and index == replacement["index"]:
                    continue
                if not isinstance(item, dict) or not item.get("media_content_id"):
                    continue
                try:
                    wav = await runtime._async_read_media(item["media_content_id"])
                    previous = await hass.async_add_executor_job(_wav_key, wav)
                except (ValueError, OSError):
                    # Preserve a new draft through temporary media failures.
                    # Training rechecks all included WAVs before publishing.
                    continue
                if previous == key:
                    raise DuplicateSampleError(
                        f"Same audio as profile recording {index + 1}. Choose a different take."
                    )
    return key


def pending_deletions(saved) -> set[str]:
    """Only queue IDs in the integration's own recording namespace."""
    ids = saved.get("pending_delete") if isinstance(saved, dict) else None
    return {item for item in ids if managed_reference(item)} if isinstance(ids, list) else set()


@dataclass
class JournalProtection:
    """Unresolved operations and media that can survive a delayed HA options write."""

    recovering: set[str]
    media_ids: set[str]

    def check_edit(self, user_id: str) -> None:
        if user_id in self.recovering:
            raise ValueError("Wait for this voice profile to finish recovery before editing recordings.")


async def async_journal_protection(hass: HomeAssistant) -> JournalProtection:
    """Read durable receipts even before entry setup or while the backend is offline."""
    protection = JournalProtection(set(), set())
    for entry in hass.config_entries.async_entries(DOMAIN):
        if entry.data.get(CONF_ENTRY_TYPE, ENTRY_TYPE_MAIN) != ENTRY_TYPE_MAIN:
            continue
        saved = await Store(hass, 1, f"{DOMAIN}.profiles.{entry.entry_id}").async_load()
        if not saved:
            continue
        generation = entry.options.get("profile_generation", 0)
        configured = _configured_media_ids(entry.options.get(CONF_VOICE_SAMPLES, []))
        staged = _pending_ids(_domain_data(hass))
        for section in ("pending", "confirmed", "removing"):
            for user, item in saved.get(section, {}).items():
                if section == "pending" or item.get("generation", 0) > generation:
                    protection.recovering.add(user)
                if row := item.get("row"):
                    media = _configured_media_ids([row])
                    protection.media_ids.update(media)
                    # Pre-generation receipts can still restore a missing row.
                    if not item.get("generation") and (media - configured) & staged:
                        protection.recovering.add(user)
    return protection


async def async_retry_deletions(hass: HomeAssistant, key: str) -> None:
    """Drain a durable draft or promotion queue under its existing store lock."""
    data = _domain_data(hass)
    pending = data.get(key + "_cleanup")
    if not pending:
        return
    # A user can also pick a panel recording as a native enrollment WAV.
    # Active profile references always take precedence over a stale deletion.
    try:
        protection = await async_journal_protection(hass)
    except OSError:
        # Leave the verified deletion queue intact until recovery can be checked.
        return
    retained = _active_media_ids(hass) | protection.media_ids
    disposable = pending - retained
    if disposable and not await hass.async_add_executor_job(_delete_managed, hass, disposable, retained):
        return
    store = data[key]
    try:
        payload = await store.async_load()
        if pending_deletions(payload) != pending:
            return
        cleared = {**payload, "pending_delete": []}
        await store.async_save(cleared)
        if await store.async_load() == cleared:
            data[key + "_cleanup"] = set()
    except OSError:
        # A repeat unlink after restart is safe even if it already succeeded.
        return


async def async_save_recordings(
    hass: HomeAssistant, store, payload: dict, label: str, new_path: Path | None
) -> None:
    """Verify HA's write before retiring any existing or new recording."""
    if hass.is_stopping:
        # A queued final write cannot authorize deleting the previous take.
        if new_path is not None:
            await hass.async_add_executor_job(_delete_paths, [new_path])
        raise OSError("Home Assistant is stopping. Retry after startup.")
    # HA can report a failed write only in the log. If an exception arrives
    # after the atomic rename, read back the file to resolve the outcome too.
    try:
        await store.async_save(payload)
    except OSError:
        pass
    try:
        saved = await store.async_load()
    except OSError:
        # Never unlink a recording when we cannot tell if it was committed.
        # An interrupted, unreferenced write is covered by orphan cleanup.
        saved = await store.async_load()
    if saved != payload:
        if new_path is not None:
            await hass.async_add_executor_job(_delete_paths, [new_path])
        raise OSError(f"Could not save the {label}. Check Home Assistant storage.")


async def _save_drafts(
    hass: HomeAssistant, drafts: dict, *, discard=(), new_path: Path | None = None
) -> None:
    data = _domain_data(hass)
    store = data["enrollment_draft_store"]
    retained = {item["media_content_id"] for row in drafts.values() for item in row.values()}
    pending = (data.get("enrollment_draft_store_cleanup", set())
               | {item for item in discard if managed_reference(item)}) - retained
    payload = {"drafts": {
        user: {str(index): sample for index, sample in rows.items()}
        for user, rows in drafts.items()
    }, "pending_delete": sorted(pending)}
    await async_save_recordings(hass, store, payload, "recording draft", new_path)
    data["enrollment_staged"] = drafts
    data["enrollment_draft_store_cleanup"] = pending


async def async_consume_committed_drafts(hass: HomeAssistant, profiles: list[dict]) -> None:
    """Drop draft metadata for successful commits while retaining trained WAVs."""
    async with enrollment_draft_lock(hass):
        await _load_drafts(hass)
        committed = _configured_media_ids(profiles)
        current = _domain_data(hass)["enrollment_staged"]
        remaining = {}
        for user_id, staged in current.items():
            unused = {
                index: sample for index, sample in staged.items()
                if sample["media_content_id"] not in committed
            }
            if unused:
                remaining[user_id] = unused
        if remaining != current:
            await _save_drafts(hass, remaining)
            prune_take_keys(hass)
        await async_retry_deletions(hass, "enrollment_draft_store")


def _check_draft_writable(hass: HomeAssistant, user_id: str) -> None:
    waiter = _domain_data(hass).get("enrollment_commit_waiters", {}).get(user_id)
    if waiter is not None and not waiter.done():
        raise ValueError("Wait for this voice profile to finish training")


def _sample_location(
    hass: HomeAssistant, user_id: str, sample_index: int
) -> tuple[Path, str]:
    """Return an HA media path plus media-source identifier for a sample."""
    if not hass.config.media_dirs:
        raise ValueError("Home Assistant has no local media directory configured")
    media_key, media_root = next(iter(hass.config.media_dirs.items()))
    safe_user = "".join(ch for ch in user_id if ch.isalnum() or ch in "-_")
    generation = secrets.token_urlsafe(8)
    relative = (
        f"{ENROLLMENT_DIRECTORY}/{safe_user}/"
        f"sample_{sample_index + 1}_{generation}.wav"
    )
    path = Path(media_root) / relative
    media_id = f"media-source://media_source/{media_key}/{relative}"
    return path, media_id


def _write_wav(path: Path, pcm_data: bytes, sample_rate: int) -> None:
    if path.parent.is_symlink() or path.parent.parent.is_symlink() or path.is_symlink():
        raise ValueError("Enrollment media must be stored in a local directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    # The draft store must never point to a not-yet-flushed recording.
    # Opening exclusively establishes ownership. A failed open (including
    # an existing filename) must never cause cleanup of someone else's file.
    stream = path.open("xb")
    try:
        with stream:
            with wave.open(stream, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(pcm_data)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        _delete_paths([path])
        raise


def _managed_media_path(hass: HomeAssistant, media_id: str) -> Path | None:
    """Resolve only enrollment media created and owned by this integration."""
    if not managed_reference(media_id):
        return None
    for media_key, media_root in hass.config.media_dirs.items():
        prefix = f"media-source://media_source/{media_key}/"
        if not media_id.startswith(prefix):
            continue
        relative = media_id[len(prefix) :]
        folder = Path(media_root) / ENROLLMENT_DIRECTORY
        file = Path(media_root) / relative
        if folder.is_symlink() or file.parent.is_symlink() or file.is_symlink():
            return None
        root = folder.resolve()
        candidate = file.resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return None
        return candidate
    return None


async def async_clear_drafts_locked(hass: HomeAssistant) -> None:
    """Discard every uncommitted draft under the caller's draft lock."""
    await _load_drafts(hass)
    for session in list(_satellite_sessions(hass).values()):
        retire_satellite_turn(hass, session)
    drafts = _domain_data(hass)["enrollment_staged"]
    await _save_drafts(hass, {}, discard=[
        item["media_content_id"] for row in drafts.values() for item in row.values()
    ])
    prune_take_keys(hass)
    await async_retry_deletions(hass, "enrollment_draft_store")


class DraftChangedError(ValueError):
    """A take changed after an administrator reviewed the draft."""


async def async_discard_staged_samples(
    hass: HomeAssistant, user_id: str, *, removing: bool = False,
    is_current: Callable[[], bool] | None = None,
) -> int:
    """Discard uncommitted audio for one user without touching active profiles."""
    async with enrollment_draft_lock(hass):
        await _load_drafts(hass)
        if not removing:
            (await async_journal_protection(hass)).check_edit(user_id)
            if is_current is not None and not is_current():
                raise DraftChangedError("Recordings changed. Refresh before discarding.")
            _check_draft_writable(hass, user_id)
        else:
            for session in list(_satellite_sessions(hass).values()):
                if session.user_id == user_id:
                    retire_satellite_turn(hass, session)
        staging = dict(_domain_data(hass)["enrollment_staged"])
        samples = staging.pop(user_id, {})
        if samples:
            await _save_drafts(
                hass, staging, discard=[item["media_content_id"] for item in samples.values()]
            )
            prune_take_keys(hass)
        await async_retry_deletions(hass, "enrollment_draft_store")
        _domain_data(hass).setdefault("enrollment_quality", {}).pop(user_id, None)
        return len(samples)


_ORPHAN_GRACE_SECONDS = 24 * 60 * 60


def _old_unreferenced_recordings(
    roots: list[Path], referenced: set[Path], cutoff: float
) -> list[Path]:
    """Locate old orphaned WAVs only under integration-managed media roots."""
    found = []
    for root in roots:
        if not root.is_dir() or root.is_symlink():
            continue
        for path in root.glob("*/*.wav"):
            if not managed_recording_name(path.name):
                continue
            try:
                # A speaker directory itself may be a symlink. Checking only
                # the WAV would allow cleanup to delete files outside this root.
                resolved = path.resolve()
                if not resolved.is_relative_to(root.resolve()):
                    continue
                if (
                    path.is_file()
                    and not path.parent.is_symlink() and not path.is_symlink()
                    and resolved not in referenced
                    and path.stat().st_mtime < cutoff
                ):
                    found.append(path)
            except OSError:
                continue
    return found


async def async_cleanup_orphaned_samples(
    hass: HomeAssistant, configured_samples: list[dict]
) -> None:
    """Reclaim interrupted enrollment files after a safe grace period."""
    from .promotions import pending_promotions

    media_ids = (await async_journal_protection(hass)).media_ids
    for row in configured_samples:
        values = row.get("samples", [])
        for value in values if isinstance(values, list) else [values]:
            if isinstance(value, dict) and isinstance(value.get("media_content_id"), str):
                media_ids.add(value["media_content_id"])
    for staged in _domain_data(hass).get("enrollment_staged", {}).values():
        for value in staged.values():
            if isinstance(value, dict) and isinstance(value.get("media_content_id"), str):
                media_ids.add(value["media_content_id"])
    for item in pending_promotions(hass):
        media_ids.add(item["media_content_id"])
    stale = await hass.async_add_executor_job(_find_stale_media, hass, media_ids)
    if stale:
        await hass.async_add_executor_job(_delete_paths, stale)


def _referenced_paths(hass, media_ids: set[str]) -> set[Path]:
    """Protect local references through overlapping media roots, including native HA picks.

    Only used to exclude files. Deletion candidates still require a managed ID.
    """
    prefix = "media-source://media_source/"
    referenced = set()
    for media_id in media_ids:
        if not media_id.startswith(prefix):
            continue
        key, _, location = media_id[len(prefix):].partition("/")
        root = hass.config.media_dirs.get(key)
        if not root or not location or Path(location).is_absolute() or ".." in Path(location).parts:
            continue
        referenced.add(Path(root, location).resolve())
    return referenced


def _find_stale_media(hass, media_ids):
    try:
        referenced = _referenced_paths(hass, media_ids)
    except (OSError, RuntimeError, ValueError):
        return []
    roots = [Path(folder).resolve() / ENROLLMENT_DIRECTORY for folder in hass.config.media_dirs.values()]
    return _old_unreferenced_recordings(roots, referenced, time.time() - _ORPHAN_GRACE_SECONDS)


def _delete_paths(paths: list[Path]) -> bool:
    """Delete integration-owned files and report whether cleanup is complete."""
    complete = True
    for path in paths:
        try:
            if path.parent.is_symlink() or path.parent.parent.is_symlink() or path.is_symlink():
                complete = False
                continue
            path.unlink(missing_ok=True)
        except OSError:
            complete = False
    return complete


async def async_cleanup_managed_samples(
    hass: HomeAssistant, voice_samples: list[dict], user_ids: set[str],
    retained_samples: list[dict] | None = None,
) -> bool:
    """Remove superseded panel recordings after a successful profile update."""
    protection = await async_journal_protection(hass)
    retained_ids = _configured_media_ids(retained_samples or []) | _active_media_ids(hass) | protection.media_ids
    media_ids = _configured_media_ids([row for row in voice_samples if row.get("user") in user_ids])
    return await hass.async_add_executor_job(
        _delete_managed, hass, media_ids - retained_ids, retained_ids
    )


def _delete_managed(hass, media_ids, retained_ids):
    try:
        referenced = _referenced_paths(hass, retained_ids)
    except (OSError, RuntimeError, ValueError):
        return False
    paths = []
    complete = True
    for media_id in media_ids:
        if not managed_reference(media_id):
            continue
        try:
            path = _managed_media_path(hass, media_id)
            # An offline media root or a symlink is not proof of deletion.
            if path is None or not path.parents[2].is_dir():
                complete = False
                continue
            if path not in referenced:
                paths.append(path)
        except (OSError, RuntimeError):
            complete = False
    return _delete_paths(paths) and complete


async def async_stage_pcm_sample(
    hass: HomeAssistant,
    user_id: str,
    sample_index: int,
    pcm_data: bytes,
    sample_rate: int,
    *,
    replacement: dict | None = None,
    session: SatelliteEnrollmentSession | None = None,
    is_current: Callable[[], bool] | None = None,
) -> dict[str, float | bool | str]:
    """Persist one enrollment sample and return basic quality metrics."""
    if not 0 <= sample_index < len(ENROLLMENT_PHRASES):
        raise ValueError("Invalid sample index")
    async with enrollment_draft_lock(hass):
        await _load_drafts(hass)
        (await async_journal_protection(hass)).check_edit(user_id)
        if is_current is not None and not is_current():
            raise DraftChangedError("Recordings changed. Review the current draft before saving this take.")
        _check_draft_writable(hass, user_id)
        staged = dict(staged_samples(hass, user_id))
        if staged and any(sample.get("replacement") != replacement for sample in staged.values()):
            raise ValueError("Finish or discard this voice's current draft before starting another")
        previous = staged.get(sample_index)
        key = await async_check_new_take(
            hass, user_id, pcm_data, sample_rate, sample_index=sample_index, replacement=replacement,
        )

        absolute_path, media_id = _sample_location(hass, user_id, sample_index)
        await hass.async_add_executor_job(_write_wav, absolute_path, pcm_data, sample_rate)
        if session is not None and not _current_session(hass, session):
            await hass.async_add_executor_job(_delete_paths, [absolute_path])
            raise ValueError("This capture was cancelled or replaced")
        staged[sample_index] = {"media_content_id": media_id}
        if replacement is not None:
            staged[sample_index]["replacement"] = replacement
        original = _domain_data(hass)["enrollment_staged"]
        await _save_drafts(
            hass, {**original, user_id: staged},
            discard=[previous["media_content_id"]] if previous else [],
            new_path=absolute_path,
        )
        if session is not None:
            # Cancellation, timeout or a new prompt can arrive during the
            # storage await. Never sacrifice the previous take in that case.
            if not _current_session(hass, session):
                await _save_drafts(hass, original, discard=[media_id])
                await async_retry_deletions(hass, "enrollment_draft_store")
                raise ValueError("This capture was cancelled or replaced")
            _satellite_sessions(hass).pop(session.satellite_id)
            _completed_satellite_captures(hass)[session.session_id] = time.monotonic()

        _domain_data(hass).setdefault("pending_take_keys", {})[media_id] = key
        prune_take_keys(hass)
        await async_retry_deletions(hass, "enrollment_draft_store")

    # Imported lazily so capture/media primitives remain independently reusable.
    from .enrollment_quality import schedule_quality_analysis

    schedule_quality_analysis(hass, user_id)
    return await hass.async_add_executor_job(_sample_levels, pcm_data, sample_rate, media_id)


def _sample_levels(pcm_data: bytes, sample_rate: int, media_id: str) -> dict:
    """Scan potentially long enrollment audio outside HA's event loop."""
    samples = array("h")
    samples.frombytes(pcm_data[: len(pcm_data) - (len(pcm_data) % 2)])
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max((abs(value) for value in samples), default=0)
    clipping = sum(abs(value) >= 32700 for value in samples)
    clipping_fraction = clipping / len(samples) if samples else 0.0
    duration = len(pcm_data) / (sample_rate * 2)
    return {
        "media_content_id": media_id,
        "duration": round(duration, 2),
        "peak": round(peak / 32768, 3),
        "too_quiet": peak < 1800,
        "clipping": clipping_fraction > 0.005,
    }


def _satellite_sessions(hass: HomeAssistant) -> dict[str, SatelliteEnrollmentSession]:
    """Return active enrollment sessions indexed by satellite entity ID."""
    return _domain_data(hass).setdefault("enrollment_satellite_sessions", {})


def _completed_satellite_captures(hass: HomeAssistant) -> dict[str, float]:
    """Return recent satellite capture completions and prune stale entries."""
    completed = _domain_data(hass).setdefault("completed_satellite_captures", {})
    cutoff = time.monotonic() - _COMPLETION_TTL
    for session_id, completed_at in list(completed.items()):
        if completed_at < cutoff:
            completed.pop(session_id, None)
    return completed


def completed_satellite_capture_ids(hass: HomeAssistant) -> list[str]:
    """Return IDs of recently completed satellite enrollment captures."""
    return list(_completed_satellite_captures(hass))


def start_satellite_session(
    hass: HomeAssistant, user_id: str, satellite_id: str, sample_index: int,
    replacement: dict | None = None,
    *, is_current: Callable[[], bool] | None = None,
) -> str:
    """Expect exactly one enrollment turn from a chosen satellite."""
    session_id = secrets.token_urlsafe(12)
    cancel_satellite_session(hass, satellite_id)
    session = SatelliteEnrollmentSession(
        session_id=session_id,
        user_id=user_id,
        satellite_id=satellite_id,
        sample_index=sample_index,
        expires_at=time.monotonic() + _SESSION_TIMEOUT,
        replacement=replacement,
        is_current=is_current,
    )
    _satellite_sessions(hass)[satellite_id] = session

    @callback
    def track_prompt(event) -> None:
        # A satellite can finish or disconnect before calling the STT proxy.
        # Never leave that prompt armed for the next command. A claimed STT
        # can still be waiting for its matching Conversation turn.
        new = event.data.get("new_state")
        old = event.data.get("old_state")
        if (new is None or new.state in ("unavailable", "unknown")
                or (session.claimed_utterance_sequence is None and old is not None
                    and old.state == "listening" and new.state != "listening")):
            retire_satellite_turn(hass, session)

    @callback
    def on_stop(_event) -> None:
        retire_satellite_turn(hass, session)

    stop_tracking = async_track_state_change_event(hass, satellite_id, track_prompt)
    stop_shutdown = hass.bus.async_listen(EVENT_HOMEASSISTANT_STOP, on_stop)

    def unsubscribe() -> None:
        stop_tracking()
        stop_shutdown()

    session.unsubscribe = unsubscribe
    session.expiry = hass.loop.call_later(_SESSION_TIMEOUT, retire_satellite_turn, hass, session)
    return session_id


def cancel_satellite_session(hass: HomeAssistant, satellite_id: str, session_id: str | None = None) -> None:
    """Cancel the pending enrollment session for one satellite."""
    if (session := _satellite_sessions(hass).get(satellite_id)) is not None:
        if session_id is None or session.session_id == session_id:
            retire_satellite_turn(hass, session)


def _current_session(hass: HomeAssistant, session: SatelliteEnrollmentSession) -> bool:
    return (_satellite_sessions(hass).get(session.satellite_id) is session
            and time.monotonic() < session.expires_at)


def failed_satellite_capture_ids(hass: HomeAssistant) -> list[str]:
    """Report a failed capture promptly so the panel can retry this phrase."""
    failed = _domain_data(hass).setdefault("failed_satellite_captures", {})
    for key, timestamp in list(failed.items()):
        if time.monotonic() - timestamp > _COMPLETION_TTL:
            failed.pop(key, None)
    return list(failed)


def retire_satellite_turn(hass: HomeAssistant, session: SatelliteEnrollmentSession) -> None:
    """Never cancel a newer prompt for the same satellite."""
    session.awaiting_conversation = None
    if session.unsubscribe is not None:
        session.unsubscribe()
        session.unsubscribe = None
    if session.expiry:
        session.expiry.cancel()
        session.expiry = None
    sessions = _satellite_sessions(hass)
    if sessions.get(session.satellite_id) is session:
        sessions.pop(session.satellite_id)
        failed_satellite_capture_ids(hass)
        _domain_data(hass)["failed_satellite_captures"][session.session_id] = time.monotonic()


def _satellite_pipeline_task(hass: HomeAssistant, satellite_id: str) -> asyncio.Task | None:
    """Optional HA capability. An exact task match can prove the STT source.

    SpeechMetadata itself has no satellite ID. HA may change how it tracks
    pipeline tasks, so unknown origins always need Conversation confirmation.
    """
    component = hass.data.get(getattr(assist_satellite, "DATA_COMPONENT", None))
    get_entity = getattr(component, "get_entity", None)
    entity = get_entity(satellite_id) if callable(get_entity) else None
    task = getattr(entity, "_pipeline_task", None)
    return task if isinstance(task, asyncio.Task) and not task.done() else None


def _listening_satellite_ids(hass: HomeAssistant) -> list[str]:
    """Return Assist Satellite entities that are currently listening."""
    return [
        state.entity_id
        for state in hass.states.async_all("assist_satellite")
        if state.state == "listening"
    ]


def claim_satellite_enrollment_turn(
    hass: HomeAssistant, utterance_sequence: int, *, pipeline_task: asyncio.Task | None = None
) -> SatelliteEnrollmentSession | None:
    """Bind a single prompt to one sequence. Listening alone cannot prove origin."""
    sessions = _satellite_sessions(hass)
    if not sessions:
        return None
    for session in list(sessions.values()):
        if not _current_session(hass, session):
            retire_satellite_turn(hass, session)
    listening = _listening_satellite_ids(hass)
    candidates = {
        satellite: sessions[satellite] for satellite in listening
        if satellite in sessions and sessions[satellite].claimed_utterance_sequence is None
    }
    owner = pipeline_task or asyncio.current_task()
    tasks = {satellite: _satellite_pipeline_task(hass, satellite) for satellite in candidates}
    matches = [satellite for satellite, task in tasks.items() if task is not None and task is owner]
    if len(matches) == 1:
        # A second listening room must not invalidate an exact task binding.
        session = candidates[matches[0]]
        session.source_verified = True
        session.claimed_utterance_sequence = utterance_sequence
        return session

    if len(listening) != 1:
        # Retire ambiguous prompts, never a different pipeline's known task.
        for satellite, session in candidates.items():
            if tasks[satellite] is None or tasks[satellite] is owner:
                retire_satellite_turn(hass, session)
        return None

    session = candidates.get(listening[0])
    if session is None or tasks[session.satellite_id] is not None:
        return None
    # No task inspection is available. Conversation must confirm this room.
    session.claimed_utterance_sequence = utterance_sequence
    return session


async def async_capture_claimed_satellite_sample(
    hass: HomeAssistant,
    session: SatelliteEnrollmentSession,
    utterance_sequence: int,
    pcm_data: bytes,
    sample_rate: int,
    *,
    from_conversation: bool = False,
) -> bool:
    """Stage successful STT only after source, session and turn all match."""
    if (not _current_session(hass, session)
            or session.claimed_utterance_sequence != utterance_sequence):
        return False
    if sample_rate <= 0 or not sample_rate <= len(pcm_data) <= sample_rate * 60:
        retire_satellite_turn(hass, session)
        return False
    if not from_conversation and not session.source_verified:
        session.awaiting_conversation = (pcm_data, sample_rate)
        return False
    try:
        user = await hass.auth.async_get_user(session.user_id)
        if not user or not user.is_active or user.system_generated or not _current_session(hass, session):
            return False
        await async_stage_pcm_sample(
            hass, session.user_id, session.sample_index, pcm_data, sample_rate,
            replacement=session.replacement, session=session, is_current=session.is_current,
        )
    finally:
        retire_satellite_turn(hass, session)
    return True


async def async_capture_satellite_sample(
    hass: HomeAssistant, satellite_id: str | None,
    utterance_sequence: int, session_id: str,
) -> bool:
    """Confirm a provisional STT claim on this exact Conversation turn."""
    session = next((item for item in _satellite_sessions(hass).values()
                    if item.session_id == session_id
                    and item.claimed_utterance_sequence == utterance_sequence), None)
    if session is None:
        return False
    try:
        if satellite_id != session.satellite_id or session.awaiting_conversation is None:
            return False
        return await async_capture_claimed_satellite_sample(
            hass, session, utterance_sequence, *session.awaiting_conversation,
            from_conversation=True,
        )
    finally:
        retire_satellite_turn(hass, session)
