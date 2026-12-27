"""Enrollment lifecycle decisions independent of Home Assistant plumbing."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol


class RecognitionLifecycle(Protocol):
    """Operations needed to initialize and update recognition state."""

    voice_samples: list[dict[str, Any]]

    @property
    def enrolled_users(self) -> set[str]:
        """Return persisted backend profile IDs."""

    @property
    def configured_users(self) -> set[str]:
        """Return configured enrollment user IDs."""

    async def async_refresh_status(self) -> bool:
        """Refresh availability from persisted backend profiles."""

    async def async_train(self, user_ids: set[str] | None = None) -> bool:
        """Train configured samples for selected users."""

    async def async_sync_profiles(self) -> bool:
        """Remove persisted profiles not present in current configuration."""

    def update_voice_samples(self, voice_samples: list[dict[str, Any]]) -> None:
        """Replace configured media references."""


class EnrollmentUpdateFailed(RuntimeError):
    """Raised when changed enrollment samples fail to replace a profile."""

    def __init__(
        self,
        changed_users: set[str],
        previous_samples: list[dict[str, Any]],
        committed_users: set[str] | None = None,
    ) -> None:
        super().__init__("Speaker enrollment update failed")
        self.changed_users = changed_users
        self.previous_samples = previous_samples
        self.committed_users = committed_users or set()


class ProfileReconciliationFailed(RuntimeError):
    """Raised when configured profiles cannot be restored at startup."""


def _samples_by_user(
    voice_samples: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Index valid enrollment configuration by user ID."""
    return {
        user_id: sample
        for sample in voice_samples
        if isinstance((user_id := sample.get("user")), str)
    }


async def async_initialize_recognition(
    recognition: RecognitionLifecycle, pending_user: str | None = None
) -> bool:
    """Reconcile configured users with persisted backend profiles."""
    await recognition.async_refresh_status()
    configured = recognition.configured_users
    missing = configured - recognition.enrolled_users
    requested = getattr(getattr(recognition, "profiles", None), "requested_user", None)
    if requested in configured:
        missing.add(requested)
    if pending_user is not None and pending_user in configured:
        missing.add(pending_user)

    # Preserve unpaired remote copies until an administrator confirms a rebuild.
    conflicts = getattr(recognition, "conflicts", set())
    missing -= conflicts
    # Recovery is resumable. Never put the entire installation in one request.
    for user in sorted(missing):
        if not await recognition.async_train({user}):
            recover = getattr(recognition, "recover_rejected_profile", None)
            if recover and recover(user):
                continue
            raise ProfileReconciliationFailed("A configured speaker profile could not be restored")

    if not await recognition.async_sync_profiles():
        raise ProfileReconciliationFailed("Profile reconciliation needs another attempt")
    return pending_user is None or pending_user in recognition.enrolled_users - conflicts


async def async_apply_enrollment_update(
    recognition: RecognitionLifecycle,
    voice_samples: list[dict[str, Any]],
) -> set[str]:
    """Train changed users, then synchronize removed profiles."""
    previous_samples = recognition.voice_samples
    previous = _samples_by_user(previous_samples)
    current = _samples_by_user(voice_samples)
    changed_users = {
        user_id
        for user_id, sample in current.items()
        if previous.get(user_id) != sample
    }

    requested = getattr(getattr(recognition, "profiles", None), "requested_user", None)
    if requested in current:
        changed_users.add(requested)
    recognition.update_voice_samples(voice_samples)
    committed: set[str] = set()
    for user in sorted(changed_users):
        if await recognition.async_train({user}):
            committed.add(user)
            continue
        # The backend has already committed the earlier users. Keep those
        # rows, restore failed and unattempted edits, and defer all removals.
        retained = [
            current[row["user"]] if row.get("user") in committed else row
            for row in previous_samples
        ]
        added = committed - previous.keys()
        retained.extend(row for row in voice_samples if row.get("user") in added)
        recognition.update_voice_samples(retained)
        raise EnrollmentUpdateFailed(changed_users - committed, previous_samples, committed)

    # Do not roll back a successfully trained configuration merely because stale
    # profile cleanup failed. The new profile is already authoritative, and
    # unconfigured backend identities are rejected by runtime validation.
    await recognition.async_sync_profiles()
    return changed_users | (set(previous) - set(current))
