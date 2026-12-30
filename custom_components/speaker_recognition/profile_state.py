"""Durable per-entry journal for HA's delayed configuration writes and remote commits."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from typing import Any
from uuid import uuid4


ENROLLMENT_DIRECTORY = "speaker_recognition_enrollment"
# Legacy panel recordings had no generation suffix. Current captures use
# secrets.token_urlsafe(8). A WAV extension alone never establishes ownership.
_MANAGED_NAME = re.compile(r"sample_[1-9][0-9]*(?:_[A-Za-z0-9_-]{11})?\.wav")


def managed_recording_name(name: str) -> bool:
    return _MANAGED_NAME.fullmatch(name) is not None


def managed_reference(media_id: object) -> bool:
    """Check the exact generated media ID structure, without filesystem I/O."""
    prefix = "media-source://media_source/"
    if not isinstance(media_id, str) or not media_id.startswith(prefix):
        return False
    parts = media_id[len(prefix):].split("/")
    return (len(parts) == 4 and parts[1] == ENROLLMENT_DIRECTORY
            and all(part not in ("", ".", "..") and "\\" not in part for part in parts)
            and managed_recording_name(parts[3]))


class ProfileWriteError(OSError):
    """Home Assistant did not persist the new profile journal."""


class TrainingPending(RuntimeError):
    """The request may have committed. Keep the requested media until reconciled."""


def fingerprint(row: dict | None) -> str:
    """Compare media references without duplicating superseded recordings."""
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def shadow_revision(revision: str) -> str:
    """Map a 64-digit pre-protocol archive hash to a transaction ID too."""
    if len(revision) == 32 and all(ch in "0123456789abcdef" for ch in revision):
        return revision
    return hashlib.sha256(revision.encode()).hexdigest()[:32]


def index_profiles(samples: list[dict]) -> dict[str, dict]:
    return {row["user"]: row for row in samples if isinstance(row.get("user"), str)}


class ProfileState:
    """One writer per main entry, serialized by HA setup or the main update lock.

    A pending operation records the intended row and prior revision before POST.
    A receipt keeps the previous row's fingerprint in case HA's delayed config
    save was lost. No PCM, bearer tokens or embeddings are stored here.
    """

    def __init__(self, base_url: str):
        self.backend = hashlib.sha256(base_url.rstrip("/").encode()).hexdigest()
        self.engine_id = "resemblyzer"
        self.shadow_id: str | None = None
        self.store: Any = None
        self.confirmed: dict[str, dict] = {}
        self.pending: dict[str, dict] = {}
        self.removing: dict[str, dict] = {}
        self.cleanup: list[dict] = []
        self.change: dict[str, Any] = {}
        self.initialized = False
        self.switched = False
        self.unpaired: set[str] = set()
        self.generation = 0
        self._saved: dict | None = None

    def select_engines(self, primary: str, shadow: str | None) -> None:
        """Bind existing receipts to the model that issued them.

        A switch can reuse saved recordings, never an old embedding. Remember
        only revision IDs for the inactive models. On return they authorize a
        rebuild or a pending removal only if the remote copy is unchanged.
        """
        self.engine_id, self.shadow_id = primary, shadow
        for removing, rows in ((False, self.confirmed), (True, self.removing)):
            for item in rows.values():
                if item.get("local_only"):
                    continue
                old = item.get("engine_id", "resemblyzer")
                old_shadow = item.get("shadow_id", "ecapa_tdnn")
                if old == primary and (not shadow or old_shadow == shadow):
                    continue
                # Account for an in-flight shadow write before rotating its
                # source revision, including a lost acknowledgement.
                owned = set(item.get("shadow_owned", []))
                if not removing and item.get("shadow_enabled") and item.get("revision"):
                    owned.add(shadow_revision(item["revision"]))
                if removing and item.get("complete"):
                    owned.clear()
                if shadow and old_shadow != shadow:
                    others = item.setdefault("other_shadows", {})
                    if owned:
                        others[old_shadow] = sorted(owned)
                    owned = set(others.pop(shadow, []))
                    item.update(shadow_id=shadow, shadow_revision=None)
                item.update(shadow_owned=sorted(owned), shadow_enabled=False)
                if old != primary:
                    prior = item.setdefault("other_primaries", {})
                    if item.get("revision") and not item.get("primary_complete"):
                        prior[old] = item["revision"]
                    revision = prior.pop(primary, None)
                    item.update(engine_id=primary, revision=revision)
                    if removing:
                        item["primary_complete"] = revision is None
                    else:
                        item.update(needs_rebuild=True, details=None)
                if removing:
                    item["complete"] = bool(item.get("primary_complete") and not owned)

    def engine_receipt(self, previous: dict) -> dict:
        """Carry the other models' ownership proofs through training or deletion."""
        return {
            "engine_id": self.engine_id,
            "shadow_id": self.shadow_id or previous.get("shadow_id", "ecapa_tdnn"),
            "other_primaries": previous.get("other_primaries", {}),
            "other_shadows": previous.get("other_shadows", {}),
        }

    async def open(
        self, store, rows: list[dict], change: dict | None, generation: int = 0
    ) -> list[dict]:
        self.store = store
        self.change = change or {}
        self.generation = generation
        saved = await store.async_load()
        if not saved:
            return rows
        self.switched = saved.get("backend") != self.backend
        if self.switched:
            self.unpaired = set(index_profiles(rows))
            return rows
        self.unpaired = set(saved.get("unpaired", []))
        self._saved = saved
        self.initialized = True
        self.confirmed = deepcopy(saved["confirmed"])
        self.pending = deepcopy(saved["pending"])
        self.removing = deepcopy(saved["removing"])
        self.cleanup = deepcopy(saved.get("cleanup", []))
        recovered = index_profiles(rows)
        # HA coalesces config writes. Two or more commits can reach the
        # journal before *any* of their options reach disk. Use each user's
        # generation, so a deletion cannot be undone by an older snapshot.
        for user, item in {**self.confirmed, **self.removing, **self.pending}.items():
            if item.get("generation", 0) > generation:
                self.generation = max(self.generation, item["generation"])
                if self.change.get("user") == user:
                    self.change = {}
                if item.get("row") is None:
                    recovered.pop(user, None)
                else:
                    recovered[user] = item["row"]
                continue
            # A newer explicit edit wins. For unversioned journal entries
            # use the exact predecessor of the most recent operation.
            if self.change.get("user") == user and self.change.get("id") != item.get("id"):
                if not item.get("supersedes") or item["supersedes"] != self.change.get("id"):
                    continue
                self.change = {}  # Only the preceding edit reached HA's config file.
            if user not in recovered and item.get("row") and not (
                self.change.get("user") == user and self.change.get("remove")
            ):
                # Missing options alone are not authorization to erase a profile.
                recovered[user] = item["row"]
                continue
            if fingerprint(recovered.get(user)) != item.get("previous"):
                continue
            if item.get("row") is None:
                recovered.pop(user, None)
            else:
                recovered[user] = item["row"]
        return list(recovered.values())

    async def save(self) -> None:
        snapshot = deepcopy({
            "backend": self.backend,
            "unpaired": sorted(self.unpaired),
            "confirmed": self.confirmed,
            "pending": self.pending,
            "removing": self.removing,
            "cleanup": self.cleanup,
        })
        if self.store is not None and snapshot != self._saved:
            # During shutdown HA reads pending saves from memory. Sending a
            # backend update then could leave us without a durable intent.
            hass = getattr(self.store, "hass", None)
            if hass is not None and hass.is_stopping:
                raise ProfileWriteError("Home Assistant is stopping")
            await self.store.async_save(snapshot)
            # HA Store can log an I/O failure and return normally. Do not send
            # a write or release old media without a durable matching record.
            if await self.store.async_load() != snapshot:
                raise ProfileWriteError("The profile journal could not be verified")
            self._saved = snapshot

    @property
    def requested_user(self) -> str | None:
        """An explicit retrain can reuse paths whose WAV contents changed."""
        user = self.change.get("user")
        operation = self.change.get("id")
        if (not operation or self.change.get("remove")
                or self.confirmed.get(user, {}).get("id") == operation):
            return None
        return user

    def begin(self, row: dict, revision: str | None) -> dict:
        user = row["user"]
        existing = self.pending.get(user)
        change = self.change if self.requested_user == user else {}
        if (existing and existing.get("engine_id", "resemblyzer") == self.engine_id
                and existing["row"] == row and existing["expected_revision"] == revision
                and (not change or existing["id"] == change.get("id"))):
            return existing
        prior = self.confirmed.get(user, {})
        item = {
            "engine_id": self.engine_id,
            "id": change.get("id") or uuid4().hex,
            "generation": change.get("generation", prior.get("generation", 0)),
            "row": row,
            "previous": fingerprint(prior.get("row")),
            "supersedes": prior.get("id"),
            "expected_revision": revision,
            "required_sample": change.get("required_sample"),
            **({"required_samples": change["required_samples"]} if change.get("required_samples") else {}),
        }
        self.pending[user] = item
        return item

    def finish(self, user: str, revision: str | None, details: dict | None = None) -> None:
        item = self.pending.pop(user)
        previous = self.confirmed.get(user) or self.removing.get(user, {})
        if previous.get("row") and previous["row"] != item["row"]:
            self.defer_cleanup(previous["row"])
        owned = set(previous.get("shadow_owned", []))
        if previous.get("revision") and previous.get("shadow_enabled"):
            owned.add(shadow_revision(previous["revision"]))
        self.confirmed[user] = {
            **self.engine_receipt(previous),
            "shadow_owned": sorted(owned), "shadow_enabled": previous.get("shadow_enabled", False),
            "supersedes": item.get("supersedes"),
            "generation": item.get("generation", 0),
            "id": item["id"], "row": item["row"], "revision": revision,
            "previous": item["previous"], "details": details,
        }
        self.removing.pop(user, None)
        self.unpaired.discard(user)

    def defer_cleanup(self, row: dict) -> None:
        """Keep superseded media references only until safe local cleanup."""
        samples = row.get("samples", [])
        items = samples if isinstance(samples, list) else [samples]
        media = [{"media_content_id": item["media_content_id"]} for item in items
                 if isinstance(item, dict) and managed_reference(item.get("media_content_id"))]
        if media:
            self.cleanup.append({"user": row["user"], "samples": media})

    def removal(self, user: str, remote_shadow: str | None) -> None:
        if user in self.removing or user not in self.confirmed:
            return
        previous = self.confirmed.pop(user)
        self.defer_cleanup(previous["row"])
        owned = set(previous.get("shadow_owned", []))
        if previous.get("revision") and previous.get("shadow_enabled"):
            owned.add(shadow_revision(previous["revision"]))
        change = self.change if self.change.get("user") == user else {}
        self.removing[user] = {
            **self.engine_receipt(previous),
            "id": change.get("id") or uuid4().hex,
            "generation": change.get("generation", previous.get("generation", 0)),
            "supersedes": previous.get("id"),
            "previous": fingerprint(previous["row"]),
            "revision": previous.get("revision"),
            "shadow_owned": sorted(owned),
            "shadow_revision": remote_shadow if remote_shadow in owned else None,
        }

    def transaction(self, user: str) -> dict:
        item = self.pending[user]
        return {
            "operation_id": item["id"],
            "expected_revision": item["expected_revision"],
            "required_sample": item["required_sample"],
            **({"required_samples": item["required_samples"]} if item.get("required_samples") else {}),
        }


def profile_update_busy(domain: dict[str, Any]) -> bool:
    """Cover both the queued sidebar operation and the running update listener."""
    lock = domain.get("main_update_lock")
    return (lock is not None and lock.locked()) or any(
        not waiter.done() for waiter in domain.get("enrollment_commit_waiters", {}).values()
    )


def mark_change(options: dict, user: str, *, required_sample: int | None = None,
                replace_backend: str | None = None) -> dict:
    """Write intent with the new options, even before HA starts its listener."""
    generation = options.get("profile_generation", 0) + 1
    return {**options, "profile_generation": generation, "profile_change": {
        "generation": generation,
        "user": user, "id": uuid4().hex, "required_sample": required_sample,
        "replace_backend": replace_backend,
    }}
