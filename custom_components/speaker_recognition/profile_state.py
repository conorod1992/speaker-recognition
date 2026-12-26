"""Durable per-entry journal for HA's delayed configuration writes and remote commits."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any
from uuid import uuid4


class TrainingPending(RuntimeError):
    """The request may have committed. Keep the requested media until reconciled."""


def fingerprint(row: dict | None) -> str:
    """Compare media references without duplicating superseded recordings."""
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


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
        self.store: Any = None
        self.confirmed: dict[str, dict] = {}
        self.pending: dict[str, dict] = {}
        self.removing: dict[str, dict] = {}
        self.change: dict[str, Any] = {}
        self.initialized = False
        self.switched = False
        self.unpaired: set[str] = set()
        self._saved: dict | None = None

    async def open(self, store, rows: list[dict], change: dict | None) -> list[dict]:
        self.store = store
        self.change = change or {}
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
        recovered = index_profiles(rows)
        # A newer explicit edit always wins over an older receipt. Recover
        # only if the config still matches that exact operation's predecessor.
        for user, item in {**self.confirmed, **self.pending, **self.removing}.items():
            if self.change.get("user") == user and self.change.get("id") != item.get("id"):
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
        })
        if self.store is not None and snapshot != self._saved:
            await self.store.async_save(snapshot)
            self._saved = snapshot

    def begin(self, row: dict, revision: str | None) -> dict:
        user = row["user"]
        existing = self.pending.get(user)
        if existing and existing["row"] == row:
            return existing
        prior = self.confirmed.get(user, {})
        change = self.change if self.change.get("user") == user else {}
        item = {
            "id": change.get("id") or uuid4().hex,
            "row": row,
            "previous": fingerprint(prior.get("row")),
            "expected_revision": revision,
            "required_sample": change.get("required_sample"),
        }
        self.removing.pop(user, None)
        self.pending[user] = item
        return item

    def finish(self, user: str, revision: str | None, details: dict | None = None) -> None:
        item = self.pending.pop(user)
        self.confirmed[user] = {
            "id": item["id"], "row": item["row"], "revision": revision,
            "previous": item["previous"], "details": details,
        }
        self.removing.pop(user, None)
        self.unpaired.discard(user)

    def removal(self, user: str, shadow_revision: str | None) -> None:
        if user in self.removing or user not in self.confirmed:
            return
        previous = self.confirmed.pop(user)
        self.removing[user] = {
            "id": self.change.get("id") or uuid4().hex,
            "previous": fingerprint(previous["row"]),
            "revision": previous.get("revision"),
            "shadow_revision": shadow_revision,
        }

    def transaction(self, user: str) -> dict:
        item = self.pending[user]
        return {
            "operation_id": item["id"],
            "expected_revision": item["expected_revision"],
            "required_sample": item["required_sample"],
        }


def mark_change(options: dict, user: str, *, required_sample: int | None = None,
                replace_backend: str | None = None) -> dict:
    """Write intent with the new options, even before HA starts its listener."""
    return {**options, "profile_change": {
        "user": user, "id": uuid4().hex, "required_sample": required_sample,
        "replace_backend": replace_backend,
    }}
