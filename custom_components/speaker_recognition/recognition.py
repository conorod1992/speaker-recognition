"""Speaker recognition module."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
from math import isclose, isfinite
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any, Callable

from aiohttp import ClientError, ClientResponseError, ClientTimeout
from homeassistant.components import media_source
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .profile_state import (
    ProfileState, ProfileWriteError, TrainingPending, fingerprint, index_profiles, shadow_revision,
)
from .audio import DuplicateSampleError, decode_persisted_training_wav, read_bounded_wav
from .correlation import RecognitionDiagnostics

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant

_LOGGER = logging.getLogger(__name__)

DEFAULT_ADDON_URL = "http://localhost:8099"
RECOGNITION_TIMEOUT_SECONDS = 4.0
SHADOW_RECOGNITION_TIMEOUT_SECONDS = 12.0
MIN_PROFILE_SAMPLES = 3
MAX_TRAINING_SAMPLES = 48
MAX_TRAINING_AUDIO_BYTES = 64 * 1024 * 1024
DEFAULT_ENGINE_ID = "resemblyzer"


def _number(value: object, minimum: float, maximum: float) -> bool:
    if type(value) not in (float, int):
        return False
    try:
        return minimum <= value <= maximum and isfinite(value)
    except OverflowError:
        return False


def _training_json(payload: dict) -> bytes:
    """Serialize multi-recording requests in a worker, before aiohttp."""
    return json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _valid_scores(candidate, similarity, margin, scores, seconds) -> bool:
    if (
        not isinstance(candidate, str) or not candidate
        or not _number(similarity, -1, 1)
        or not _number(seconds, 0, float("inf"))
        or not isinstance(scores, dict) or candidate not in scores
        or any(not isinstance(user, str) or not _number(score, -1, 1) for user, score in scores.items())
    ):
        return False
    ordered = sorted(scores.values(), reverse=True)
    if scores[candidate] != ordered[0] or not isclose(similarity, ordered[0], abs_tol=1e-6):
        return False
    if margin is not None:
        return (len(ordered) > 1 and _number(margin, 0, 2)
                and isclose(margin, ordered[0] - ordered[1], abs_tol=1e-6))
    return True


def duplicate_positions(samples: list[dict], fresh: set[int] | None = None) -> list[int]:
    """Reject duplicate new takes and retain original ordinals for legacy copies."""
    seen: dict[tuple[int, str], int] = {}
    duplicates = []
    for index, sample in enumerate(samples, 1):
        audio = sample["audio"]
        key = (audio["sample_rate"], audio["audio_data"])
        if key in seen:
            if fresh and (index in fresh or seen[key] in fresh):
                raise DuplicateSampleError(
                    f"Recordings {seen[key]} and {index} have the same audio. Choose a different take."
                )
            duplicates.append(index)
        else:
            seen[key] = index
    return duplicates


def _recording_ids(row: dict) -> list[str]:
    items = row.get("samples", [])
    return [item["media_content_id"] for item in (items if isinstance(items, list) else [items])
            if isinstance(item, dict) and isinstance(item.get("media_content_id"), str)]


class ProfileTooLarge(ValueError):
    """An individual profile cannot be split without losing recordings."""


class _ShadowBusy(OSError):
    """The backend declined a shadow training request before it started."""


class InsufficientSpeechError(RuntimeError):
    """The backend found no usable speech in this recording."""


class RecognitionBackendUnavailable(RuntimeError):
    """Raised when the Speaker Recognition backend cannot provide valid status."""


class ProfileRecoveryRequired(RecognitionBackendUnavailable):
    """The backend cannot establish the last committed primary profiles."""


@dataclass(frozen=True)
class TrainingResult:
    """Training response returned by the Speaker Recognition app."""

    users_trained: list[str]


@dataclass(frozen=True)
class RecognitionResult:
    """Authoritative recognition response returned by the app."""

    engine_id: str
    user_id: str | None
    candidate_user_id: str
    confidence: float
    similarity: float
    margin: float | None
    accepted: bool
    all_scores: dict[str, float]
    processing_seconds: float = 0.0
    profile_signature: str | None = None


@dataclass(frozen=True)
class ShadowRecognitionResult:
    """Non-authoritative raw scores returned by an experimental engine."""

    engine_id: str
    candidate_user_id: str
    similarity: float
    margin: float | None
    all_scores: dict[str, float]
    processing_seconds: float
    profile_signature: str | None = None


class SpeakerRecognition:
    """Handle speaker recognition from audio data."""

    def __init__(
        self,
        hass: HomeAssistant,
        voice_samples: list[dict],
        base_url: str = DEFAULT_ADDON_URL,
        api_token: str = "",
    ) -> None:
        """Initialize speaker recognition."""
        self.hass = hass
        self.voice_samples = voice_samples
        self.backend_unavailable = False
        self.recovery_required = False
        self.acceptance_thresholds: dict[str, float] | None = None
        self._trained = False
        self._enrolled_users: set[str] = set()
        self._shadow_engine_id: str | None = None
        self._shadow_enrolled_users: set[str] = set()
        self._shadow_pending_users: set[str] = set()
        self._shadow_training_task: asyncio.Task[None] | None = None
        self._base_url = base_url.rstrip("/")
        self._api_token = api_token.strip()
        self.profiles = ProfileState(self._base_url)
        self._uncertain: set[str] = set()
        self._revisions: dict[str, str] = {}
        self._shadow_revisions: dict[str, str] = {}
        self.versioned = False
        self.scoped_diagnostics = False
        self.supports_required_samples = False
        self.on_revision_conflict: Callable[[], None] | None = None
        self.engine_id = DEFAULT_ENGINE_ID
        self.backend_policy = {"min_similarity": 0.55, "min_margin": 0.05}
        self.training_error: str | None = None
        self.invalid_profile_count = 0
        self.conflicts: set[str] = set()
        self.training_details: dict[str, dict] = {}
        self.restore_failures: set[str] = set()
        self.restore_errors: dict[str, str] = {}
        self.shadow_cleanup_pending = False
        self.shadow_conflicts: set[str] = set()

    def matches_connection(self, url: str, token: str) -> bool:
        """A loaded runtime may still predate the latest connection edit."""
        return self._base_url == url.rstrip("/") and self._api_token == token.strip()

    def _request_headers(self) -> dict[str, str]:
        """Return authorization headers for a secured remote backend."""
        if not self._api_token:
            return {}
        return {"Authorization": f"Bearer {self._api_token}"}

    @property
    def configured_users(self) -> set[str]:
        """Return currently configured HA user IDs with enrollment samples."""
        return {
            user_id
            for sample in self.voice_samples
            if isinstance((user_id := sample.get("user")), str) and user_id
        }

    @property
    def enrolled_users(self) -> set[str]:
        """Return authoritative backend profile IDs."""
        return set(self._enrolled_users)

    @property
    def shadow_engine_id(self) -> str | None:
        """Return the configured experimental engine, if any."""
        return self._shadow_engine_id

    @property
    def shadow_enrolled_users(self) -> set[str]:
        """Return users with experimental shadow profiles."""
        return set(self._shadow_enrolled_users)

    @property
    def shadow_ready(self) -> bool:
        """Return whether shadow scoring can run without waiting for training."""
        return bool(
            self._shadow_engine_id
            and self.configured_users & self._shadow_enrolled_users
            and (self._shadow_training_task is None or self._shadow_training_task.done())
        )

    async def _async_post(
        self,
        path: str,
        payload: dict[str, Any],
        timeout_seconds: float = 300,
    ) -> dict[str, Any]:
        """Call the local Speaker Recognition app without external dependencies."""
        session = async_get_clientsession(self.hass)
        headers = self._request_headers()
        if path in {"/train", "/shadow/train", "/enrollment/quality"}:
            body = {"data": await self.hass.async_add_executor_job(_training_json, payload)}
            headers["Content-Type"] = "application/json"
        else:
            body = {"json": payload}
        async with session.post(
            f"{self._base_url}{path}",
            **body,
            headers=headers,
            allow_redirects=False,
            timeout=ClientTimeout(total=timeout_seconds),
        ) as response:
            if (path in ("/recognize", "/shadow/train") and response.status == 503
                    and getattr(response, "content_type", None) == "application/json"):
                body = await response.json()
                detail = body.get("detail") if isinstance(body, dict) else None
                if path == "/shadow/train" and detail in (
                    {"code": "shadow_busy"}, "Shadow engine is temporarily busy",
                ):
                    raise _ShadowBusy
                if detail in (
                    {"code": "profile_recovery_required"}, {"code": "primary_model_unavailable"},
                ):
                    raise OSError("Primary recognition unavailable")
            if path == "/recognize" and response.status == 422:
                body = await response.json()
                detail = body.get("detail") if isinstance(body, dict) else None
                if isinstance(detail, dict) and detail.get("code") == "insufficient_speech":
                    raise InsufficientSpeechError("No usable speech was detected")
            if 300 <= response.status < 400:
                raise ValueError("Backend redirects are not supported")
            response.raise_for_status()
            data = await response.json()
        if not isinstance(data, dict):
            raise ValueError("Unexpected response from Speaker Recognition app")
        return data

    async def _async_get(self, path: str) -> dict[str, Any]:
        """Read lightweight status from the local Speaker Recognition app."""
        session = async_get_clientsession(self.hass)
        async with session.get(
            f"{self._base_url}{path}",
            headers=self._request_headers(),
            allow_redirects=False,
            timeout=ClientTimeout(total=10),
        ) as response:
            if 300 <= response.status < 400:
                raise ValueError("Backend redirects are not supported")
            response.raise_for_status()
            data = await response.json()
        if not isinstance(data, dict):
            raise ValueError("Unexpected response from Speaker Recognition app")
        return data

    async def async_backend_setup_error(self) -> str | None:
        """Check the backend before the config flow asks for enrollment."""
        try:
            health = await self._async_get("/health")
        except ClientResponseError as error:
            if error.status in (401, 403):
                return "backend_auth"
            if error.status == 503:
                return "backend_starting"
            if error.status >= 500:
                return "cannot_connect_backend"
            return "backend_incompatible"
        except (ClientError, OSError, asyncio.TimeoutError):
            return "cannot_connect_backend"
        except ValueError:
            return "backend_incompatible"

        users = health.get("enrolled_users")
        if (
            not isinstance(health.get("trained"), bool)
            or not isinstance(health.get("encoder_ready"), bool)
            or not isinstance(users, list)
            or not all(isinstance(user, str) and user for user in users)
        ):
            return "backend_incompatible"
        self.recovery_required = health.get("profile_recovery_required") is True
        if self.recovery_required and health.get("profile_protocol") == 1:
            # A new installation must be able to connect to open HA Repairs.
            return None
        if health.get("status") == "degraded" or health.get("encoder_ready") is False:
            return "backend_starting"
        return None

    async def _async_read_media(self, media_content_id: str) -> bytes:
        """Resolve and read a locally selected media-source item."""
        from homeassistant.components.media_source.error import MediaSourceError

        try:
            resolved_media = await media_source.async_resolve_media(
                self.hass, media_content_id, None
            )
        except MediaSourceError as err:
            # Missing HA media roots fail before we get a filesystem path.
            raise ValueError("Enrollment media is unavailable") from err
        if resolved_media.path is None:
            raise ValueError("Selected media source does not provide a local file")
        return await self.hass.async_add_executor_job(read_bounded_wav, resolved_media.path)

    async def _async_training_payload(
        self, user_ids: set[str] | None
    ) -> tuple[list[dict[str, Any]], set[str]]:
        """Build a backend training payload from configured local media."""
        selected_samples = [
            sample
            for sample in self.voice_samples
            if user_ids is None or sample.get("user") in user_ids
        ]
        expected_users = {
            user
            for sample in selected_samples
            if isinstance((user := sample.get("user")), str)
        }
        voice_sample_models: list[dict[str, Any]] = []
        total_bytes = 0
        for sample in selected_samples:
            user_id = sample.get("user")
            if not isinstance(user_id, str):
                continue
            selected_media = sample.get("samples", [])
            media_items = (
                selected_media if isinstance(selected_media, list) else [selected_media]
            )
            if len(voice_sample_models) + len(media_items) > MAX_TRAINING_SAMPLES:
                raise ProfileTooLarge("A profile can contain up to 48 recordings. Choose fewer recordings.")
            for media_item in media_items:
                if not isinstance(media_item, dict):
                    raise ValueError("Invalid media reference")
                media_id = media_item.get("media_content_id", "")
                if not isinstance(media_id, str) or not media_id.startswith("media-source://"):
                    raise ValueError("Invalid media reference")
                audio_data = await self._async_read_media(media_id)
                pcm_data, sample_rate = await self.hass.async_add_executor_job(
                    decode_persisted_training_wav, audio_data
                )
                # Same upper bound as the server's base64 length check.
                total_bytes += ((len(pcm_data) + 2) // 3) * 3
                if total_bytes > MAX_TRAINING_AUDIO_BYTES:
                    raise ProfileTooLarge("This profile exceeds 64 MiB. Choose shorter or fewer recordings.")
                encoded = await self.hass.async_add_executor_job(base64.b64encode, pcm_data)
                voice_sample_models.append(
                    {
                        "user": user_id,
                        "audio": {
                            "audio_data": encoded.decode("ascii"),
                            "sample_rate": sample_rate,
                        },
                    }
                )
        return voice_sample_models, expected_users

    @staticmethod
    def _validate_training_response(
        response: dict[str, Any], expected_users: set[str]
    ) -> list[str]:
        """Validate the shared authoritative/shadow training contract."""
        trained_users = response.get("trained_users")
        accepted_samples = response.get("accepted_samples")
        if not isinstance(trained_users, list) or not all(
            isinstance(user, str) for user in trained_users
        ):
            raise ValueError("Invalid training response from Speaker Recognition app")
        if not isinstance(accepted_samples, dict):
            raise ValueError("Training response omitted accepted sample diagnostics")
        trained_user_set = set(trained_users)
        if not expected_users.issubset(trained_user_set):
            raise ValueError("Speaker Recognition app did not train all requested users")
        for field in ("rejected_samples", "outlier_samples", "failed_samples", "duplicate_samples"):
            if not isinstance(response.get(field, {}), dict):
                raise ValueError("Invalid training diagnostics")
        for user_id in expected_users:
            accepted = accepted_samples.get(user_id)
            rejected = response.get("rejected_samples", {}).get(user_id, 0)
            if type(accepted) is not int or accepted < MIN_PROFILE_SAMPLES:
                raise ValueError("Speaker Recognition app accepted too few samples")
            if (type(rejected) is not int or rejected < 0
                    or accepted + rejected > MAX_TRAINING_SAMPLES):
                raise ValueError("Invalid sample counts")
            for field in ("outlier_samples", "failed_samples", "duplicate_samples"):
                positions = response.get(field, {}).get(user_id, [])
                if not isinstance(positions, list) or not all(
                    type(pos) is int and 1 <= pos <= accepted + rejected for pos in positions
                ):
                    raise ValueError("Invalid training sample position")
        return trained_users

    def _schedule_shadow_training(self, user_ids: set[str]) -> None:
        """Queue best-effort shadow profile training without blocking setup/Assist."""
        if not self._shadow_engine_id or not user_ids:
            return
        self._shadow_pending_users.update(user_ids)
        if self._shadow_training_task is not None and not self._shadow_training_task.done():
            return
        self._shadow_training_task = self.hass.async_create_task(
            self._async_drain_shadow_training(),
            "Speaker Recognition experimental shadow profile training",
        )

    async def _async_drain_shadow_training(self) -> None:
        """Train queued shadow users serially and absorb all experimental failures."""
        try:
            while self._shadow_engine_id and self._shadow_pending_users:
                pending = set(self._shadow_pending_users)
                self._shadow_pending_users.difference_update(pending)
                for user in sorted(pending):
                    await self.async_train_shadow({user})
        except Exception:
            _LOGGER.exception("Unexpected failure in experimental shadow training task")

    @staticmethod
    def _revision_map(response: dict, key: str) -> dict[str, str]:
        revisions = response.get(key, {})
        if not isinstance(revisions, dict) or not all(
            isinstance(user, str) and user and isinstance(revision, str) and revision
            for user, revision in revisions.items()
        ):
            raise ValueError("Invalid profile revision map")
        return dict(revisions)

    def profile_signature(self, users: set[str]) -> str:
        """Bind calibration to a destination and the exact profile set scored."""
        confirmed = self.profiles.confirmed
        return fingerprint({
            "backend": self.profiles.backend,
            **({"engine": self.engine_id} if self.engine_id != DEFAULT_ENGINE_ID else {}),
            "versions": {
                user: self._revisions.get(user) or confirmed.get(user, {}).get("id")
                or fingerprint(confirmed.get(user, {}).get("row"))
                for user in users
            },
        })

    def operation_receipts(self, active: set[str] | None = None) -> dict[str, str]:
        """Only report outcomes that still match the reconciled runtime."""
        configured = self.configured_users
        available = (configured & self._enrolled_users) - self.conflicts - self.restore_failures
        available -= self._uncertain | self.profiles.pending.keys()
        if active is not None:
            available &= active
        receipts = {
            item["id"]: "trained"
            for user, item in self.profiles.confirmed.items()
            if user in available and item.get("id")
        }
        receipts.update({
            item["id"]: "removed"
            for user, item in self.profiles.removing.items()
            if user not in configured and item.get("primary_complete")
        })
        return receipts

    def revision_token(self, user: str) -> str:
        """Bind explicit administrator confirmation to this backend and revision."""
        revision = self._revisions.get(user, "legacy" if user in self._enrolled_users else "absent")
        key = f"{self.profiles.backend}:{self.engine_id}:{user}:{revision}"
        return hashlib.sha256(key.encode()).hexdigest()

    def _confirmed_replacement(self, user: str) -> bool:
        change = self.profiles.change
        return (change.get("user") == user
                and change.get("replace_backend") == self.revision_token(user))

    async def _reconcile_revisions(self) -> None:
        """Recover receipts and request a rebuild for incomplete media updates."""
        state = self.profiles
        self.conflicts.clear()
        for user, row in index_profiles(self.voice_samples).items():
            revision = self._revisions.get(user)
            pending = state.pending.get(user)
            prior = state.confirmed.get(user)
            if pending and pending.get("engine_id", DEFAULT_ENGINE_ID) != self.engine_id:
                # A lost acknowledgement on a disabled model cannot be proved
                # by observing a different engine's profile directory.
                if self._confirmed_replacement(user) and state.requested_user == user:
                    self._enrolled_users.discard(user)
                    continue
                self.conflicts.add(user)
                continue
            if pending and self.versioned and pending["id"] == revision:
                state.finish(user, revision)
                prior = state.confirmed[user]
                pending = None
                self._uncertain.discard(user)
            if prior and prior.get("details"):
                self.training_details[user] = prior["details"]
            if self._confirmed_replacement(user) and state.requested_user == user:
                # A new administrator confirmation supersedes an interrupted
                # attempt against an older remote revision, even for the same WAVs.
                # The config edit may have survived a restart before the POST.
                self._enrolled_users.discard(user)
                continue
            if user in state.unpaired and not pending:
                self.conflicts.add(user)
                continue
            if user not in self._enrolled_users:
                if pending:
                    pending["expected_revision"] = None
                continue
            if prior is None and pending is None:
                # Only Resemblyzer predates the HA journal. Even a matching
                # account ID cannot prove ownership of a newer model's copy
                # when the local journal was lost or restored separately.
                if (self.engine_id != DEFAULT_ENGINE_ID or state.switched
                        or state.initialized or state.change.get("user") == user):
                    self.conflicts.add(user)
                    continue
                prior = {"row": row, "revision": revision, **state.engine_receipt({})}
                if state.shadow_id == "ecapa_tdnn" and user in self._shadow_revisions:
                    # An in-place upgrade can have two independent legacy hashes.
                    prior["shadow_owned"] = [self._shadow_revisions[user]]
                state.confirmed[user] = prior
            if (prior and self.versioned and prior.get("revision") is None
                    and not prior.get("needs_rebuild")):
                prior["revision"] = revision
            if (prior and not pending and prior.get("revision") != revision) or (
                pending and pending.get("expected_revision") != revision
            ):
                self.conflicts.add(user)
                # A different committed revision makes this operation's
                # precondition obsolete. Restore the last confirmed references
                # so the saved replacement can still identify its original.
                state.pending.pop(user, None)
                if prior:
                    self._restore_confirmed_row(user, prior)
                continue
            if (pending or state.requested_user == user or user in self._uncertain
                    or (prior and (prior.get("needs_rebuild") or prior["row"] != row))):
                self._enrolled_users.discard(user)
        state.initialized = True
        await state.save()

    async def _eligible_users(self) -> set[str]:
        """Resolve active users on the current turn, including account changes."""
        return self.configured_users - self.conflicts - self._uncertain - self.profiles.pending.keys()

    async def async_refresh_status(self) -> bool:
        """Refresh authoritative and optional shadow profile status."""
        try:
            response = await self._async_get("/health")
            self.recovery_required = response.get("profile_recovery_required") is True
            if self.recovery_required:
                # An uncertain roster is never an empty installation. Neither
                # adoption nor automatic retraining is safe until confirmation.
                self._trained = False
                self._enrolled_users.clear()
                self._shadow_enrolled_users.clear()
                self._shadow_engine_id = None
                raise ProfileRecoveryRequired
            if response.get("profiles_busy"):
                raise ValueError("Profile update is in progress")
            if response.get("encoder_ready") is False:
                raise ValueError("Primary speaker model is unavailable")
            protocol = response.get("profile_protocol")
            if "profile_protocol" in response and (type(protocol) is not int or protocol != 1):
                raise ValueError("Unsupported profile transaction protocol")
            self.versioned = protocol == 1
            self.scoped_diagnostics = self.versioned and response.get("scoped_diagnostics") is True
            self.supports_required_samples = self.versioned and response.get("supports_required_samples") is True
            self.engine_id = response.get("engine_id", DEFAULT_ENGINE_ID)
            defaults = response.get("acceptance_thresholds", {"min_similarity": 0.55, "min_margin": 0.05})
            if (not isinstance(self.engine_id, str) or not self.engine_id
                    or not isinstance(defaults, dict)
                    or not _number(defaults.get("min_similarity"), 0, 1)
                    or not _number(defaults.get("min_margin"), 0, 2)):
                raise ValueError("Invalid recognition defaults")
            self.backend_policy = dict(defaults)
            self._revisions = self._revision_map(response, "profile_revisions")
            self._shadow_revisions = self._revision_map(response, "shadow_profile_revisions")
            self.invalid_profile_count = response.get("invalid_profile_count", 0)
            trained = response.get("trained")
            enrolled_users = response.get("enrolled_users")
            if not isinstance(trained, bool) or not isinstance(enrolled_users, list):
                raise ValueError("Invalid profile status from Speaker Recognition app")
            if not all(isinstance(user, str) and user for user in enrolled_users):
                raise ValueError("Invalid enrolled user list from Speaker Recognition app")

            if self.versioned and set(enrolled_users) != self._revisions.keys():
                raise ValueError("Incomplete profile revisions")
            shadow_engine_id = response.get("shadow_engine_id")
            shadow_users = response.get("shadow_enrolled_users", [])
            shadow_error = response.get("shadow_error")
            if shadow_engine_id is not None and not isinstance(shadow_engine_id, str):
                raise ValueError("Invalid shadow engine ID from Speaker Recognition app")
            if not isinstance(shadow_users, list) or not all(
                isinstance(user, str) and user for user in shadow_users
            ):
                raise ValueError("Invalid shadow enrolled user list")
            if shadow_error is not None and not isinstance(shadow_error, str):
                raise ValueError("Invalid shadow error status")
        except (ClientError, OSError, ValueError, TypeError, asyncio.TimeoutError) as error:
            self._trained = False
            self._enrolled_users = set()
            self._shadow_engine_id = None
            self._shadow_enrolled_users = set()
            _LOGGER.warning("Unable to read speaker recognition status (%s)", type(error).__name__)
            raise RecognitionBackendUnavailable(
                "Speaker Recognition backend is unavailable"
            ) from error

        self._enrolled_users = set(enrolled_users)
        self.profiles.select_engines(self.engine_id, shadow_engine_id)
        await self._reconcile_revisions()
        self._trained = trained and bool((self.configured_users - self.conflicts) & self._enrolled_users)
        self._shadow_engine_id = shadow_engine_id
        self._shadow_enrolled_users = set(shadow_users)
        _LOGGER.info(
            "Speaker recognition backend has %d persisted authoritative profiles",
            len(self._enrolled_users),
        )

        known = (self.configured_users & self._enrolled_users) - self.conflicts
        missing_shadow = known - self._shadow_enrolled_users
        self.shadow_conflicts.clear()
        if self.versioned and self._shadow_engine_id:
            for user in known:
                remote = self._shadow_revisions.get(user)
                target = shadow_revision(self._revisions[user])
                item = self.profiles.confirmed[user]
                item["shadow_enabled"] = True
                if user in self._shadow_enrolled_users and (
                    not remote or (remote != target and remote not in item.get("shadow_owned", []))
                ):
                    self.shadow_conflicts.add(user)
                    continue
                if remote != target:
                    missing_shadow.add(user)
                # Retain only the last confirmed predecessor once caught up.
                if remote == target:
                    item["shadow_owned"] = [target]
            await self.profiles.save()
        # A failed lazy model load may recover on the next setup. Never retry
        # training on top of a failed storage or journal recovery.
        if self._shadow_engine_id and missing_shadow and shadow_error in (None, "EngineLoadError"):
            self._schedule_shadow_training(missing_shadow - self.shadow_conflicts)
        elif self._shadow_engine_id and shadow_error:
            _LOGGER.warning("Experimental shadow engine is unavailable")
        return self._trained

    def can_require_recordings(self, count: int) -> bool:
        """Protocol 1 originally supported one mandatory position per transaction."""
        return count == 0 or (self.versioned and (count == 1 or self.supports_required_samples))

    async def async_train(self, user_ids: set[str] | None = None) -> bool:
        """Durably record intent before a train request and verify its receipt."""
        rows = index_profiles(self.voice_samples)
        selected = set(rows) if user_ids is None else user_ids
        if not selected or not selected <= rows.keys():
            return False
        for user in sorted(selected):
            if not await self._train_one(rows[user]):
                return False
        return True

    async def _train_one(self, row: dict) -> bool:
        user = row["user"]
        state = self.profiles
        self.training_error = None
        replacing = self._confirmed_replacement(user)
        if not replacing and (user in self.conflicts or (
            user in self._enrolled_users and user not in state.confirmed
        )):
            self.training_error = "This backend already has a different profile. Confirm it before replacing it."
            return False
        current = state.confirmed.get(user, {})
        if (current.get("id") and state.requested_user != user
                and current["row"] == row and user not in self._uncertain
                and user in self._enrolled_users):
            return True
        operation = state.begin(row, self._revisions.get(user))
        required = operation.get("required_samples", [])
        required_count = len(required) + int(bool(operation.get("required_sample")))
        self.training_details.pop(user, None)
        sent = False
        try:
            # A saved operation may resume against a different backend version.
            if not self.can_require_recordings(required_count):
                raise ValueError("Backend cannot enforce required recording positions")
            samples, expected = await self._async_training_payload({user})
            if not samples:
                raise ValueError("No recordings")
            # Recheck the actual bytes after media resolution. A source may be
            # edited after staging, or a retained WAV may have been offline then.
            fresh = set(required)
            if operation.get("required_sample"):
                fresh.add(operation["required_sample"])
            if state.requested_user == user:
                retained = set(_recording_ids(current.get("row", {})))
                fresh.update(i for i, media in enumerate(_recording_ids(row), 1) if media not in retained)
            duplicates = await self.hass.async_add_executor_job(duplicate_positions, samples, fresh)
            payload: dict[str, Any] = {"voice_samples": samples}
            if self.versioned:
                transaction = state.transaction(user)
                if required and not self.supports_required_samples:
                    # Preserve the queue intent in the journal. Only translate
                    # the wire field for servers with the original strict schema.
                    transaction["required_sample"], = transaction.pop("required_samples")
                payload["transaction"] = transaction
            await state.save()
            sent = True
            response = await self._async_post("/train", payload)
            self._validate_training_response(response, expected)
            if response.get("engine_id", self.engine_id) != self.engine_id:
                raise ValueError("Unexpected primary model in training response")
            if self.versioned and response.get("profile_revisions") != {user: operation["id"]}:
                raise ValueError("Missing or stale transaction receipt")
            self.training_details[user] = {
                "accepted": response["accepted_samples"][user],
                "duplicates": duplicates,
                "rejected": response.get("rejected_samples", {}).get(user, 0),
                "outliers": response.get("outlier_samples", {}).get(user, []),
                "failed": response.get("failed_samples", {}).get(user, []),
            }
        except (ClientError, OSError, ValueError, TypeError, asyncio.TimeoutError) as error:
            status = getattr(error, "status", None)
            if sent and status not in (400, 401, 403, 404, 409, 422):
                self._uncertain.add(user)
                if self.versioned:
                    # A lost response is not a rejection. A busy health
                    # snapshot cannot prove that the old voice is current.
                    try:
                        health = await self._async_get("/health")
                        committed = (not health.get("profiles_busy")
                                     and health.get("engine_id", DEFAULT_ENGINE_ID) == self.engine_id
                                     and self._revision_map(health, "profile_revisions").get(user) == operation["id"])
                    except (ClientError, OSError, ValueError, TypeError, asyncio.TimeoutError):
                        committed = False
                    if not committed:
                        raise TrainingPending("Checking the committed profile revision") from error
                elif self.profiles.store is not None and status is None:
                    # Old servers cannot prove a commit. Retry the intended
                    # recordings on reload, keeping identity disabled meanwhile.
                    raise TrainingPending("Rechecking legacy profile training") from error
                else:
                    # An explicit failure from an older server must not
                    # resurrect the failed options on the following reload.
                    state.pending.pop(user, None)
                    await state.save()
                    return False
            else:
                if status == 409:
                    self.conflicts.add(user)
                if not sent or status in (400, 422):
                    self.training_error = "Check that every WAV is readable and at least three recordings contain clear, consistent speech."
                if isinstance(error, (ProfileTooLarge, DuplicateSampleError)):
                    self.training_error = str(error)
                elif isinstance(error, ProfileWriteError):
                    self.training_error = "Could not save the profile update. Check Home Assistant storage and retry."
                elif not self.can_require_recordings(required_count):
                    self.training_error = (
                        "Update the backend to validate all queued recordings." if required
                        else "Update the backend to support safe recording replacement."
                    )
                if operation.get("required_sample") and status == 400:
                    self.training_error = "The replacement was rejected. Record it again. The original is unchanged."
                if operation.get("required_samples") and status == 400:
                    self.training_error = "A training recording was rejected. Review the queued clips. The original profile is unchanged."
                state.pending.pop(user, None)
                await state.save()
                _LOGGER.warning("Profile update rejected (%s)", type(error).__name__)
                return False

        revision = operation["id"] if self.versioned else None
        if revision:
            self._revisions[user] = revision
        state.finish(user, revision, self.training_details.get(user))
        if self._shadow_engine_id:
            state.confirmed[user]["shadow_enabled"] = True
        self.conflicts.discard(user)
        try:
            await state.save()
        except OSError as error:
            raise TrainingPending("The profile receipt needs to be recovered") from error
        self._uncertain.discard(user)
        self.restore_failures.discard(user)
        self.restore_errors.pop(user, None)
        self._enrolled_users.add(user)
        self._trained = True
        self._schedule_shadow_training({user})
        return True

    def _restore_confirmed_row(self, user: str, prior: dict) -> None:
        self.update_voice_samples([
            prior["row"] if row["user"] == user else row for row in self.voice_samples
        ])
        if prior.get("details"):
            self.training_details[user] = prior["details"]

    def recover_rejected_profile(self, user: str) -> bool:
        """A definite rejection must leave the panel usable for a retake."""
        if not self.training_error or user in self._uncertain:
            return False
        self.restore_errors[user] = self.training_error
        prior = self.profiles.confirmed.get(user)
        if prior:
            self._restore_confirmed_row(user, prior)
        if (prior and not prior.get("needs_rebuild") and user not in self.conflicts
                and self._revisions.get(user) == prior["revision"]
                and (self.versioned or user in self._enrolled_users)):
            self._enrolled_users.add(user)
            self._trained = True
            self.restore_errors[user] += " The previous voice profile is still active."
        else:
            self.restore_failures.add(user)
            self._uncertain.add(user)
        return True

    async def async_train_shadow(self, user_ids: set[str]) -> bool:
        """Best-effort training for the experimental engine only."""
        engine = self._shadow_engine_id
        if not engine or len(user_ids) != 1:
            return False
        user = next(iter(user_ids))
        source = self._revisions.get(user)
        expected = self._shadow_revisions.get(user)
        row = index_profiles(self.voice_samples).get(user)
        if self.versioned:
            if not source or user in self.shadow_conflicts or user in self.conflicts:
                return False
            target = shadow_revision(source)
            prior = self.profiles.confirmed.get(user, {})
            if prior.get("row") != row or prior.get("revision") != source:
                return False
            if expected == target:
                return True
            if expected and expected not in prior.get("shadow_owned", []):
                self.shadow_conflicts.add(user)
                return False
        try:
            samples, expected_users = await self._async_training_payload(user_ids)
            if not samples or expected_users != user_ids:
                return False
            payload: dict[str, Any] = {"voice_samples": samples}
            if self.versioned:
                payload["transaction"] = {
                    "operation_id": target,
                    "expected_revision": expected,
                }
                payload["source_revision"] = source
            # A previous score can still hold the backend's shadow lock.
            # Only retry explicit refusals, never an ambiguous write or a
            # model failure. Revalidate consent after each asynchronous wait.
            for delay in (0, 0.25, 0.75):
                if delay:
                    await asyncio.sleep(delay)
                if (user not in await self._eligible_users()
                        or row != index_profiles(self.voice_samples).get(user)
                        or engine != self._shadow_engine_id
                        or source != self._revisions.get(user)
                        or expected != self._shadow_revisions.get(user)
                        or user in self.conflicts or user in self.shadow_conflicts):
                    return False
                try:
                    response = await self._async_post("/shadow/train", payload, timeout_seconds=300)
                    break
                except _ShadowBusy:
                    continue
            else:
                _LOGGER.warning("Experimental shadow profile training is still busy")
                return False
            trained_users = self._validate_training_response(response, expected_users)
            if response.get("engine_id", self._shadow_engine_id) != self._shadow_engine_id:
                raise ValueError("Unexpected shadow model in training response")
            if self.versioned:
                if response.get("profile_revisions") != {user: target}:
                    raise ValueError("Invalid shadow training receipt")
                self._shadow_revisions[user] = target
        except (ClientError, OSError, ValueError, TypeError, asyncio.TimeoutError) as error:
            _LOGGER.warning("Experimental shadow profile training failed (%s)", type(error).__name__)
            return False

        self._shadow_enrolled_users.update(trained_users)
        _LOGGER.info(
            "Experimental %s shadow profiles are ready for %d configured users",
            self._shadow_engine_id,
            len(self.configured_users & self._shadow_enrolled_users),
        )
        return True

    async def async_sync_profiles(self) -> bool:
        """Only remove profiles this HA entry has explicitly stopped managing."""
        state = self.profiles
        desired = self.configured_users
        removed_user = state.change.get("user")
        if state.change.get("remove") and removed_user not in desired:
            # An unpaired preview authorized local cleanup only. Persist that
            # limit across restarts even if the old backend revision reappears.
            if (state.change.get("local_only") or "cleanup" in state.change
                    or removed_user not in state.confirmed or removed_user in self.conflicts):
                if removed_user not in state.removing:
                    state.defer_cleanup(state.change.get("cleanup") or
                                        state.confirmed.get(removed_user, {}).get("row", {}))
                state.removing.setdefault(removed_user, {
                    "id": state.change["id"], "previous": state.change["remove"],
                    "generation": state.change.get("generation", 0),
                    "complete": True, "local_only": True,
                })
                state.confirmed.pop(removed_user, None)
            state.unpaired.discard(removed_user)
            state.pending.pop(removed_user, None)
        for user in set(state.confirmed) - desired:
            if self._shadow_engine_id:
                state.confirmed[user]["shadow_enabled"] = True
            state.removal(user, self._shadow_revisions.get(user))
        await state.save()
        # Explicit tombstones survive lost sync responses and process restarts.
        # Extra IDs observed on first contact never become deletion candidates.
        scoped = set(state.removing) - desired
        if not await self._sync_engine(desired, scoped, shadow=False):
            return False
        for user in scoped:
            state.removing[user]["primary_complete"] = True
        self.shadow_cleanup_pending = False
        if self._shadow_engine_id and scoped:
            if not await self._sync_engine(desired, scoped, shadow=True):
                # Experimental outages must never block the primary runtime.
                self.shadow_cleanup_pending = True
                await state.save()
                return True
        for user in scoped:
            item = state.removing[user]
            if self._shadow_engine_id or not item.get("shadow_owned"):
                item["complete"] = True
        await state.save()
        return True

    async def _sync_engine(self, desired: set[str], scoped: set[str], *, shadow: bool) -> bool:
        remote = self._shadow_enrolled_users if shadow else self._enrolled_users
        enabled = "shadow_revision" if shadow else "revision"
        tombstones = self.profiles.removing
        removals = {u for u in scoped if not tombstones[u].get("complete")
                    and (shadow or not tombstones[u].get("primary_complete"))}
        if not removals:
            return True
        payload: dict[str, Any] = {"desired_users": sorted(desired | (remote - removals))}
        if self.versioned:
            # Replaced independently since the removal preview. Never remove
            # that newer copy, and never retry deleting it on every startup.
            revisions = self._revisions
            if shadow:
                # A shadow training request may have finished after the main
                # removal. Check again on each retry and send a scoped sync
                # even if absent, so a busy writer cannot escape cleanup.
                try:
                    health = await self._async_get("/health")
                    revisions = self._revision_map(health, "shadow_profile_revisions")
                except (ClientError, OSError, ValueError, TypeError, asyncio.TimeoutError):
                    return False
                for user in removals:
                    item = tombstones[user]
                    owned = item.get("shadow_owned", [])
                    item[enabled] = revisions.get(user, owned[-1] if owned else None)
                    if item[enabled] not in owned:
                        item[enabled] = None
            for user in removals:
                if revisions.get(user) and revisions[user] != tombstones[user].get(enabled):
                    tombstones[user]["changed_remote"] = True
            removals = {u for u in removals if tombstones[u].get(enabled) and
                        revisions.get(u, tombstones[u][enabled]) == tombstones[u][enabled]}
            if not removals:
                return True
            payload["desired_users"] = sorted(desired)
            payload["remove_revisions"] = {
                u: self.profiles.removing[u][enabled] for u in removals
                if self.profiles.removing[u].get(enabled)
            }
        else:
            # Refresh the legacy list just before an explicit deletion so
            # profiles created by a different client are preserved.
            try:
                status = await self._async_get("/health")
                key = "shadow_enrolled_users" if shadow else "enrolled_users"
                ids = status[key]
                if not isinstance(ids, list) or not all(isinstance(u, str) and u for u in ids):
                    return False
                payload["desired_users"] = sorted(desired | (set(ids) - removals))
            except (ClientError, OSError, ValueError, TypeError, KeyError, asyncio.TimeoutError):
                return False
        try:
            response = await self._async_post(
                "/shadow/profiles/sync" if shadow else "/profiles/sync", payload, timeout_seconds=30
            )
            enrolled, removed = response.get("enrolled_users"), response.get("removed_users", [])
            if (not isinstance(enrolled, list) or not isinstance(removed, list)
                    or not all(isinstance(u, str) and u for u in enrolled + removed)
                    or not set(removed) <= removals or removals.intersection(enrolled)):
                raise ValueError("Invalid profile synchronization response")
        except (ClientError, OSError, ValueError, TypeError, asyncio.TimeoutError) as error:
            _LOGGER.warning("Profile reconciliation deferred (%s)", type(error).__name__)
            return False
        if shadow:
            self._shadow_enrolled_users = set(enrolled)
        else:
            self._enrolled_users = set(enrolled)
            self._trained = bool((desired - self.conflicts) & self._enrolled_users)
        return True

    async def async_recognize(
        self, audio_data: bytes, sample_rate: int = 16000, *,
        diagnostics: RecognitionDiagnostics | None = None,
        utterance_sequence: int | None = None,
    ) -> RecognitionResult | None:
        """Recognize speaker from audio data without delaying Assist indefinitely."""
        details = diagnostics if diagnostics is not None else RecognitionDiagnostics()
        if self.recovery_required:
            details.recognition_reason = "backend_unavailable"
            return None
        if not self._trained:
            details.recognition_reason = "backend_unavailable" if self.backend_unavailable else "no_profiles"
            return None
        try:
            audio_base64 = base64.b64encode(audio_data).decode("utf-8")
            policy = dict(self.acceptance_thresholds) if self.acceptance_thresholds else None
            payload: dict[str, Any] = {
                "audio": {"audio_data": audio_base64, "sample_rate": sample_rate}
            }
            eligible = await self._eligible_users()
            if not eligible:
                details.recognition_reason = "stale_revision" if self.conflicts or self._uncertain else "no_profiles"
                return None
            if self.versioned:
                payload["profile_revisions"] = {u: self._revisions[u] for u in eligible if u in self._revisions}
                if not payload["profile_revisions"]:
                    details.recognition_reason = "stale_revision"
                    return None
            if policy is not None:
                payload["acceptance_thresholds"] = policy
            request_started = perf_counter()
            try:
                response = await asyncio.wait_for(
                    self._async_post(
                        "/recognize",
                        payload,
                    ),
                    timeout=RECOGNITION_TIMEOUT_SECONDS,
                )
            finally:
                _LOGGER.debug(
                    "Speaker recognition backend request completed in %.3fs",
                    perf_counter() - request_started,
                )

            if policy is not None and response.get("acceptance_thresholds") != policy:
                raise ValueError("Backend did not acknowledge the configured acceptance thresholds")
            raw_user_id = response.get("user_id")
            confidence = response.get("confidence")
            all_scores = response.get("all_scores")
            candidate_user_id = response.get("candidate_user_id", raw_user_id)
            similarity = response.get("similarity", confidence)
            margin = response.get("margin")
            accepted = response.get("accepted", isinstance(raw_user_id, str))
            engine_id = response.get("engine_id", DEFAULT_ENGINE_ID)
            processing_seconds = response.get("processing_seconds", 0.0)
            if (
                raw_user_id is not None and not isinstance(raw_user_id, str)
                or not _number(confidence, -1, 1)
                or not isinstance(accepted, bool)
                or not isinstance(engine_id, str) or not engine_id
                or not _valid_scores(candidate_user_id, similarity, margin, all_scores, processing_seconds)
                or not isclose(confidence, similarity, abs_tol=1e-6)
                or (len(all_scores) > 1 and margin is None and "accepted" in response)
                or (accepted and (raw_user_id != candidate_user_id or margin == 0
                    or list(all_scores.values()).count(max(all_scores.values())) != 1))
            ):
                raise ValueError("Invalid recognition response from Speaker Recognition app")

            acknowledged = response.get("acceptance_thresholds")
            if self.versioned and (
                response.get("engine_id") != self.engine_id
                or acknowledged != (policy or self.backend_policy)
                or not {"candidate_user_id", "accepted", "similarity", "margin"} <= response.keys()
            ):
                raise ValueError("Unexpected recognition engine or policy")
            if acknowledged is not None:
                if (not isinstance(acknowledged, dict)
                        or not _number(acknowledged.get("min_similarity"), 0, 1)
                        or not _number(acknowledged.get("min_margin"), 0, 2)):
                    raise ValueError("Invalid acceptance policy")
                expected = similarity >= acknowledged["min_similarity"] and (
                    len(all_scores) == 1 or (margin is not None and margin > 0
                                             and margin >= acknowledged["min_margin"])
                )
                if accepted != expected:
                    raise ValueError("Recognition decision contradicts its policy")
            configured = await self._eligible_users()
            if self.versioned and (set(all_scores) != set(payload["profile_revisions"])
                                    or any(self._revisions.get(u) != v for u, v in payload["profile_revisions"].items())):
                details.recognition_reason = "stale_revision"
                raise ValueError("Profile revisions changed during recognition")
            if candidate_user_id not in configured:
                raise ValueError("Backend returned an unconfigured speaker candidate")
            if raw_user_id is not None and raw_user_id not in configured:
                raise ValueError("Backend accepted an unconfigured speaker identity")
            if any(user not in configured for user in all_scores):
                raise ValueError("Backend scored an unconfigured speaker profile")
            if accepted and raw_user_id is None:
                raise ValueError("Accepted recognition result has no user_id")
            if not accepted and raw_user_id is not None:
                raise ValueError("Rejected recognition result unexpectedly has a user_id")

            details.backend_thresholds = (
                {key: float(acknowledged[key]) for key in ("min_similarity", "min_margin")}
                if acknowledged is not None else None
            )
            metrics = RecognitionDiagnostics.from_values(response)
            details.queue_seconds = metrics.queue_seconds
            details.preprocessing_seconds = metrics.preprocessing_seconds
            details.embedding_seconds = metrics.embedding_seconds
            details.scoring_seconds = metrics.scoring_seconds
            result = RecognitionResult(
                engine_id=engine_id,
                user_id=raw_user_id,
                candidate_user_id=candidate_user_id,
                confidence=float(confidence),
                similarity=float(similarity),
                margin=float(margin) if margin is not None else None,
                accepted=accepted,
                all_scores={user: float(score) for user, score in all_scores.items()},
                processing_seconds=float(processing_seconds),
                profile_signature=self.profile_signature(set(all_scores)),
            )
        except asyncio.TimeoutError:
            details.recognition_reason = "request_timeout"
            _LOGGER.warning(
                "Speaker recognition exceeded %.1fs; continuing Assist without identity",
                RECOGNITION_TIMEOUT_SECONDS,
            )
            return None
        except (ClientError, OSError, ValueError, TypeError) as error:
            status = getattr(error, "status", None)
            if status in (429, 503):
                details.recognition_reason = "queue_busy"
            elif status == 409:
                details.recognition_reason = "stale_revision"
            elif not details.recognition_reason:
                details.recognition_reason = (
                    "invalid_response" if isinstance(error, (ValueError, TypeError))
                    else "backend_unavailable"
                )
            if (self.versioned and status == 409
                    and self.on_revision_conflict is not None):
                # Stop using this snapshot immediately. Coalesce concurrent
                # stale turns and leave reconciliation off the Assist path.
                refresh, self.on_revision_conflict = self.on_revision_conflict, None
                self._uncertain.update(self.configured_users)
                refresh()
            _LOGGER.warning("Recognition unavailable (%s)", type(error).__name__)
            return None
        return result

    async def async_evaluation_users(self) -> set[str]:
        """Only compare complete, current copies of the same versioned roster."""
        if not self.versioned or not self.shadow_ready:
            return set()
        users = await self._eligible_users() & self._enrolled_users
        if not users <= self._shadow_enrolled_users or any(
            user not in self._revisions
            or self._shadow_revisions.get(user) != shadow_revision(self._revisions[user])
            for user in users
        ):
            return set()
        return users

    async def async_shadow_recognize(
        self, audio_data: bytes, sample_rate: int = 16000
    ) -> ShadowRecognitionResult | None:
        """Score with the experimental engine without affecting Assist latency/identity."""
        if not self.shadow_ready:
            return None
        eligible = await self._eligible_users()
        scope = {user: shadow_revision(self._revisions[user])
                 for user in eligible & self._enrolled_users if user in self._revisions}
        if self.versioned and (not scope or any(
            self._shadow_revisions.get(user) != value for user, value in scope.items()
        )):
            return None
        try:
            response = await asyncio.wait_for(
                self._async_post(
                    "/shadow/recognize",
                    {
                        "audio": {
                            "audio_data": base64.b64encode(audio_data).decode("utf-8"),
                            "sample_rate": sample_rate,
                        },
                        **({"profile_revisions": scope} if self.versioned else {}),
                    },
                    timeout_seconds=SHADOW_RECOGNITION_TIMEOUT_SECONDS,
                ),
                timeout=SHADOW_RECOGNITION_TIMEOUT_SECONDS,
            )
            engine_id = response.get("engine_id")
            candidate = response.get("candidate_user_id")
            similarity = response.get("similarity")
            margin = response.get("margin")
            scores = response.get("all_scores")
            processing_seconds = response.get("processing_seconds")
            if (
                not isinstance(engine_id, str)
                or engine_id != self._shadow_engine_id
                or not _valid_scores(candidate, similarity, margin, scores, processing_seconds)
            ):
                raise ValueError("Invalid experimental shadow response")
            configured = await self._eligible_users()
            if self.versioned and (set(scores) != scope.keys() or any(
                user not in self._revisions or shadow_revision(self._revisions[user]) != revision
                for user, revision in scope.items()
            )):
                raise ValueError("Shadow scores do not match active revisions")
            if candidate not in configured or any(user not in configured for user in scores):
                raise ValueError("Shadow engine returned an unconfigured speaker")
            return ShadowRecognitionResult(
                engine_id=engine_id,
                candidate_user_id=candidate,
                similarity=float(similarity),
                margin=float(margin) if margin is not None else None,
                all_scores={user: float(score) for user, score in scores.items()},
                processing_seconds=float(processing_seconds),
                profile_signature=self.profile_signature(set(scores)) if self.versioned else None,
            )
        except asyncio.TimeoutError:
            _LOGGER.debug(
                "Experimental shadow scoring exceeded %.1fs; result discarded",
                SHADOW_RECOGNITION_TIMEOUT_SECONDS,
            )
        except ClientResponseError as error:
            if error.status not in (400, 409):
                _LOGGER.warning("Experimental shadow scoring HTTP failure (%s)", error.status)
        except (ClientError, OSError, ValueError, TypeError) as error:
            _LOGGER.warning("Experimental shadow scoring failed (%s)", type(error).__name__)
        return None

    def update_voice_samples(self, voice_samples: list[dict]) -> None:
        """Replace the configured roster without changing ownership records."""
        self.voice_samples = voice_samples
        self._trained = bool(self.configured_users & self._enrolled_users)
