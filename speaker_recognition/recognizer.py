"""Speaker recognition logic."""

from __future__ import annotations

import base64
from collections import OrderedDict, defaultdict
from contextlib import nullcontext
import hashlib
from uuid import uuid4
from zipfile import BadZipFile
from zlib import error as ZlibError
import logging
from pathlib import Path
from time import monotonic, perf_counter
from threading import Event
from typing import Any, BinaryIO, ContextManager, Optional

import numpy as np
from numpy.typing import NDArray

from speaker_recognition import profile_storage
from speaker_recognition.const import CAMPPLUS_ENGINE_ID, DEFAULT_ENGINE_ID
from speaker_recognition.engines import (
    EngineLoadError, InsufficientSpeechError, SpeakerEmbeddingEngine, create_engine,
)
from speaker_recognition.model_access import PreviewBusy
from speaker_recognition.models import (
    AudioInput,
    CAMPPLUS_DEFAULTS,
    Config,
    EnrollmentQualityResult,
    EnrollmentSampleQuality,
    ProfileHealth,
    ProfileHealthResult,
    ProfileSampleSeparation,
    RecognitionRequest,
    RecognitionResult,
    RecognitionScores,
    TrainingRequest,
    TrainingResult,
    config,
)

_LOGGER = logging.getLogger(__name__)
MIN_PROFILE_SAMPLES = 3
MIN_ACCEPTED_SIMILARITY = 0.55
MIN_ACCEPTED_MARGIN = 0.05
PROFILE_SAMPLE_WEIGHT = 0.5
OUTLIER_MIN_GAP = 0.10
PROFILE_SCHEMA_VERSION = 2
LEGACY_PROFILE_SCHEMA_VERSION = 1


_INVALID_ARCHIVE = (OSError, EOFError, AttributeError, RuntimeError, BadZipFile, ZlibError, ValueError, KeyError, TypeError, OverflowError, IndexError)


class RevisionConflict(ValueError):
    """A saved profile changed since the caller observed it."""


class _InferenceTiming:
    """Local to one inference. Never stored in a profile or the preview cache."""

    def __init__(self) -> None:
        self.preprocessing_seconds = 0.0
        self.embedding_seconds = 0.0


class SpeakerRecognizer:
    """Handle speaker recognition operations independently of embedding engine."""

    def __init__(
        self,
        config: Config,
        engine: Optional[SpeakerEmbeddingEngine] = None,
        *,
        strict_recovery: bool = False,
    ) -> None:
        """Initialize the speaker recognizer."""
        self._engine = engine or create_engine(
            config.primary_engine,
            model_cache_directory=config.model_cache_directory,
            cpu_threads=config.cpu_threads,
        )
        self._strict_recovery = strict_recovery
        self._reference_embeddings: dict[str, NDArray[np.float32]] = {}
        self._sample_embeddings: dict[str, NDArray[np.float32]] = {}
        self._preview_embeddings: OrderedDict[str, tuple[float, NDArray[np.float32]]] = OrderedDict()
        self._profile_epoch = 0
        self._sync_epoch = 0
        self._is_trained = False
        self._config = config
        self._embeddings_directory = config.profile_directory
        self._load_embeddings()

    @property
    def engine(self) -> SpeakerEmbeddingEngine:
        """Return the active speaker embedding engine."""
        return self._engine

    @property
    def engine_id(self) -> str:
        """Return the stable ID of the active embedding engine."""
        return self._engine.info.engine_id

    @property
    def engine_name(self) -> str:
        """Return the human-readable active embedding engine name."""
        return self._engine.info.display_name

    @property
    def _encoder(self) -> Any:
        """Expose the Resemblyzer encoder for compatibility with older tests/tools."""
        encoder = getattr(self._engine, "encoder", None)
        if encoder is None:
            raise AttributeError("Active embedding engine does not expose an encoder")
        return encoder

    @_encoder.setter
    def _encoder(self, value: Any) -> None:
        if not hasattr(self._engine, "encoder"):
            raise AttributeError("Active embedding engine does not expose an encoder")
        setattr(self._engine, "encoder", value)

    @property
    def is_trained(self) -> bool:
        """Check if the model is trained."""
        return self._is_trained

    @property
    def enrolled_users(self) -> list[str]:
        """Return user IDs with usable persisted reference profiles."""
        return sorted(self._reference_embeddings)

    @property
    def embeddings_directory(self) -> Path:
        """Get the embeddings directory."""
        return self._embeddings_directory

    @embeddings_directory.setter
    def embeddings_directory(self, value: str) -> None:
        """Set the embeddings directory."""
        self._config.embeddings_directory = value
        self._embeddings_directory = self._config.profile_directory
        self._load_embeddings()

    def _profile_engine_id(self, profile: Any, schema_version: int) -> str:
        """Return the profile engine, treating schema v1 as Resemblyzer."""
        if schema_version == LEGACY_PROFILE_SCHEMA_VERSION:
            return DEFAULT_ENGINE_ID
        if schema_version != PROFILE_SCHEMA_VERSION:
            raise ValueError("unsupported profile schema version")
        engine_id = str(profile["engine_id"].item())
        if not engine_id:
            raise ValueError("profile contains no embedding engine ID")
        return engine_id

    @property
    def profile_revisions(self) -> dict[str, str]:
        """Opaque committed IDs, never derived from HA user names alone."""
        return dict(self._revisions)

    @property
    def sync_epoch(self) -> int:
        """Invalidate requests queued before a removal, even for an absent voice."""
        return self._sync_epoch

    def _load_profile(self, path: Path, dimension: Optional[int]) -> Optional[int]:
        with np.load(path, allow_pickle=False) as profile:
            version = int(profile["schema_version"].item())
            if self._profile_engine_id(profile, version) != self.engine_id:
                return dimension
            user_id = str(profile["user_id"].item())
            if not user_id or self._profile_path(user_id) != path.with_suffix(".npz"):
                raise ValueError("Invalid profile identity")
            embedding = self._normalize_embedding(profile["centroid"])
            if dimension is not None and embedding.size != dimension:
                raise ValueError("Incompatible embedding dimension")
            samples = np.asarray(profile["sample_embeddings"])
            if samples.ndim != 2 or not samples.shape[0] or samples.shape[1] != embedding.size:
                raise ValueError("Invalid sample shape")
            normalized = np.stack([self._normalize_embedding(row) for row in samples])
            if "sample_numbers" in profile:
                stored = profile["sample_numbers"]
                if (stored.shape != (len(normalized),) or stored.dtype.kind not in "iu"
                        or np.any(stored < 1) or np.any(stored[1:] <= stored[:-1])):
                    raise ValueError("Invalid sample numbering")
                numbers = tuple(int(index) for index in stored)
            else:
                # Legacy archives only know retained sample ordinals.
                numbers = ()
            revision = (str(profile["revision"].item()) if "revision" in profile
                        else hashlib.sha256(path.read_bytes()).hexdigest())
            if not revision:
                raise ValueError("Missing profile revision")
            digest = str(profile["request_digest"].item()) if "request_digest" in profile else ""
            receipt = TrainingResult.model_validate_json(str(profile["receipt"].item())) if digest else None
            if receipt and receipt.profile_revisions != {user_id: revision}:
                raise ValueError("Invalid transaction receipt")
        if path.suffix == ".bak":
            path.replace(path.with_suffix(".npz"))
            _LOGGER.warning("Recovered speaker profile from backup")
        self._reference_embeddings[user_id] = embedding
        self._sample_embeddings[user_id] = normalized
        if numbers:
            self._sample_numbers[user_id] = numbers
        self._revisions[user_id] = revision
        if receipt is not None:
            self._receipts[user_id] = (digest, receipt)
        return int(embedding.size)

    def _load_embeddings(self) -> None:
        """Recover interrupted updates, then validate each archive independently."""
        self._profile_epoch += 1
        self._preview_embeddings.clear()
        self._reference_embeddings = {}
        self._sample_embeddings = {}
        self._sample_numbers: dict[str, tuple[int, ...]] = {}
        self._revisions: dict[str, str] = {}
        self._receipts: dict[str, tuple[str, TrainingResult]] = {}
        self.invalid_profile_count = 0
        self.recovery: Optional[profile_storage.Recovery] = None
        self._is_trained = False
        directory = self._embeddings_directory
        if not directory.is_dir():
            return
        try:
            profile_storage.recover(directory)
        except (OSError, ValueError, RecursionError) as error:
            if self._strict_recovery:
                raise
            self.recovery = profile_storage.Recovery.inspect(directory, self.engine_id == DEFAULT_ENGINE_ID)
            _LOGGER.error("Profile journal recovery failed (%s). Recognition is paused.", type(error).__name__)
            return
        profile_storage.discard_staging(directory)
        dimension = getattr(self._engine, "embedding_dimension", None)
        targets = set(directory.glob("*_profile.npz"))
        targets.update(path.with_suffix(".npz") for path in directory.glob("*_profile.bak"))
        for target in sorted(targets):
            for path in (target, target.with_suffix(".bak")):
                if not path.exists():
                    continue
                try:
                    dimension = self._load_profile(path, dimension)
                    break
                except _INVALID_ARCHIVE as error:
                    _LOGGER.warning("Unreadable speaker profile (%s)", type(error).__name__)
            else:
                self.invalid_profile_count += 1

        if self.engine_id == DEFAULT_ENGINE_ID:
            for path in directory.glob("*_embedding.npy"):
                user_id = path.name[: -len("_embedding.npy")]
                if not user_id or user_id in self._reference_embeddings:
                    continue
                try:
                    embedding = self._normalize_embedding(np.load(path, allow_pickle=False))
                    if dimension is not None and embedding.size != dimension:
                        raise ValueError("Incompatible legacy embedding dimension")
                    revision = hashlib.sha256(path.read_bytes()).hexdigest()
                    self._reference_embeddings[user_id] = embedding
                    self._revisions[user_id] = revision
                    dimension = embedding.size
                except _INVALID_ARCHIVE as error:
                    self.invalid_profile_count += 1
                    _LOGGER.warning("Unreadable legacy speaker profile (%s)", type(error).__name__)
        self._is_trained = bool(self._reference_embeddings)
        if self._is_trained:
            _LOGGER.info(
                "Loaded saved %s embeddings for %d users from %s",
                self.engine_name,
                len(self._reference_embeddings),
                self._embeddings_directory,
            )

    def recover_profiles(self, token: str) -> int:
        """Quarantine the confirmed damaged snapshot, leaving an empty active roster."""
        recovery = self.recovery
        if not recovery or token != recovery.token:
            raise profile_storage.RecoveryChanged
        directory = self._embeddings_directory
        legacy = self.engine_id == DEFAULT_ENGINE_ID
        try:
            count = recovery.quarantine(directory, legacy, token)
        except (OSError, profile_storage.RecoveryChanged):
            self.recovery = profile_storage.Recovery.inspect(directory, legacy)
            raise
        self._sync_epoch += 1
        self._load_embeddings()
        return count

    def _ensure_profiles_available(self) -> None:
        if self.recovery:
            raise RuntimeError("Profile journal recovery required")

    @staticmethod
    def _validate_embedding(embedding: NDArray[np.generic]) -> NDArray[np.float32]:
        """Return an embedding after rejecting invalid encoder output."""
        value = np.asarray(embedding, dtype=np.float32)
        if value.ndim != 1 or value.size == 0 or not np.isfinite(value).all():
            raise ValueError("embedding must be a finite, one-dimensional array")
        norm = float(np.linalg.norm(value))
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValueError("embedding must have a non-zero norm")
        return value

    @classmethod
    def _normalize_embedding(
        cls, embedding: NDArray[np.generic]
    ) -> NDArray[np.float32]:
        """Validate and L2-normalize an embedding."""
        value = cls._validate_embedding(embedding)
        return value / float(np.linalg.norm(value))

    @classmethod
    def _profile_diagnostics(
        cls, sample_embeddings: NDArray[np.float32]
    ) -> tuple[float, list[int]]:
        """Return enrollment consistency and one-based outlier sample indexes."""
        normalized = np.stack(
            [cls._normalize_embedding(sample) for sample in sample_embeddings]
        ).astype(np.float32, copy=False)
        sample_count = normalized.shape[0]
        if sample_count < 2:
            return 1.0, []

        similarities = normalized @ normalized.T
        upper = similarities[np.triu_indices(sample_count, k=1)]
        consistency = float(np.mean(upper))
        peer_scores = (similarities.sum(axis=1) - 1.0) / (sample_count - 1)
        median = float(np.median(peer_scores))
        mad = float(np.median(np.abs(peer_scores - median)))
        cutoff = median - max(OUTLIER_MIN_GAP, 2.0 * mad)
        outliers = [
            index + 1
            for index, score in enumerate(peer_scores)
            if float(score) < cutoff
        ]
        return consistency, outliers

    @staticmethod
    def _profile_score(
        centroid: NDArray[np.float32],
        sample_embeddings: NDArray[np.float32],
        chunk_embedding: NDArray[np.float32],
    ) -> float:
        """Combine centroid similarity with the strongest enrollment examples."""
        centroid_score = float(np.dot(centroid, chunk_embedding))
        if sample_embeddings.shape[0] < 2:
            return centroid_score
        sample_scores = sample_embeddings @ chunk_embedding
        strongest_count = min(2, sample_scores.size)
        strongest = np.partition(sample_scores, -strongest_count)[-strongest_count:]
        sample_score = float(np.mean(strongest))
        return (
            (1.0 - PROFILE_SAMPLE_WEIGHT) * centroid_score
            + PROFILE_SAMPLE_WEIGHT * sample_score
        )

    def profile_snapshot(self, scope: Optional[dict[str, str]] = None) -> tuple[
        dict[str, NDArray[np.float32]], dict[str, NDArray[np.float32]], dict[str, tuple[int, ...]]
    ]:
        """Copy immutable diagnostic inputs while the API holds its short lock."""
        if scope is not None and any(
            self._revisions.get(user) != version or user not in self._reference_embeddings
            for user, version in scope.items()
        ):
            raise RevisionConflict("Diagnostic roster has changed")
        users = self._reference_embeddings.keys() if scope is None else scope.keys()
        return (
            {user: self._reference_embeddings[user].copy() for user in users},
            {user: self._sample_embeddings[user].copy() for user in users
             if isinstance(self._sample_embeddings.get(user), np.ndarray)},
            {user: self._sample_numbers[user] for user in users if user in self._sample_numbers},
        )

    @classmethod
    def _peer_score(cls, samples: NDArray[np.float32], index: int) -> float:
        """Score one normalized take without letting it match itself."""
        peers = np.delete(samples, index, axis=0)
        try:
            centroid = cls._normalize_embedding(peers.mean(axis=0))
        except ValueError:
            return -1.0  # Opposing vectors cannot form a usable profile.
        return cls._profile_score(centroid, peers, samples[index])

    def profile_health(
        self, snapshot: tuple[dict[str, NDArray[np.float32]], dict[str, NDArray[np.float32]], dict[str, tuple[int, ...]]]
    ) -> ProfileHealthResult:
        """Compute cross-profile diagnostics without inference or derived persistence.

        CAM++ uses held-out samples and the model's default operating point.
        All warnings are advisory. No recognition policy or profile is changed.
        """
        references, samples, sample_numbers = snapshot
        normalized: dict[str, NDArray[np.float32]] = {}
        dimension: Optional[int] = None
        for user in sorted(references):
            try:
                value = self._normalize_embedding(references[user])
                if dimension is not None and value.size != dimension:
                    continue
                dimension = value.size
                normalized[user] = value
            except ValueError:
                continue
        users = list(normalized)
        if not users:
            return ProfileHealthResult(engine_id=self.engine_id, profiles=[])
        centers = np.stack(list(normalized.values()))
        similarities = np.clip(centers @ centers.T, -1.0, 1.0)
        campplus = self.engine_id == CAMPPLUS_ENGINE_ID
        comparison_samples: dict[str, NDArray[np.float32]] = {}
        positions_by_user: dict[str, list[int]] = {}
        profiles: list[ProfileHealth] = []
        for user in users:
            valid: list[NDArray[np.float32]] = []
            indexes: list[int] = []
            raw = samples.get(user)
            incomplete = raw is None or raw.ndim != 2 or raw.shape[1] != dimension
            if not incomplete and raw is not None:
                for index, sample in enumerate(raw, 1):
                    try:
                        valid.append(self._normalize_embedding(sample))
                        positions = sample_numbers.get(user, ())
                        indexes.append(positions[index - 1] if index <= len(positions) else index)
                    except ValueError:
                        incomplete = True
            consistency = None
            if valid:
                matrix = np.stack(valid)
                comparison_samples[user] = matrix
                positions_by_user[user] = indexes
                if len(valid) >= 2:
                    consistency = self._profile_diagnostics(matrix)[0]
            profiles.append(ProfileHealth(
                user_id=user, sample_count=len(valid), internal_consistency=consistency,
                sample_data_incomplete=incomplete or not valid,
                original_sample_numbers=user in sample_numbers,
            ))
        for position, health in enumerate(profiles):
            user = health.user_id
            if len(users) > 1:
                competitor = min(
                    (index for index in range(len(users)) if index != position),
                    key=lambda index: (-float(similarities[position, index]), users[index]),
                )
                similarity = float(similarities[position, competitor])
                health.nearest_user_id = users[competitor]
                health.nearest_similarity = similarity
                health.separation = 1.0 - similarity
                if campplus:
                    health.low_separation = health.separation <= CAMPPLUS_DEFAULTS.min_margin
                    minimum, lead = CAMPPLUS_DEFAULTS.min_similarity, CAMPPLUS_DEFAULTS.min_margin
                else:
                    health.low_separation = health.separation < 0.10
                    minimum, lead = 0.80, 0.05
                own = comparison_samples.get(user)
                if own is None or (campplus and len(own) < 2):
                    continue
                for offset, sample in enumerate(own):
                    index = positions_by_user[user][offset]
                    scores = np.clip(centers @ sample, -1.0, 1.0)
                    if campplus:
                        scores[position] = self._peer_score(own, offset)
                        for i, name in enumerate(users):
                            if i != position and name in comparison_samples:
                                scores[i] = self._profile_score(centers[i], comparison_samples[name], sample)
                    other = min(
                        (i for i in range(len(users)) if i != position),
                        key=lambda i: (-float(scores[i]), users[i]),
                    )
                    gap = float(scores[position] - scores[other])
                    if float(scores[other]) >= minimum and gap <= lead:
                        if campplus and other == competitor:
                            health.low_separation = True
                        health.sample_warnings.append(ProfileSampleSeparation(
                            sample_index=index, competing_user_id=users[other],
                            competing_similarity=float(scores[other]), separation=gap,
                        ))
        return ProfileHealthResult(engine_id=self.engine_id, profiles=profiles)

    def _profile_path(self, user_id: str) -> Path:
        """Return a filesystem-safe stable profile path for a user."""
        digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
        return self._embeddings_directory / f"{digest}_profile.npz"

    def _persist_profiles_transactionally(
        self,
        profiles: dict[str, tuple[NDArray[np.float32], NDArray[np.float32]]],
        result: Optional[TrainingResult] = None,
        request_digest: str = "",
    ) -> None:
        targets = {self._profile_path(user): user for user in profiles}
        revisions = result.profile_revisions if result else {user: uuid4().hex for user in profiles}

        numbers: dict[str, tuple[int, ...]] = {}
        for user, (_, samples) in profiles.items():
            omitted = set() if result is None else set(
                result.outlier_samples.get(user, []) + result.failed_samples.get(user, [])
                + result.duplicate_samples.get(user, [])
            )
            numbers[user] = tuple(i for i in range(1, len(samples) + len(omitted) + 1) if i not in omitted)

        def write(stream: BinaryIO, path: Path) -> None:
            user = targets[path]
            centroid, samples = profiles[user]
            np.savez(
                stream,
                schema_version=np.array(PROFILE_SCHEMA_VERSION, dtype=np.int16),
                engine_id=np.array(self.engine_id),
                user_id=np.array(user),
                centroid=centroid,
                sample_embeddings=samples,
                sample_numbers=np.array(numbers[user], dtype=np.int32),
                revision=np.array(revisions[user]),
                request_digest=np.array(request_digest),
                receipt=np.array(result.model_dump_json() if request_digest and result else ""),
            )

        profile_storage.install(self._embeddings_directory, list(targets), write)
        self._revisions.update(revisions)
        self._sample_numbers.update(numbers)
        for user in profiles:
            self._receipts.pop(user, None)
            if result and request_digest:
                self._receipts[user] = (request_digest, result.model_copy(deep=True))
        if self.engine_id == DEFAULT_ENGINE_ID:
            for user_id in profiles:
                legacy_name = f"{user_id}_embedding.npy"
                if Path(legacy_name).name == legacy_name:
                    legacy = self._embeddings_directory / legacy_name
                    try:
                        legacy.unlink(missing_ok=True)
                    except OSError:
                        _LOGGER.warning("Committed legacy profile cleanup deferred")

    def sync_profiles(
        self, desired_users: set[str], remove_revisions: Optional[dict[str, str]] = None
    ) -> list[str]:
        """Optionally scope deletion to explicitly named, unchanged revisions."""
        self._ensure_profiles_available()
        obsolete = set(self._reference_embeddings) - desired_users
        if remove_revisions is not None:
            obsolete.intersection_update(remove_revisions)
            if any(self._revisions[user] != remove_revisions[user] for user in obsolete):
                raise RevisionConflict("Profile changed before removal")
        if remove_revisions is None or remove_revisions:
            # A pending create can have an empty committed roster. A removal
            # targeting that roster must still fence off the pending writer.
            self._sync_epoch += 1
            self._profile_epoch += 1
            self._preview_embeddings.clear()
        removed: list[str] = []
        for user_id in sorted(obsolete):
            path = self._profile_path(user_id)
            legacy_name = f"{user_id}_embedding.npy"
            legacy = None
            if self.engine_id == DEFAULT_ENGINE_ID and Path(legacy_name).name == legacy_name:
                legacy = self._embeddings_directory / legacy_name
            profile_storage.remove(path, legacy)
            self._reference_embeddings.pop(user_id, None)
            self._sample_embeddings.pop(user_id, None)
            self._sample_numbers.pop(user_id, None)
            self._revisions.pop(user_id, None)
            self._receipts.pop(user_id, None)
            removed.append(user_id)
        self._is_trained = bool(self._reference_embeddings)
        return removed

    def process_audio_input(self, audio_input: AudioInput) -> NDArray[np.float32]:
        """Prepare audio using the active embedding engine."""
        return self._engine.prepare_audio(audio_input)

    def _embed_audio(
        self, audio_input: AudioInput, timing: Optional[_InferenceTiming] = None
    ) -> NDArray[np.float32]:
        """Return a validated embedding from the active engine."""
        started = perf_counter()
        waveform = self.process_audio_input(audio_input)
        prepared = perf_counter()
        result = self._validate_embedding(
            np.asarray(self._engine.embed_prepared(waveform), dtype=np.float32)
        )
        if timing is not None:
            timing.preprocessing_seconds = prepared - started
            timing.embedding_seconds = perf_counter() - prepared
        return result

    def _preview_key(self, audio: AudioInput) -> str:
        """Compare decoded mono PCM, even when base64 padding or whitespace differs."""
        digest = hashlib.sha256(f"{self.engine_id}:{audio.sample_rate}:".encode())
        digest.update(base64.b64decode(audio.audio_data))
        return digest.hexdigest()

    def _staged_embedding(
        self, audio: AudioInput, key: str, *, preview: bool = False
    ) -> NDArray[np.float32]:
        """Reuse only successful preview embeddings, bounded to 48 for 15 minutes.

        Recognition never consults this cache.
        """
        now = monotonic()
        for expired in [key for key, (created, _) in self._preview_embeddings.items() if now - created > 900]:
            self._preview_embeddings.pop(expired)
        cached = self._preview_embeddings.get(key)
        if cached is not None:
            self._preview_embeddings.move_to_end(key)
            return cached[1].copy()
        embedding = self._embed_audio(audio)
        if preview:
            self._preview_embeddings[key] = (now, embedding.copy())
            while len(self._preview_embeddings) > 48:
                self._preview_embeddings.popitem(last=False)
        return embedding

    @staticmethod
    def preview_target(request: TrainingRequest) -> str:
        """Validate a preview before allowing it to supersede an earlier job."""
        users = {sample.user for sample in request.voice_samples}
        if len(users) != 1 or len(request.voice_samples) > 12:
            raise ValueError("Quality preview requires one user and at most twelve staged samples")
        return next(iter(users))

    def enrollment_quality(
        self, request: TrainingRequest, *,
        access: ContextManager[Any] = nullcontext(),
        cancelled: Optional[Event] = None,
        submitted_sync_epoch: Optional[int] = None,
    ) -> EnrollmentQualityResult:
        """Assess each take separately without changing any committed profile."""
        self._ensure_profiles_available()
        user_id = self.preview_target(request)
        with access:
            if submitted_sync_epoch is not None and submitted_sync_epoch != self._sync_epoch:
                raise PreviewBusy
            epoch = self._profile_epoch
            reference = self._reference_embeddings.get(user_id)
            dimension = (next(iter(self._reference_embeddings.values())).size
                         if self._reference_embeddings else None)

        def check_current() -> None:
            if self._profile_epoch != epoch or (cancelled and cancelled.is_set()):
                raise PreviewBusy

        assessments = []
        embedded = []
        seen: dict[str, int] = {}
        for index, sample in enumerate(request.voice_samples, 1):
            assessment = EnrollmentSampleQuality(sample_index=index, assessment="insufficient_evidence")
            assessments.append(assessment)
            key = self._preview_key(sample.audio)
            if key in seen:
                assessment.duplicate_of = seen[key]
                continue
            seen[key] = index
            try:
                with access:
                    check_current()
                    embedding = self._normalize_embedding(
                        self._staged_embedding(sample.audio, key, preview=True)
                    )
            except InsufficientSpeechError:
                assessment.assessment = "insufficient_speech"
                continue
            embedded.append((assessment, embedding))

        consistency = None
        if embedded:
            embeddings = np.stack([embedding for _, embedding in embedded])
            if dimension is not None and embeddings.shape[1] != dimension:
                raise ValueError("Sample embedding dimensions do not match profiles")
            if len(embeddings) >= MIN_PROFILE_SAMPLES:
                consistency, outliers = self._profile_diagnostics(embeddings)
                weak_takes: set[int] = set()
                if self.engine_id == CAMPPLUS_ENGINE_ID:
                    # A known outlier must not drag down the other takes.
                    retained = [i for i in range(len(embeddings)) if i + 1 not in outliers]
                    if len(retained) >= 2:
                        peers = embeddings[retained]
                        weak_takes = {
                            original + 1 for local, original in enumerate(retained)
                            if self._peer_score(peers, local) < CAMPPLUS_DEFAULTS.min_similarity
                        }
                elif consistency < 0.5:
                    weak_takes = set(range(1, len(embedded) + 1))
                for index, (assessment, _) in enumerate(embedded, 1):
                    assessment.outlier = index in outliers
                    assessment.assessment = "inconsistent" if assessment.outlier or index in weak_takes else "good"
            if reference is not None:
                for assessment, embedding in embedded:
                    assessment.profile_similarity = float(np.dot(embedding, reference))
        with access:
            check_current()
        return EnrollmentQualityResult(
            engine_id=self.engine_id,
            consistency=consistency,
            samples=assessments,
        )

    def train(
        self, request: TrainingRequest, *, access: ContextManager[Any] = nullcontext(),
        submitted_sync_epoch: Optional[int] = None,
    ) -> TrainingResult:
        """Build all requested profiles first, then commit them as one transaction."""
        self._ensure_profiles_available()
        if not request.voice_samples:
            raise ValueError("No voice samples provided")
        self._embeddings_directory.mkdir(parents=True, exist_ok=True)
        samples_by_user = defaultdict(list)
        for sample in request.voice_samples:
            samples_by_user[sample.user].append(sample.audio)

        transaction = request.transaction
        digest = ""
        if transaction:
            user = next(iter(samples_by_user))
            serialized = request.model_dump_json(exclude=request.wire_exclusions)
            digest = hashlib.sha256(serialized.encode()).hexdigest()
            del serialized

        # Capture preconditions once. All proposals stay private while live
        # readers continue to score the last complete committed roster.
        with access:
            if submitted_sync_epoch is not None and submitted_sync_epoch != self._sync_epoch:
                raise RevisionConflict("Profiles changed while training was queued")
            if transaction:
                current = self._revisions.get(user)
                if current == transaction.operation_id:
                    receipt = self._receipts.get(user)
                    if receipt and receipt[0] == digest:
                        return receipt[1].model_copy(deep=True)
                    raise RevisionConflict("Operation ID already used for different training data")
                if current != transaction.expected_revision:
                    raise RevisionConflict("The speaker profile has changed. Refresh before retraining.")
            epoch = self._profile_epoch
            revisions = self.profile_revisions
            count = len(set(self._reference_embeddings).union(samples_by_user))
            request_dimension: Optional[int] = (
                next(iter(self._reference_embeddings.values())).size
                if self._reference_embeddings
                else getattr(self._engine, "embedding_dimension", None)
            )

        failed_samples: dict[str, list[int]] = {}
        duplicate_samples: dict[str, list[int]] = {}
        accepted_samples: dict[str, int] = {}
        rejected_samples: dict[str, int] = {}
        profile_consistency: dict[str, float] = {}
        outlier_samples: dict[str, list[int]] = {}
        proposed: dict[str, tuple[NDArray[np.float32], NDArray[np.float32]]] = {}

        for user_id, audio_inputs in samples_by_user.items():
            embeddings: list[NDArray[np.float32]] = []
            numbers: list[int] = []
            failed_samples[user_id] = []
            duplicate_samples[user_id] = []
            seen: dict[str, int] = {}
            repeated: set[int] = set()
            for sample_number, audio_input in enumerate(audio_inputs, start=1):
                try:
                    key = self._preview_key(audio_input)
                    if key in seen:
                        duplicate_samples[user_id].append(sample_number)
                        # A replacement may occur BEFORE the original clip.
                        # Require a fresh take in either position.
                        repeated.update((seen[key], sample_number))
                        continue
                    seen[key] = sample_number
                    with access:
                        # Removal clears the cache. An interrupted writer
                        # must never reuse it or republish a removed profile.
                        if self._profile_epoch != epoch:
                            raise RevisionConflict("Profiles changed during training")
                        embedding = self._staged_embedding(audio_input, key)
                    if request_dimension is not None and embedding.size != request_dimension:
                        raise ValueError("sample embedding dimensions do not match profiles")
                    request_dimension = embedding.size
                    embeddings.append(embedding)
                    numbers.append(sample_number)
                except (RevisionConflict, EngineLoadError):
                    raise
                except Exception as error:
                    failed_samples[user_id].append(sample_number)
                    _LOGGER.error(
                        "Error processing voice sample %d (%s)",
                        sample_number,
                        type(error).__name__,
                    )

            if embeddings:
                raw_embeddings = np.stack(embeddings).astype(np.float32, copy=False)
                consistency, outliers = self._profile_diagnostics(raw_embeddings)
            else:
                raw_embeddings = np.empty((0, request_dimension or 0), dtype=np.float32)
                consistency, outliers = 0.0, []

            outlier_indexes = {index - 1 for index in outliers}
            retained = [
                embedding
                for index, embedding in enumerate(embeddings)
                if index not in outlier_indexes
            ]
            accepted_samples[user_id] = len(retained)
            rejected_samples[user_id] = len(audio_inputs) - len(retained)
            profile_consistency[user_id] = consistency
            outlier_samples[user_id] = [numbers[index - 1] for index in outliers]
            ineligible = repeated.union(failed_samples[user_id], outlier_samples[user_id])
            if transaction and transaction.required_sample in ineligible:
                raise ValueError("Replacement recording was rejected. Record it again.")
            if transaction and ineligible.intersection(transaction.required_samples):
                raise ValueError("A required recording was rejected or duplicates another recording.")

            if len(retained) < MIN_PROFILE_SAMPLES:
                raise ValueError(
                    f"User {user_id} has only {len(retained)} distinct usable non-outlier samples; "
                    f"at least {MIN_PROFILE_SAMPLES} are required"
                )

            sample_embeddings = np.stack(retained).astype(np.float32, copy=False)
            normalized_samples = np.stack(
                [self._normalize_embedding(sample) for sample in sample_embeddings]
            ).astype(np.float32, copy=False)
            centroid = self._normalize_embedding(normalized_samples.mean(axis=0))
            proposed[user_id] = (centroid, normalized_samples)

        result = TrainingResult(
            status="success",
            trained_users=sorted(proposed),
            count=count,
            failed_samples=failed_samples,
            duplicate_samples=duplicate_samples,
            profile_revisions={
                user: transaction.operation_id if transaction else uuid4().hex for user in proposed
            },
            engine_id=self.engine_id,
            accepted_samples=accepted_samples,
            rejected_samples=rejected_samples,
            profile_consistency=profile_consistency,
            outlier_samples=outlier_samples,
        )
        with access:
            # The epoch also catches removal and recreation with the same ID.
            if self._profile_epoch != epoch or self._revisions != revisions:
                raise RevisionConflict("Profiles changed during training")
            self._persist_profiles_transactionally(proposed, result, digest)
            for user_id, (centroid, normalized_samples) in proposed.items():
                self._reference_embeddings[user_id] = centroid
                self._sample_embeddings[user_id] = normalized_samples
            self._is_trained = bool(self._reference_embeddings)
            self._profile_epoch += 1
        return result

    def score(self, request: RecognitionRequest) -> RecognitionScores:
        """Return raw speaker scores before applying acceptance thresholds."""
        self._ensure_profiles_available()
        # A scoped caller needs a specific signal even when a service
        # restart lost every profile. HA can then reconcile in the background.
        scope = request.profile_revisions
        if scope is not None and (
            not scope or any(self._revisions.get(user) != revision for user, revision in scope.items())
        ):
            raise RevisionConflict("Recognition roster has changed")
        if not self._is_trained or not self._reference_embeddings:
            raise RuntimeError("Model not trained")
        timing = _InferenceTiming()
        embedding = self._embed_audio(request.audio, timing)
        scoring_started = perf_counter()
        chunk_embedding = self._normalize_embedding(embedding)
        expected_dimension = next(iter(self._reference_embeddings.values())).size
        if chunk_embedding.size != expected_dimension:
            raise ValueError("Recognition embedding dimension does not match profiles")

        scores: dict[str, float] = {}
        for user_id, reference_embedding in self._reference_embeddings.items():
            if scope is not None and user_id not in scope:
                continue
            samples = self._sample_embeddings.get(user_id)
            if samples is None:
                samples = reference_embedding.reshape(1, -1)
            score = self._profile_score(reference_embedding, samples, chunk_embedding)
            scores[user_id] = min(1.0, max(-1.0, score))
        if not scores:
            raise RuntimeError("No scores calculated")

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        candidate_user_id, best_score = ranked[0]
        margin = best_score - ranked[1][1] if len(ranked) > 1 else None
        return RecognitionScores(
            engine_id=self.engine_id,
            candidate_user_id=candidate_user_id,
            similarity=best_score,
            margin=margin,
            all_scores=scores,
            preprocessing_seconds=timing.preprocessing_seconds,
            embedding_seconds=timing.embedding_seconds,
            scoring_seconds=perf_counter() - scoring_started,
        )

    def recognize(self, request: RecognitionRequest) -> RecognitionResult:
        """Recognize or reject a speaker from audio data."""
        scores = self.score(request)
        policy = request.acceptance_thresholds or self._config.acceptance_thresholds
        accepted = scores.similarity >= policy.min_similarity and (
            scores.margin is None or (scores.margin > 0 and scores.margin >= policy.min_margin)
        )
        return RecognitionResult(
            acceptance_thresholds=policy,
            engine_id=scores.engine_id,
            user_id=scores.candidate_user_id if accepted else None,
            candidate_user_id=scores.candidate_user_id,
            confidence=scores.similarity,
            similarity=scores.similarity,
            margin=scores.margin,
            accepted=accepted,
            all_scores=scores.all_scores,
            preprocessing_seconds=scores.preprocessing_seconds,
            embedding_seconds=scores.embedding_seconds,
            scoring_seconds=scores.scoring_seconds,
        )


recognizer = SpeakerRecognizer(config=config)
