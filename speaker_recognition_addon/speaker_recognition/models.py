"""Data models for speaker recognition."""

from pathlib import Path
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from speaker_recognition.const import (
    CAMPPLUS_ENGINE_ID,
    DEFAULT_ACCESS_LOG,
    DEFAULT_ALLOW_INSECURE_REMOTE,
    DEFAULT_API_TOKEN,
    DEFAULT_CPU_THREADS,
    DEFAULT_EMBEDDINGS_DIR,
    DEFAULT_ENGINE_ID,
    DEFAULT_HOST,
    DEFAULT_LOG_LEVEL,
    DEFAULT_MODEL_CACHE_DIR,
    DEFAULT_PORT,
    DEFAULT_RECOGNITION_GRACE_MS,
    MAX_AUDIO_BASE64_CHARS,
    MAX_CPU_THREADS,
    MAX_RECOGNITION_GRACE_MS,
    MAX_SAMPLE_RATE,
    MAX_TRAINING_AUDIO_BYTES,
    MAX_TRAINING_SAMPLES,
    MIN_SAMPLE_RATE,
)


class AcceptanceThresholds(BaseModel):
    """Validated authoritative policy, optionally supplied by a persisted HA entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    min_similarity: float = Field(0.55, ge=0.0, le=1.0, allow_inf_nan=False)
    min_margin: float = Field(0.05, ge=0.0, le=1.0, allow_inf_nan=False)


CAMPPLUS_DEFAULTS = AcceptanceThresholds(min_similarity=0.45, min_margin=0.05)
RESEMBLYZER_DEFAULTS = AcceptanceThresholds(min_similarity=0.55, min_margin=0.05)


class Config(BaseModel):
    """Application configuration."""

    model_config = ConfigDict(validate_assignment=True)

    acceptance_thresholds: AcceptanceThresholds = RESEMBLYZER_DEFAULTS
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    log_level: str = DEFAULT_LOG_LEVEL
    access_log: bool = DEFAULT_ACCESS_LOG
    cpu_threads: int = Field(default=DEFAULT_CPU_THREADS, strict=True, ge=0, le=MAX_CPU_THREADS)
    recognition_grace_ms: int = Field(
        default=DEFAULT_RECOGNITION_GRACE_MS, strict=True, ge=0, le=MAX_RECOGNITION_GRACE_MS
    )
    embeddings_directory: str = DEFAULT_EMBEDDINGS_DIR
    model_cache_directory: str = DEFAULT_MODEL_CACHE_DIR
    primary_engine: Literal["resemblyzer", "campplus"] = "resemblyzer"
    shadow_engine: Literal["none", "ecapa_tdnn", "campplus"] = "none"
    api_token: str = DEFAULT_API_TOKEN
    allow_insecure_remote: bool = DEFAULT_ALLOW_INSECURE_REMOTE

    @model_validator(mode="after")
    def _engine_defaults(self) -> "Config":
        if self.primary_engine == self.shadow_engine:
            raise ValueError("Select different primary and shadow engines")
        if "acceptance_thresholds" not in self.model_fields_set:
            # Do not mark the engine default as an explicit user override.
            defaults = CAMPPLUS_DEFAULTS if self.primary_engine == CAMPPLUS_ENGINE_ID else RESEMBLYZER_DEFAULTS
            object.__setattr__(self, "acceptance_thresholds", defaults)
        return self

    @property
    def profile_directory(self) -> Path:
        """Preserve the original directory layout for existing Resemblyzer profiles."""
        root = Path(self.embeddings_directory)
        if self.primary_engine != DEFAULT_ENGINE_ID:
            return root / "primary" / self.primary_engine
        return root


class AudioInput(BaseModel):
    """Audio input data model."""

    audio_data: str = Field(
        ...,
        min_length=1,
        max_length=MAX_AUDIO_BASE64_CHARS,
        description="Base64 encoded audio data",
    )
    sample_rate: int = Field(
        16000,
        ge=MIN_SAMPLE_RATE,
        le=MAX_SAMPLE_RATE,
        description="Audio sample rate in Hz",
    )


class VoiceSample(BaseModel):
    """Audio sample associated with one user."""

    user: str = Field(..., min_length=1, max_length=256, description="User identifier")
    audio: AudioInput = Field(..., description="Audio input for voice sample")

    @field_validator("user")
    @classmethod
    def validate_profile_id(cls, user: str) -> str:
        """A trainable identity must also be addressable by profile sync."""
        if not user.strip() or user != user.strip():
            raise ValueError("Invalid profile ID")
        return user


class ProfileTransaction(BaseModel):
    """Compare-and-set for a single profile. Null means create only."""

    model_config = ConfigDict(extra="forbid")
    operation_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    expected_revision: Optional[str] = Field(..., min_length=1, max_length=128)
    required_sample: Optional[int] = Field(None, strict=True, ge=1, le=MAX_TRAINING_SAMPLES)
    required_samples: list[Annotated[int, Field(strict=True, ge=1, le=MAX_TRAINING_SAMPLES)]] = Field(
        default_factory=list, max_length=MAX_TRAINING_SAMPLES,
    )


class TrainingRequest(BaseModel):
    """Training request data model."""

    # A misspelled precondition must never become an unconditional write.
    model_config = ConfigDict(extra="forbid")
    transaction: Optional[ProfileTransaction] = None
    voice_samples: list[VoiceSample] = Field(
        ...,
        min_length=1,
        max_length=MAX_TRAINING_SAMPLES,
        description="List of voice samples",
    )

    @property
    def wire_exclusions(self) -> dict[str, set[str]]:
        """Preserve old strict transaction payloads and their persisted receipts."""
        if self.transaction and not self.transaction.required_samples:
            return {"transaction": {"required_samples"}}
        return {}

    @model_validator(mode="after")
    def validate_total_audio_budget(self) -> "TrainingRequest":
        """Reject requests whose combined decoded audio can exhaust memory."""
        if self.transaction:
            if len({item.user for item in self.voice_samples}) != 1:
                raise ValueError("A versioned transaction requires exactly one speaker")
            if (self.transaction.required_sample or 0) > len(self.voice_samples):
                raise ValueError("Replacement sample is missing")
            required = self.transaction.required_samples
            if len(set(required)) != len(required) or any(i > len(self.voice_samples) for i in required):
                raise ValueError("Required recordings must have unique, valid positions")
        estimated_bytes = sum(
            (len(sample.audio.audio_data) * 3 + 3) // 4
            for sample in self.voice_samples
        )
        if estimated_bytes > MAX_TRAINING_AUDIO_BYTES:
            raise ValueError(
                "Combined training audio exceeds the 64 MiB request budget"
            )
        return self


class ShadowTrainingRequest(TrainingRequest):
    """Optional link to the authoritative revision these recordings came from."""

    source_revision: Optional[str] = Field(None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_source(self) -> "ShadowTrainingRequest":
        if self.source_revision and not self.transaction:
            raise ValueError("A source revision requires a single-profile transaction")
        return self


class TrainingResult(BaseModel):
    """Result of training operation."""

    status: str
    trained_users: list[str]
    count: int
    engine_id: str = DEFAULT_ENGINE_ID
    accepted_samples: dict[str, int] = Field(default_factory=dict)
    rejected_samples: dict[str, int] = Field(default_factory=dict)
    profile_consistency: dict[str, float] = Field(default_factory=dict)
    outlier_samples: dict[str, list[int]] = Field(default_factory=dict)
    failed_samples: dict[str, list[int]] = Field(default_factory=dict)
    duplicate_samples: dict[str, list[int]] = Field(default_factory=dict)
    profile_revisions: dict[str, str] = Field(default_factory=dict)


class EnrollmentSampleQuality(BaseModel):
    """Advisory diagnostics for one staged recording (one-based index)."""

    sample_index: int
    assessment: str
    duplicate_of: Optional[int] = None
    outlier: bool = False
    profile_similarity: Optional[float] = None


class EnrollmentQualityResult(BaseModel):
    """Read-only preview; final training remains authoritative."""

    engine_id: str = DEFAULT_ENGINE_ID
    consistency: Optional[float] = None
    samples: list[EnrollmentSampleQuality]


class ProfileSampleSeparation(BaseModel):
    """Stored sample that is close to a competing profile centroid."""

    sample_index: int
    competing_user_id: str
    competing_similarity: float
    separation: float


class ProfileHealth(BaseModel):
    """Diagnostic-only separation and internal consistency for one profile."""

    user_id: str
    sample_count: int
    internal_consistency: Optional[float] = None
    sample_data_incomplete: bool = False
    original_sample_numbers: bool = False
    nearest_user_id: Optional[str] = None
    nearest_similarity: Optional[float] = None
    separation: Optional[float] = None
    low_separation: bool = False
    sample_warnings: list[ProfileSampleSeparation] = Field(default_factory=list)


class ProfileHealthRequest(BaseModel):
    """Only compare the exact set of profiles and revisions eligible for this caller."""

    model_config = ConfigDict(extra="forbid")
    profile_revisions: dict[str, str] = Field(..., max_length=256)


class ProfileHealthResult(BaseModel):
    """Fresh diagnostics derived from stored embeddings, with no inference."""

    engine_id: str = DEFAULT_ENGINE_ID
    profiles: list[ProfileHealth]
    profile_revisions: dict[str, str] = Field(default_factory=dict)


class ProfileSyncRequest(BaseModel):
    """Desired set of persisted speaker profiles."""

    model_config = ConfigDict(extra="forbid")
    desired_users: list[str] = Field(..., max_length=256)
    # Scoped clients may only delete these exact revisions. An empty map
    # explicitly requests a read-only reconciliation.
    remove_revisions: Optional[dict[str, str]] = Field(None, max_length=256)

    @model_validator(mode="after")
    def validate_roster(self) -> "ProfileSyncRequest":
        ids = self.desired_users
        remove = self.remove_revisions or {}
        if "remove_revisions" in self.model_fields_set and self.remove_revisions is None:
            raise ValueError("Removal scope must be a mapping")
        if any(not user.strip() or user != user.strip() or len(user) > 256 for user in [*ids, *remove]):
            raise ValueError("Invalid profile ID")
        if len(set(ids)) != len(ids) or set(ids).intersection(remove):
            raise ValueError("Conflicting profile IDs")
        if any(not revision.strip() for revision in remove.values()):
            raise ValueError("Invalid profile revision")
        return self


class ProfileSyncResult(BaseModel):
    """Result of synchronizing persisted profiles."""

    enrolled_users: list[str]
    removed_users: list[str] = Field(default_factory=list)


class RecognitionRequest(BaseModel):
    """Recognition request data model."""

    model_config = ConfigDict(extra="forbid")
    acceptance_thresholds: Optional[AcceptanceThresholds] = None
    profile_revisions: Optional[dict[str, str]] = Field(None, max_length=256)

    audio: AudioInput = Field(..., description="Audio input for recognition")


class RecognitionScores(BaseModel):
    """Raw per-profile scores before the open-set acceptance policy."""

    engine_id: str = DEFAULT_ENGINE_ID
    candidate_user_id: str
    similarity: float
    margin: Optional[float] = None
    all_scores: dict[str, float]
    preprocessing_seconds: Optional[float] = None
    embedding_seconds: Optional[float] = None
    scoring_seconds: Optional[float] = None


class ShadowRecognitionScores(RecognitionScores):
    """Raw scores from a non-authoritative shadow engine."""

    processing_seconds: float


class RecognitionResult(RecognitionScores):
    """Result of recognition operation after acceptance policy."""

    acceptance_thresholds: AcceptanceThresholds = AcceptanceThresholds(min_similarity=0.55, min_margin=0.05)

    user_id: Optional[str]
    confidence: float
    accepted: bool
    processing_seconds: float = 0.0
    queue_seconds: Optional[float] = None


class DenoiseRequest(BaseModel):
    """Neural speech denoise request."""

    audio: AudioInput = Field(..., description="Mono PCM16 audio to denoise")


class DenoiseResult(BaseModel):
    """Neural speech denoise response."""

    audio_data: str = Field(..., description="Base64 encoded denoised mono PCM16")
    sample_rate: int
    processing_seconds: float
    engine: str = "rnnoise"


class ProfileRecoveryRequest(BaseModel):
    """Explicit consent for one exact damaged primary storage snapshot."""

    model_config = ConfigDict(extra="forbid")
    confirm: bool = Field(strict=True)
    recovery_token: str = Field(pattern=r"^[a-f0-9]{32}$")


class HealthResponse(BaseModel):
    """Health check response data model."""

    status: str
    acceptance_thresholds: AcceptanceThresholds = AcceptanceThresholds(min_similarity=0.55, min_margin=0.05)
    supports_acceptance_thresholds: bool = True
    profile_protocol: int = 0
    scoped_diagnostics: bool = False
    supports_required_samples: bool = False
    profiles_busy: bool = False
    recognition_requests: int = 0
    recognition_busy_count: int = 0
    profile_revisions: dict[str, str] = Field(default_factory=dict)
    shadow_profile_revisions: dict[str, str] = Field(default_factory=dict)
    invalid_profile_count: int = 0
    profile_recovery_required: bool = False
    profile_recovery_error: Optional[str] = None
    profile_recovery_token: Optional[str] = None
    profile_recovery_files: int = 0
    trained: bool = False
    enrolled_users: list[str] = Field(default_factory=list)
    encoder_ready: bool = False
    cpu_threads: int = DEFAULT_CPU_THREADS
    recognition_grace_ms: int = DEFAULT_RECOGNITION_GRACE_MS
    warmup_seconds: Optional[float] = None
    warmup_error: Optional[str] = None
    engine_id: str = DEFAULT_ENGINE_ID
    engine_name: str = "Resemblyzer"
    shadow_engine_id: Optional[str] = None
    shadow_engine_name: Optional[str] = None
    shadow_trained: bool = False
    shadow_enrolled_users: list[str] = Field(default_factory=list)
    shadow_error: Optional[str] = None


class ErrorResponse(BaseModel):
    """Error response data model."""

    error: str


config = Config()
