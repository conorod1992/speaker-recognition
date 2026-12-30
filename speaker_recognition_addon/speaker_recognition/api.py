"""FastAPI application for speaker recognition service."""

from __future__ import annotations

import base64
import binascii
from ipaddress import ip_address
import logging
import os
import secrets
from threading import BoundedSemaphore, Lock
from time import perf_counter
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from speaker_recognition.const import MAX_REQUEST_BODY_BYTES
from speaker_recognition.engines import EngineLoadError, InsufficientSpeechError
from speaker_recognition.model_access import ModelAccess, PreviewBusy, PreviewQueue
from speaker_recognition.models import (
    ErrorResponse,
    EnrollmentQualityResult,
    ProfileHealthRequest,
    ProfileHealthResult,
    ProfileRecoveryRequest,
    HealthResponse,
    ProfileSyncRequest,
    ProfileSyncResult,
    RecognitionRequest,
    RecognitionResult,
    ShadowRecognitionScores,
    ShadowTrainingRequest,
    TrainingRequest,
    TrainingResult,
    config,
)
from speaker_recognition.profile_storage import RecoveryChanged
from speaker_recognition.recognizer import RevisionConflict, recognizer
from speaker_recognition.shadow import shadow_service
from speaker_recognition.warmup import WarmupStatus, warm_encoder

_LOGGER = logging.getLogger(__name__)
_RECOGNIZER_LOCK = ModelAccess()
# One active train and at most one queued retry. A burst of heavy jobs
# must not occupy every sync request worker needed by Assist or /health.
_TRAINING_SLOTS = BoundedSemaphore(2)
_TRAINING_LOCK = Lock()
_PREVIEWS = PreviewQueue()
_RECOGNITION_GRACE_SECONDS = config.recognition_grace_ms / 1000
_SHADOW_LOCK = Lock()
_WARMUP_STATUS: WarmupStatus = warm_encoder(recognizer)
# Updated under the authoritative lock; health reads it if training holds the lock.
_LAST_HEALTH_PROFILES = (
    recognizer.is_trained,
    recognizer.enrolled_users,
    recognizer.engine_id,
    recognizer.engine_name,
    recognizer.profile_revisions,
    recognizer.invalid_profile_count,
)


def _configured_trusted_local_hosts() -> set[str]:
    """Return normalized local host addresses supplied by the runtime."""
    configured = os.environ.get("TRUSTED_LOCAL_HOSTS", "172.30.32.1")
    trusted: set[str] = set()
    for value in configured.split(","):
        candidate = value.strip()
        if not candidate:
            continue
        try:
            trusted.add(str(ip_address(candidate)))
        except ValueError:
            continue
    return trusted or {"172.30.32.1"}


_TRUSTED_LOCAL_HOSTS = _configured_trusted_local_hosts()


class RequestBodyTooLarge(Exception):
    """Raised when an HTTP request exceeds the configured transport budget."""


class RequestBodyLimitMiddleware:
    """Reject oversized Content-Length and chunked HTTP request bodies."""

    def __init__(self, app: ASGIApp, max_body_size: int) -> None:
        self.app = app
        self.max_body_size = max_body_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_body_size:
                    response = JSONResponse(
                        {"detail": "Request body exceeds the 96 MiB limit"},
                        status_code=413,
                    )
                    await response(scope, receive, send)
                    return
            except ValueError:
                pass

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_size:
                    raise RequestBodyTooLarge
            return message

        try:
            await self.app(scope, limited_receive, send)
        except RequestBodyTooLarge:
            response = JSONResponse(
                {"detail": "Request body exceeds the 96 MiB limit"},
                status_code=413,
            )
            await response(scope, receive, send)


def _is_trusted_local(host: Optional[str]) -> bool:
    """Return whether a request source is local to the service/HA host."""
    if not host:
        return False
    try:
        address = ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or str(address) in _TRUSTED_LOCAL_HOSTS


def _authorization_token(authorization: Optional[str]) -> str:
    """Extract a bearer token or a token supplied via HTTP Basic credentials."""
    if not authorization:
        return ""
    if authorization.startswith("Bearer "):
        return authorization[7:]
    if not authorization.startswith("Basic "):
        return ""
    try:
        decoded = base64.b64decode(authorization[6:], validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return ""
    username, separator, password = decoded.partition(":")
    if not separator:
        return ""
    return username or password


async def require_api_access(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> None:
    """Allow trusted local callers, or require the configured token remotely."""
    client_host = request.client.host if request.client is not None else None
    if _is_trusted_local(client_host) or config.allow_insecure_remote:
        return
    expected = config.api_token.strip()
    supplied = _authorization_token(authorization)
    if expected and supplied and secrets.compare_digest(supplied, expected):
        return
    raise HTTPException(
        status_code=401,
        detail="Speaker Recognition API authentication required",
    )


app = FastAPI(
    title="Speaker Recognition Service",
    description="API for training and recognizing speakers using voice samples",
    version="3.4.1",
    dependencies=[Depends(require_api_access)],
)
app.add_middleware(RequestBodyLimitMiddleware, max_body_size=MAX_REQUEST_BODY_BYTES)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Health check endpoint, retrying only the authoritative encoder warm-up."""
    global _WARMUP_STATUS, _LAST_HEALTH_PROFILES
    acquired = _RECOGNIZER_LOCK.acquire(blocking=False)
    if acquired:
        try:
            if not _WARMUP_STATUS.ready:
                _WARMUP_STATUS = warm_encoder(recognizer)
            _LAST_HEALTH_PROFILES = (
                recognizer.is_trained,
                recognizer.enrolled_users,
                recognizer.engine_id,
                recognizer.engine_name,
                recognizer.profile_revisions,
                recognizer.invalid_profile_count,
            )
        finally:
            _RECOGNIZER_LOCK.release()
    # Keep the health endpoint responsive while training holds the model lock.
    # The last snapshot is advisory; readiness still reflects encoder warm-up.
    trained, enrolled_users, engine_id, engine_name, revisions, invalid = _LAST_HEALTH_PROFILES
    # Never wait for the experimental lock in /health. A first shadow model
    # download or shadow training run may take much longer than the container
    # health-check timeout, but it must not make the authoritative service unhealthy.
    if shadow_service.enabled:
        shadow = shadow_service.recognizer
        shadow_engine_id = shadow.engine_id
        shadow_engine_name = shadow.engine_name
        shadow_trained = shadow.is_trained
        try:
            shadow_enrolled_users = shadow.enrolled_users
        except RuntimeError:
            shadow_enrolled_users = []
    else:
        shadow_engine_id = None
        shadow_engine_name = None
        shadow_trained = False
        shadow_enrolled_users = []
    shadow_error = shadow_service.last_error
    attempts, busy = _RECOGNIZER_LOCK.live_counts()
    recovery = recognizer.recovery

    return HealthResponse(
        status="healthy" if _WARMUP_STATUS.ready and not recovery else "degraded",
        profile_recovery_required=recovery is not None,
        profile_recovery_error=recovery.error if recovery else None,
        profile_recovery_token=recovery.token if recovery else None,
        profile_recovery_files=len(recovery.files) if recovery and recovery.files else 0,
        profile_protocol=1,
        scoped_diagnostics=True,
        supports_required_samples=True,
        profiles_busy=not acquired or _TRAINING_LOCK.locked(),
        recognition_requests=attempts,
        recognition_busy_count=busy,
        profile_revisions=revisions,
        invalid_profile_count=invalid,
        shadow_profile_revisions=shadow_service.recognizer.profile_revisions if shadow_service.enabled else {},
        acceptance_thresholds=config.acceptance_thresholds,
        trained=trained,
        enrolled_users=enrolled_users,
        encoder_ready=_WARMUP_STATUS.ready,
        cpu_threads=config.cpu_threads,
        recognition_grace_ms=config.recognition_grace_ms,
        warmup_seconds=_WARMUP_STATUS.seconds,
        warmup_error=_WARMUP_STATUS.error,
        engine_id=engine_id,
        engine_name=engine_name,
        shadow_engine_id=shadow_engine_id,
        shadow_engine_name=shadow_engine_name,
        shadow_trained=shadow_trained,
        shadow_enrolled_users=shadow_enrolled_users,
        shadow_error=shadow_error,
    )


def _require_profiles() -> None:
    if getattr(recognizer, "recovery", None):
        raise HTTPException(status_code=503, detail={"code": "profile_recovery_required"})


@app.post("/profiles/recover", tags=["Training"])
def recover_profiles(request: ProfileRecoveryRequest) -> dict[str, int]:
    """Preserve the exact confirmed damaged snapshot before an explicit rebuild."""
    if not request.confirm:
        raise HTTPException(status_code=400, detail="Explicit recovery confirmation required")
    if not _RECOGNIZER_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Service is busy")
    try:
        count = recognizer.recover_profiles(request.recovery_token)
        return {"preserved_files": count}
    except RecoveryChanged as error:
        raise HTTPException(status_code=409, detail="Recovery snapshot changed") from error
    except OSError as error:
        raise HTTPException(status_code=503, detail="Could not preserve profile storage") from error
    finally:
        _RECOGNIZER_LOCK.release()


@app.get("/profiles/diagnostics", response_model=ProfileHealthResult, tags=["Training"])
def profile_diagnostics() -> ProfileHealthResult:
    """Keep the original whole-backend view available to legacy clients."""
    return _diagnostics(None)


@app.post("/profiles/diagnostics", response_model=ProfileHealthResult, tags=["Training"])
def scoped_profile_diagnostics(request: ProfileHealthRequest) -> ProfileHealthResult:
    """Restrict peers and all derived metrics to this verified roster."""
    return _diagnostics(request.profile_revisions)


def _diagnostics(scope: Optional[dict[str, str]]) -> ProfileHealthResult:
    """Snapshot briefly under lock; do all diagnostic computation after releasing it."""
    _require_profiles()
    if not _RECOGNIZER_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Profile diagnostics are temporarily busy")
    try:
        snapshot = recognizer.profile_snapshot(scope)
    except RevisionConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    finally:
        _RECOGNIZER_LOCK.release()
    result = recognizer.profile_health(snapshot)
    if scope is not None:
        result.profile_revisions = dict(scope)
    return result


@app.post("/enrollment/quality", response_model=EnrollmentQualityResult, tags=["Training"])
def enrollment_quality(request: TrainingRequest) -> EnrollmentQualityResult:
    """Bounded, on-demand advisory analysis using the authoritative engine."""
    _require_profiles()
    try:
        epoch = recognizer.sync_epoch
        with _PREVIEWS.claim(recognizer.preview_target(request)) as cancelled:
            return recognizer.enrollment_quality(
                request, access=_RECOGNIZER_LOCK, cancelled=cancelled, submitted_sync_epoch=epoch,
            )
    except PreviewBusy as error:
        raise HTTPException(status_code=503, detail="Enrollment analysis is temporarily busy") from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        _LOGGER.exception("Enrollment analysis unavailable")
        raise HTTPException(status_code=503, detail="Enrollment analysis unavailable") from error


@app.post(
    "/train",
    response_model=TrainingResult,
    responses={400: {"model": ErrorResponse}, 409: {"model": ErrorResponse},
               500: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["Training"],
)
def train(request: TrainingRequest) -> TrainingResult:
    """Train the authoritative speaker recognition model."""
    _require_profiles()
    if not _TRAINING_SLOTS.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Speaker training is temporarily busy")
    try:
        epoch = recognizer.sync_epoch
        with _TRAINING_LOCK:
            return recognizer.train(request, access=_RECOGNIZER_LOCK, submitted_sync_epoch=epoch)
    except EngineLoadError as error:
        raise HTTPException(status_code=503, detail={"code": "primary_model_unavailable"}) from error
    except ValueError as error:
        if isinstance(error, RevisionConflict):
            raise HTTPException(status_code=409, detail=str(error)) from error
        _LOGGER.warning("Training rejected the supplied recordings")
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        _LOGGER.exception("Error during training")
        raise HTTPException(
            status_code=500,
            detail="Speaker recognition training failed",
        ) from error
    finally:
        _TRAINING_SLOTS.release()


def _shadow_load_failure(error: EngineLoadError) -> HTTPException:
    """Keep local paths and download details out of health and client errors."""
    shadow_service.record_error(error)
    _LOGGER.warning("Experimental model could not load (%s)", type(error.__cause__).__name__)
    return HTTPException(status_code=503, detail="Experimental shadow model unavailable")


@app.post(
    "/shadow/train",
    response_model=TrainingResult,
    responses={409: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    tags=["Experimental"],
)
def train_shadow(request: ShadowTrainingRequest) -> TrainingResult:
    """Train the optional shadow engine without touching authoritative profiles."""
    _require_profiles()
    if not shadow_service.enabled:
        raise HTTPException(status_code=409, detail="No shadow engine is configured")
    if not _SHADOW_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Shadow engine is temporarily busy")
    try:
        # Recheck under the shadow lock. A removal that races this request
        # either comes first (the source no longer exists) or retries sync
        # after this lock is released. Never block Assist waiting for shadow.
        if request.source_revision is not None:
            user = request.voice_samples[0].user
            if recognizer.profile_revisions.get(user) != request.source_revision:
                raise RevisionConflict("The authoritative recording set has changed")
        result = shadow_service.recognizer.train(request)
        shadow_service.clear_error()
        return result
    except EngineLoadError as error:
        raise _shadow_load_failure(error) from error
    except ValueError as error:
        if isinstance(error, RevisionConflict):
            raise HTTPException(status_code=409, detail=str(error)) from error
        _LOGGER.warning("Shadow training rejected recordings")
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        shadow_service.record_error(error)
        _LOGGER.exception("Experimental shadow training failed")
        raise HTTPException(status_code=500, detail="Shadow training failed") from error
    finally:
        _SHADOW_LOCK.release()


@app.post(
    "/profiles/sync",
    response_model=ProfileSyncResult,
    responses={500: {"model": ErrorResponse}},
    tags=["Training"],
)
def sync_profiles(request: ProfileSyncRequest) -> ProfileSyncResult:
    """Remove authoritative profiles no longer present in HA configuration."""
    _require_profiles()
    try:
        with _RECOGNIZER_LOCK:
            removed_users = recognizer.sync_profiles(set(request.desired_users), request.remove_revisions)
            return ProfileSyncResult(
                enrolled_users=recognizer.enrolled_users,
                removed_users=removed_users,
            )
    except RevisionConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Exception as error:
        _LOGGER.exception("Error synchronizing speaker profiles")
        raise HTTPException(
            status_code=500,
            detail="Speaker profile synchronization failed",
        ) from error


@app.post(
    "/shadow/profiles/sync",
    response_model=ProfileSyncResult,
    responses={409: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    tags=["Experimental"],
)
def sync_shadow_profiles(request: ProfileSyncRequest) -> ProfileSyncResult:
    """Synchronize shadow profiles independently of authoritative profiles."""
    _require_profiles()
    if not shadow_service.enabled:
        raise HTTPException(status_code=409, detail="No shadow engine is configured")
    if not _SHADOW_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Shadow engine is temporarily busy")
    try:
        shadow = shadow_service.recognizer
        removed_users = shadow.sync_profiles(set(request.desired_users), request.remove_revisions)
        shadow_service.clear_error(storage_only=True)
        return ProfileSyncResult(
            enrolled_users=shadow.enrolled_users,
            removed_users=removed_users,
        )
    except RevisionConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Exception as error:
        shadow_service.record_error(error)
        _LOGGER.exception("Error synchronizing experimental shadow profiles")
        raise HTTPException(status_code=500, detail="Shadow profile sync failed") from error
    finally:
        _SHADOW_LOCK.release()


@app.post(
    "/recognize",
    response_model=RecognitionResult,
    responses={
        400: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    tags=["Recognition"],
)
def recognize(request: RecognitionRequest) -> RecognitionResult:
    """Give one overlapping turn a brief chance to finish within Assist's budget."""
    _require_profiles()
    started = perf_counter()
    if not _RECOGNIZER_LOCK.acquire_live(_RECOGNITION_GRACE_SECONDS):
        raise HTTPException(
            status_code=503,
            detail="Speaker recognition is temporarily busy",
        )

    try:
        acquired_at = perf_counter()
        try:
            result = recognizer.recognize(request)
        except EngineLoadError as error:
            raise HTTPException(status_code=503, detail={"code": "primary_model_unavailable"}) from error
        except RevisionConflict as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except InsufficientSpeechError as error:
            raise HTTPException(
                status_code=422,
                detail={"code": "insufficient_speech", "message": str(error)},
            ) from error
        except (ValueError, RuntimeError) as error:
            _LOGGER.error("Recognition error: %s", error)
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            _LOGGER.exception("Error during recognition")
            raise HTTPException(
                status_code=500,
                detail="Speaker recognition failed",
            ) from error
    finally:
        _RECOGNIZER_LOCK.release()

    result.queue_seconds = acquired_at - started
    result.processing_seconds = perf_counter() - started
    return result


@app.post(
    "/shadow/recognize",
    response_model=ShadowRecognitionScores,
    responses={409: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    tags=["Experimental"],
)
def recognize_shadow(request: RecognitionRequest) -> ShadowRecognitionScores:
    """Score audio with the shadow engine without applying an identity decision."""
    _require_profiles()
    if not shadow_service.enabled:
        raise HTTPException(status_code=409, detail="No shadow engine is configured")
    if not _SHADOW_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Shadow engine is temporarily busy")
    started = perf_counter()
    try:
        shadow = shadow_service.recognizer
        if not shadow.is_trained:
            raise HTTPException(status_code=409, detail="Shadow engine is not trained")
        scores = shadow.score(request)
        shadow_service.clear_error()
    except HTTPException:
        raise
    except EngineLoadError as error:
        raise _shadow_load_failure(error) from error
    except RevisionConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except (ValueError, RuntimeError) as error:
        _LOGGER.warning("Experimental shadow scoring failed: %s", error)
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        shadow_service.record_error(error)
        _LOGGER.exception("Experimental shadow scoring failed")
        raise HTTPException(status_code=500, detail="Shadow scoring failed") from error
    finally:
        _SHADOW_LOCK.release()
    return ShadowRecognitionScores(
        engine_id=scores.engine_id,
        candidate_user_id=scores.candidate_user_id,
        similarity=scores.similarity,
        margin=scores.margin,
        all_scores=scores.all_scores,
        preprocessing_seconds=scores.preprocessing_seconds,
        embedding_seconds=scores.embedding_seconds,
        scoring_seconds=scores.scoring_seconds,
        processing_seconds=perf_counter() - started,
    )
