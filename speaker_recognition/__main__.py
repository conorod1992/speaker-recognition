"""Main entry point for speaker recognition service."""

import logging
import os
import warnings
from typing import Literal

import typer
import uvicorn
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=UserWarning, module="webrtcvad")

from speaker_recognition.const import (  # noqa: E402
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
    DEFAULT_SHADOW_ENGINE,
    ENV_ACCESS_LOG,
    ENV_ALLOW_INSECURE_REMOTE,
    ENV_API_TOKEN,
    ENV_CPU_THREADS,
    ENV_EMBEDDINGS_DIR,
    ENV_HOST,
    ENV_LOG_LEVEL,
    ENV_MODEL_CACHE_DIR,
    ENV_PORT,
    ENV_PRIMARY_ENGINE,
    ENV_RECOGNITION_GRACE_MS,
    ENV_SHADOW_ENGINE,
    MAX_CPU_THREADS,
    MAX_RECOGNITION_GRACE_MS,
)
from speaker_recognition.logging_config import configure_logging  # noqa: E402
from speaker_recognition.models import config  # noqa: E402

load_dotenv()
cli = typer.Typer(name="speaker-recognition", help="Speaker Recognition Service")

_LOGGER = logging.getLogger(__name__)


@cli.command()
def serve(
    host: str = typer.Option(
        DEFAULT_HOST,
        "--host",
        "-h",
        help="Host to bind the server to",
        envvar=ENV_HOST,
    ),
    port: int = typer.Option(
        DEFAULT_PORT,
        "--port",
        "-p",
        help="Port to bind the server to",
        envvar=ENV_PORT,
    ),
    log_level: str = typer.Option(
        DEFAULT_LOG_LEVEL,
        "--log-level",
        "-l",
        help="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
        envvar=ENV_LOG_LEVEL,
    ),
    access_log: bool = typer.Option(
        DEFAULT_ACCESS_LOG,
        "--access-log/--no-access-log",
        help="Enable or disable access logging",
        envvar=ENV_ACCESS_LOG,
    ),
    cpu_threads: int = typer.Option(
        DEFAULT_CPU_THREADS,
        "--cpu-threads",
        min=0,
        max=MAX_CPU_THREADS,
        help="CPU threads per operation. Zero preserves runtime and environment defaults.",
        envvar=ENV_CPU_THREADS,
    ),
    recognition_grace_ms: int = typer.Option(
        DEFAULT_RECOGNITION_GRACE_MS,
        "--recognition-grace-ms",
        min=0,
        max=MAX_RECOGNITION_GRACE_MS,
        help="Maximum wait for one overlapping live request, in milliseconds.",
        envvar=ENV_RECOGNITION_GRACE_MS,
    ),
    embeddings_dir: str = typer.Option(
        DEFAULT_EMBEDDINGS_DIR,
        "--embeddings-dir",
        "-e",
        help="Directory to store voice embeddings",
        envvar=ENV_EMBEDDINGS_DIR,
    ),
    model_cache_dir: str = typer.Option(
        DEFAULT_MODEL_CACHE_DIR,
        "--model-cache-dir",
        help="Directory used to persist optional downloaded model files",
        envvar=ENV_MODEL_CACHE_DIR,
    ),
    primary_engine: Literal["resemblyzer", "campplus"] = typer.Option(
        DEFAULT_ENGINE_ID,
        "--primary-engine",
        help="Authoritative model. Changing it requires separate profiles.",
        envvar=ENV_PRIMARY_ENGINE,
    ),
    shadow_engine: Literal["none", "ecapa_tdnn", "campplus"] = typer.Option(
        DEFAULT_SHADOW_ENGINE,
        "--shadow-engine",
        help="Optional experimental model for comparison only",
        envvar=ENV_SHADOW_ENGINE,
    ),
    api_token: str = typer.Option(
        DEFAULT_API_TOKEN,
        "--api-token",
        help="Bearer token required for non-loopback API clients",
        envvar=ENV_API_TOKEN,
        show_default=False,
    ),
    allow_insecure_remote: bool = typer.Option(
        DEFAULT_ALLOW_INSECURE_REMOTE,
        "--allow-insecure-remote/--no-allow-insecure-remote",
        help="Explicitly permit unauthenticated non-loopback API clients",
        envvar=ENV_ALLOW_INSECURE_REMOTE,
    ),
) -> None:
    """Start the Speaker Recognition Service."""

    config.host = host
    config.port = port
    config.log_level = log_level.upper()
    config.access_log = access_log
    config.cpu_threads = cpu_threads
    config.recognition_grace_ms = recognition_grace_ms
    config.embeddings_directory = embeddings_dir
    config.model_cache_directory = model_cache_dir
    if primary_engine == shadow_engine:
        raise typer.BadParameter("Select different primary and shadow engines")
    config.primary_engine = primary_engine
    config.shadow_engine = shadow_engine
    config.api_token = api_token
    config.allow_insecure_remote = allow_insecure_remote

    configure_logging(config.log_level)

    # Native pools read the environment when NumPy, SciPy or Torch is imported.
    # Keep these imports below the override and out of the CLI import path.
    if config.cpu_threads:
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[variable] = str(config.cpu_threads)
        if config.primary_engine == DEFAULT_ENGINE_ID or config.shadow_engine == "ecapa_tdnn":
            import torch

            torch.set_num_threads(config.cpu_threads)
        _LOGGER.info("CPU threads per operation: %d", config.cpu_threads)

    # Importing the service initializes the engine and recovers its journal.
    # Resolve CLI/environment options first so ./embeddings is never opened
    # when the user chose another directory (or only requested --help).
    from speaker_recognition.api import app
    from speaker_recognition.shadow import shadow_service

    shadow_service.configure(config)

    _LOGGER.info("Starting Speaker Recognition Service...")
    _LOGGER.info("Host: %s", config.host)
    _LOGGER.info("Port: %s", config.port)
    _LOGGER.info("Log Level: %s", config.log_level)
    _LOGGER.info("Embeddings Directory: %s", config.embeddings_directory)
    _LOGGER.info("Model Cache Directory: %s", config.model_cache_directory)
    _LOGGER.info("Primary speaker engine: %s", config.primary_engine)
    _LOGGER.info(
        "Experimental shadow engine: %s",
        shadow_service.engine_name or "disabled",
    )
    _LOGGER.info(
        "Remote API authentication: %s",
        "disabled by explicit override"
        if config.allow_insecure_remote
        else (
            "bearer token configured"
            if config.api_token
            else "trusted local hosts only"
        ),
    )

    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_level=config.log_level.lower(),
        access_log=config.access_log,
        log_config=None,
    )


def main() -> None:
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
