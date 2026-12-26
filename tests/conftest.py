"""Pytest configuration for speaker recognition tests."""

from tempfile import TemporaryDirectory

import pytest


def pytest_configure(config):
    """Isolate the module-level recognizer before test collection imports it."""
    from speaker_recognition.models import config as backend_config

    scratch = TemporaryDirectory(prefix="speaker-test-profiles-")
    config.add_cleanup(scratch.cleanup)
    backend_config.embeddings_directory = scratch.name


@pytest.fixture(scope="session")
def event_loop_policy():
    """Configure event loop policy for tests."""
    import asyncio

    return asyncio.get_event_loop_policy()
