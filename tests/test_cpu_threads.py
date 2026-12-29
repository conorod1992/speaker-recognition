"""The process-wide Torch thread override is opt-in and startup-only."""
from types import SimpleNamespace
import sys

import pytest
from typer.testing import CliRunner

from speaker_recognition import __main__ as service
from speaker_recognition.models import Config


@pytest.mark.parametrize(
    "env,arguments,expected",
    [("", [], []), ("0", [], []), ("2", [], [2]), ("2", ["--cpu-threads", "4"], [4])],
)
def test_thread_override_precedes_server_start(monkeypatch, env, arguments, expected):
    from speaker_recognition import api
    from speaker_recognition.shadow import shadow_service

    calls = []
    monkeypatch.setattr(service, "config", Config())
    monkeypatch.setattr(service, "configure_logging", lambda _: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=calls.append))
    monkeypatch.setattr(shadow_service, "configure", lambda _: calls.append("configure"))
    monkeypatch.setattr(service.uvicorn, "run", lambda app, **kwargs: calls.append(app))
    monkeypatch.setenv("CPU_THREADS", env)
    result = CliRunner().invoke(service.cli, arguments)
    assert result.exit_code == 0, result.output
    assert calls == [*expected, "configure", api.app]


@pytest.mark.parametrize("value", ["-1", "65", "1.5"])
def test_invalid_cpu_threads_rejected_before_startup(value):
    result = CliRunner().invoke(service.cli, ["--cpu-threads", value])
    assert result.exit_code == 2
