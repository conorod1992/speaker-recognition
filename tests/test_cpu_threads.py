"""Configure native compute pools before the service starts."""
import os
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
    variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    for key in variables:
        monkeypatch.setenv(key, "7")

    def set_threads(count):
        assert all(os.environ[key] == str(count) for key in variables)
        calls.append(count)

    monkeypatch.setattr(service, "config", Config())
    monkeypatch.setattr(service, "configure_logging", lambda _: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=set_threads))
    monkeypatch.setattr(shadow_service, "configure", lambda _: calls.append("configure"))
    monkeypatch.setattr(service.uvicorn, "run", lambda app, **kwargs: calls.append(app))
    monkeypatch.setenv("CPU_THREADS", env)
    result = CliRunner().invoke(service.cli, arguments)
    assert result.exit_code == 0, result.output
    assert calls == [*expected, "configure", api.app]
    assert all(os.environ[key] == (str(expected[0]) if expected else "7") for key in variables)


@pytest.mark.parametrize("value", ["-1", "501", "1.5"])
def test_invalid_recognition_grace_rejected_before_startup(value):
    result = CliRunner().invoke(service.cli, ["--recognition-grace-ms", value])
    assert result.exit_code == 2


@pytest.mark.parametrize("value", ["-1", "65", "1.5"])
def test_invalid_cpu_threads_rejected_before_startup(value):
    result = CliRunner().invoke(service.cli, ["--cpu-threads", value])
    assert result.exit_code == 2
