"""Protect stable/upcoming Home Assistant interpreter selection."""

from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest

from scripts import resolve_ha_python as resolver
from scripts.resolve_ha_python import harness_core_version, latest_harness_version, resolve_python


@pytest.mark.parametrize("after", ["10", "Thu, 01 Jan 1970 00:00:10 GMT"])
def test_rate_limit_retry_honours_server_and_keeps_stdout_clean(after, capsys):
    limited = HTTPError("url", 429, "limited", {"Retry-After": after}, BytesIO())
    with patch.object(resolver, "urlopen", side_effect=[limited, BytesIO(b"3.15\n")]), \
            patch.object(resolver.time, "time", return_value=0), \
            patch.object(resolver.time, "sleep") as sleep:
        assert resolve_python("upcoming") == ("dev", "3.15")
    sleep.assert_called_once_with(10)
    assert capsys.readouterr().out == ""


def test_metadata_retries_are_bounded_and_back_off():
    with patch.object(resolver, "urlopen", side_effect=URLError("offline")) as read, \
            patch.object(resolver.time, "sleep") as sleep, pytest.raises(URLError):
        latest_harness_version()
    assert read.call_count == 4
    assert [int(call.args[0]) for call in sleep.call_args_list] == [2, 4, 8]


@pytest.mark.parametrize("code", [404, 429])
def test_permanent_or_long_rate_limit_errors_propagate(code):
    error = HTTPError("url", code, "failure", {"Retry-After": "90"} if code == 429 else {}, BytesIO())
    with patch.object(resolver, "urlopen", side_effect=error), \
            patch.object(resolver.time, "sleep") as sleep, pytest.raises(HTTPError):
        latest_harness_version()
    sleep.assert_not_called()


def test_retries_json_on_503_but_does_not_retry_invalid_content():
    failed = HTTPError("url", 503, "unavailable", {}, BytesIO())
    with patch.object(resolver, "urlopen", side_effect=[failed, BytesIO(b"bad")]), \
            patch.object(resolver.time, "sleep") as sleep, pytest.raises(ValueError):
        latest_harness_version()
    sleep.assert_called_once()


def test_extracts_exact_home_assistant_pin() -> None:
    assert harness_core_version([
        "pytest>=8",
        "homeassistant==2026.10.2",
        "aiohttp>=3",
    ]) == "2026.10.2"


@pytest.mark.parametrize("requirements", [
    [],
    ["homeassistant>=2026.10.2"],
    ["homeassistant==2026.10.2", "homeassistant==2026.10.3"],
])
def test_rejects_missing_or_ambiguous_pin(requirements: list[str]) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        harness_core_version(requirements)


def test_stable_uses_pinned_core_release_python() -> None:
    with patch("scripts.resolve_ha_python._get_json", return_value={
        "info": {"requires_dist": ["homeassistant==2026.10.2"]}
    }), patch("scripts.resolve_ha_python._get_text", return_value="3.14.9") as read:
        assert resolve_python("stable") == ("2026.10.2", "3.14.9")
    assert "/2026.10.2/.python-version" in read.call_args.args[0]


def test_upcoming_uses_dev_python_without_pypi_lookup() -> None:
    with patch("scripts.resolve_ha_python._get_json") as pypi, patch(
        "scripts.resolve_ha_python._get_text", return_value="3.15"
    ) as read:
        assert resolve_python("upcoming") == ("dev", "3.15")
    pypi.assert_not_called()
    assert "/dev/.python-version" in read.call_args.args[0]


def test_latest_stable_uses_published_core_python() -> None:
    with patch("scripts.resolve_ha_python._get_json", return_value={
        "info": {"version": "2026.11.1"}
    }) as pypi, patch(
        "scripts.resolve_ha_python._get_text", return_value="3.15.0"
    ) as read:
        assert resolve_python("latest-stable") == ("2026.11.1", "3.15.0")
    assert pypi.call_args.args[0] == "https://pypi.org/pypi/homeassistant/json"
    assert "/2026.11.1/.python-version" in read.call_args.args[0]


def test_cli_writes_resolved_core_and_python(tmp_path, monkeypatch) -> None:
    from scripts.resolve_ha_python import main

    output = tmp_path / "outputs"
    monkeypatch.setattr("sys.argv", ["resolve", "latest-stable", "--github-output", str(output)])
    with patch("scripts.resolve_ha_python.resolve_python", return_value=("2026.11.1", "3.15.0")):
        main()
    assert output.read_text() == "latest-stable-python=3.15.0\nlatest-stable-core=2026.11.1\n"


def test_failed_resolution_does_not_write_outputs(tmp_path, monkeypatch) -> None:
    from scripts.resolve_ha_python import main

    output = tmp_path / "outputs"
    monkeypatch.setattr("sys.argv", ["resolve", "stable", "--github-output", str(output)])
    with patch("scripts.resolve_ha_python.resolve_python", side_effect=OSError("unavailable")):
        with pytest.raises(OSError, match="unavailable"):
            main()
    assert not output.exists()


def test_bad_python_version_fails_closed() -> None:
    with patch("scripts.resolve_ha_python._get_text", return_value="malformed"):
        with pytest.raises(ValueError, match="Invalid Python version"):
            resolve_python("upcoming")


def test_unknown_lane_fails_closed() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        resolve_python("beta")


def test_resolver_uses_versioned_harness_metadata() -> None:
    with patch("scripts.resolve_ha_python._get_json", return_value={
        "info": {"requires_dist": ["homeassistant==2026.10.2"]}
    }) as request, patch(
        "scripts.resolve_ha_python._get_text", return_value="3.14.9"
    ):
        resolve_python("stable", harness_version="0.13.373")
    assert request.call_args.args[0].endswith("/0.13.373/json")


def test_harness_release_version_is_validated() -> None:
    with patch("scripts.resolve_ha_python._get_json", return_value={
        "info": {"version": "0.13.373"}
    }):
        assert latest_harness_version() == "0.13.373"

    with patch("scripts.resolve_ha_python._get_json", return_value={
        "info": {"version": "not-a-version"}
    }):
        with pytest.raises(ValueError, match="Unexpected"):
            latest_harness_version()


def test_real_ha_workflows_pin_selected_harness() -> None:
    from pathlib import Path

    root = Path(__file__).parents[1] / ".github/workflows"
    for name in ("real-ha.yml", "real-ha-addon-bridge.yml"):
        workflow = (root / name).read_text(encoding="utf-8")
        assert "resolve_ha_python.py harness-version" in workflow
        assert "resolve_ha_python.py stable --harness-version" in workflow
        assert "pytest-homeassistant-custom-component==${{" in workflow
