"""Resolve Python independently for the HA harness and upcoming HA Core."""

from __future__ import annotations

import argparse
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
import json
from pathlib import Path
import random
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

CORE_RAW = "https://raw.githubusercontent.com/home-assistant/core"
PYPI_HARNESS = "https://pypi.org/pypi/pytest-homeassistant-custom-component/json"


def _retry_after(value: str | None) -> float:
    if not value:
        return 0
    try:
        if value.isascii() and value.isdigit():
            return float(value)
        return parsedate_to_datetime(value).timestamp() - time.time()
    except (TypeError, ValueError, OverflowError, OSError):
        return 0


def _read(url: str) -> bytes:
    """Retry transient metadata failures without ever printing to GitHub outputs."""
    for attempt in range(4):
        try:
            with urlopen(url, timeout=20) as response:
                return response.read()
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
            if attempt == 3:
                raise
            delay = 2 ** (attempt + 1) + random.random()
            if isinstance(error, HTTPError):
                error.close()
                if error.code not in (408, 429, 500, 502, 503, 504):
                    raise
                retry_after = _retry_after((error.headers or {}).get("Retry-After"))
                if retry_after > 60:
                    # Let CI fail instead of ignoring a long rate-limit window.
                    raise
                delay = max(delay, retry_after)
            print(f"Metadata fetch failed ({error}). Retrying in {delay:.1f}s", file=sys.stderr)
            time.sleep(delay)
    raise AssertionError("unreachable")


def _get_json(url: str) -> dict:
    return json.loads(_read(url))


def _get_text(url: str) -> str:
    return _read(url).decode("utf-8").strip()


def harness_core_version(requires_dist: list[str]) -> str:
    """Find the exact HA release selected by the published test harness."""
    versions = set()
    for requirement in requires_dist:
        match = re.match(r"^homeassistant\s*==\s*([0-9]+(?:\.[0-9]+){2})\b", requirement, re.I)
        if match:
            versions.add(match.group(1))
    if len(versions) != 1:
        raise ValueError(f"Expected exactly one pinned HA Core requirement, got {sorted(versions)}")
    return versions.pop()


def latest_harness_version() -> str:
    """Select a single published harness release for every CI job."""
    version = _get_json(PYPI_HARNESS)["info"]["version"]
    if not re.fullmatch(r"\d+(?:\.\d+){2,3}", version):
        raise ValueError(f"Unexpected HA harness release version: {version!r}")
    return version


def resolve_python(lane: str, *, harness_version: str | None = None) -> tuple[str, str]:
    if lane == "upcoming":
        ref = "dev"
    elif lane == "stable":
        harness = _get_json(
            f"https://pypi.org/pypi/pytest-homeassistant-custom-component/{harness_version}/json"
            if harness_version else PYPI_HARNESS
        )
        ref = harness_core_version(harness["info"]["requires_dist"])
    elif lane == "latest-stable":
        ref = _get_json("https://pypi.org/pypi/homeassistant/json")["info"]["version"]
        if not re.fullmatch(r"\d+\.\d+\.\d+", ref):
            raise ValueError(f"Unexpected stable HA release: {ref!r}")
    else:
        raise ValueError(f"Unknown HA lane: {lane}")

    version = _get_text(f"{CORE_RAW}/{ref}/.python-version")
    if not re.fullmatch(r"\d+\.\d+(?:\.\d+)?", version):
        raise ValueError(f"Invalid Python version from HA Core {ref}: {version!r}")
    return ref, version


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("lane", choices=("stable", "upcoming", "latest-stable", "harness-version"))
    parser.add_argument("--harness-version")
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args()
    if args.lane == "harness-version":
        print(latest_harness_version(), end="")
        return
    ref, python_version = resolve_python(args.lane, harness_version=args.harness_version)
    if args.github_output:
        with args.github_output.open("a", encoding="utf-8") as output:
            output.write(f"{args.lane}-python={python_version}\n{args.lane}-core={ref}\n")
    print(f"Home Assistant {args.lane}: Core {ref}; Python {python_version}", file=sys.stderr)
    print(python_version, end="")


if __name__ == "__main__":
    main()
