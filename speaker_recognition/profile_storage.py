"""Single-writer, crash-recoverable commit for a set of profile archives."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
from typing import BinaryIO, Callable

_LOGGER = logging.getLogger(__name__)
_JOURNAL = ".speaker-transaction.json"


def _flush(directory: Path) -> None:
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def discard_staging(directory: Path) -> None:
    """Remove only our own abandoned scratch files after journal recovery."""
    pending = (directory / _JOURNAL).with_suffix(".tmp")
    for path in [pending, *directory.glob("*_profile.txn")]:
        if path != pending and not re.fullmatch(r"[a-f0-9]{64}_profile[.]txn", path.name):
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError:
            _LOGGER.warning("Deferred cleanup of incomplete profile data")


def remove(target: Path, legacy: Path | None) -> None:
    """Delete fallbacks durably before removing the primary archive."""
    for suffix in (".txn", ".bak"):
        target.with_suffix(suffix).unlink(missing_ok=True)
    if legacy is not None:
        legacy.unlink(missing_ok=True)
    _flush(target.parent)
    target.unlink(missing_ok=True)
    _flush(target.parent)


def recover(directory: Path) -> None:
    """A surviving journal means roll back the entire set, including new users."""
    journal = directory / _JOURNAL
    if not journal.exists():
        return
    original = json.loads(journal.read_text(encoding="utf-8"))
    if not isinstance(original, dict) or not all(
        re.fullmatch(r"[a-f0-9]{64}_profile[.]npz", name) and type(existed) is bool
        for name, existed in original.items()
    ):
        raise ValueError("Invalid speaker profile transaction journal")
    for name, existed in original.items():
        path = directory / name
        backup = path.with_suffix(".bak")
        if not existed:
            path.unlink(missing_ok=True)
        elif backup.exists():
            backup.replace(path)
        path.with_suffix(".txn").unlink(missing_ok=True)
    _flush(directory)
    journal.unlink()
    _flush(directory)


def install(directory: Path, targets: list[Path], write: Callable[[BinaryIO, Path], None]) -> None:
    """Flush staging files before recording intent. Journal removal commits the set."""
    recover(directory)
    journal = directory / _JOURNAL
    pending = journal.with_suffix(".tmp")
    original = {target.name: target.exists() for target in targets}
    try:
        for target in targets:
            with target.with_suffix(".txn").open("wb") as stream:
                write(stream, target)
                stream.flush()
                os.fsync(stream.fileno())
            backup = target.with_suffix(".bak")
            if backup.exists():
                backup.unlink()
        with pending.open("w", encoding="utf-8") as file:
            json.dump(original, file)
            file.flush()
            os.fsync(file.fileno())
        pending.replace(journal)
        _flush(directory)
        for target in targets:
            if original[target.name]:
                target.replace(target.with_suffix(".bak"))
            target.with_suffix(".txn").replace(target)
        _flush(directory)
        journal.unlink()
    except Exception:
        recover(directory)
        raise
    finally:
        for path in [pending, *(target.with_suffix(".txn") for target in targets)]:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                _LOGGER.warning("Temporary profile cleanup deferred")
    # After the commit point, cleanup errors cannot undo the transaction.
    try:
        _flush(directory)
    except OSError:
        _LOGGER.warning("Could not confirm directory flush after profile commit")
        return
    for target in targets:
        try:
            target.with_suffix(".bak").unlink(missing_ok=True)
        except OSError:
            _LOGGER.warning("Committed profile backup cleanup deferred")
