"""Single-writer, crash-recoverable commit for a set of profile archives."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import stat
from typing import BinaryIO, Callable, Optional
from uuid import uuid4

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


def _read_journal(journal: Path) -> dict[str, bool]:
    if journal.is_symlink() or not journal.is_file():
        raise OSError("Unsafe profile journal")

    def unique_keys(items: list[tuple[str, bool]]) -> dict[str, bool]:
        values = dict(items)
        if len(values) != len(items):
            raise ValueError("Ambiguous profile transaction journal")
        return values

    original = json.loads(journal.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(original, dict) or not all(
        re.fullmatch(r"[a-f0-9]{64}_profile[.]npz", name) and type(existed) is bool
        for name, existed in original.items()
    ):
        raise ValueError("Invalid speaker profile transaction journal")
    return original


def recover(directory: Path) -> None:
    """A surviving journal means roll back the entire set, including new users."""
    journal = directory / _JOURNAL
    if not journal.is_symlink() and not journal.exists():
        return
    original = _read_journal(journal)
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


class RecoveryChanged(ValueError):
    """An old confirmation cannot authorize changes to a different snapshot."""


def _inventory(directory: Path, legacy: bool) -> dict[str, str]:
    """Fingerprint only this engine's own regular files, never subdirectories."""
    files = {}
    for path in directory.iterdir():
        if not (path.name in {_JOURNAL, ".speaker-transaction.tmp"}
                or re.fullmatch(r"[a-f0-9]{64}_profile[.](npz|bak|txn)", path.name)
                or legacy and path.name.endswith("_embedding.npy")):
            continue
        if not stat.S_ISREG(path.lstat().st_mode):
            raise OSError("Unsafe profile storage entry")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        files[path.name] = digest.hexdigest()
    return files


@dataclass(frozen=True)
class Recovery:
    """A one-use confirmation bound to this process and a readable damaged journal."""

    error: str
    token: Optional[str] = None
    files: Optional[dict[str, str]] = None

    @classmethod
    def inspect(cls, directory: Path, legacy: bool) -> Recovery:
        try:
            try:
                _read_journal(directory / _JOURNAL)
            except (ValueError, RecursionError):
                files = _inventory(directory, legacy)
                if _JOURNAL in files:
                    return cls("invalid_journal", uuid4().hex, files)
        except OSError:
            pass
        # A recoverable rollback or unreadable storage needs attention. Never
        # offer to discard a valid transaction because of a temporary I/O error.
        return cls("storage_unavailable")

    def quarantine(self, directory: Path, legacy: bool, token: str) -> int:
        """Durably preserve every uncertain file before retiring the journal last."""
        if not self.token or token != self.token or not self.files:
            raise RecoveryChanged
        if self.files != self.inspect(directory, legacy).files:
            raise RecoveryChanged
        backup = directory / f"quarantine-{uuid4().hex}"
        backup.mkdir(mode=0o700)
        for name in self.files:
            with (directory / name).open("rb") as source, (backup / name).open("xb") as target:
                shutil.copyfileobj(source, target)
                target.flush()
                os.fsync(target.fileno())
        _flush(backup)
        _flush(directory)
        if _inventory(backup, legacy) != self.files or _inventory(directory, legacy) != self.files:
            raise RecoveryChanged
        # A crash during cleanup leaves the bad journal in place and the
        # complete verified backup untouched. No partial roster may be loaded.
        for name in self.files:
            if name != _JOURNAL:
                (directory / name).unlink()
        _flush(directory)
        (directory / _JOURNAL).unlink()
        _flush(directory)
        return len(self.files)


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
