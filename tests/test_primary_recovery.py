"""Primary stores remain untouched and unavailable until an exact confirmation."""
import sys

from fastapi.testclient import TestClient
import pytest

from speaker_recognition import api, profile_storage
from speaker_recognition.models import Config
from speaker_recognition.recognizer import SpeakerRecognizer

JOURNAL = ".speaker-transaction.json"
PROFILE = "a" * 64 + "_profile"


@pytest.fixture
def service(tmp_path, monkeypatch):
    def start():
        model = SpeakerRecognizer(Config(embeddings_directory=str(tmp_path)), engine=api.recognizer.engine)
        monkeypatch.setattr(api, "recognizer", model)
        return model

    monkeypatch.setattr(api, "_LAST_HEALTH_PROFILES", api._LAST_HEALTH_PROFILES)
    monkeypatch.setattr(api.config, "api_token", "recovery-test")
    client = TestClient(api.app, headers={"Authorization": "Bearer recovery-test"})
    return start, client


@pytest.mark.parametrize("damage", [
    b"{", b"[]", b"[" * (sys.getrecursionlimit()+1), b"\xff",
    ('{"%s.npz":true,"%s.npz":false}' % (PROFILE, PROFILE)).encode(),
])
def test_recovery_requires_consent_before_any_profile_operation(tmp_path, service, damage):
    start, client = service
    files = {JOURNAL: damage, ".speaker-transaction.tmp": b"pending", "old_embedding.npy": b"old",
             **{PROFILE + suffix: suffix.encode() for suffix in (".bak", ".npz", ".txn")}}
    for name, contents in files.items():
        (tmp_path / name).write_bytes(contents)
    untouched = [tmp_path / other / JOURNAL for other in ("shadow", "other_engine")]
    for path in untouched:
        path.parent.mkdir()
        path.write_bytes(b"other")
    (tmp_path / "other.txn").write_bytes(b"unrelated")
    backend = start()
    health = client.get("/health").json()
    assert health["status"] == "degraded" and health["profile_recovery_required"]
    assert health["profile_recovery_error"] == "invalid_journal"
    assert health["profile_recovery_files"] == len(files)
    assert not health["trained"] and not health["enrolled_users"] and not health["profile_revisions"]
    assert "old_embedding" not in str(health)
    turn = {"audio": {"audio_data": "AQA="}}
    train = {"voice_samples": [{"user": "test", **turn}]}
    for endpoint, body in (
        ("/recognize", turn), ("/train", train), ("/enrollment/quality", train),
        ("/profiles/sync", {"desired_users": []}), ("/profiles/diagnostics", {"profile_revisions": {}}),
        ("/shadow/train", train), ("/shadow/recognize", turn), ("/shadow/profiles/sync", {"desired_users": []}),
    ):
        response = client.post(endpoint, json=body)
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "profile_recovery_required"
    assert client.get("/profiles/diagnostics").status_code == 503
    with pytest.raises(RuntimeError):
        backend.sync_profiles(set())
    request = {"confirm": True, "recovery_token": health["profile_recovery_token"]}
    def post(**changes):
        return client.post("/profiles/recover", json={**request, **changes})
    assert client.post("/profiles/recover", headers={"Authorization":"Bearer wrong"}, json=request).status_code == 401
    assert post(confirm=False).status_code == 400
    assert post(confirm=1).status_code == 422
    assert post(extra=True).status_code == 422
    assert post(recovery_token="0"*32).status_code == 409
    assert {name: (tmp_path / name).read_bytes() for name in files} == files
    assert post().json() == {"preserved_files": len(files)}
    assert post().status_code == 409
    folder, = tmp_path.glob("quarantine-*")
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == files
    assert all(not (tmp_path / name).exists() for name in files)
    assert all(path.read_bytes() == b"other" for path in untouched)
    assert (tmp_path / "other.txn").read_bytes() == b"unrelated"
    assert client.get("/health").json()["profile_recovery_required"] is False
    restarted = start()
    assert restarted.recovery is None and not restarted.enrolled_users


def test_recovery_rechecks_storage_and_rejects_replayed_tokens(tmp_path, service):
    start, client = service
    journal = tmp_path / JOURNAL
    journal.write_bytes(b"{")
    start()
    def confirmation():
        return {"confirm": True, "recovery_token": client.get("/health").json()["profile_recovery_token"]}
    stale = confirmation()
    start()
    assert client.post("/profiles/recover", json=stale).status_code == 409
    changed = confirmation()
    (tmp_path / (PROFILE + ".bak")).write_bytes(b"backup")
    assert client.post("/profiles/recover", json=changed).status_code == 409
    assert confirmation() != changed
    restored = confirmation()
    journal.write_bytes(b"{}")
    assert client.post("/profiles/recover", json=restored).status_code == 409
    assert confirmation()["recovery_token"] is None
    assert not list(tmp_path.glob("quarantine-*"))
    assert journal.read_bytes() == b"{}"


def test_failed_backup_is_retryable_and_never_uses_partial_profiles(tmp_path, service, monkeypatch):
    start, client = service
    (tmp_path / JOURNAL).write_bytes(b"{")
    (tmp_path / (PROFILE + ".bak")).write_bytes(b"backup")
    model = start()
    request = {"confirm": True, "recovery_token": model.recovery.token}
    with monkeypatch.context() as patch:
        def fail(*args):
            raise OSError("no space")
        patch.setattr(profile_storage.shutil, "copyfileobj", fail)
        assert client.post("/profiles/recover", json=request).status_code == 503
    assert (tmp_path / JOURNAL).read_bytes() == b"{"
    assert (tmp_path / (PROFILE + ".bak")).read_bytes() == b"backup"
    assert not model.is_trained and model.recovery
    request["recovery_token"] = model.recovery.token
    assert client.post("/profiles/recover", json=request).json() == {"preserved_files": 2}


def test_interrupted_cleanup_keeps_full_backup_and_journal_until_retry(tmp_path, service, monkeypatch):
    start, client = service
    files = {JOURNAL: b"{", PROFILE + ".bak": b"old", PROFILE + ".npz": b"uncertain"}
    for name, value in files.items():
        (tmp_path / name).write_bytes(value)
    model = start()
    request = {"confirm": True, "recovery_token": model.recovery.token}
    original = type(tmp_path).unlink
    with monkeypatch.context() as patch:
        def interrupted(path, *args, **kwargs):
            if path.name == JOURNAL:
                raise OSError("storage failure")
            return original(path, *args, **kwargs)
        patch.setattr(type(tmp_path), "unlink", interrupted)
        assert client.post("/profiles/recover", json=request).status_code == 503
    backup, = tmp_path.glob("quarantine-*")
    assert {path.name: path.read_bytes() for path in backup.iterdir()} == files
    assert (tmp_path / JOURNAL).read_bytes() == b"{"
    restarted = start()
    assert restarted.recovery and restarted.recovery.token != request["recovery_token"]
    assert not restarted.enrolled_users


def test_symlink_is_not_quarantined_or_followed(tmp_path, service):
    start, _ = service
    journal = tmp_path / JOURNAL
    journal.write_bytes(b"{")
    outside = tmp_path / "not-a-profile"
    outside.write_bytes(b"untouched")
    try:
        (tmp_path / (PROFILE + ".npz")).symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")
    model = start()
    assert model.recovery.error == "storage_unavailable" and not model.recovery.token
    assert outside.read_bytes() == b"untouched" and journal.read_bytes() == b"{"
