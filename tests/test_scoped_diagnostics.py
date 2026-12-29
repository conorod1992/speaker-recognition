"""Profile diagnostics must be calculated using the caller's exact roster."""
import httpx
import numpy as np
import pytest

from speaker_recognition import api
from speaker_recognition.models import Config
from speaker_recognition.recognizer import SpeakerRecognizer


@pytest.mark.asyncio
async def test_diagnostics_scope_excludes_closer_foreign_voice(monkeypatch, tmp_path):
    recognizer = SpeakerRecognizer(Config(embeddings_directory=str(tmp_path)), engine=api.recognizer.engine)
    monkeypatch.setattr(api, "recognizer", recognizer)
    for user, x in [("A", 1.0), ("B", .93), ("C", .96)]:
        center = np.array([x, np.sqrt(1 - x**2)], dtype=np.float32)
        recognizer._reference_embeddings[user] = center
        recognizer._sample_embeddings[user] = np.stack([center] * 3)
        recognizer._revisions[user] = user * 32
    recognizer._sample_numbers["A"] = (2, 4, 5)
    # Make the first sample warn about a peer in either scope.
    recognizer._sample_embeddings["A"][0] = recognizer._reference_embeddings["C"]
    transport = httpx.ASGITransport(app=api.app)
    path = "/profiles/diagnostics"
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        original = (await client.get(path)).json()
        assert original["profiles"][0]["nearest_user_id"] == "C"
        scope = {user: user * 32 for user in "AB"}
        response = await client.post(path, json={"profile_revisions": scope})
        assert response.status_code == 200
        result = response.json()
        assert result["profile_revisions"] == scope
        alice, bob = result["profiles"]
        assert alice["nearest_user_id"] == "B" and bob["nearest_user_id"] == "A"
        assert alice["nearest_similarity"] == pytest.approx(.93)
        assert alice["original_sample_numbers"] and not bob["original_sample_numbers"]
        assert alice["sample_warnings"][0]["sample_index"] == 2
        assert alice["sample_warnings"][0]["competing_user_id"] == "B"
        assert (await client.post(path, json={"profile_revisions": {}})).json()["profiles"] == []
        for stale in ({"A": "stale"}, {"deleted": "old"}):
            assert (await client.post(path, json={"profile_revisions": stale})).status_code == 409
        for bad in ({}, {"profile_revisions": None}, {"profile_revision": scope}):
            assert (await client.post(path, json=bad)).status_code == 422
        with api._RECOGNIZER_LOCK:
            assert (await client.post(path, json={"profile_revisions": scope})).status_code == 503
