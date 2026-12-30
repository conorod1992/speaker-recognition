"""HA must never start rebuilding uncertain storage without a reviewed repair."""
from unittest.mock import patch

from aiohttp import web
import pytest
from homeassistant.components import media_source, repairs
from homeassistant.config_entries import ConfigEntryState
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import issue_registry as ir
from homeassistant.setup import async_setup_component

from custom_components.speaker_recognition.const import DOMAIN
from tests_real_ha.test_main_entry_lifecycle import BackendStub, _main_entry
from tests_real_ha.test_options_retraining_lifecycle import (
    StatefulBackend, _enrollment, _main_entry as configured, _write_wav,
)

pytestmark = pytest.mark.asyncio


async def test_two_startup_failures_trigger_one_repair_and_success_clears_it(hass):
    server = BackendStub()
    server.health_status = 503
    await server.start()
    try:
        entry = _main_entry(server.url)
        entry.add_to_hass(hass)
        issues = ir.async_get(hass)
        key = DOMAIN, f"backend_unavailable_{entry.entry_id}"
        assert not await hass.config_entries.async_setup(entry.entry_id)
        assert entry.state is ConfigEntryState.SETUP_RETRY
        assert not issues.async_get_issue(*key)
        assert not await hass.config_entries.async_reload(entry.entry_id)
        assert issues.async_get_issue(*key)
        server.health_status = 200
        assert await hass.config_entries.async_reload(entry.entry_id)
        assert not issues.async_get_issue(*key)
        server.health_status = 503
        assert not await hass.config_entries.async_reload(entry.entry_id)
        assert not issues.async_get_issue(*key)
    finally:
        await server.stop()


class RecoveryServer(StatefulBackend):
    damaged = True
    token = "1" * 32

    async def start(self):
        @web.middleware
        async def close_connection(request, handler):
            response = await handler(request)
            response.force_close()
            return response

        self.versioned = True
        app = web.Application(middlewares=[close_connection])
        app.router.add_get("/health", self._health)
        app.router.add_post("/profiles/recover", self._recover)
        app.router.add_post("/train", self._train)
        app.router.add_post("/profiles/sync", self._sync)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    async def _health(self, request):
        if not self.damaged:
            return await super()._health(request)
        return web.json_response({
            "status": "degraded", "trained": False, "enrolled_users": [],
            "encoder_ready": True, "profile_protocol": 1, "profile_revisions": {},
            "profile_recovery_required": True, "profile_recovery_token": self.token,
            "profile_recovery_files": 3, "profile_recovery_error": "invalid_journal",
        })

    async def _recover(self, request):
        payload = await request.json()
        self.requests.append(("POST /profiles/recover", payload))
        assert self.damaged and payload == {"confirm": True, "recovery_token": self.token}
        assert request.headers.get("Authorization") == "Bearer test-auth"
        self.damaged = False
        self.enrolled_users.clear()
        self.revisions.clear()
        return web.json_response({"preserved_files": 3})


@pytest.mark.parametrize("case", ["zero", "ok", "live", "changed", "unreadable", "new_audio", "storage"])
async def test_native_repair_checks_consent_snapshot_and_recordings(hass, tmp_path, case):
    assert await async_setup_component(hass, "repairs", {})
    server = RecoveryServer()
    await server.start()
    user = await hass.auth.async_create_user("Recovery")
    rows = [] if case == "zero" else [_enrollment(user.id, "voice")]
    entry = configured(server.url, rows, token="test-auth")
    entry.add_to_hass(hass)
    paths = [tmp_path / f"voice-{i}.wav" for i in range(5)]
    for i, path in enumerate(paths):
        await hass.async_add_executor_job(lambda: _write_wav(path, frames=16000+i))

    async def resolve(_hass, media_id, target):
        path = tmp_path / media_id.rsplit("/", 1)[-1]
        return media_source.PlayMedia(url="/media/sample.wav", mime_type="audio/wav", path=path)

    try:
        with patch("custom_components.speaker_recognition.recognition.media_source.async_resolve_media",
                   side_effect=resolve):
            if case == "live":
                server.damaged = False
                with patch("custom_components.speaker_recognition.async_track_time_interval") as timer:
                    assert await hass.config_entries.async_setup(entry.entry_id)
                    check = timer.call_args.args[1]
                server.requests.clear()
                server.damaged = True
                await check(None)
                assert entry.runtime_data.backend_unavailable
                assert await entry.runtime_data.async_recognize(b"unused") is None
            else:
                assert not await hass.config_entries.async_setup(entry.entry_id)
                assert entry.state is ConfigEntryState.SETUP_RETRY
            issue_id = f"profile_recovery_{entry.entry_id}"
            registry = ir.async_get(hass)
            assert registry.async_get_issue(DOMAIN, issue_id).is_fixable
            assert not registry.async_get_issue(DOMAIN, f"backend_unavailable_{entry.entry_id}")
            assert not server.requests
            if case == "unreadable":
                await hass.async_add_executor_job(paths[0].unlink)
            if case == "storage":
                server.token = None
            manager = repairs.repairs_flow_manager(hass)
            first = await manager.async_init(DOMAIN, context={"issue_id": issue_id})
            assert not server.requests
            if case in ("unreadable", "storage"):
                assert first["type"] is FlowResultType.ABORT
                assert first["reason"] == ("media" if case == "unreadable" else "storage")
                return
            assert first["step_id"] == "confirm"
            assert first["description_placeholders"] == {"profiles": str(len(rows)), "files": "3"}
            refused = await manager.async_configure(first["flow_id"], {"confirm": False})
            assert refused["errors"]["base"] == "confirmation"
            assert not server.requests
            if case == "changed":
                server.token = "2" * 32
            elif case == "new_audio":
                await hass.async_add_executor_job(lambda: _write_wav(paths[0], frames=18001))
            result = await manager.async_configure(first["flow_id"], {"confirm": True})
            if case in ("changed", "new_audio"):
                assert result["type"] is FlowResultType.ABORT and result["reason"] == "changed"
                assert not server.requests and server.damaged
                return
            assert result["type"] is FlowResultType.CREATE_ENTRY, result
            assert not registry.async_get_issue(DOMAIN, issue_id)
            assert entry.state is ConfigEntryState.LOADED
            assert entry.runtime_data.enrolled_users == ({user.id} if rows else set())
            posts = [name for name, _ in server.requests if name.startswith("POST ")]
            assert posts == ["POST /profiles/recover"] + ["POST /train"] * len(rows)
    finally:
        await hass.async_block_till_done()
        await server.stop()
