"""Optional, transient last-speaker indication for each Assist satellite."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from homeassistant.components.sensor import SensorEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import Event, EventStateChangedData, HomeAssistant, State, callback
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.event import (
    async_call_later,
    async_track_state_added_domain,
    async_track_state_change_event,
)

from .const import DOMAIN, SIGNAL_SATELLITE_TURN

_EXPIRY_SECONDS = 300


def _source_key(hass: HomeAssistant, satellite_id: str) -> str:
    """Keep the same sensor across satellite renames but not replacements."""
    entry = er.async_get(hass).async_get(satellite_id)
    return entry.id if entry else satellite_id


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddEntitiesCallback
) -> None:
    """Discover satellites even if Assist starts after the main entry."""
    sensors: dict[str, LastSpeakerSensor] = {}

    @callback
    def discover(state: State) -> None:
        key = _source_key(hass, state.entity_id)
        if key in sensors:
            sensors[key].async_bind_source(state.entity_id)
            return
        sensors[key] = LastSpeakerSensor(key, state)
        async_add_entities([sensors[key]])

    @callback
    def added(event: Event[EventStateChangedData]) -> None:
        if state := event.data["new_state"]:
            discover(state)

    entry.async_on_unload(async_track_state_added_domain(hass, "assist_satellite", added))
    for state in hass.states.async_all("assist_satellite"):
        discover(state)


class LastSpeakerSensor(SensorEntity):
    """Expose the latest policy-allowed display name, never a restored identity."""

    _attr_entity_registry_enabled_default = False
    _attr_has_entity_name = True
    _attr_translation_key = "last_speaker"
    _attr_icon = "mdi:account-voice"
    _attr_should_poll = False

    def __init__(self, key: str, satellite: State) -> None:
        self._key = key
        self._satellite_id = satellite.entity_id
        self._attr_unique_id = f"last_speaker_{key}"
        self._attr_translation_placeholders = {"satellite": satellite.name}
        self._last_sequence = -1
        self._cancel_expiry: Callable[[], None] | None = None
        self._untrack: Callable[[], None] | None = None

    @property
    def extra_state_attributes(self) -> dict[str, str]:
        return {"satellite_id": self._satellite_id}

    @property
    def available(self) -> bool:
        state = self.hass.states.get(self._satellite_id)
        return bool(
            state and state.state not in (STATE_UNAVAILABLE, STATE_UNKNOWN)
            and _source_key(self.hass, self._satellite_id) == self._key
        )

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        # Ignore a Conversation response from before the sensor was enabled.
        self._reset_source()
        self.async_on_remove(
            async_dispatcher_connect(self.hass, SIGNAL_SATELLITE_TURN, self._turn)
        )
        self._track_source()

    async def async_will_remove_from_hass(self) -> None:
        self._clear()
        if self._untrack:
            self._untrack()
            self._untrack = None
        await super().async_will_remove_from_hass()

    @callback
    def async_bind_source(self, satellite_id: str) -> None:
        if satellite_id == self._satellite_id:
            return
        self._satellite_id = satellite_id
        if self._untrack:
            self._untrack()
            self._track_source()
            self._reset_source()
            self.async_write_ha_state()

    @callback
    def _track_source(self) -> None:
        self._untrack = async_track_state_change_event(
            self.hass, self._satellite_id, self._source_changed
        )

    @callback
    def _source_changed(self, event: Event[EventStateChangedData]) -> None:
        before = event.data["old_state"]
        after = event.data["new_state"]
        if self.available and before and before.state not in (STATE_UNAVAILABLE, STATE_UNKNOWN):
            # A local intent may never reach Conversation. Invalidate the
            # previous turn on entry to listening, before STT allocates the
            # new sequence. Attribute updates must not discard that sequence.
            if not after or after.state != "listening" or before.state == "listening":
                return
        self._reset_source()
        self.async_write_ha_state()

    def _reset_source(self) -> None:
        """Ignore turns already in flight before listening, reconnect or rename."""
        self._last_sequence = max(
            self._last_sequence, self.hass.data[DOMAIN].get("utterance_sequence", 0)
        )
        self._clear()

    @callback
    def _clear(self) -> None:
        if self._cancel_expiry:
            self._cancel_expiry()
            self._cancel_expiry = None
        self._attr_native_value = None

    @callback
    def _turn(self, satellite_id: str, sequence: int, name: str | None) -> None:
        if satellite_id != self._satellite_id or sequence <= self._last_sequence:
            return
        self._last_sequence = sequence
        self._clear()
        if name and self.available:
            self._attr_native_value = name[:255]
            self._cancel_expiry = async_call_later(self.hass, _EXPIRY_SECONDS, self._expire)
        self.async_write_ha_state()

    @callback
    def _expire(self, _now: datetime) -> None:
        self._cancel_expiry = None
        self._attr_native_value = None
        self.async_write_ha_state()
