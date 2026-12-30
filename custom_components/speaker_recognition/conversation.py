"""Conversation platform for Speaker Recognition integration."""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
import logging
from typing import Any

from homeassistant.auth.models import User
from homeassistant.components import conversation
from homeassistant.components.conversation import (
    AbstractConversationAgent,
    ConversationEntity,
    ConversationInput,
    ConversationResult,
)
from homeassistant.components.conversation.chat_log import (
    UserContent,
    current_chat_log,
)
from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import (
    Context,
    Event,
    EventStateChangedData,
    HomeAssistant,
    callback,
)
from homeassistant.exceptions import TemplateError
from homeassistant.helpers import (
    chat_session,
    device_registry as dr,
    entity_registry as er,
)
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.helpers.intent import IntentResponse, IntentResponseErrorCode
from homeassistant.helpers.template import Template
from homeassistant.helpers.typing import UNDEFINED

from .proxy import effective_proxy_source
from .const import (
    ENTRY_TYPE_CONVERSATION,
    CONF_ENTRY_TYPE,
    CONF_MIN_CONFIDENCE,
    CONF_SPEAKER_NOTE_ENABLED,
    CONF_SPEAKER_NOTE_TEMPLATE,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_SPEAKER_NOTE_ENABLED,
    DEFAULT_SPEAKER_NOTE_TEMPLATE,
    DOMAIN,
    ENTRY_TYPE_MAIN,
    IDENTITY_ALL_USERS,
    IDENTITY_NON_ADMINS,
    IDENTITY_PERSONALIZATION_ONLY,
    SIGNAL_SATELLITE_TURN,
    effective_identity_policy,
)
from .correlation import CorrelatedRecognition, take_correlated_recognition
from .diagnostics import record_live_test_result
from .audio import DuplicateSampleError
from .enrollment import _satellite_pipeline_task, async_capture_satellite_sample
from .recognition import SpeakerRecognition
from .telemetry import get_decision_history

_LOGGER = logging.getLogger(__name__)


@callback
def _publish_satellite_turn(
    hass: HomeAssistant, satellite_id: str | None, sequence: int, speaker: User | None
) -> None:
    """Notify opt-in sensors after exact STT correlation and Conversation validation."""
    if not satellite_id or not satellite_id.startswith("assist_satellite."):
        return
    state = hass.states.get(satellite_id)
    if state is None or state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN):
        return
    owner = _satellite_pipeline_task(hass, satellite_id)
    if owner is not None and owner is not asyncio.current_task():
        return
    # Never substitute a signed-in context, a raw account ID or a runner-up.
    async_dispatcher_send(
        hass, SIGNAL_SATELLITE_TURN, satellite_id, sequence, speaker.name if speaker else None
    )


@contextmanager
def _scoped_session_owner(
    conversation_id: str | None, recognized_user_id: str | None
) -> Generator[None]:
    """Let a recognized speaker own an anonymous chat session for one turn.

    Since Home Assistant 2026.11, a chat session belongs to the user of its first
    context and rejects the context of any other user. A satellite pipeline opens
    an anonymous session, so without this the enriched context handed to the
    wrapped agent fails with Unauthorized. The owner is restored after the turn,
    so follow-up turns of the conversation can start anonymous again. A session
    owned by another user is left alone and keeps rejecting the context.
    """
    session = chat_session.current_session.get()
    if (
        recognized_user_id is None
        or session is None
        or session.conversation_id != conversation_id
        # Sessions have no owner before Home Assistant 2026.11.
        or not hasattr(session, "user_id")
        or (session.user_id is not None and session.user_id is not UNDEFINED)
    ):
        yield
        return

    previous_owner = session.user_id
    session.user_id = recognized_user_id
    try:
        yield
    finally:
        session.user_id = previous_owner


def _get_main_entry(hass: HomeAssistant) -> ConfigEntry | None:
    """Get the main config entry."""
    entries = hass.config_entries.async_entries(DOMAIN)
    for entry in entries:
        if entry.data.get(CONF_ENTRY_TYPE) == ENTRY_TYPE_MAIN:
            return entry
    return None


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Speaker Recognition Conversation platform via config entry."""
    registry = er.async_get(hass)
    configured_conversation = effective_proxy_source(config_entry, ENTRY_TYPE_CONVERSATION)
    if not configured_conversation:
        return
    conversation_entity_id = str(configured_conversation)
    entity_id = er.async_validate_entity_id(registry, conversation_entity_id)

    main_entry = _get_main_entry(hass)
    if main_entry is None:
        _LOGGER.error("Main config entry not found")
        return

    async_add_entities(
        [
            SpeakerRecognitionConversationEntity(
                hass,
                config_entry.title,
                entity_id,
                config_entry.entry_id,
                config_entry,
                main_entry,
            )
        ]
    )


class SpeakerRecognitionConversationEntity(
    ConversationEntity, AbstractConversationAgent
):
    """Speaker Recognition Conversation Entity."""

    _attr_should_poll = False

    def __init__(
        self,
        hass: HomeAssistant,
        config_entry_title: str,
        conversation_entity_id: str,
        unique_id: str,
        config_entry: ConfigEntry,
        main_entry: ConfigEntry,
    ) -> None:
        """Initialize the conversation entity."""
        registry = er.async_get(hass)
        device_registry = dr.async_get(hass)
        wrapped_conversation = registry.async_get(conversation_entity_id)
        device_id = wrapped_conversation.device_id if wrapped_conversation else None
        entity_category = (
            wrapped_conversation.entity_category if wrapped_conversation else None
        )
        has_entity_name = (
            wrapped_conversation.has_entity_name if wrapped_conversation else False
        )

        name: str | None = config_entry_title
        if wrapped_conversation:
            if wrapped_conversation.original_name:
                name = f"{wrapped_conversation.original_name} Speaker Recognition"
            else:
                entity_name = conversation_entity_id.split(".", 1)[-1]
                name = f"{entity_name} Speaker Recognition"

        if device_id and (device := device_registry.async_get(device_id)):
            self.device_entry = device

        self._attr_entity_category = entity_category
        self._attr_has_entity_name = has_entity_name
        self._attr_name = name
        self._attr_unique_id = unique_id
        self._conversation_entity_id = conversation_entity_id
        self._config_entry = config_entry

    @property
    def _main_entry(self) -> ConfigEntry | None:
        """Resolve the current entry even after deletion and recreation."""
        return _get_main_entry(self.hass)

    @property
    def recognition(self) -> SpeakerRecognition | None:
        """Get the speaker recognition instance."""
        return getattr(self._main_entry, "runtime_data", None)

    @property
    def min_confidence(self) -> float:
        """Get minimum confidence threshold."""
        return float(
            self._config_entry.options.get(
                CONF_MIN_CONFIDENCE,
                self._config_entry.data.get(CONF_MIN_CONFIDENCE, DEFAULT_MIN_CONFIDENCE),
            )
        )

    def _proxy_setting(self, key: str, default: Any) -> Any:
        """Return a proxy setting, preferring saved options over setup data."""
        return self._config_entry.options.get(
            key, self._config_entry.data.get(key, default)
        )

    @callback
    def _async_state_changed_listener(
        self, event: Event[EventStateChangedData] | None = None
    ) -> None:
        """Handle source entity state changes."""
        if (
            state := self.hass.states.get(self._conversation_entity_id)
        ) is None or state.state == STATE_UNAVAILABLE:
            self._attr_available = False
            self._attr_supported_features = 0
        else:
            self._attr_available = True
            self._attr_supported_features = (
                (state.attributes.get("supported_features") or 0)
                & conversation.ConversationEntityFeature.CONTROL
            )

    async def async_added_to_hass(self) -> None:
        """Handle entity added to hass."""
        await super().async_added_to_hass()

        @callback
        def _state_changed_listener(
            event: Event[EventStateChangedData] | None = None,
        ) -> None:
            """Handle child updates."""
            self._async_state_changed_listener(event)
            self.async_write_ha_state()

        self.async_on_remove(
            async_track_state_change_event(
                self.hass, [self._conversation_entity_id], _state_changed_listener
            )
        )
        _state_changed_listener()

    @property
    def supported_languages(self) -> list[str] | str:
        """Return a list of supported languages."""
        agent = conversation.async_get_agent(self.hass, self._conversation_entity_id)
        return getattr(agent, "supported_languages", None) or []

    @property
    def supports_streaming(self) -> bool:
        """Mirror the wrapped agent, so the pipeline treats the proxy like it.

        Deltas need no forwarding: the wrapped agent runs in the same task and
        finds the pipeline's chat log, including its listener, by context
        variable. Legacy agents without this property do not stream.
        """
        source_agent = conversation.async_get_agent(
            self.hass, self._conversation_entity_id
        )
        return getattr(source_agent, "supports_streaming", False) is True

    async def async_prepare(self, language: str | None = None) -> None:
        """Forward Assist warm-up to the agent that will handle this turn."""
        source = conversation.async_get_agent(self.hass, self._conversation_entity_id)
        prepare = getattr(source, "async_prepare", None)
        if prepare is not None:
            await prepare(language)

    async def _async_resolve_speaker(
        self, decision: CorrelatedRecognition
    ) -> tuple[User | None, str | None]:
        """Check the account and current profile before sharing any identity."""
        if not decision.accepted or not decision.user_id or decision.confidence < self.min_confidence:
            return None, None
        user = await self.hass.auth.async_get_user(decision.user_id)
        if not user or user.system_generated or not user.is_active:
            return None, "inactive_user"
        if decision.profile_signature:
            main = self._main_entry
            runtime = getattr(main, "runtime_data", None)
            if (main is None or main.state is not ConfigEntryState.LOADED
                    or not isinstance(runtime, SpeakerRecognition)):
                return None, "stale_profile"
            active = await runtime._eligible_users()
            if (runtime is not self.recognition or user.id not in active
                    or runtime.profile_signature(active & runtime.enrolled_users)
                    != decision.profile_signature):
                return None, "stale_profile"
        return user, None

    async def async_process(self, user_input: ConversationInput) -> ConversationResult:
        """Process a conversation turn."""
        speaker_data = take_correlated_recognition()
        if speaker_data is not None and (prompt := speaker_data.enrollment) is not None:
            confirmed = prompt.captured is not None or user_input.satellite_id == prompt.satellite_id
            if prompt.captured is None:
                # Only this exact turn can prove the provisional source. Even a
                # cancelled or superseded prompt must never become a command.
                try:
                    captured = await async_capture_satellite_sample(
                        self.hass, user_input.satellite_id, speaker_data.utterance_sequence,
                        prompt.session_id,
                    )
                    prompt = replace(prompt, captured=captured)
                except DuplicateSampleError as exc:
                    prompt = replace(prompt, captured=False, retry_message=str(exc))
                except (ValueError, OSError) as exc:
                    _LOGGER.warning("Unable to stage satellite sample (%s)", type(exc).__name__)
            if confirmed:
                response = IntentResponse(language=user_input.language)
                response.async_set_speech(prompt.reply)
                return ConversationResult(
                    response=response, conversation_id=user_input.conversation_id,
                )
            # A different satellite or browser still owns its ordinary command.
            speaker_data = None

        source_agent = conversation.async_get_agent(
            self.hass, self._conversation_entity_id
        )

        if source_agent is None:
            response = IntentResponse(language=user_input.language)
            response.async_set_error(
                IntentResponseErrorCode.FAILED_TO_HANDLE,
                f"Source conversation entity {self._conversation_entity_id} not found",
            )
            return ConversationResult(response=response, conversation_id=None)

        enriched_user_id: str | None = None
        note_user: User | None = None
        if speaker_data is not None:
            signed_in = user_input.context.user_id is not None
            speaker, blocked = await self._async_resolve_speaker(speaker_data)
            # Read the proxy permissions after all account/profile lookups.
            # No await may change a voice-derived identity before dispatch.
            policy = effective_identity_policy(self._config_entry.data, self._config_entry.options)
            min_confidence = self.min_confidence
            if speaker and speaker_data.confidence >= min_confidence:
                admin = speaker.is_admin or speaker.is_owner
                if policy == IDENTITY_NON_ADMINS and admin:
                    blocked = "admin"
                else:
                    note_user = speaker
                    if policy == IDENTITY_PERSONALIZATION_ONLY or (admin and policy != IDENTITY_ALL_USERS):
                        blocked = "personalization_only"
            identity_eligible = note_user is not None and blocked is None
            # An intentional restriction is not a missed recognition and
            # cannot be fixed by tuning the Conversation threshold.
            applicable = not signed_in and not blocked and policy != IDENTITY_PERSONALIZATION_ONLY

            history = get_decision_history(self.hass)
            if history is not None:
                history.record(
                    speaker_data,
                    user_input.satellite_id,
                    threshold=min_confidence,
                    identity_eligible=identity_eligible,
                    conversation_entry_id=self._config_entry.entry_id,
                    identity_applied=identity_eligible if applicable else None,
                    identity_policy=policy,
                    identity_blocked_reason=blocked,
                    signed_in_context=signed_in,
                )
            self.hass.data.setdefault(DOMAIN, {}).get("utterance_audio", {}).pop(
                speaker_data.utterance_sequence, None
            )

            if identity_eligible:
                if user_input.context.user_id is None:
                    _LOGGER.debug("Applying speaker identity to unauthenticated turn")
                    enriched_user_id = speaker_data.user_id
                    enriched_context = Context(
                        user_id=speaker_data.user_id,
                        parent_id=user_input.context.parent_id,
                        id=user_input.context.id,
                    )
                    user_input = replace(user_input, context=enriched_context)
                elif user_input.context.user_id != speaker_data.user_id:
                    _LOGGER.debug("Keeping existing Home Assistant user context")
            else:
                _LOGGER.debug(
                    "Correlated speaker decision not eligible for identity: "
                    "accepted=%s confidence=%.3f threshold=%.3f utterance=%d",
                    speaker_data.accepted,
                    speaker_data.confidence,
                    min_confidence,
                    speaker_data.utterance_sequence,
                )

            record_live_test_result(
                self.hass,
                user_input.satellite_id,
                speaker_data,
                threshold=min_confidence,
                identity_eligible=identity_eligible,
                conversation_checked=True,
                conversation_entry_id=self._config_entry.entry_id,
                identity_applied=enriched_user_id is not None,
                identity_policy=policy,
                identity_blocked_reason=blocked,
                signed_in_context=signed_in,
            )
            _publish_satellite_turn(
                self.hass, user_input.satellite_id, speaker_data.utterance_sequence, note_user
            )

        if self._proxy_setting(CONF_SPEAKER_NOTE_ENABLED, DEFAULT_SPEAKER_NOTE_ENABLED):
            if user_input.context.user_id and not enriched_user_id:
                # The signed-in account takes precedence in notes too.
                note_user = await self.hass.auth.async_get_user(user_input.context.user_id)
            user_input = self._add_speaker_note(user_input, note_user)

        with _scoped_session_owner(user_input.conversation_id, enriched_user_id):
            return await source_agent.async_process(user_input)

    def _add_speaker_note(
        self, user_input: ConversationInput, user: User | None
    ) -> ConversationInput:
        """Put a note about the speaker in front of this turn's message.

        This lets users move speaker details out of the system prompt. It does not
        freeze other prompt content or remove stale provider thinking blocks.
        """
        try:
            note = Template(
                self._proxy_setting(
                    CONF_SPEAKER_NOTE_TEMPLATE, DEFAULT_SPEAKER_NOTE_TEMPLATE
                ),
                self.hass,
            ).async_render(
                {
                    "user_name": user.name if user else None,
                    "user_id": user.id if user else None,
                    "device_id": user_input.device_id,
                    "satellite_id": user_input.satellite_id,
                },
                parse_result=False,
            )
        except TemplateError as err:
            # The turn matters more than the note.
            _LOGGER.warning("Could not render the speaker note (%s)", type(err).__name__)
            return user_input

        if not (note := note.strip()):
            return user_input

        text = f"{note} {user_input.text}"
        # The pipeline already added this turn's message to its chat log. Replace it,
        # or the wrapped agent would see the sentence twice.
        chat_log = current_chat_log.get()
        if (
            chat_log is not None
            and chat_log.conversation_id == user_input.conversation_id
            and isinstance(last_content := chat_log.content[-1], UserContent)
            and last_content.content == user_input.text
        ):
            chat_log.content[-1] = replace(last_content, content=text)
        return replace(user_input, text=text)
