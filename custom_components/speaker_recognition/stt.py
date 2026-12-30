"""STT platform for Speaker Recognition integration."""

from __future__ import annotations

from collections.abc import AsyncIterable
from dataclasses import asdict, replace
import logging
from time import perf_counter

from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
    async_get_speech_to_text_entity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import STATE_UNAVAILABLE
from homeassistant.core import Event, EventStateChangedData, HomeAssistant, callback
from homeassistant.helpers import device_registry as dr, entity_registry as er
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.event import async_track_state_change_event

from .audio import DuplicateSampleError, prepare_live_pcm
from .proxy import effective_proxy_source
from .const import (
    CONF_ENTRY_TYPE,
    CONF_MIN_CONFIDENCE,
    ENTRY_TYPE_STT,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_SPEAKER_WAIT_MS,
    DOMAIN,
    ENTRY_TYPE_CONVERSATION,
    ENTRY_TYPE_MAIN,
    effective_speaker_wait_ms,
    effective_use_basic_dsp,
)
from .correlation import (
    CorrelatedRecognition,
    EnrollmentTurn,
    RecognitionDiagnostics,
    begin_stt_turn,
    prepare_assist_turn,
    set_correlated_recognition,
)
from .diagnostics import (
    claim_live_test_turn,
    discard_live_test_turn,
    record_live_test_result,
    schedule_whisper_analysis,
)
from .enrollment import (
    async_capture_claimed_satellite_sample,
    claim_satellite_enrollment_turn,
    retire_satellite_turn,
)
from .recognition import InsufficientSpeechError, SpeakerRecognition
from .live_evaluation import get_live_model_evaluation
from .stream import async_process_buffered_stream
from .streaming_enhancement import async_enhance_stt_stream

_LOGGER = logging.getLogger(__name__)


def _usable_transcript(result: SpeechResult) -> bool:
    return result.result == SpeechResultState.SUCCESS and bool((result.text or "").strip())


def _get_main_entry(hass: HomeAssistant) -> ConfigEntry | None:
    """Get the main config entry."""
    entries = hass.config_entries.async_entries(DOMAIN)
    for entry in entries:
        if entry.data.get(CONF_ENTRY_TYPE) == ENTRY_TYPE_MAIN:
            return entry
    return None


def _diagnostic_threshold(hass: HomeAssistant) -> float:
    """Return the single configured Conversation threshold when unambiguous."""
    entries = [
        entry
        for entry in hass.config_entries.async_entries(DOMAIN)
        if entry.data.get(CONF_ENTRY_TYPE) == ENTRY_TYPE_CONVERSATION
    ]
    if len(entries) != 1:
        return DEFAULT_MIN_CONFIDENCE
    entry = entries[0]
    return float(
        entry.options.get(
            CONF_MIN_CONFIDENCE,
            entry.data.get(CONF_MIN_CONFIDENCE, DEFAULT_MIN_CONFIDENCE),
        )
    )


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Speaker Recognition STT platform via config entry."""
    registry = er.async_get(hass)
    configured_stt = effective_proxy_source(config_entry, ENTRY_TYPE_STT)
    if not configured_stt:
        return
    stt_entity_id = str(configured_stt)
    entity_id = er.async_validate_entity_id(registry, stt_entity_id)

    main_entry = _get_main_entry(hass)
    if main_entry is None:
        _LOGGER.error("Main config entry not found")
        return

    async_add_entities(
        [
            SpeakerRecognitionSTTEntity(
                hass,
                config_entry.title,
                entity_id,
                config_entry.entry_id,
                main_entry,
                effective_use_basic_dsp(config_entry.data, config_entry.options),
                effective_speaker_wait_ms(config_entry.options),
            )
        ]
    )


class SpeakerRecognitionSTTEntity(SpeechToTextEntity):
    """Speaker Recognition STT Entity."""

    _attr_should_poll = False

    def __init__(
        self,
        hass: HomeAssistant,
        config_entry_title: str,
        stt_entity_id: str,
        unique_id: str,
        main_entry: ConfigEntry,
        use_basic_dsp: bool = False,
        speaker_wait_ms: int = DEFAULT_SPEAKER_WAIT_MS,
    ) -> None:
        """Initialize the STT entity."""
        registry = er.async_get(hass)
        device_registry = dr.async_get(hass)
        wrapped_stt = registry.async_get(stt_entity_id)
        device_id = wrapped_stt.device_id if wrapped_stt else None
        entity_category = wrapped_stt.entity_category if wrapped_stt else None
        has_entity_name = wrapped_stt.has_entity_name if wrapped_stt else False

        name: str | None = config_entry_title
        if wrapped_stt:
            if wrapped_stt.original_name:
                name = f"{wrapped_stt.original_name} Speaker Recognition"
            else:
                entity_name = stt_entity_id.split(".", 1)[-1]
                name = f"{entity_name} Speaker Recognition"

        if device_id and (device := device_registry.async_get(device_id)):
            self.device_entry = device

        self._attr_entity_category = entity_category
        self._attr_has_entity_name = has_entity_name
        self._attr_name = name
        self._attr_unique_id = unique_id
        self._stt_entity_id = stt_entity_id
        self._use_basic_dsp = use_basic_dsp
        self._speaker_wait_ms = speaker_wait_ms

    def _provider(self):
        """Read capabilities directly. Providers can change without state events."""
        return async_get_speech_to_text_entity(self.hass, self._stt_entity_id)

    @callback
    def _async_state_changed_listener(
        self, event: Event[EventStateChangedData] | None = None
    ) -> None:
        """Handle source entity state changes."""
        if (
            state := self.hass.states.get(self._stt_entity_id)
        ) is None or state.state == STATE_UNAVAILABLE:
            self._attr_available = False
        else:
            self._attr_available = True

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
                self.hass, [self._stt_entity_id], _state_changed_listener
            )
        )
        _state_changed_listener()

    @property
    def recognition(self) -> SpeakerRecognition | None:
        """Get the speaker recognition instance."""
        # A proxy can outlive its original main entry.
        return getattr(_get_main_entry(self.hass), "runtime_data", None)

    @property
    def audio_processing(self):
        """Preserve provider preferences on HA versions with static settings."""
        source = self._provider()
        return getattr(source, "audio_processing", getattr(super(), "audio_processing", None))

    @property
    def supported_languages(self) -> list[str]:
        """Return a list of supported languages."""
        return getattr(self._provider(), "supported_languages", None) or []

    @property
    def supported_formats(self) -> list[AudioFormats]:
        """Return a list of supported formats."""
        return getattr(self._provider(), "supported_formats", None) or []

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        """Return a list of supported codecs."""
        return getattr(self._provider(), "supported_codecs", None) or []

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        """Return a list of supported bit rates."""
        return getattr(self._provider(), "supported_bit_rates", None) or []

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        """Return a list of supported sample rates."""
        return getattr(self._provider(), "supported_sample_rates", None) or []

    @property
    def supported_channels(self) -> list[AudioChannels]:
        """Return a list of supported channels."""
        return getattr(self._provider(), "supported_channels", None) or []

    @callback
    def async_get_audio_processing(self, metadata: SpeechMetadata):
        """Preserve provider preferences and bind this request to its caller."""
        source = self._provider()
        get_processing = getattr(source, "async_get_audio_processing", None)
        if get_processing is not None:
            processing = get_processing(metadata)
        else:
            processing = getattr(source, "audio_processing", getattr(super(), "audio_processing", None))
        prepare_assist_turn(self, metadata)
        return processing

    async def async_process_audio_stream(
        self, metadata: SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> SpeechResult:
        """Process audio while keeping recognition bound to this Assist task."""
        turn = begin_stt_turn(self, metadata)

        source_entity = async_get_speech_to_text_entity(self.hass, self._stt_entity_id)
        # Keep one utterance bound to the recognition runtime that existed when
        # the turn started. A main-entry reload may replace runtime_data while
        # the wrapped STT is still consuming audio, but that new generation
        # belongs to subsequent turns rather than the in-flight utterance.
        recognition = self.recognition

        domain_data = self.hass.data.setdefault(DOMAIN, {})
        utterance_sequence = int(domain_data.get("utterance_sequence", 0)) + 1
        domain_data["utterance_sequence"] = utterance_sequence

        enrollment_turn_claimed = claim_satellite_enrollment_turn(
            self.hass, utterance_sequence, pipeline_task=turn.owner() if turn else None
        )
        captured = False
        retry_message = None
        provider_error: Exception | None = None
        prepared_audio: tuple[bytes, int] | None = None
        live_test_claimed = False
        if not enrollment_turn_claimed:
            live_test_claimed = claim_live_test_turn(
                self.hass, utterance_sequence, pipeline_task=turn.owner() if turn else None
            )

        stt_seconds = 0.0
        recognition_seconds = 0.0
        preparation_seconds = 0.0
        audio_seconds: float | None = None
        stt_completed_at: float | None = None
        recognition_completed_at: float | None = None
        recognition_started_at: float | None = None
        recognition_timed_out = False
        insufficient_speech = False
        diagnostics = RecognitionDiagnostics()

        async def process_stt(buffered_stream: AsyncIterable[bytes]) -> SpeechResult:
            nonlocal stt_seconds, stt_completed_at, provider_error
            stt_started = perf_counter()
            if source_entity is None:
                return SpeechResult(None, SpeechResultState.ERROR)
            stt_stream = buffered_stream
            if self._use_basic_dsp:
                if (
                    metadata.format == AudioFormats.WAV
                    and metadata.codec == AudioCodecs.PCM
                    and metadata.bit_rate == AudioBitRates.BITRATE_16
                ):
                    stt_stream = async_enhance_stt_stream(
                        buffered_stream,
                        int(metadata.sample_rate),
                        int(metadata.channel),
                    )
                else:
                    _LOGGER.warning(
                        "Basic DSP is enabled but this STT audio format is unsupported; "
                        "passing the original stream through unchanged"
                    )
            try:
                return await source_entity.async_process_audio_stream(
                    metadata, stt_stream
                )
            except Exception as exc:
                # Discard recognition and publish a content-free failure reason
                # before propagating the original provider exception to Assist.
                provider_error = exc
                return SpeechResult(None, SpeechResultState.ERROR)
            finally:
                stt_completed_at = perf_counter()
                stt_seconds = stt_completed_at - stt_started
                _LOGGER.debug(
                    "Wrapped STT completed in %.3fs for utterance %d (basic DSP: %s)",
                    stt_seconds,
                    utterance_sequence,
                    self._use_basic_dsp,
                )

        async def recognize_speaker(audio_data: bytes):
            nonlocal recognition_seconds, preparation_seconds, insufficient_speech, prepared_audio
            nonlocal audio_seconds, recognition_completed_at, recognition_started_at
            recognition_started_at = perf_counter()
            try:
                if (
                    metadata.format != AudioFormats.WAV
                    or metadata.codec != AudioCodecs.PCM
                    or metadata.bit_rate != AudioBitRates.BITRATE_16
                ):
                    diagnostics.recognition_reason = "unsupported_audio"
                    _LOGGER.warning(
                        "Skipping speaker and whisper analysis for unsupported STT audio: "
                        "format=%s codec=%s bit_rate=%s",
                        metadata.format,
                        metadata.codec,
                        metadata.bit_rate,
                    )
                    return None

                preparation_started = perf_counter()
                pcm_audio, sample_rate = await self.hass.async_add_executor_job(
                    prepare_live_pcm,
                    audio_data,
                    int(metadata.sample_rate),
                    int(metadata.channel),
                )
                preparation_seconds = perf_counter() - preparation_started
                if sample_rate <= 0:
                    diagnostics.recognition_reason = "unsupported_audio"
                    return None
                audio_seconds = len(pcm_audio) / (sample_rate * 2)
                _LOGGER.debug(
                    "Prepared recognition audio in %.3fs for utterance %d",
                    preparation_seconds,
                    utterance_sequence,
                )
                # Neither prompt nor review audio should outlive a failed
                # transcription, even when recognition completes first.
                prepared_audio = (pcm_audio, sample_rate)
                if enrollment_turn_claimed or recognition is None:
                    return None

                try:
                    return await recognition.async_recognize(
                        pcm_audio, sample_rate=sample_rate, diagnostics=diagnostics,
                        utterance_sequence=utterance_sequence,
                    )
                except InsufficientSpeechError:
                    insufficient_speech = True
                    return None
            finally:
                recognition_completed_at = perf_counter()
                recognition_seconds = recognition_completed_at - recognition_started_at
                _LOGGER.debug(
                    "Speaker analysis took %.3fs for utterance %d",
                    recognition_seconds,
                    utterance_sequence,
                )

        def on_recognition_timeout() -> None:
            nonlocal recognition_timed_out, recognition_completed_at, recognition_seconds
            recognition_timed_out = True
            recognition_completed_at = perf_counter()
            if recognition_started_at is not None:
                recognition_seconds = recognition_completed_at - recognition_started_at

        try:
            result, recognition_result = await async_process_buffered_stream(
                stream,
                process_stt,
                recognize_speaker,
                # The explicitly requested recording is required for enrollment.
                recognition_wait_seconds=(
                    None if enrollment_turn_claimed else self._speaker_wait_ms / 1000
                ),
                on_recognition_timeout=on_recognition_timeout,
                # Providers with their own endpointing (Home Assistant Cloud STT v2)
                # can return before the input ends. Only pass buffered audio to
                # recognition or enrollment on a successful early return.
                accept_early_return=_usable_transcript,
                accept_final_result=_usable_transcript,
            )
            if not _usable_transcript(result):
                prepared_audio = None
                recognition_result = None
                insufficient_speech = False
            elif enrollment_turn_claimed and prepared_audio is not None:
                try:
                    captured = await async_capture_claimed_satellite_sample(
                        self.hass, enrollment_turn_claimed, utterance_sequence, *prepared_audio
                    )
                except DuplicateSampleError as exc:
                    retry_message = str(exc)
                except (ValueError, OSError) as exc:
                    _LOGGER.warning("Unable to stage satellite sample (%s)", type(exc).__name__)
        except BaseException:
            prepared_audio = None
            if live_test_claimed:
                discard_live_test_turn(self.hass, utterance_sequence)
            raise
        finally:
            if prepared_audio is None and (evaluation := get_live_model_evaluation(self.hass)):
                evaluation.abandon_utterance(utterance_sequence)
            if enrollment_turn_claimed and enrollment_turn_claimed.awaiting_conversation is None:
                retire_satellite_turn(self.hass, enrollment_turn_claimed)

        added_latency_seconds = 0.0
        if stt_completed_at is not None and recognition_completed_at is not None:
            added_latency_seconds = max(0.0, recognition_completed_at - stt_completed_at)

        if prepared_audio is not None and not enrollment_turn_claimed:
            # Hand off only to the same turn's event listeners.
            audio_cache = domain_data.setdefault("utterance_audio", {})
            audio_cache[utterance_sequence] = prepared_audio
            for old_sequence in sorted(audio_cache)[:-8]:
                audio_cache.pop(old_sequence, None)
        whisper_pending = bool(
            recognition is not None and not enrollment_turn_claimed
            and not insufficient_speech and prepared_audio
            and schedule_whisper_analysis(
                self.hass, utterance_sequence, self.entity_id, *prepared_audio
            )
        )

        if recognition_result is None:
            # Do not publish a mutable object that cancelled work can still update.
            if not _usable_transcript(result):
                reason = "provider_failure"
            elif recognition_timed_out:
                reason = "post_stt_deadline"
            elif insufficient_speech:
                reason = "insufficient_speech"
            else:
                reason = diagnostics.recognition_reason or "backend_unavailable"
            _LOGGER.debug(
                "Speaker recognition produced no result for utterance %d",
                utterance_sequence,
            )
            correlated = CorrelatedRecognition(
                user_id=None,
                candidate_user_id="",
                confidence=0.0,
                similarity=0.0,
                margin=None,
                accepted=False,
                all_scores={},
                stt_entity_id=self.entity_id,
                utterance_sequence=utterance_sequence,
                diagnostics=RecognitionDiagnostics(recognition_reason=reason),
                whisper_pending=whisper_pending,
                stt_seconds=stt_seconds,
                recognition_seconds=recognition_seconds,
                preparation_seconds=preparation_seconds,
                added_latency_seconds=added_latency_seconds,
                audio_seconds=audio_seconds,
                timed_out=recognition_timed_out,
                insufficient_speech=insufficient_speech,
                enrollment=EnrollmentTurn(
                    enrollment_turn_claimed.session_id,
                    enrollment_turn_claimed.satellite_id,
                    captured if enrollment_turn_claimed.source_verified else None,
                    retry_message,
                ) if enrollment_turn_claimed else None,
            )
        else:
            correlated = CorrelatedRecognition(
                user_id=recognition_result.user_id,
                diagnostics=replace(diagnostics),
                profile_signature=getattr(recognition_result, "profile_signature", None),
                engine_id=getattr(recognition_result, "engine_id", "resemblyzer"),
                backend_processing_seconds=getattr(recognition_result, "processing_seconds", 0.0),
                candidate_user_id=recognition_result.candidate_user_id,
                confidence=recognition_result.confidence,
                similarity=recognition_result.similarity,
                margin=recognition_result.margin,
                accepted=recognition_result.accepted,
                all_scores=recognition_result.all_scores,
                stt_entity_id=self.entity_id,
                utterance_sequence=utterance_sequence,
                whisper_pending=whisper_pending,
                stt_seconds=stt_seconds,
                recognition_seconds=recognition_seconds,
                preparation_seconds=preparation_seconds,
                added_latency_seconds=added_latency_seconds,
                audio_seconds=audio_seconds,
            )

            _LOGGER.debug(
                "Speaker recognition accepted=%s duration=%.3fs added_latency=%.3fs",
                recognition_result.accepted, recognition_seconds, added_latency_seconds,
            )

        if enrollment_turn_claimed:
            # Prompted audio and placeholder decisions stay out of event
            # listeners, review history, diagnostics and model evaluation.
            if provider_error is not None:
                raise provider_error
            if not _usable_transcript(result):
                # There is no Conversation step for a failed transcription.
                # A later typed command on this same task must remain usable.
                return result
            set_correlated_recognition(correlated, turn)
            # Local intents may run before our Conversation proxy. Once the
            # source is proven, never hand the training transcript to them.
            if correlated.enrollment is not None and correlated.enrollment.captured is not None:
                return SpeechResult(correlated.enrollment.reply, SpeechResultState.SUCCESS)
            return result

        if live_test_claimed:
            threshold = _diagnostic_threshold(self.hass)
            record_live_test_result(
                self.hass,
                None,
                correlated,
                threshold=threshold,
                identity_eligible=bool(
                    correlated.accepted
                    and correlated.confidence >= threshold
                    and correlated.user_id
                ),
            )

        if provider_error is None and source_entity is not None:
            set_correlated_recognition(correlated, turn)
        self.hass.bus.async_fire(
            "speaker_recognition_detected",
            {
                "user_id": correlated.user_id,
                "candidate_user_id": correlated.candidate_user_id,
                "confidence": correlated.confidence,
                "similarity": correlated.similarity,
                "margin": correlated.margin,
                "accepted": correlated.accepted,
                "recognition_status": correlated.recognition_status,
                **asdict(correlated.diagnostics),
                "all_scores": correlated.all_scores,
                "profile_signature": correlated.profile_signature,
                "engine_id": correlated.engine_id,
                "backend_processing_seconds": correlated.backend_processing_seconds,
                "whispering": correlated.whispering,
                "whisper_score": correlated.whisper_score,
                "whisper_available": correlated.whisper_available,
                "whisper_pending": correlated.whisper_pending,
                "entity_id": self.entity_id,
                "utterance_sequence": utterance_sequence,
                "stt_seconds": stt_seconds,
                "recognition_seconds": recognition_seconds,
                "preparation_seconds": preparation_seconds,
                "added_latency_seconds": added_latency_seconds,
                "audio_seconds": audio_seconds,
            },
        )

        if provider_error is not None:
            raise provider_error
        return result
