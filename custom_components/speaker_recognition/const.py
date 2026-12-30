"""Constants for speaker recognition integration."""

from __future__ import annotations

from typing import Any, Mapping
from urllib.parse import urlsplit

DOMAIN = "speaker_recognition"
SIGNAL_SATELLITE_TURN = f"{DOMAIN}_satellite_turn"


def threshold_option(engine_id: str) -> str:
    """Keep the original Resemblyzer key, including on upgrade and rollback."""
    if engine_id == "resemblyzer":
        return "acceptance_thresholds"
    return f"{engine_id}_acceptance_thresholds"

# Configuration keys
CONF_BACKEND_URL = "backend_url"
CONF_BACKEND_TOKEN = "backend_token"
CONF_VOICE_SAMPLES = "voice_samples"
CONF_USER = "user"
CONF_SAMPLES = "samples"
CONF_SAMPLE = "sample"
CONF_FINISH_ENROLLMENT = "finish_enrollment"
CONF_ENROLLMENT_ACTION = "enrollment_action"
CONF_PENDING_ENROLLMENT = "pending_enrollment"

# Sub-entry types
CONF_ENTRY_TYPE = "entry_type"
ENTRY_TYPE_MAIN = "main"
ENTRY_TYPE_STT = "stt"
ENTRY_TYPE_CONVERSATION = "conversation"

# STT configuration
CONF_STT_ENTITY = "stt_entity"
CONF_USE_BASIC_DSP = "use_basic_dsp"
CONF_SPEAKER_WAIT_MS = "speaker_wait_ms"
DEFAULT_SPEAKER_WAIT_MS = 300
MAX_SPEAKER_WAIT_MS = 2000

# Conversation configuration
CONF_CONVERSATION_ENTITY = "conversation_entity"
CONF_MIN_CONFIDENCE = "min_confidence"
CONF_IDENTITY_POLICY = "identity_policy"
IDENTITY_NON_ADMINS = "non_admins"
IDENTITY_PERSONALIZE_ALL = "personalize_all"
IDENTITY_PERSONALIZATION_ONLY = "personalization_only"
IDENTITY_ALL_USERS = "all_users"
IDENTITY_POLICIES = (IDENTITY_NON_ADMINS, IDENTITY_PERSONALIZE_ALL, IDENTITY_PERSONALIZATION_ONLY, IDENTITY_ALL_USERS)
CONF_SPEAKER_NOTE_ENABLED = "speaker_note_enabled"
CONF_SPEAKER_NOTE_TEMPLATE = "speaker_note_template"

# Defaults
DEFAULT_BACKEND_URL = "http://localhost:8099"
DEFAULT_MIN_CONFIDENCE = 0.0
DEFAULT_IDENTITY_POLICY = IDENTITY_NON_ADMINS
DEFAULT_SPEAKER_NOTE_ENABLED = False
DEFAULT_SPEAKER_NOTE_TEMPLATE = '[Speaker: {{ user_name or "unknown" }}]'
DEFAULT_USE_BASIC_DSP = False


def explicit_identity_policy(data: Mapping[str, Any], options: Mapping[str, Any]) -> str | None:
    """Distinguish a saved choice from an unreviewed upgrade default."""
    value = options.get(CONF_IDENTITY_POLICY, data.get(CONF_IDENTITY_POLICY))
    return value if value in IDENTITY_POLICIES else None


def effective_identity_policy(data: Mapping[str, Any], options: Mapping[str, Any]) -> str:
    """Older proxies exclude admins until explicitly configured otherwise."""
    return explicit_identity_policy(data, options) or DEFAULT_IDENTITY_POLICY


def effective_backend_url(data: Mapping[str, Any], options: Mapping[str, Any]) -> str:
    """Return the current backend URL using runtime precedence."""
    value = options.get(CONF_BACKEND_URL, data.get(CONF_BACKEND_URL))
    return value if isinstance(value, str) else DEFAULT_BACKEND_URL


def backend_origin(address: str) -> tuple[str, str, int] | None:
    """Validate an HTTP(S) base URL and canonicalize its credential scope."""
    if not isinstance(address, str) or any(
        c.isspace() or ord(c) < 32 or c in "\\?#" for c in address
    ):
        return None
    try:
        url = urlsplit(address)
        if (url.scheme not in ("http", "https") or not url.hostname
                or url.username is not None or url.port == 0
                or url.netloc.endswith(":") or "%" in url.netloc):
            return None
        return url.scheme, url.hostname, url.port or (443 if url.scheme == "https" else 80)
    except ValueError:
        return None


def effective_backend_token(data: Mapping[str, Any], options: Mapping[str, Any]) -> str:
    """Never reuse an earlier credential at a different origin."""
    origin = backend_origin(effective_backend_url(data, options))
    bound = data.get(CONF_BACKEND_URL, DEFAULT_BACKEND_URL)
    if CONF_BACKEND_TOKEN in options:
        bound = options.get("backend_token_url", bound)
    if origin is None or origin != backend_origin(bound):
        return ""
    value = options.get(CONF_BACKEND_TOKEN, data.get(CONF_BACKEND_TOKEN, ""))
    return value if isinstance(value, str) else ""


def backend_options(data: Mapping[str, Any], options: Mapping[str, Any],
                    url: str, token: str = "", *, clear: bool = False) -> dict:
    """Keep a saved secret only for an unchanged origin and a blank password field."""
    if clear:
        token = ""
    elif not token and backend_origin(url) == backend_origin(effective_backend_url(data, options)):
        token = effective_backend_token(data, options)
    return {
        **options, CONF_BACKEND_URL: url,
        CONF_BACKEND_TOKEN: token, "backend_token_url": url,
    }


def save_backend_connection(hass, entry, options: Mapping[str, Any]) -> dict:
    """Keep the secret with the connection, independent of replaceable options."""
    updated = dict(options)
    url = effective_backend_url(entry.data, updated)
    token = effective_backend_token(entry.data, updated)
    updated.pop(CONF_BACKEND_TOKEN, None)
    updated.pop("backend_token_url", None)
    data = {**entry.data, CONF_BACKEND_URL: url, CONF_BACKEND_TOKEN: token}
    hass.config_entries.async_update_entry(entry, data=data, options=updated)
    return updated


def effective_use_basic_dsp(data: Mapping[str, Any], options: Mapping[str, Any]) -> bool:
    """Return whether streaming basic DSP is enabled for an STT proxy."""
    return bool(options.get(CONF_USE_BASIC_DSP, data.get(CONF_USE_BASIC_DSP, False)))


def effective_speaker_wait_ms(options: Mapping[str, Any]) -> int:
    """Return a bounded wait for optional identity after STT finishes."""
    value = options.get(CONF_SPEAKER_WAIT_MS, DEFAULT_SPEAKER_WAIT_MS)
    if type(value) is not int or not 0 <= value <= MAX_SPEAKER_WAIT_MS:
        return DEFAULT_SPEAKER_WAIT_MS
    return value
