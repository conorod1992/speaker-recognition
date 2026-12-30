"""Snapshot labelled scores on HA's loop. Run simulations in its executor."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from uuid import uuid4

from .assist_metrics import summarize_assist, summarize_speakers
from .calibration import analyze_backend_thresholds, analyze_thresholds, compare_saved_policies
from .const import (
    CONF_CONVERSATION_ENTITY, CONF_ENTRY_TYPE, CONF_MIN_CONFIDENCE, CONF_VOICE_SAMPLES,
    DEFAULT_MIN_CONFIDENCE, DOMAIN, ENTRY_TYPE_CONVERSATION, ENTRY_TYPE_MAIN,
    IDENTITY_NON_ADMINS, IDENTITY_PERSONALIZATION_ONLY, effective_identity_policy,
    threshold_option,
)
from .recognition import SpeakerRecognition
from .telemetry import get_decision_history

_DEFAULT_POLICY = {"min_similarity": 0.55, "min_margin": 0.05}


@dataclass(frozen=True)
class CalibrationInputs:
    history_revision: int
    main: str | None
    engine: str
    profiles: str | None
    similarity: float
    margin: float
    proxies: tuple[tuple[str, str, str | None, float], ...]
    active_users: frozenset[str] = frozenset()
    identity_policies: tuple[tuple[str, str], ...] = ()
    admins: frozenset[str] = frozenset()
    campplus_policy: tuple[float, float] | None = None


class CalibrationChanged(RuntimeError):
    """The recommendation displayed by the panel is no longer current."""


async def _inputs(hass, history) -> CalibrationInputs:
    main = None
    proxies = []
    identity_policies = []
    for entry in hass.config_entries.async_entries(DOMAIN):
        kind = entry.data.get(CONF_ENTRY_TYPE, ENTRY_TYPE_MAIN)
        if kind == ENTRY_TYPE_MAIN:
            main = entry
        elif kind == ENTRY_TYPE_CONVERSATION:
            options = {**entry.data, **entry.options}
            identity_policies.append((entry.entry_id, effective_identity_policy(entry.data, entry.options)))
            proxies.append((
                entry.entry_id, entry.title, options.get(CONF_CONVERSATION_ENTITY),
                float(options.get(CONF_MIN_CONFIDENCE, DEFAULT_MIN_CONFIDENCE)),
            ))
    runtime = getattr(main, "runtime_data", None)
    engine, profiles = "resemblyzer", None
    active_users: frozenset[str] = frozenset()
    policy = _DEFAULT_POLICY
    if isinstance(runtime, SpeakerRecognition):
        engine = runtime.engine_id
        eligible = await runtime._eligible_users()
        active_users = frozenset((eligible & runtime.enrolled_users) - runtime.restore_failures)
        profiles = runtime.profile_signature(set(active_users))
        policy = runtime.backend_policy
    elif main is not None and main.options.get(CONF_VOICE_SAMPLES):
        profiles = "unavailable"
    comparison = None
    if main is not None:
        policy = main.options.get(threshold_option(engine), policy)
        if engine == "resemblyzer" and getattr(runtime, "shadow_engine_id", None) == "campplus":
            saved = main.options.get(threshold_option("campplus"), {})
            comparison = (saved.get("min_similarity", 0.45), saved.get("min_margin", 0.05))
    admins = frozenset(
        user.id for user in await hass.auth.async_get_users()
        if user.id in active_users and (user.is_admin or user.is_owner)
    )
    return CalibrationInputs(
        history.revision if history else -1, main.entry_id if main else None,
        engine, profiles, float(policy["min_similarity"]), float(policy["min_margin"]),
        tuple(proxies), active_users, tuple(identity_policies), admins, comparison,
    )


def _calculate(inputs: CalibrationInputs, records: list[dict]) -> dict:
    """Pure worker with no Home Assistant object or live history references."""
    observed = summarize_assist(records)
    records = [row for row in records if row.get('feedback')]
    policies = dict(inputs.identity_policies)

    def applicable(row: dict) -> bool:
        # Replay against today's permissions, including for decisions made
        # before this setting existed. Never turn a blocked match into a miss.
        policy = policies.get(row.get("conversation_entry_id"))
        if (row.get("identity_blocked_reason") or row.get("signed_in_context")
                or policy == IDENTITY_PERSONALIZATION_ONLY):
            return False
        return policy != IDENTITY_NON_ADMINS or not any(
            isinstance(row.get(key), str) and row[key] in inputs.admins
            for key in ("candidate_user_id", "actual_user_id")
        )

    comparable = [
        row for row in records
        if inputs.profiles and inputs.profiles != "unavailable"
        and row.get("engine_id", "resemblyzer") == inputs.engine
        and row.get("profile_signature") == inputs.profiles
    ]
    speakers = summarize_speakers(comparable, set(inputs.active_users))
    # Preserve the observed outcomes and all acoustic evidence. Mask only
    # the application outcomes used by threshold and per-proxy replay.
    replay = [row if applicable(row) else {**row, "identity_applied": None} for row in comparable]
    policy = {"min_similarity": inputs.similarity, "min_margin": inputs.margin}
    entries = []
    for entry_id, title, source, threshold in inputs.proxies:
        # Do not infer identity applicability from STT, existing signed-in
        # contexts or old decisions without an explicit anonymous outcome.
        scoped = [
            row for row in replay if row.get("conversation_entry_id") == entry_id
            and type(row.get("identity_applied")) is bool
        ]
        analysis = analyze_thresholds(scoped, threshold, policy)
        analysis["excluded_count"] = len(records) - analysis["labelled_count"]
        entries.append({
            "entry_id": entry_id, "title": title, "conversation_entity": source, "analysis": analysis,
            "identity_policy": policies.get(entry_id),
        })
    backend = None
    if inputs.main:
        analysis = analyze_backend_thresholds(
            replay, policy, engine_id=inputs.engine,
            proxy_thresholds={entry[0]: entry[3] for entry in inputs.proxies},
        )
        analysis["excluded_count"] = len(records) - analysis["labelled_count"]
        backend = {"entry_id": inputs.main, "analysis": analysis}
    return {
        "conversation_entries": entries, "backend": backend,
        "comparison": compare_saved_policies(
            comparable, (inputs.similarity, inputs.margin), inputs.campplus_policy, inputs.active_users,
        ) if inputs.campplus_policy else None,
        "speakers": speakers,
        "observed": observed, "analysis_id": uuid4().hex,
    }


async def async_calibration(hass, *, applying=False, analysis_id=None) -> dict:
    """Coalesce concurrent panel reads and never apply a stale worker result."""
    data = hass.data.setdefault(DOMAIN, {})
    async with data.setdefault("calibration_lock", asyncio.Lock()):
        for _ in range(2):
            history = get_decision_history(hass)
            inputs = await _inputs(hass, history)
            cache = data.get("calibration_cache")
            if cache is not None and cache[0] == inputs:
                result = cache[1]
            else:
                records = history.calibration_snapshot() if history else []
                result = await hass.async_add_executor_job(_calculate, inputs, records)
                if inputs != await _inputs(hass, get_decision_history(hass)):
                    if applying:
                        raise CalibrationChanged
                    continue
                data["calibration_cache"] = (inputs, result)
            if analysis_id is not None and result["analysis_id"] != analysis_id:
                raise CalibrationChanged
            return result
    raise CalibrationChanged
