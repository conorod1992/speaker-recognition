import { icon } from "./speaker-recognition-view.js";

const reasons = {
  insufficient_speech: ["Too little speech", "Try a longer request, closer to the microphone."],
  post_stt_deadline: ["Speaker wait expired", "If this repeats, check added delay before increasing the speaker wait."],
  queue_busy: ["Recognition busy", "Try again after the other request or profile update finishes."],
  request_timeout: ["Request timed out", "Check the connection and response time of the recognition service."],
  stale_revision: ["Profile changed", "Refresh Voices and check that all affected profiles are active."],
  backend_unavailable: ["Service unavailable", "Check that the recognition service is running and reachable."],
  provider_failure: ["Transcription failed", "Check the speech-to-text provider and try again."],
  no_profiles: ["No active voices", "Enroll someone or check the profile status in Voices."],
  unsupported_audio: ["Unsupported audio", "Check the audio format from the speech-to-text source."],
  invalid_response: ["Invalid response", "Check the recognition service version and logs."],
  unavailable: ["Recognition unavailable", "Check the connection and profile status."],
};

export function reasonFor(item) {
  if (item.recognition_reason) return item.recognition_reason;
  if (item.recognition_status === "timeout") return "post_stt_deadline";
  if (item.recognition_status === "insufficient_speech") return "insufficient_speech";
  return item.recognition_status === "unavailable" ? "unavailable" : "";
}

export function reasonText(p, reason, advice = false) {
  return p._t((reasons[reason] || reasons.unavailable)[advice ? 1 : 0]);
}

export function reasonLabel(p, reason, advice = false) {
  return p._escape(reasonText(p, reason, advice));
}

function matched(item) {
  return (item.accepted || item.identity_eligible) && item.user_id;
}

export function recognitionOutcome(p, item) {
  const reason = reasonFor(item);
  if (reason) return reasonLabel(p, reason);
  return matched(item) ? p._label("Matched {name}", { name: p._userName(item.user_id) }) : p._label("No match");
}

export function appliedOutcome(p, item) {
  if (item.signed_in_context === true) return p._label("Assist kept the signed-in user");
  if (item.conversation_checked === false) {
    const active = p._liveBusy || (item.session_id && p._status?.live_test_active?.session_id === item.session_id);
    return p._label(active && item.recognition_reason !== "provider_failure"
      ? "Waiting for the Conversation proxy" : "No Conversation result");
  }
  if (item.identity_applied === true) return p._label("Assist used {name}", { name: p._userName(item.user_id) });
  const blocked = {
    admin: "Voice permissions exclude administrators",
    personalization_only: "Personalization only · No account applied",
    inactive_user: "Account inactive",
    stale_profile: "Voice profile changed · No account applied",
  };
  if (Object.hasOwn(blocked, item.identity_blocked_reason)) return p._label(blocked[item.identity_blocked_reason]);
  if (item.identity_applied === false) return p._label("Assist did not use a voice identity");
  return p._label(item.conversation_entry_id ? "Assist identity unconfirmed" : "No Conversation result");
}

export function renderDetails(p, item) {
  const t = p._label.bind(p);
  const number = value => Number(value).toFixed(3);
  const thresholds = item.backend_thresholds;
  const hasLead = item.margin != null && (!item.all_scores || Object.keys(item.all_scores).length > 1);
  const gates = [];
  if (!reasonFor(item) && item.similarity != null) {
    gates.push(["Similarity", item.similarity, thresholds?.min_similarity]);
    if (hasLead) gates.push(["Lead over runner-up", item.margin, thresholds?.min_margin, item.margin === 0]);
    if (!item.signed_in_context && !item.identity_blocked_reason && (item.conversation_checked || item.conversation_entry_id)) {
      gates.push(["Assist identity", item.confidence, item.threshold]);
    }
  }
  const metrics = [
    ["Recognition", item.recognition_seconds], ["Speech-to-text", item.stt_seconds],
    ["Audio preparation", item.preparation_seconds], ["Service time", item.backend_processing_seconds],
    ["Queue", item.queue_seconds], ["Preprocessing", item.preprocessing_seconds],
    ["Embedding", item.embedding_seconds], ["Scoring", item.scoring_seconds],
  ];
  const scores = Object.entries(item.all_scores || {}).sort((a, b) => b[1] - a[1]);
  return `<details class="decisionDiagnostics" data-key="diagnostics">
    <summary>${t("Why this result?")}</summary>
    ${gates.length ? `<p>${t("Similarity measures how closely voices match. It is not a probability.")}</p>
      ${item.candidate_user_id ? `<p>${t("Closest voice · {name}", { name: p._userName(item.candidate_user_id) })}</p>` : ""}
      <dl class="facts">${gates.filter(([, value]) => value != null).map(([label, value, minimum, tied]) => `<dt>${t(label)}</dt>
        <dd>${number(value)}${tied ? `<br><small class="warning">${t("Tied scores cannot identify a speaker.")}</small>` :
          minimum == null ? "" : `<br><small class="${value < minimum ? "warning" : ""}">${t(value < minimum ? "Below minimum {n}" : "Minimum {n}", { n: number(minimum) })}</small>`}</dd>`).join("")}</dl>` : ""}
    ${item.added_latency_seconds == null ? "" : `<p><b>${t("{delay} added to Assist", { delay: p._formatMs(item.added_latency_seconds) })}</b></p>`}
    <dl class="facts">${metrics.filter(([, value]) => value != null).map(([label, seconds]) =>
      `<dt>${t(label)}</dt><dd>${p._formatMs(seconds)}</dd>`).join("")}
      ${item.audio_seconds == null ? "" : `<dt>${t("Audio length")}</dt><dd>${Number(item.audio_seconds).toFixed(1)} s</dd>`}
    </dl>
    ${scores.length ? `<details data-key="scores"><summary>${t("All voice scores")}</summary>
      <dl class="facts">${scores.map(([id, value]) => `<dt>${p._escape(p._userName(id))}</dt><dd>${number(value)}</dd>`).join("")}</dl>
    </details>` : ""}
  </details>`;
}

function feedback(p, item) {
  const t = p._label.bind(p);
  const id = p._escape(item.decision_id);
  const selected = p._feedbackSelections.get(item.decision_id);
  const correcting = selected !== undefined;
  const accepted = matched(item);
  const disabled = p._reviewBusy ? "disabled" : "";
  const choices = p._status.users.filter(user => p._status.enrolled_users?.includes(user.id) && user.id !== accepted);
  if (accepted) choices.push({ id: "__unknown__", name: p._t("Unenrolled guest") });
  const valid = choices.some(choice => choice.id === selected);
  const ignore = !item.feedback ? `<button class="link" data-review-ignore="${id}" ${disabled}>${t("Ignore")}</button>` : "";
  if (reasonFor(item)) return `<div class="row"><p class="grow">${reasonLabel(p, reasonFor(item), true)}</p>${ignore}</div>`;
  const question = accepted ? t("Was this {name}?", { name: p._userName(accepted) }) : t("Was this an unenrolled guest?");
  const actions = `<div class="feedback-actions row" data-feedback-card="${id}" data-key="actions" role="group" aria-label="${question}">
    ${correcting ? `<label>${t("Who actually spoke?")}
        <select data-feedback-speaker ${disabled}>
          <option value="" ${!valid ? "selected" : ""}>${t("Choose who spoke")}</option>
          ${choices.map(choice => `<option value="${p._escape(choice.id)}" ${selected === choice.id ? "selected" : ""}>${p._escape(choice.name)}</option>`).join("")}
        </select>
      </label>
      <button class="primary" data-feedback="${accepted ? "wrong_speaker" : "missed_speaker"}" ${valid ? disabled : "disabled"}>${t("Save")}</button>
      <button class="link" data-cancel-correction>${t("Cancel")}</button>`
    : `${item.feedback ? `<strong>${question}</strong>` : ""}
      <button data-feedback="correct" ${disabled}>${icon("tick")}${t("Yes")}</button>
      ${choices.length ? `<button data-correct-person ${disabled}>${t("No")}</button>` : ""}
      ${ignore}`}
  </div>`;
  if (!item.feedback) return actions;
  const contradictory = (item.feedback === "correct" && accepted && !item.identity_eligible && item.actual_user_id !== item.user_id)
    || (item.feedback === "wrong_speaker" && item.actual_user_id && item.actual_user_id === item.user_id);
  const actual = item.feedback === "correct" && item.identity_eligible ? item.user_id : item.actual_user_id;
  const canPromote = item.has_audio && !contradictory && !item.promoted_user_id && p._status.enrolled_users?.includes(actual);
  return `<div data-key="saved">
    <p class="feedback-saved ${contradictory ? "warning" : "good"}">${contradictory ? t("Feedback needs correction before it can be used.")
      : actual ? t("Confirmed speaker · {name}", { name: p._userName(actual) }) : t("Confirmed unenrolled guest")}</p>
    <details data-key="change"><summary>${t("Change feedback")}</summary>${actions}</details>
    ${canPromote ? `<button data-promote-decision="${id}" ${disabled}>${t("Add to voice profile")}</button>` : ""}
    ${item.promoted_user_id ? `<small>${t("Previously added to profile training material")}</small>` : ""}
  </div>`;
}

export function renderDecision(p, item) {
  const t = p._label.bind(p);
  const id = p._escape(item.decision_id);
  const url = p._reviewAudioUrls.get(item.decision_id);
  const meta = [p._sourceName(item), p._reviewWhen(item.created_at)].filter(Boolean).join(" · ");
  return `<article class="review reviewDecision" data-key="row-${id}" data-decision-id="${id}">
    <div class="row between" data-key="header">
      <div class="grow">
        <h3>${item.feedback || reasonFor(item) ? recognitionOutcome(p, item) : matched(item)
          ? t("Was this {name}?", { name: p._userName(item.user_id) }) : t("Was this an unenrolled guest?")}</h3>
        <div>${appliedOutcome(p, item)}</div>
        <small>${p._escape(meta)}</small>
      </div>
      ${item.has_audio ? (url ? "" : `<button data-review-play="${id}">${icon("play")}${t("Play")}</button>`)
        : `<small>${t(p._history?.retention?.enabled === false ? "Audio off" : "Clip expired or unavailable")}</small>`}
    </div>
    ${item.has_audio && url ? `<audio data-key="player" aria-label="${t("Review recording")}" controls preload="metadata"
       data-review-audio="${id}" src="${p._escape(url)}"></audio>` : ""}
    ${feedback(p, item)}
    ${renderDetails(p, item)}
  </article>`;
}
