import { renderDetails } from "./speaker-recognition-results.js";
import { icon } from "./speaker-recognition-view.js";

// The idle motif is decorative. Capture and playback use the actual microphone
// levels. An imported file never shows a fabricated recording preview.
export function waveform(levels) {
  let path = "";
  for (let i = 0; i < 96; i++) {
    const height = levels
      ? 1 + Math.round(31 * (levels[Math.floor(i * levels.length / 96)] || 0))
      : Math.round(1 + Math.sin(i * .119) ** 4 * (.16 + .84 * Math.sin(i / 30) ** 2) * (10 + 20 * Math.sin(i * 1.98) ** 2));
    path += `M${i * 5 + 2} ${35 - height}v${2 * height}`;
  }
  return path;
}

const idleWave = waveform();

function renderWave(p) {
  if (p._lastWav && !p._takeWave) return "";
  const d = p._recording ? waveform(p._recording.levels) : p._takeWave || idleWave;
  return `<svg class="wave" viewBox="0 0 480 70" preserveAspectRatio="none" aria-hidden="true">
    <path d="${d}" stroke="currentColor" stroke-linecap="round" stroke-width="2.6"/>
  </svg>`;
}

const voiceLabels = { active: "Active profile", checking: "Checking profile", paused: "Profile paused", new: "No profile yet" };

function roster(p) {
  const t = p._label.bind(p);
  const s = p._status;
  const disabled = p._locked() ? "disabled" : "";
  return `<section class="card" id="roster">
    <h3>${t("Household voices")}</h3>
    ${s.users.map(user => {
      const current = user.id === p._userId;
      const name = user.name || user.id;
      const initials = name.trim().split(/\s+/).slice(0, 2).map(word => Array.from(word)[0]).join("").toUpperCase();
      const state = p._voiceState(user.id);
      const n = p._readyIndexes(user.id).length;
      const hasDraft = s.staged?.[user.id]?.length;
      const label = hasDraft ? t("Draft · {n} ready", { n }) : t(voiceLabels[state]);
      return `<button data-key="person-${p._escape(user.id)}" class="person" data-user="${p._escape(user.id)}"
        aria-pressed="${current}" ${disabled}>
        <span class="avatar" aria-hidden="true">${p._escape(initials)}</span>
        <span>${p._escape(name)}<small>${label}</small></span>${icon("next")}
      </button>`;
    }).join("")}
  </section>`;
}

function accountCleanup(p) {
  const t = p._label.bind(p);
  const s = p._status;
  const disabled = p._locked() || p._trainingBlocked() ? "disabled" : "";
  if (!s.inactive_profiles?.length && !s.inactive_drafts?.length) return "";
  return `<section class="card" id="inactive">
    <h3>${t("Inactive or deleted accounts")}</h3>
    <p>${t("These voices are excluded from matching. Review the impact before removing recordings.")}</p>
    ${(s.inactive_profiles || []).map(user => `<div class="row between">
      ${p._escape(user.name)}<button class="danger" data-remove-profile="${p._escape(user.id)}" ${disabled}>${t("Remove profile…")}</button>
    </div>`).join("")}
    ${(s.inactive_drafts || []).map(user => `<div class="row between">
      ${t("{name} · {n} unfinished", { name: user.name, n: user.count })}
      <button class="danger" data-discard-draft="${p._escape(user.id)}" ${p._locked() ? "disabled" : ""}>${t("Discard recordings…")}</button>
    </div>`).join("")}
  </section>`;
}

function profileWarnings(p, canRebuild) {
  const t = p._label.bind(p);
  const s = p._status;
  const progress = s.training_status;
  const restore = s.training_errors?.[p._userId];
  const failed = progress?.state === "failed" && (!progress.user_id || progress.user_id === p._userId);
  const blocked = p._trainingBlocked();
  const warnings = [
    [s.unmanaged_count, "Other backend profiles outside this installation are excluded from matching."],
    [s.invalid_profile_count, "Some stored profiles could not be read. Check backend storage and backups."],
    [s.shadow_conflict_count, "A different experimental profile was excluded from comparisons and left unchanged."],
    [s.changed_remote_count, "A backend profile changed during removal. Its newer copy was kept outside this installation."],
    [s.media_cleanup_pending, "Some old recordings could not be removed. Check media access. Cleanup will retry on reload."],
    [s.shadow_cleanup_deferred, "Re-enable the experimental engine to finish removing its voice profile copies."],
    [s.primary_cleanup_deferred, "Switch back to the previous primary model and reload the integration to finish removing its voice profiles."],
    [s.shadow_cleanup_pending, "Home Assistant will retry removing experimental profile copies."],
  ];
  const updating = progress?.state === "training" || progress?.state === "retrying";
  const issue = restore || failed;
  return `${updating || issue ? `<div class="message ${issue ? "warning" : ""}" id="trainingStatus" role="status">
      ${p._escape(restore || progress?.message || p._t("Checking training status…"))}
      <button class="link" id="refreshTrainingBtn">${t("Check status")}</button>
    </div>` : ""}
    ${warnings.filter(([show]) => show).map(([, message]) => `<p class="warning">${t(message)}</p>`).join("")}
    ${s.profile_conflicts?.[p._userId] ? `<div class="message warning" id="unpaired">
      <strong>${t("Confirm the backend profile")}</strong>
      <p>${t("This voice is paused until you approve rebuilding it from Home Assistant recordings on this backend.")}</p>
      ${canRebuild ? `<button id="rebuildProfileBtn" ${blocked || p._locked() ? "disabled" : ""}>${t("Rebuild from saved recordings")}</button>` : ""}
    </div>` : ""}`;
}

function quality(p) {
  const t = p._label.bind(p);
  const check = p._status.enrollment_quality?.[p._userId];
  if (!check) return "";
  if (check.state === "analyzing") return `<p role="status">${t("Checking this recording…")}</p>`;
  if (check.state === "unavailable") return `<p>${t("Saved. The optional quality check is temporarily unavailable.")}</p>`;
  const labels = {
    good: "Looks good",
    inconsistent: "Sounds different from the others. Consider a retake.",
    insufficient_evidence: "More recordings needed to check this take.",
    insufficient_speech: "Too little speech. Record this take again.",
  };
  const prompts = p._status.phrases.length;
  const items = Object.entries(check.samples || {});
  return `<details data-key="quality-${p._escape(p._userId)}">
    <summary>${t("Recording quality")}</summary>
    ${items.map(([i, item]) => `<p><b>${Number(i) < prompts ? t("Phrase {n}", { n: Number(i) + 1 })
      : t("Confirmed clip {n}", { n: Number(i) - prompts + 1 })}</b> · ${item.duplicate
        ? t("Duplicate audio. Record a fresh take.") : t(labels[item.assessment] || "Could not check")}
      ${item.profile_similarity == null ? "" : `<br><small>${t("Existing profile similarity {score}", { score: Number(item.profile_similarity).toFixed(3) })}</small>`}</p>`).join("")}
    ${check.consistency == null ? "" : `<small>${t("Internal consistency {score}", { score: Number(check.consistency).toFixed(3) })}</small>`}
  </details>`;
}

function queuedClips(p, rows, blocked) {
  if (!rows.length) return "";
  const t = p._label.bind(p);
  const reasons = {
    expired: "Review label expired. Discard this copy.",
    label_changed: "The label changed. Discard this copy.",
    missing: "Training audio unavailable. Restore media access or discard this copy.",
    duplicate: "Duplicate audio. Keep just one copy.",
    insufficient_speech: "Too little speech. Discard this copy.",
  };
  const disabled = p._locked() ? "disabled" : "";
  return `<section class="card" id="trainingQueue">
    <h3>${t("Confirmed clips · {n}", { n: rows.length })}</h3>
    <p>${t("These training copies stay separate from review audio. The original review label must still be valid when you update the profile.")}</p>
    ${blocked && !rows.some(item => item.reason) ? `<p class="warning">${t("Training audio unavailable. Restore media access or discard this copy.")}</p>` : ""}
    ${rows.map((clip, i) => `<div class="divider" data-key="clip-${p._escape(clip.decision_id)}">
      <div class="row between">
        <div class="grow">
          <strong>${p._escape(p._sourceName(clip) || p._t("Confirmed clip {n}", { n: i + 1 }))}</strong>
          <div class="meta">${p._escape(p._reviewWhen(clip.created_at))}</div>
        </div>
        <button class="danger" data-discard-clip="${p._escape(clip.decision_id)}" ${disabled}>${t("Discard…")}</button>
      </div>
      ${clip.reason ? `<p class="warning">${t(reasons[clip.reason] || "Check this recording before training.")}</p>` : ""}
    </div>`).join("")}
    ${p._stagedIndexes().length || p._replacementIndex != null
      ? `<p>${t(p._replacementIndex != null ? "Finish replacing the recording first. These copies will stay queued."
          : "These clips will be included when you finish the new draft.")}</p>`
      : `<button id="trainPromotedBtn" ${blocked || p._lastWav || p._locked() || p._trainingBlocked() ? "disabled" : ""}>${t("Update with confirmed clips")}</button>`}
    ${rows.length > 1 ? `<button class="link danger" id="discardPromotedBtn" ${disabled}>${t("Discard all {n}…", { n: rows.length })}</button>` : ""}
  </section>`;
}

function recorder(p, prompt, replacing) {
  const t = p._label.bind(p);
  const s = p._status;
  const disabled = p._locked() ? "disabled" : "";
  const sources = p._testOnly ? [["mic", "This device"], ["file", "WAV file"]]
    : [["mic", "This device"], ["sat", "Satellite"], ["file", "WAV file"]];
  const satellites = s.enrollment_satellites || s.satellites || [];
  const selected = satellites.find(item => item.entity_id === p._satelliteId);
  let controls;
  if (p._lastWav) {
    controls = `${p._sampleNote ? `<p class="warning">${p._escape(p._sampleNote)}</p>` : ""}
      <div class="row action" id="takePreview">
        <button id="playBtn" ${disabled}>${icon("play")}${t("Play")}</button>
        <button id="retakeBtn" ${disabled}>${t(p._source === "file" ? "Change file" : "Retake")}</button>
        ${p._testOnly ? "" : `<button id="useBtn" class="primary" ${disabled}>${t("Use this take")}</button>`}
      </div>
      ${p._testOnly || (s.backend_profiles || s.enrolled_users)?.length ? `<div class="row action">
        <button id="testBtn" class="${p._testOnly ? "primary" : "link"}" ${p._trainingBlocked() ? "disabled" : disabled}>${t("Test against active voices")}</button>
      </div>` : ""}`;
  } else if (p._source === "sat") {
    controls = satellites.length ? `<div class="row action">
      <select id="satelliteSelect" aria-label="${t("Enrollment satellite")}" ${disabled}>
        ${satellites.map(item => `<option value="${p._escape(item.entity_id)}"
          ${item.entity_id === p._satelliteId ? "selected" : ""} ${item.available ? "" : "disabled"}>
          ${p._escape(item.name || item.entity_id)}${item.available ? "" : " · " + t("Unavailable")}
        </option>`).join("")}
      </select>
      <button class="primary" id="satelliteBtn" ${!selected?.available || p._liveBusy ? "disabled" : disabled}>${icon("sat")}${t("Prompt satellite")}</button>
    </div>
    <p class="help">${selected?.available ? t("Recommended · Use the satellite you normally speak to. Repeat the phrase after the prompt.") : t("Choose an available satellite or another recording source.")}</p>`
      : `<p class="help">${t("No compatible satellite. You can finish enrollment with this device or a WAV file.")}</p>`;
  } else if (p._source === "file") {
    controls = `<div class="row action">
      <input hidden type="file" id="importEnrollmentWav" accept=".wav,audio/wav" aria-label="${t("Import WAV")}" ${disabled}>
      <button id="chooseFile" class="primary" ${disabled}>${icon("file")}${t("Choose WAV file")}</button>
    </div>
    <p class="help">${t("Use a fresh 16-bit PCM take, 8–96 kHz, up to 16 MiB.")}</p>`;
  } else {
    controls = p._canUseMicrophone() ? `<div class="row action">
        <button class="primary" id="recordBtn" ${disabled}>${icon("mic")}${t(p._recordingPending ? "Waiting for permission" : p._recording ? "Recording…" : "Start recording")}</button>
      </div>
      <p class="help">${t("Read naturally at your usual speaking volume.")}</p>`
      : `<p class="help warning">${t("Microphone unavailable. Open Home Assistant over HTTPS, use a satellite or import a WAV file.")}</p>`;
  }
  return `<div id="recorder">
    <div class="source${p._testOnly ? " testSources" : ""}" role="group" aria-label="${t("Recording source")}">
      ${sources.map(([id, label]) => `<button data-source="${id}" aria-pressed="${p._source === id}" ${disabled}>
        ${icon(id)}${t(label)}
      </button>`).join("")}
    </div>
    ${p._testOnly && p._source === "file" ? "" : `<div class="prompt" data-key="prompt">
      <small>${p._testOnly ? t("Test recording") : replacing ? t("Replacement phrase") : t("Phrase {n} of {total}", { n: prompt + 1, total: s.phrases.length })}</small>
      <blockquote>“${p._testOnly ? t("A small bird landed on the windowsill this morning.") : p._escape(s.phrases[prompt])}”</blockquote>
      ${renderWave(p)}
    </div>`}
    ${controls}
  </div>`;
}

function recordingFeedback(p) {
  return p._notice(p._message, p._messageTone, "voiceNotice") +
    (p._voiceTestResult?.similarity == null ? "" : renderDetails(p, p._voiceTestResult));
}

function testRecording(p) {
  const t = p._label.bind(p);
  return `<p>${t("Compare a fresh recording with active voices. This test leaves profiles, drafts and review history unchanged.")}</p>
    ${recorder(p)}
    ${recordingFeedback(p)}
    <button class="link" id="endRecordingTest" ${p._locked() ? "disabled" : ""}>${t(p._lastWav ? "End test and discard recording" : "Close test")}</button>`;
}

function draft(p, state, clips, missingPromotions) {
  const t = p._label.bind(p);
  const s = p._status;
  const staged = p._stagedIndexes();
  const ready = p._readyIndexes();
  const disabled = p._locked() ? "disabled" : "";
  const replacing = p._replacementIndex != null;
  const min = replacing ? 1 : s.minimum_samples || 5;
  const invalid = ready.length !== staged.length;
  const enough = ready.length >= min;
  const usable = enough && !invalid && !missingPromotions;
  const canFinish = usable && !p._trainingBlocked() && !p._lastWav && !p._locked();
  const prompt = replacing ? clips.find(item => item.index === p._replacementIndex)?.prompt_index ?? 0 : p._sampleIndex;
  const missing = p._unavailableIndexes();
  const duplicate = p._duplicateIndexes();
  const numbers = indexes => indexes.map(i => Number(i) + 1).join(", ");
  const quiet = staged.filter(i => !ready.includes(i) && !missing.includes(i) && !duplicate.includes(i));
  const uncertain = ready.filter(i => s.enrollment_quality?.[p._userId]?.samples?.[i]?.assessment === "inconsistent");
  const recording = !enough || invalid || p._recordWhenReady || p._lastWav;
  const update = state !== "new";
  const progress = replacing
    ? `<div class="row between"><strong>${t("Replacing recording {n}", { n: p._replacementIndex + 1 })}</strong>
      ${staged.length ? "" : `<button id="cancelReplaceBtn" ${disabled}>${t("Cancel replacement")}</button>`}</div>
      <p>${t(enough ? "Replacement saved as a draft. Apply it to keep all other recordings." : "Read the original phrase to change just this recording.")}</p>`
    : `<div class="row between">
      <strong>${ready.length > min ? t("{n} ready", { n: ready.length }) : t("{n} of {min} ready", { n: ready.length, min })}</strong>
      <small>${t(invalid ? "Retake needed" : missingPromotions ? "Check queued clips" : enough ? "Ready to train" : "{n} more needed", { n: min - ready.length })}</small>
    </div>
    <div class="steps" role="group" aria-label="${t("Recording progress")}">
      ${s.phrases.map((_, i) => {
        const done = ready.includes(i);
        const retake = staged.includes(i) && !done;
        const current = i === prompt && recording;
        const label = done ? "Phrase {n} saved" : missing.includes(i) ? "Phrase {n} unavailable"
          : retake ? "Phrase {n} needs a retake" : "Phrase {n}";
        return `<button class="sample ${done ? "done" : retake ? "warning" : ""}" data-sample="${i}"
          aria-label="${t(label, { n: i + 1 })}" title="${t(label, { n: i + 1 })}" ${current ? 'aria-current="step"' : ""} ${disabled}>
          ${done && !current ? icon("tick") : i + 1}${retake ? " !" : ""}
        </button>`;
      }).join("")}
    </div>`;
  return `<div id="selectedEnrollmentStatus">
    ${progress}
    ${missing.length ? `<p class="warning" role="status">${replacing ? t("The replacement recording is unavailable.") :
      t("Missing audio for phrase {n}.", { n: numbers(missing) })} ${t("Restore media access and reload the integration, record again or discard the draft.")}</p>` : ""}
    ${duplicate.length ? `<p class="warning">${t("Duplicate audio on phrase {n}. Record a fresh take.", { n: numbers(duplicate) })}</p>` : ""}
    ${quiet.length ? `<p class="warning">${t("Too little speech on phrase {n}. Retake it.", { n: numbers(quiet) })}</p>` : ""}
    ${uncertain.length ? `<p>${t("Phrase {n} sounds different. Consider a retake.", { n: numbers(uncertain) })}</p>` : ""}
    ${missingPromotions ? `<p class="warning">${t("Check the flagged confirmed clips before training.")}</p>` : ""}
  </div>
  ${(enough || staged.length >= min) && !p._lastWav ? `<div class="row action">
    <button id="commitBtn" class="primary" ${canFinish ? "" : "disabled"}>${icon("tick")}
      ${t(replacing ? "Apply replacement" : update ? "Update profile" : "Create profile")}</button>
    ${replacing && !recording ? `<button id="redoReplacement" data-sample="0" ${disabled}>${t("Retake")}</button>` : ""}
  </div>
  ${update ? `<p class="help">${t("Keep these recordings until training is confirmed. Voice matching may pause during the update.")}</p>` : ""}
  ${!recording && !replacing && ready.length < s.phrases.length ? `<p class="help">${t("You can also select the remaining phrase for an extra take.")}</p>` : ""}` : ""}
  ${recording ? recorder(p, prompt, replacing) : ""}
  ${recordingFeedback(p)}
  ${quality(p)}
  ${staged.length ? `<details data-key="draft-${p._escape(p._userId)}">
    <summary>${t("Manage draft")}</summary>
    <p>${t("Use different distances and your usual satellite. Any five clear, distinct phrases count.")}</p>
    <button class="danger" id="discardStagedBtn" ${disabled}>${t("Discard unfinished recordings…")}</button>
  </details>` : p._editing && !replacing ? `<button class="link" id="closeDraftBtn" ${disabled}>${t("Cancel new draft")}</button>` : ""}`;
}

function activeProfile(p, clips, state) {
  const t = p._label.bind(p);
  const s = p._status;
  const disabled = p._locked() ? "disabled" : "";
  const promoted = s.profile_promoted_counts?.[p._userId] || 0;
  const canTest = state === "active" && s.satellites?.some(satellite => satellite.available);
  return `${p._notice(p._message, p._messageTone, "voiceNotice")}
    ${state !== "active" ? `<p>${t("Check the profile and backend status before retraining.")}</p>` : ""}
    ${state !== "active" ? "" : `<div class="row action">
      ${canTest ? `<button id="testTrainedVoice" class="primary" ${disabled}>${icon("test")}${t("Test this voice on a satellite")}</button>` : ""}
      <button id="openRecordingTest" class="${canTest ? "link" : "primary"}" ${disabled}>${icon("mic")}${t("Test a recording")}</button>
    </div>`}
    ${promoted ? `<p>${t("Includes {n} confirmed Assist recordings.", { n: promoted })}</p>` : ""}
    ${clips.length && s.versioned_profiles === false ? `<p>${t("Update the backend to replace a single recording safely.")}</p>` : ""}
    ${clips.length && s.versioned_profiles !== false ? `<div class="divider">
      <label>${t("Replace one recording")}
        <select id="replaceSampleSelect" ${disabled}>
          <option value="" selected>${t("Choose a recording")}</option>
          ${clips.map(clip => `<option value="${Number(clip.index)}">${Number(clip.index) + 1}. ${clip.promoted
            ? t("Confirmed Assist recording") : p._escape(clip.phrase || p._t("Recording"))}</option>`).join("")}
        </select>
      </label>
    </div>` : ""}
    <button id="newDraftBtn" ${disabled}>${t("Start a new draft")}</button>
    <p>${t("The current profile stays in use until you update it. Use five different takes to retrain.")}</p>`;
}

export function renderVoices(p) {
  const t = p._label.bind(p);
  const s = p._status;
  const user = p._userId;
  if (!user) return `<section class="card">${t("Add a Home Assistant user to enroll a voice.")}</section>${accountCleanup(p)}`;
  const state = p._voiceState(user);
  const staged = p._stagedIndexes();
  const clips = s.profile_clips?.[user] || [];
  const replacing = p._replacementIndex != null;
  const promoted = (s.promoted_samples || []).filter(item => item.user === user);
  const missing = !replacing && (s.unavailable_promotions?.includes(user) || promoted.some(item => item.reason));
  const editing = state === "new" || p._editing || staged.length || replacing;
  const labels = [];
  if (state !== "new") labels.push(voiceLabels[state]);
  if (staged.length) labels.push("Draft saved");
  const pending = p._pendingCount();
  const summary = p._trainingSummary(s.training_details?.[user]);
  return `${p._setupHint?.("enrollment") || ""}<div class="grid" data-key="voices">
    <div class="stack" id="voiceMain">
      <section class="card" id="voiceTask">
        <div class="row between heading">
          <h2 class="personPicker">
            ${state === "new" ? t("Enroll {name}", { name: p._userName(user) }) : p._escape(p._userName(user))}
            ${s.users.length > 1 ? icon("next") : ""}
            <select id="userSelect" aria-label="${t("Choose a person")}" ${p._locked() ? "disabled" : ""}>
              ${s.users.map(item => `<option value="${p._escape(item.id)}" ${item.id === user ? "selected" : ""}>
                ${p._escape(item.name)}</option>`).join("")}
            </select>
          </h2>
          <div class="row">${labels.map(label => `<span class="tag ${label === voiceLabels.paused ? "quiet" : ""}">${t(label)}</span>`).join("")}</div>
        </div>
        ${profileWarnings(p, !p._testOnly && clips.length && !staged.length && !promoted.length && !replacing)}
        ${p._testOnly ? testRecording(p) : editing ? draft(p, state, clips, missing) : activeProfile(p, clips, state)}
      </section>
      ${p._testOnly ? "" : queuedClips(p, promoted, missing)}
      ${state !== "new" ? p._renderProfileHealth?.() || "" : ""}
      ${!p._testOnly && (summary || s.removal_previews?.[user]) ? `<details class="card" data-key="manage-${p._escape(user)}">
        <summary>${t("Manage profile")}</summary>
        ${summary ? `<p id="profileTrainingDetails">${t("Last training")} · ${p._escape(summary)}</p>` : ""}
        ${s.removal_previews?.[user] ? `<button class="danger" data-remove-profile="${p._escape(user)}"
          ${p._trainingBlocked() || p._locked() ? "disabled" : ""}>${t("Remove selected voice…")}</button>` : ""}
      </details>` : ""}
    </div>
    <aside class="stack" id="voiceSide">
      ${roster(p)}
      ${pending ? `<section class="card" id="recentRequests">
        <h3>${t("Recent requests")}</h3>
        <p>${t("{n} waiting for review. Your feedback helps tune recognition.", { n: pending })}</p>
        <button class="link" data-section="calibration">${t("Open review")}${icon("next")}</button>
      </section>` : ""}
      ${accountCleanup(p)}
    </aside>
  </div>`;
}
