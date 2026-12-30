import "./speaker-recognition-enhancement-panel.js";
import { icon } from "./speaker-recognition-view.js";

const BasePanel = customElements.get("speaker-recognition-test-panel");

class SpeakerRecognitionSettingsPanel extends BasePanel {
  constructor() {
    super();
    this._permissionsTarget = new URLSearchParams(window.location.search).get("voice_permissions");
    if (this._permissionsTarget) this._panelSection = "settings";
    this._settings = null;
    this._profileHealth = null;
    this._settingsMessage = "";
    this._settingsBusy = "";
    this._settingsDrafts = new Map();
    this._editBase = new Map();
    for (const event of ["input", "change"]) {
      this.shadowRoot.addEventListener(event, e => this._rememberDraft(e.target));
    }
  }

  _onStatus(before, silent) {
    super._onStatus(before, silent);
    if (!silent || !this._settings && !this._inFlight.has("settings")) this._refreshSettings(true);
    const changed = before?.profile_signature !== this._status.profile_signature;
    if (changed || !silent) {
      this._inFlight.delete("health");
      this._profileHealth = null;
      this._healthTime = null;
    }
    if (changed) {
      this._inFlight.delete("analysis");
      this._calibration = null;
      if (this._panelSection === "calibration") this._refreshCalibration(true);
    }
    this._ensureHealth();
  }

  _ensureHealth() {
    if (this._panelSection !== "enrollment" || this._profileHealth ||
        this._inFlight.has("health") || this._voiceState(this._userId) !== "active") return;
    this._refreshProfileHealth();
  }

  _refreshProfileHealth() {
    const signature = this._status?.profile_signature;
    return this._query("health", { type: "speaker_recognition/profile_health" }, data => {
      if (signature !== this._status?.profile_signature || (signature && data.profile_signature !== signature)) {
        this._profileHealth = { available: false, stale: true };
        return;
      }
      this._profileHealth = data;
      this._healthTime = new Date();
    }, () => { this._profileHealth = { available: false }; });
  }

  _renderProfileHealth() {
    const t = this._label.bind(this);
    const health = this._profileHealth;
    const user = this._userId;
    const name = this._userName(user);
    const state = this._voiceState(user);
    const match = health?.profiles?.find(item => item.user_id === user);
    const stale = health?.stale || this._status.profile_signature && health?.profile_signature !== this._status.profile_signature;
    const current = state === "active" && health?.available && match && !stale;
    const heading = `<div class="row between"><h3>${t("Voice check · {name}", { name })}</h3>
      <button class="flat" id="checkHealth" aria-label="${t("Check profile again")}">${icon("refresh")}</button></div>`;
    if (!current) {
      const reason = state === "checking" ? "Checking profile" : state === "paused" ? "Profile paused"
        : !health ? "Checking…" : stale ? "The profile changed. Refresh to check again." : "Check temporarily unavailable.";
      return `<section class="card" id="profileHealth">${heading}
        <p>${t("No current check for {name}.", { name })} ${t(reason)}</p>
      </section>`;
    }
    const number = value => Number.isFinite(value) ? Number(value).toFixed(2) : t("Unavailable");
    const canReplace = this._status.versioned_profiles !== false && !this._stagedIndexes().length &&
      this._replacementIndex == null && !this._locked();
    const voice = match.nearest_user_name || this._userName(match.nearest_user_id);
    const summary = match.comparison_unavailable ? t("Update the recognition service to compare only available profiles.")
      : match.nearest_user_id ? (match.low_separation
        ? t("This voice is unusually similar to {name}. Try a new recording.", { name: voice })
        : t("No unusually similar enrolled voice was found."))
        : t("No other active voices to compare yet.");
    const warnings = (match.sample_warnings || []).map(sample => {
      const i = sample.recording_index;
      const verified = Number.isInteger(i) && this._status.profile_clips?.[user]?.some(clip => clip.index === i);
      const label = verified ? t("Recording {n}", { n: i + 1 }) : t("Stored sample {n}", { n: sample.sample_index });
      return `<div class="row between">
        <p class="grow">${label} · ${t("close to {name}, gap {n}", { name: sample.competing_user_name, n: number(sample.separation) })}</p>
        ${verified && canReplace ? `<button data-replace="${i}">${t("Replace recording {n}", { n: i + 1 })}</button>` : ""}
      </div>`;
    }).join("");
    return `<section class="card" id="profileHealth">${heading}
      <p>${summary}</p>
      ${match.sample_data_incomplete ? `<p>${t("Some older profile data could not be checked.")}</p>` : ""}
      ${warnings}
      <details class="profileTechnicalDetails" data-key="health-${this._escape(user)}">
        <summary>${t("Details for {name}", { name })}</summary>
        <p>${t("Internal consistency {score}", { score: number(match.internal_consistency) })}</p>
        <p>${t("Higher values mean the training recordings are more similar to one another.")}</p>
        ${match.nearest_user_id ? `<p>${t("Nearest voice · {name} · separation {n}", { name: voice, n: number(match.separation) })}</p>` : ""}
      </details>
      ${this._healthTime ? `<small>${t("Last checked {when}", { when: this._reviewWhen(this._healthTime) })}</small>` : ""}
    </section>`;
  }

  _setupHint(section) {
    if (!this._settings) return "";
    const s = this._status;
    const t = this._label.bind(this);
    const connected = !s.backend_unavailable && s.backend_loaded !== false;
    const voices = (s.backend_profiles || []).filter(id => this._voiceState(id) === "active");
    const stt = this._settings.stt_entries?.length;
    const conversation = this._settings.conversation_entries?.length;
    const reviewAccess = this._settings.conversation_entries?.some(entry => entry.identity_policy_needs_review);
    const satellite = s.satellites?.some(item => item.available);
    const test = s.live_test_result;
    const proxy = this._settings.conversation_entries?.find(entry => entry.entry_id === test?.conversation_entry_id);
    const currentPolicy = !test?.conversation_entry_id || (proxy && proxy.identity_policy === test.identity_policy &&
      Number(proxy.min_confidence) === Number(test.threshold));
    const personalized = ["personalization_only", "personalize_all"].includes(test?.identity_policy) && test.accepted &&
      test.identity_blocked_reason === "personalization_only" && test.signed_in_context === false;
    const checked = Boolean(test?.conversation_checked && test.source_confirmed && currentPolicy &&
      (test.identity_applied || personalized) &&
      (!s.profile_signature || test.profile_signature === s.profile_signature) &&
      test.expected_user_id && test.user_id === test.expected_user_id && voices.includes(test.user_id) &&
      s.satellites?.some(item => item.available && item.entity_id === test.satellite_id));
    let message = "", action = "";
    if (!connected) {
      message = t("Check the recognition service and connection settings.");
      action = section !== "settings" ? `<button data-section="settings">${t("Open settings")}</button>` : "";
    } else if (!voices.length) {
      message = t("Enroll a voice or check the paused profile in Voices.");
      if (section !== "enrollment") action = `<button data-section="enrollment">${t("Open Voices")}</button>`;
    } else if (!stt || !conversation) {
      message = t(!stt ? "Add a speech-to-text proxy so Assist can check voices." : "Add a Conversation proxy so Assist can use matched identities.");
      action = `<a href="/config/integrations/integration/speaker_recognition">${t("Devices & services")}</a>`;
    } else if (reviewAccess) {
      message = t("Review which accounts this Conversation proxy can use. Administrator accounts are excluded by default.");
      if (section !== "settings") action = `<button data-section="settings">${t("Open settings")}</button>`;
    } else if (satellite && !checked) {
      message = test?.source_confirmed && test.profile_signature && s.profile_signature && test.profile_signature !== s.profile_signature
        ? t("Voice profiles have changed since the last test. Test the updated voices on the satellite.")
        : !currentPolicy
        ? t("Voice permissions or the identity threshold changed. Test the satellite again.")
        : test?.source_confirmed && test.conversation_checked && test.signed_in_context
        ? t("Both proxies responded. Assist kept the signed-in user. Test from a satellite without a signed-in user to verify voice identity.")
        : test?.identity_blocked_reason === "admin"
        ? t("Voice permissions prevented account access. Test with an allowed user or review the Conversation proxy settings.")
        : t("Select both Speaker Recognition proxies in the satellite’s pipeline. Test with the expected person selected.");
      action = `<div class="row"><a href="/config/voice-assistants">${t("Voice assistants")}</a>
        ${section === "settings" ? `<button id="openSetupLiveTest" data-section="recognition">${t("Open satellite test")}</button>` : ""}</div>`;
    }
    const steps = [
      [connected, "Connect the service"], [voices.length, "Enroll a voice"],
      [stt, "Add speech-to-text"], [conversation, "Add Conversation"],
      ...(reviewAccess ? [[false, "Review voice permissions"]] : []),
      ...(satellite ? [[checked, "Test a satellite"]] : []),
    ];
    const next = steps.find(([done]) => !done);
    const ready = checked ? t(personalized ? "Verified voice only · {name} · {when}" : "Last verified test · {name} · {when}", {
      name: this._userName(test.user_id), when: this._reviewWhen(test.created_at),
    }) : t("A satellite is optional. You can enroll and check voices on this device.");
    return `<details class="card setup" id="setupReadiness" data-key="setup-${next ? "pending" : "done"}"
        ${next && section === "settings" ? "open" : ""}>
      <summary>${next ? t("Next · {step}", { step: this._t(next[1]) }) : t("Services ready")}
        <small>${steps.filter(([done]) => done).length}/${steps.length}</small></summary>
      <ol>${steps.map(([done, step]) => `<li class="${done ? "good" : ""}">${done ? icon("tick") : ""}${t(step)}</li>`).join("")}</ol>
      <p>${message || ready}</p>${action}
    </details>`;
  }

  _refreshSettings(silent = false) {
    return this._query("settings", { type: "speaker_recognition/settings" }, data => {
      if (data.main && this._hasDraft(data.main.entry_id, "acceptance_thresholds") &&
          data.main.engine_id !== this._settings?.main?.engine_id) {
        this._clearDrafts(data.main.entry_id, ["acceptance_thresholds"]);
        this._settingsTone = "warning";
        this._settingsMessage = this._t("The recognition engine changed. Check its thresholds before editing again.");
      } else if (!silent) this._settingsMessage = "";
      this._settings = data;
      this._syncRetention(data.review_audio);
    }, error => {
      this._settingsTone = "warning";
      this._settingsMessage = this._errorText(error);
    });
  }

  _entry(id) {
    if (id === "privacy") return this._settings?.review_audio;
    const entries = [this._settings?.main, ...this._settings?.stt_entries || [], ...this._settings?.conversation_entries || []];
    return entries.find(entry => entry?.entry_id === id);
  }

  _rememberDraft(field) {
    const id = field.closest?.("[data-settings-entry]")?.dataset.settingsEntry;
    const name = field.dataset?.field;
    const entry = this._entry(id);
    if (!name || !entry || !id) return;
    const key = id + ":" + name;
    const property = name.split(".")[0];
    const original = this._originalValue(entry, name);
    const value = field.type === "checkbox" ? field.checked : field.value;
    if (String(original) === String(value) && !(name === "identity_policy" && entry.identity_policy_needs_review)) {
      this._settingsDrafts.delete(key);
      if (!this._hasDraft(id, property)) this._editBase.delete(id + ":" + property);
    } else {
      this._settingsDrafts.set(key, value);
      const base = id + ":" + property;
      if (!this._editBase.has(base)) this._editBase.set(base, entry[property]);
    }
    if (name === "min_confidence") {
      const label = field.closest("[data-settings-entry]").querySelector("[data-confidence-label]");
      if (label) label.textContent = Number(value).toFixed(2);
    }
    if (name === "identity_policy") this._render();
    if (name === "acceptance_thresholds.min_similarity" && value !== "") {
      this.shadowRoot.getElementById("strictnessRange").value = value;
    }
  }

  _originalValue(entry, name) {
    const [property, child] = name.split(".");
    return child ? entry[property]?.[child] : entry[property];
  }

  _value(id, name, fallback = "") {
    return this._settingsDrafts.get(id + ":" + name) ?? this._originalValue(this._entry(id), name) ?? fallback;
  }

  _hasDraft(id, property) {
    const base = id + ":" + property;
    return Array.from(this._settingsDrafts.keys()).some(key => key === base || key.startsWith(base + "."));
  }

  _clearDrafts(id, properties) {
    for (const map of [this._settingsDrafts, this._editBase]) {
      for (const key of map.keys()) {
        if (key.startsWith(id + ":") && (!properties || properties.includes(key.slice(id.length + 1).split(".")[0]))) map.delete(key);
      }
    }
  }

  async _afterSettingsWrite(id, values, fields) {
    // Update both snapshots synchronously, including when a reload makes the
    // follow-up read fail. Unrelated unsaved edits keep their original baseline.
    this._inFlight.delete("settings");
    this._inFlight.delete("analysis");
    const entry = this._entry(id);
    if (entry) Object.assign(entry, values);
    if (entry && fields.includes("identity_policy")) entry.identity_policy_needs_review = false;
    this._clearDrafts(id, fields);
    this._calibration = null;
    this._render();
    await Promise.all([this._refreshSettings(true), this._refreshCalibration(true)]);
  }

  _submitSettings(container) {
    const id = container.dataset.settingsEntry;
    const entry = this._entry(id);
    if (!entry || this._settingsBusy || this._calibrationBusy) return;
    const changes = {};
    const expected = {};
    for (const field of container.querySelectorAll("[data-field]")) {
      const [property, child] = field.dataset.field.split(".");
      if (!this._hasDraft(id, property)) continue;
      if (!field.reportValidity()) return;
      const value = field.type === "checkbox" ? field.checked :
        ["number", "range"].includes(field.type) ? Number(field.value) : field.value;
      if (child) (changes[property] ??= {})[child] = value;
      else changes[property] = value;
      const key = id + ":" + property;
      expected[property] = this._editBase.get(key) ?? entry[property];
    }
    if (!Object.keys(changes).length) {
      this._settingsTone = "";
      this._settingsMessage = this._t("No changes to save.");
      this._render();
      return;
    }
    if (!this._confirmConflicts(entry, expected)) return;
    if (changes.identity_policy === "all_users" && !window.confirm(this._t("Allow administrator accounts by voice? A recording or mistaken match could give someone administrator permissions."))) return;
    if (changes.acceptance_thresholds && entry.engine_id) changes.engine_id = entry.engine_id;
    return this._saveSettings({ entry_id: id, expected, ...changes }, id);
  }

  _confirmConflicts(entry, expected) {
    const conflicts = Object.keys(expected).filter(key => JSON.stringify(entry[key]) !== JSON.stringify(expected[key]));
    if (conflicts.length) {
      if (!window.confirm(this._t("These settings changed since you began editing. Replace the newer values with your edits?"))) return false;
      for (const key of conflicts) expected[key] = entry[key];
    }
    return true;
  }

  async _saveSettings(message, id) {
    if (this._settingsBusy || this._calibrationBusy) return;
    this._settingsBusy = id;
    this._settingsTone = "";
    this._settingsMessage = this._t("Saving settings…");
    this._render();
    try {
      const { entry_id, expected, ...changes } = message;
      const result = await this._call({ type: "speaker_recognition/update_settings", ...message });
      this._settingsMessage = this._t("Settings saved.");
      this._settingsTone = "good";
      this._calibrationMessage = "";
      await this._afterSettingsWrite(id, result?.values || changes, Object.keys(changes));
    } catch (error) {
      this._settingsMessage = this._errorText(error);
      this._settingsTone = "warning";
      if (error.code === "settings_changed") await this._refreshSettings(true);
    } finally {
      this._settingsBusy = "";
      this._render();
    }
  }

  _entityOptions(domain, current, allowed = null) {
    const ids = Array.isArray(allowed)
      ? [...allowed]
      : (this._hass
        ? Object.keys(this._hass.states || {}).filter(entityId => entityId.startsWith(`${domain}.`))
        : []);
    if (current && !ids.includes(current)) ids.push(current);
    ids.sort();
    return ids.map(entityId => {
      const state = this._hass?.states?.[entityId];
      const friendly = state && state.attributes && state.attributes.friendly_name
        ? state.attributes.friendly_name
        : entityId;
      const label = friendly === entityId ? entityId : `${friendly} (${entityId})`;
      return `<option value="${this._escape(entityId)}" ${entityId === current ? "selected" : ""}>${this._escape(label)}</option>`;
    }).join("");
  }


  _identityPolicy(entry, disabled) {
    if (!entry.identity_policy) return "";
    const t = this._label.bind(this);
    const chosen = this._value(entry.entry_id, "identity_policy");
    const undecided = entry.identity_policy_needs_review && !this._hasDraft(entry.entry_id, "identity_policy");
    const choices = [
      ["personalization_only", "Personalization only"],
      ["non_admins", "Non-administrator accounts"],
      ["personalize_all", "Names for everyone, accounts for non-admins"],
      ["all_users", "All accounts, including administrators"],
    ];
    return `<div class="policy" data-key="permissions">
      <label>${t("Voice permissions")}
        <select data-field="identity_policy" ${disabled}>
          ${undecided ? `<option value="" selected disabled>${t("Review voice permissions")}</option>` : ""}
          ${choices.map(([value, name]) => `<option value="${value}" ${!undecided && value === chosen ? "selected" : ""}>${t(name)}</option>`).join("")}
        </select>
      </label>
      <div role="status">
        ${undecided ? `<p class="warning">${t("Review which accounts this Conversation proxy can use. Administrator accounts are excluded by default.")}</p>` : ""}
        ${chosen === "personalization_only" || chosen === "personalize_all"
          ? `<p>${t(chosen === "personalize_all"
              ? "Administrator and owner matches can share a name without granting account access. A false match can grant an ordinary account’s permissions."
              : "Voice matching never chooses an account. Signed-in users keep their account.")}</p>`
          : `<p class="${chosen === "all_users" ? "warning" : ""}">${t(chosen === "all_users"
              ? "A recording or false match could grant administrator permissions. Voice is not secure authentication."
              : "Anonymous requests can use a matched non-administrator account. A recording or false match could grant that account’s permissions.")}</p>`}
      </div>
      ${typeof entry.speaker_note_enabled === "boolean" ? `
        <label class="speakerNote">${t("Include a speaker note")}
          <input type="checkbox" role="switch" data-field="speaker_note_enabled"
            aria-describedby="note-help-${this._escape(entry.entry_id)}"
            ${this._value(entry.entry_id, "speaker_note_enabled") ? "checked" : ""} ${disabled}>
        </label>
        <p id="note-help-${this._escape(entry.entry_id)}">${t("Sends your note with each message to the AI agent. By default it includes the speaker’s name or “unknown”. Leave off for the built-in Home Assistant agent.")}</p>` : ""}
    </div>`;
  }

  _renderService(entry, kind) {
    const t = this._label.bind(this);
    const id = entry.entry_id;
    const e = this._escape(id);
    const val = (name, fallback) => this._escape(this._value(id, name, fallback));
    const stt = kind === "stt";
    const title = entry.title || this._t(stt ? "Speech-to-text proxy" : "Conversation proxy");
    const disabled = this._settingsBusy || this._calibrationBusy ? "disabled" : "";
    const provider = kind + "_entity";
    const options = this._entityOptions(kind, this._value(id, provider), entry[kind + "_options"]);
    return `<section class="card" data-key="services-${e}" data-settings-entry="${e}">
      <h3>${this._escape(title)}</h3>
      <p>${t(stt ? "Send audio to this transcriber while checking the speaker." : "Send requests to this agent and apply eligible voice identities.")}</p>
      <label>${t(stt ? "Transcription provider" : "Conversation agent")}
        <select data-${kind}-entity="${e}" data-field="${provider}" ${disabled}>${options}</select>
      </label>
      ${stt ? "" : this._identityPolicy(entry, disabled)}
      <details class="advancedSettings" data-key="advanced">
        <summary>${t(stt ? "Audio processing and speaker wait" : "Require a stronger match before applying an account")}</summary>
        ${stt ? `<label class="row"><input type="checkbox" data-field="use_basic_dsp" data-dsp="${e}"
          ${this._value(id, "use_basic_dsp") ? "checked" : ""} ${disabled}>${t("Basic DSP for transcription")}</label>
          <p>${t("Only the transcription provider receives cleaned audio. Recognition still uses the original.")}</p>
          <label>${t("Speaker wait after transcription (ms)")}
            <input type="number" data-field="speaker_wait_ms" data-speaker-wait="${e}" min="0" max="2000" step="1"
              required value="${val("speaker_wait_ms", 300)}" ${disabled}>
          </label>
          <p>${t("A longer wait can reduce missed identities and delay Assist. Zero skips the extra wait.")}</p>`
        : `<label>${t("Identity threshold")} · <span data-confidence-label="${e}">${Number(this._value(id, "min_confidence", 0)).toFixed(2)}</span>
            <input type="range" min="0" max="1" step="0.01" value="${val("min_confidence", 0)}" data-confidence="${e}"
              data-field="min_confidence" ${disabled}>
          </label>
          <p>${t("This extra minimum only affects this proxy. A value of zero uses the voice match alone. Signed-in requests keep their account.")}</p>`}
      </details>
      <button data-save-${kind}="${e}" data-save ${disabled}>${t("Save service")}</button>
    </section>`;
  }

  _renderConnection(main) {
    if (!main) return "";
    const t = this._label.bind(this);
    const id = main.entry_id;
    const disabled = this._settingsBusy || this._calibrationBusy ? "disabled" : "";
    const value = (name, fallback) => this._escape(this._value(id, name, fallback));
    const similarity = value("acceptance_thresholds.min_similarity", .55);
    return `<section class="card" data-key="connection-${this._escape(id)}" data-settings-entry="${this._escape(id)}">
      <h3>${t("Recognition strictness")}</h3>
      <p>${t("Higher values reject weaker matches. Lower values can recognize more voices but may accept a guest.")}</p>
      ${main.engine_id === "campplus" ? `<p class="warning">${t("CAM++ scores differ from Resemblyzer scores. Test residents and guests before lowering the minimum.")}</p>` : ""}
      <div class="row strictness">
        <input id="strictnessRange" aria-label="${t("Recognition strictness")}" type="range" min="0" max="1" step="0.01"
          value="${similarity}" ${disabled}>
        <input id="backendSimilarity" aria-label="${t("Minimum similarity")}" type="number" min="0" max="1" step="any"
          required data-field="acceptance_thresholds.min_similarity" value="${similarity}" ${disabled}>
      </div>
      <details class="advancedSettings" data-key="thresholds">
        <summary>${t("Advanced recognition thresholds")}</summary>
        <label>${t("Minimum lead")}
          <input id="backendMargin" type="number" min="0" max="1" step="any" required data-field="acceptance_thresholds.min_margin"
            value="${value("acceptance_thresholds.min_margin", .05)}" ${disabled}>
        </label>
        <p>${t("Raise similarity to reject weaker matches. The lead matters only when multiple voices are compared.")}</p>
      </details>
      <details class="advancedSettings" data-key="address">
        <summary>${t("Recognition service connection")}</summary>
        <label>${t("Recognition service address")}
          <input id="backendUrl" autocomplete="off" data-field="backend_url" required value="${value("backend_url", "")}" ${disabled}>
        </label>
      </details>
      <button data-save id="saveMainSettings" ${disabled}>${t("Save connection and thresholds")}</button>
    </section>`;
  }

  _impact() {
    const data = this._settings?.local_data;
    if (!data || !this._settings.local_data_confirmation) return this._t("Refresh to check what will be deleted.");
    return this._t("{decisions} decisions, {clips} review clips, {drafts} drafts, {queued} queued clips and {comparisons} comparisons", data);
  }

  _privacyCard(policy) {
    if (!policy) return "";
    const t = this._label.bind(this);
    const v = name => this._escape(this._value("privacy", name));
    const disabled = this._settingsBusy || this._calibrationBusy ? "disabled" : "";
    return `<section class="card" id="privacy" data-settings-entry="privacy">
      <h3>${t("Review audio")}</h3>
      <p>${t("{n} of {max} clips retained on this Home Assistant instance.", { n: policy.retained, max: policy.max_clips })}</p>
      <label class="row"><input id="keepReviewAudio" type="checkbox" data-field="enabled"
        ${this._value("privacy", "enabled") ? "checked" : ""} ${disabled}>${t("Keep recordings for playback")}</label>
      <div class="row">
        <label>${t("Clips (1–10)")}
          <input required id="reviewLimit" data-field="max_clips" type="number" step="1" min="1" max="10" value="${v("max_clips")}" ${disabled}>
        </label>
        <label>${t("Days (0–3650)")}
          <input required id="reviewDays" data-field="max_days" type="number" step="1" min="0" max="3650" value="${v("max_days")}" ${disabled}>
        </label>
      </div>
      <p>${t("Zero days keeps clips until the count limit or decision expiry. Turning playback off deletes review audio. Labels and training copies remain.")}</p>
      <div class="row"><button id="saveReviewPrivacy" ${disabled}>${t("Save audio settings")}</button>
        <button id="clearReviewAudio" class="link danger" ${!policy.retained ? "disabled" : disabled}>${t("Clear review audio…")}</button>
      </div>
    </section>`;
  }

  _renderSettingsCard() {
    const t = this._label.bind(this);
    const settings = this._settings;
    const message = this._notice(this._settingsMessage, this._settingsTone, "settingsNotice");
    if (!settings) return `<section class="card">${message}${this._inFlight.has("settings") ?
      t("Loading…") : `<button id="retrySettingsBtn">${t("Retry connection")}</button>`}</section>`;
    return `<div id="settingsCard">
      <h2 class="visuallyHidden">${t("Settings")}</h2>
      ${message}
      ${this._setupHint("settings")}
      <div class="grid" data-key="services">
        <div class="stack">
          ${this._renderConnection(settings.main)}
          ${(settings.stt_entries || []).map(entry => this._renderService(entry, "stt")).join("")}
          ${(settings.conversation_entries || []).map(entry => this._renderService(entry, "conversation")).join("")}
          <div class="row"><a href="/config/integrations/integration/speaker_recognition">${t("Manage proxies")}</a>
            <a href="/config/voice-assistants">${t("Voice assistants")}</a></div>
        </div>
        <aside class="stack">
          ${this._privacyCard(settings.review_audio)}
          <details class="card" id="localCleanup">
            <summary>${t("Delete local data")}</summary>
            <p><b>${this._escape(this._impact())}</b></p>
            <p>${t("Deletes review history, audio, feedback, comparisons, drafts, queued clips and obsolete recovery journals for all users. Review recording turns off. New decisions may still be logged.")}</p>
            <p>${t("Active profiles, their training files, connection settings, backups and backend data stay unchanged.")}</p>
            <button id="deleteLocalData" class="danger" ${this._canDeleteLocalData() ? "" : "disabled"}>${t("Delete local data…")}</button>
          </details>
        </aside>
      </div>
    </div>`;
  }

  _canDeleteLocalData() {
    return Boolean(this._settings?.local_data && this._settings.local_data_confirmation &&
      !this._settingsBusy && !this._locked() && !this._calibrationBusy && !this._reviewBusy && !this._evaluationBusy);
  }

  _forgetDeletedData() {
    for (const key of ["settings", "reviews", "analysis", "evaluation"]) this._inFlight.delete(key);
    clearTimeout(this._evaluationPollTimer);
    this._comparison = null;
    this._evaluationGroundTruth = "";
    this._liveBusy = false;
    this._liveStart = null;
    this._liveTestSessionId = this._liveMessage = "";
    clearTimeout(this._livePollTimer);
    this._syncRetention({ enabled: false, max_days: 0, max_clips: 10, retained: 0 });
    this._settings.local_data = this._settings.local_data_confirmation = null;
    // Forget the deleted rows immediately, even if the integration goes offline.
    // Wait for a current draft snapshot before accepting any new profile changes.
    this._needsProfileRefresh = true;
    Object.assign(this._status, {
      staged: {}, draft_confirmations: {}, duplicate_drafts: {}, unavailable_drafts: {},
      replacement_drafts: {}, enrollment_quality: {}, inactive_drafts: [], removal_previews: {},
      promoted_samples: [], promotion_previews: {}, unavailable_promotions: [],
      live_test_result: null, live_test_active: null,
    });
  }

  async _deleteLocalData() {
    if (!this._canDeleteLocalData()) return;
    const message = this._t("Permanently delete local data for all users? Review recording will turn off. Active profiles and backend data will remain.");
    if (!window.confirm([message, this._impact()].filter(Boolean).join("\n\n"))) return;
    this._settingsBusy = "cleanup";
    const generation = this._recordingGeneration;
    this._settingsTone = "";
    this._settingsMessage = this._t("Deleting local data…");
    this._clearReviewPlayback();
    this._render();
    try {
      const current = this._settings;
      await this._call({
        type: "speaker_recognition/delete_local_data", confirm: true,
        expected_counts: current.local_data, confirmation: current.local_data_confirmation,
      });
      this._forgetDeletedData();
      if (generation === this._recordingGeneration) {
        this._clearLocalRecording();
        this._replacementIndex = null;
        this._testOnly = this._editing = false;
        this._notify("");
      }
      this._settingsTone = "good";
      this._settingsMessage = this._t("Local history and drafts deleted. Review recording is off.");
    } catch (err) {
      this._settingsTone = "warning";
      this._settingsMessage = this._errorText(err);
    } finally {
      this._clearReviewPlayback();
      this._clearDrafts("privacy");
      this._feedbackSelections.clear();
      this._pendingBefore = null;
      this._newRequests = 0;
      this._lastEdit = this._history = this._calibration = null;
      this._cursors = [];
      this._inFlight.delete("analysis");
      await Promise.allSettled([this._refresh(true), this._refreshHistory(true), this._refreshSettings(true)]);
      this._settingsBusy = "";
      this._render();
    }
  }

  async _saveReviewPrivacy(clear) {
    if (this._settingsBusy || this._calibrationBusy) return;
    const current = this._settings.review_audio;
    const count = this.shadowRoot.getElementById("reviewLimit");
    const days = this.shadowRoot.getElementById("reviewDays");
    const enabled = this.shadowRoot.getElementById("keepReviewAudio").checked;
    if (!clear && (!count.reportValidity() || !days.reportValidity())) return;
    const max_clips = Number(count.value), max_days = Number(days.value);
    const expected = {};
    for (const key of ["enabled", "max_days", "max_clips"]) {
      expected[key] = this._editBase.get("privacy:" + key) ?? current[key];
    }
    if (!clear && !this._confirmConflicts(current, expected)) return;
    const shorter = max_clips < current.retained || (max_days && (!current.max_days || max_days < current.max_days));
    if (clear || (current.retained && (!enabled || shorter))) {
      const action = clear || !enabled ? "Delete all review recordings, including reviewed clips?" : "Delete recordings outside the new limits?";
      if (!window.confirm(this._t(action) + " " + this._t("Training copies and labels will remain."))) return;
    }
    this._settingsBusy = "privacy";
    this._settingsTone = "";
    this._settingsMessage = this._t("Updating audio settings…");
    this._clearReviewPlayback();
    this._render();
    try {
      const result = await this._call(clear
        ? { type: "speaker_recognition/clear_review_audio", confirm: true }
        : { type: "speaker_recognition/configure_review_audio", enabled, max_days, max_clips, expected });
      this._clearReviewPlayback();
      this._inFlight.delete("settings");
      this._inFlight.delete("reviews");
      this._syncRetention(result);
      if (!clear) this._clearDrafts("privacy");
      this._settingsTone = "good";
      this._settingsMessage = this._t("Audio settings updated. {n} review recordings removed.", { n: Number(result.removed) });
      await Promise.all([this._refreshHistory(true), this._refreshSettings(true)]);
    } catch (err) {
      this._settingsTone = "warning";
      this._settingsMessage = this._errorText(err);
      this._clearReviewPlayback();
      if (err?.code === "settings_changed") this._clearDrafts("privacy");
      await Promise.all([this._refreshHistory(true), this._refreshSettings(true)]);
    } finally {
      this._settingsBusy = "";
      this._render();
    }
  }

  _bindEvents() {
    super._bindEvents();
    const on = (id, handler) => {
      const button = this.shadowRoot.getElementById(id);
      if (button) button.onclick = handler;
    };
    on("checkHealth", () => this._refreshProfileHealth());
    on("retrySettingsBtn", () => this._refreshSettings());
    on("saveReviewPrivacy", () => this._saveReviewPrivacy(false));
    on("clearReviewAudio", () => this._saveReviewPrivacy(true));
    on("deleteLocalData", () => this._deleteLocalData());
    const slider = this.shadowRoot.getElementById("strictnessRange");
    if (slider) slider.oninput = () => {
      const number = this.shadowRoot.getElementById("backendSimilarity");
      number.value = slider.value;
      this._rememberDraft(number);
    };
    for (const button of this.shadowRoot.querySelectorAll("[data-save]")) {
      button.onclick = () => this._submitSettings(button.closest("[data-settings-entry]"));
    }
    if (this._permissionsTarget && this._settings && this._panelSection === "settings") {
      const target = Array.from(this.shadowRoot.querySelectorAll("[data-settings-entry]"))
        .find(card => card.dataset.settingsEntry === this._permissionsTarget);
      this._permissionsTarget = null;
      const field = target?.querySelector('[data-field="identity_policy"]');
      field?.focus();
      field?.scrollIntoView?.({ block: "center" });
    }
  }
}

customElements.define("speaker-recognition-settings-panel", SpeakerRecognitionSettingsPanel);
