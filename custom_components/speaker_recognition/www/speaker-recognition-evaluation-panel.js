import "./speaker-recognition-settings-panel.js";

// Only the optional maintainer panel loads evaluation code and requests.
const BasePanel = customElements.get("speaker-recognition-settings-panel");

class SpeakerRecognitionEvaluationPanel extends BasePanel {
  _sections() {
    return [...super._sections(), ["evaluation", "Evaluation", "test"]];
  }

  disconnectedCallback() {
    clearTimeout(this._evaluationPollTimer);
    super.disconnectedCallback();
  }

  async _refreshComparison(silent = false) {
    if (!this.isConnected || this._evaluationBusy) return;
    await this._query("evaluation", { type: "speaker_recognition/evaluation_status" }, data => {
      if (data.pending?.trial_id !== this._comparison?.pending?.trial_id) this._evaluationGroundTruth = "";
      this._comparison = data;
      if (!silent) this._comparisonMessage = "";
    }, error => { this._comparisonMessage = this._errorText(error); });
    this._scheduleEvaluationPoll();
  }

  _scheduleEvaluationPoll() {
    if (this._evaluationPollTimer) clearTimeout(this._evaluationPollTimer);
    this._evaluationPollTimer = null;
    const data = this._comparison;
    if (!this.isConnected || this._panelSection !== "evaluation" || !data || !data.running || data.pending) return;
    this._evaluationPollTimer = setTimeout(() => this._refreshComparison(true), 800);
  }

  async _evaluationAction(type, payload = {}) {
    if (!this._hass || this._evaluationBusy) return;
    this._inFlight.delete("evaluation");
    this._evaluationBusy = true;
    this._comparisonMessage = "";
    this._render();
    try {
      this._comparison = await this._call({ type: `speaker_recognition/${type}`, ...payload });
      this._evaluationGroundTruth = "";
    } catch (err) {
      this._comparisonMessage = this._errorText(err);
    } finally {
      this._evaluationBusy = false;
      this._render();
      this._scheduleEvaluationPoll();
    }
  }

  _formatEngineName(engineId) {
    if (engineId === "resemblyzer") return "Resemblyzer";
    if (engineId === "ecapa_tdnn") return "ECAPA-TDNN";
    if (engineId === "campplus") return "CAM++";
    return engineId || this._t("Unknown engine");
  }

  _modelPair(data, scores = null) {
    const status = data.shadow_status || {};
    const active = scores?.authoritative?.engine_id || status.primary_engine_id ||
      data.authoritative?.engine_id || this._settings?.main?.engine_id;
    const other = scores?.shadow?.engine_id || status.engine_id || data.shadow?.engine_id;
    return {
      primary: active ? this._formatEngineName(active) : this._t("The active model"),
      shadow: other && other !== active ? this._formatEngineName(other) : this._t("The comparison model"),
      option: active === "campplus" ? "ecapa_tdnn" : "campplus",
    };
  }

  _evaluationUserName(userId) {
    if (!userId) return this._t("Not enrolled");
    const users = this._status && Array.isArray(this._status.users) ? this._status.users : [];
    const match = users.find(user => user.id === userId);
    return match ? match.name : userId;
  }

  _evalMs(seconds) {
    return seconds == null ? "—" : `${Math.round(Number(seconds) * 1000)} ms`;
  }

  _pendingLatency(engine) {
    if (!engine || engine.effective_added_latency_seconds == null) return "—";
    const value = this._evalMs(engine.effective_added_latency_seconds);
    return engine.effective_added_latency_upper_bound ? `≤ ${value}` : value;
  }

  _aggregateLatency(engine) {
    if (!engine || engine.median_effective_added_latency_seconds == null) return "—";
    const value = this._evalMs(engine.median_effective_added_latency_seconds);
    return engine.effective_latency_contains_upper_bounds ? `~${value}*` : value;
  }

  _metricValue(engine, key) {
    if (!engine) return "—";
    if (key === "similarity_threshold") return Number(engine[key] || 0).toFixed(2);
    if (key === "margin_threshold") {
      return engine.margin_relevant ? Number(engine[key] || 0).toFixed(2) : "n/a";
    }
    if (key === "backend") return this._evalMs(engine.median_backend_seconds);
    if (key === "call") return this._evalMs(engine.median_call_seconds);
    if (key === "effective") return this._aggregateLatency(engine);
    return String(engine[key] ?? "—");
  }

  _renderComparisonTable(data) {
    const t = this._label.bind(this);
    const pair = this._modelPair(data, data);
    const authoritative = data.authoritative;
    const shadow = data.shadow;
    if (!authoritative || !shadow) {
      return `<div class="comparisonEmpty">
        <strong>${t("No comparable A/B trials yet")}</strong>
        ${data.shadow_status?.enabled && data.shadow_status.ready
          ? `<p class="muted">${t("Start testing, use Assist normally, then tell the evaluator who actually spoke. Clear saved trials when you are finished.")}</p>` : ""}
      </div>`;
    }

    const rows = [
      ["Correct decisions", "correct"],
      ["Correct enrolled-speaker IDs", "correct_identity"],
      ["Correct not-enrolled rejections", "correct_rejection"],
      ["Wrong-speaker / false accepts", "false_identifications"],
      ["False unknowns", "false_unknowns"],
      ["Weighted error score", "score"],
      ["Best similarity threshold", "similarity_threshold"],
      ["Best margin threshold", "margin_threshold"],
      ["Median backend time", "backend"],
      ["Median end-to-end model call", "call"],
      ["Median effective Assist latency", "effective"],
    ];
    return `<div class="comparisonTableWrap"><table class="comparisonTable">
      <thead><tr><th>${t("Metric")}</th><th>${this._escape(pair.primary)}<span>${t("Active")}</span></th><th>${this._escape(pair.shadow)}<span>${t("Shadow")}</span></th></tr></thead>
      <tbody>${rows.map(([label, key]) => `<tr><th>${t(label)}</th><td>${this._escape(this._metricValue(authoritative, key))}</td><td>${this._escape(this._metricValue(shadow, key))}</td></tr>`).join("")}</tbody>
    </table></div>`;
  }

  _renderPrefixComparisonTable(data) {
    const t = this._label.bind(this);
    const pair = this._modelPair(data, data);
    const prefixes = data.shadow_prefixes || {};
    const rows = [
      ["Eligible labelled trials", "trials"],
      ["Correct enrolled-speaker IDs", "correct_identity"],
      ["Correct not-enrolled rejections", "correct_rejection"],
      ["Wrong-speaker / false accepts", "false_identifications"],
      ["False unknowns", "false_unknowns"],
      ["Weighted error score", "score"],
      ["Best similarity threshold", "similarity_threshold"],
      ["Median backend time", "backend"],
      ["Median end-to-end model call", "call"],
      ["Median effective Assist latency", "effective"],
    ];
    const tables = ["1.0", "1.5", "2.0"].map(duration => {
      const prefix = prefixes[duration];
      if (!prefix?.paired_full || !prefix?.paired_authoritative) return "";
      const columns = [prefix, prefix.paired_full, prefix.paired_authoritative];
      return `<div class="comparisonTableWrap"><table class="comparisonTable prefixTable">
        <thead><tr><th>${t("Metric")}</th>
          <th>${t("{shadow} {duration} s (projected)", { ...pair, duration })}</th>
          <th>${t("{shadow} full (projected)", pair)}</th><th>${t("{primary} (measured)", pair)}</th></tr></thead>
        <tbody>${rows.map(([label, key]) => `<tr><th>${t(label)}</th>${columns.map(column => `<td>${this._escape(this._metricValue(column, key))}</td>`).join("")}</tr>`).join("")}</tbody>
      </table></div>`;
    }).join("");
    return tables ? `<div class="prefixExperiment">
      <h3>${t("{shadow} audio-length experiment", pair)}</h3>
      <p>${t("Each table compares the same labelled turns with the current profile versions. Sample sizes may differ across durations. Only the active Assist delay was measured.")}</p>
      ${tables}
    </div>` : "";
  }

  _renderPendingPrefixDiagnostics(pending, pair) {
    const t = this._label.bind(this);
    const prefixes = pending && pending.shadow_prefixes;
    if (!prefixes || typeof prefixes !== "object" || !Object.keys(prefixes).length) return "";
    const rows = ["1.0", "1.5", "2.0"].filter(key => prefixes[key]).map(key => {
      const engine = prefixes[key];
      return `<tr><th>${this._escape(`${key} s`)}</th><td>${this._escape(this._evaluationUserName(engine.candidate_user_id))}</td><td>${this._escape(Number(engine.similarity).toFixed(3))}</td><td>${this._escape(this._evalMs(engine.backend_processing_seconds))}</td><td>${this._escape(this._pendingLatency(engine))}</td></tr>`;
    }).join("");
    if (!rows) return "";
    return `<div class="prefixPending"><h4>${t("{shadow} early-audio diagnostics", pair)}</h4><div class="comparisonTableWrap"><table class="comparisonTable pendingTable">
      <thead><tr>${["Audio used", "Candidate", "Similarity", "Backend time", "Projected Assist latency"].map(label => `<th>${t(label)}</th>`).join("")}</tr></thead>
      <tbody>${rows}</tbody>
    </table></div></div>`;
  }

  _renderPendingDiagnostics(data) {
    const t = this._label.bind(this);
    const pending = data.pending;
    if (!pending) return "";
    const pair = this._modelPair(data, pending);
    if (pending.authoritative_error || pending.shadow_error || !pending.authoritative || !pending.shadow) {
      const error = pending.authoritative_error || pending.shadow_error || this._t("The paired score was incomplete.");
      return `<div class="evaluationPending">
        <h3>${t("Trial could not be scored")}</h3>
        <p>${this._escape(error)}</p>
        <button id="evaluationDiscardBtn" class="secondary">${t("Discard and wait for another")}</button>
      </div>`;
    }

    const auth = pending.authoritative;
    const shadow = pending.shadow;
    const diagnostics = [
      ["Candidate", this._evaluationUserName(auth.candidate_user_id), this._evaluationUserName(shadow.candidate_user_id)],
      ["Raw similarity", Number(auth.similarity).toFixed(3), Number(shadow.similarity).toFixed(3)],
      ["Raw margin", auth.margin == null ? "n/a" : Number(auth.margin).toFixed(3), shadow.margin == null ? "n/a" : Number(shadow.margin).toFixed(3)],
      ["Backend time", this._evalMs(auth.backend_processing_seconds), this._evalMs(shadow.backend_processing_seconds)],
      ["End-to-end model call", this._evalMs(auth.call_seconds), this._evalMs(shadow.call_seconds)],
      ["Effective Assist latency", this._pendingLatency(auth), this._pendingLatency(shadow)],
    ];
    const configured = data.shadow_status && Array.isArray(data.shadow_status.configured_users)
      ? data.shadow_status.configured_users : [];
    const stt = pending.stt_seconds == null ? "" : `<span>STT: ${this._escape(this._evalMs(pending.stt_seconds))}</span>`;

    let groundTruth = "";
    if (configured.length === 1) {
      const userId = configured[0];
      const name = this._evaluationUserName(userId);
      groundTruth = `<div class="groundTruth"><strong>${t("Was that {name}?", { name })}</strong><div class="evaluationButtons">
        <button data-evaluation-user="${this._escape(userId)}">${t("Yes")} · ${this._escape(name)}</button>
        <button data-evaluation-user="__unknown__" class="secondary">${t("No — someone not enrolled")}</button>
        <button id="evaluationDiscardBtn" class="secondary">${t("Discard trial")}</button>
      </div></div>`;
    } else {
      groundTruth = `<div class="groundTruth"><strong>${t("Who actually spoke?")}</strong><div class="evaluationButtons">
        <select id="evaluationGroundTruthSelect" aria-label="${t("Who actually spoke?")}">
          <option value="" ${!this._evaluationGroundTruth ? "selected" : ""}>${t("Choose who spoke")}</option>
          ${configured.map(userId => `<option value="${this._escape(userId)}" ${this._evaluationGroundTruth === userId ? "selected" : ""}>${this._escape(this._evaluationUserName(userId))}</option>`).join("")}
          <option value="__unknown__" ${this._evaluationGroundTruth === "__unknown__" ? "selected" : ""}>${t("Someone not enrolled")}</option>
        </select>
        <button id="evaluationSaveGroundTruthBtn" ${this._evaluationGroundTruth ? "" : "disabled"}>${t("Save ground truth")}</button>
        <button id="evaluationDiscardBtn" class="secondary">${t("Discard trial")}</button>
      </div></div>`;
    }

    return `<div class="evaluationPending">
      <div class="pendingHeading"><div><h3>${t("Utterance scored")}</h3><p class="muted">${t("Both engines heard the exact same buffered Assist audio.")}</p></div>${stt}</div>
      <div class="comparisonTableWrap"><table class="comparisonTable pendingTable">
        <thead><tr><th>${t("Diagnostic")}</th><th>${this._escape(pair.primary)}</th><th>${this._escape(pair.shadow)}</th></tr></thead>
        <tbody>${diagnostics.map(row => `<tr><th>${t(row[0])}</th><td>${this._escape(row[1])}</td><td>${this._escape(row[2])}</td></tr>`).join("")}</tbody>
      </table></div>
      ${this._renderPendingPrefixDiagnostics(pending, pair)}
      <p class="muted latencyNote">${t("Effective Assist latency accounts for parallel transcription and voice matching. A ≤ value marks an upper bound when transcription was still running.")}</p>
      ${groundTruth}
    </div>`;
  }

  _evaluationState(data) {
    const status = data && data.shadow_status ? data.shadow_status : {};
    if (!status.enabled) return { label: "Disabled", className: "comparison-disabled", text: "No comparison model is enabled." };
    if (!status.ready) return { label: "Preparing profiles", className: "comparison-preparing", text: "Wait for the shadow profile to finish preparing before starting a test." };
    if (data.pending) return { label: "Ground truth needed", className: "comparison-preparing", text: "Review the paired diagnostics below and tell the evaluator who actually spoke." };
    if (data.scoring) return { label: "Scoring utterance", className: "comparison-preparing", text: "Both models are scoring the same Assist audio. The audio-length experiment uses {shadow}." };
    if (data.running) return { label: "Waiting for utterance", className: "comparison-ready", text: "Use Assist normally. The next Speaker Recognition utterance will become a test trial." };
    return { label: "Ready", className: "comparison-ready", text: "Start testing when you are ready to collect explicitly labelled A/B trials." };
  }

  _renderComparisonCard() {
    const t = this._label.bind(this);
    const data = this._comparison;
    if (!data) {
      return `<section class="card" id="modelComparisonCard"><h2>${t("Model evaluation")}</h2>
        ${this._comparisonMessage
          ? `${this._notice(this._comparisonMessage, "warning")}<button id="refreshComparisonBtn">${t("Retry")}</button>`
          : `<p>${t("Loading live model evaluation…")}</p>`}
      </section>`;
    }
    const status = data.shadow_status || {};
    const pair = this._modelPair(data);
    const state = this._evaluationState(data);
    const configuredCount = Array.isArray(status.configured_users) ? status.configured_users.length : 0;
    const enrolledCount = Array.isArray(status.enrolled_users) ? status.enrolled_users.length : 0;
    const trials = Number(data.trial_count || 0);
    const known = Number(data.known_trials || 0);
    const unknown = Number(data.unknown_trials || 0);
    const controlsDisabled = this._evaluationBusy ? "disabled" : "";

    return `<div class="card" id="modelComparisonCard">
      <div class="comparisonHeading"><div><h2>${t("Model evaluation")}</h2>
        <p class="muted">${t("Compare two models on the same Assist requests, then identify the actual speaker.")}</p></div>
        <div class="evaluationTopButtons"><button id="refreshComparisonBtn" class="secondary" ${controlsDisabled}>${t("Refresh")}</button>
          <button id="evaluationStartStopBtn" ${(!data.running && (!status.enabled || !status.ready)) || this._evaluationBusy ? "disabled" : ""}>${t(data.running ? "Stop testing" : "Start testing")}</button>
        </div></div>
      <div class="comparisonNotice"><strong>${t("{primary} remains authoritative.", pair)}</strong>
        ${status.enabled ? t("{shadow} runs beside it only for measurement and never changes the identity Home Assistant uses.", pair) : ""}
      </div>
      ${this._comparisonMessage ? `<div class="message">${this._escape(this._comparisonMessage)}</div>` : ""}
      <div class="comparisonStatusRow"><span class="comparisonBadge ${state.className}">${t(state.label)}</span><span>${t(state.text, pair)}</span></div>
      ${status.enabled ? `<p class="muted">${t("Comparison profiles ready · {ready} of {total}", { ready: enrolledCount, total: configuredCount || enrolledCount })}</p>`
        : `<p class="muted">${t("Set this option in the Speaker Recognition app and restart the app.")} <code>shadow_engine: ${pair.option}</code></p>`}
      ${this._renderPendingDiagnostics(data)}
      <div class="savedTrialsHeading"><div><h3>${t("Saved results")}</h3>
        <p class="muted">${t("There is no trial limit. Results stay on this server until you clear them.")}</p>
        <p class="muted">${t("Labelled comparisons · {trials} total · {known} enrolled · {unknown} not enrolled", { trials, known, unknown })}
          ${data.excluded_trial_count ? t("{n} excluded because timing, labels or profile versions differ.", { n: Number(data.excluded_trial_count) }) : ""}</p></div>
        <button id="evaluationClearBtn" class="secondary" ${!(data.saved_trial_count ?? trials) || this._evaluationBusy ? "disabled" : ""}>${t("Clear results")}</button></div>
      ${this._renderComparisonTable(data)}
      ${this._renderPrefixComparisonTable(data)}
      <p class="muted comparisonFootnote">${t("False identifications count {wrong}× and false unknowns {missed}×.", {
        wrong: Number(data.false_identification_weight || 5), missed: Number(data.false_unknown_weight || 1),
      })} ${t("Raw similarity values are not comparable between models. Verify estimated thresholds on independent recordings. Active delay is measured. Shadow delay is projected.")}
        ${data.authoritative?.effective_latency_contains_upper_bounds || data.shadow?.effective_latency_contains_upper_bounds
          ? t("* The median includes conservative upper bounds.") : ""}</p>
    </div>`;
  }

  _installComparisonStyles() {
    if (!this.shadowRoot || this.shadowRoot.getElementById("comparison-ui-style")) return;
    const style = document.createElement("style");
    style.id = "comparison-ui-style";
    style.textContent = `
      .comparisonHeading, .savedTrialsHeading, .pendingHeading { display:flex; justify-content:space-between; align-items:flex-start; gap:16px; }
      .comparisonHeading h2, .savedTrialsHeading h3, .pendingHeading h3 { margin-bottom:4px; }
      .comparisonHeading p, .savedTrialsHeading p, .pendingHeading p { margin-top:0; }
      .evaluationTopButtons, .evaluationButtons { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
      .comparisonNotice { margin:14px 0; padding:12px 14px; border-radius:10px; border:1px solid var(--primary-color); background:var(--secondary-background-color); }
      .comparisonStatusRow { display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-top:16px; font-weight:600; }
      .comparisonBadge { display:inline-flex; align-items:center; min-height:28px; padding:4px 9px; border:1px solid var(--divider-color); border-radius:999px; font-size:.88rem; }
      .comparison-ready { border-color:var(--success-color, #43a047); }
      .comparison-preparing { border-color:var(--warning-color, #ff9800); }
      .comparison-disabled { color:var(--secondary-text-color); }
      .evaluationPending { margin:18px 0; padding:16px; border:1px solid var(--divider-color); border-radius:12px; background:var(--secondary-background-color); }
      .groundTruth { margin-top:16px; padding-top:14px; border-top:1px solid var(--divider-color); }
      .groundTruth strong { display:block; margin-bottom:10px; }
      .comparisonTableWrap { overflow-x:auto; margin-top:14px; }
      .comparisonTable { width:100%; min-width:600px; border-collapse:collapse; }
      .comparisonTable th, .comparisonTable td { padding:10px 12px; border-bottom:1px solid var(--divider-color); text-align:right; }
      .comparisonTable th:first-child { text-align:left; }
      .comparisonTable thead th { vertical-align:bottom; }
      .comparisonTable thead span { display:block; margin-top:2px; color:var(--secondary-text-color); font-size:.78rem; font-weight:500; }
      .pendingTable { min-width:520px; }
      .comparisonEmpty { padding:16px; border:1px dashed var(--divider-color); border-radius:10px; }
      .comparisonEmpty p { margin-bottom:0; }
      .savedTrialsHeading { margin-top:22px; align-items:center; }
      .prefixExperiment { margin-top:28px; padding-top:4px; }
      .prefixExperiment h3 { margin-bottom:4px; }
      .prefixExperiment > p { margin-top:0; }
      .prefixTable { min-width:760px; }
      .prefixPending { margin-top:18px; padding-top:2px; }
      .prefixPending h4 { margin-bottom:6px; }
      .comparisonFootnote, .latencyNote { margin-top:14px; font-size:.9rem; }
      @media (max-width: 700px) {
        .comparisonHeading, .savedTrialsHeading, .pendingHeading { flex-direction:column; }
        .evaluationTopButtons, .evaluationButtons { width:100%; }
        .evaluationTopButtons button, .evaluationButtons button, .evaluationButtons select, .savedTrialsHeading button { flex:1 1 auto; }
      }
    `;
    this.shadowRoot.append(style);
  }

  _bindEvents() {
    super._bindEvents();
    this._installComparisonStyles();
    const $ = id => this.shadowRoot && this.shadowRoot.getElementById(id);
    if ($("refreshComparisonBtn")) $("refreshComparisonBtn").onclick = () => this._refreshComparison();
    if ($("evaluationStartStopBtn")) $("evaluationStartStopBtn").onclick = () => this._evaluationAction(this._comparison && this._comparison.running ? "evaluation_stop" : "evaluation_start");
    if ($("evaluationClearBtn")) $("evaluationClearBtn").onclick = () => {
      if (window.confirm(this._t("Clear all saved model evaluation results?"))) this._evaluationAction("evaluation_clear");
    };
    const trial_id = this._comparison?.pending?.trial_id;
    if (!trial_id) return;
    if ($("evaluationDiscardBtn")) $("evaluationDiscardBtn").onclick = () => this._evaluationAction("evaluation_discard", { trial_id });
    if ($("evaluationGroundTruthSelect")) $("evaluationGroundTruthSelect").onchange = event => {
      this._evaluationGroundTruth = event.target.value;
      $("evaluationSaveGroundTruthBtn").disabled = !this._evaluationGroundTruth;
    };
    if ($("evaluationSaveGroundTruthBtn")) $("evaluationSaveGroundTruthBtn").onclick = () => {
      if (!this._evaluationGroundTruth) return;
      const value = this._evaluationGroundTruth === "__unknown__" ? null : this._evaluationGroundTruth;
      this._evaluationAction("evaluation_label", { actual_user_id: value, trial_id });
    };
    for (const button of this.shadowRoot.querySelectorAll("[data-evaluation-user]")) {
      button.onclick = () => {
        const value = button.dataset.evaluationUser === "__unknown__" ? null : button.dataset.evaluationUser;
        this._evaluationAction("evaluation_label", { actual_user_id: value, trial_id });
      };
    }
  }

}

customElements.define("speaker-recognition-evaluation-panel", SpeakerRecognitionEvaluationPanel);
