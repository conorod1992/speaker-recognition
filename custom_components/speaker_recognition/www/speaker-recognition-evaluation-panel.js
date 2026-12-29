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
    return engineId || "Unknown engine";
  }

  _evaluationUserName(userId) {
    if (!userId) return "Not enrolled";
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
    const authoritative = data.authoritative;
    const shadow = data.shadow;
    if (!authoritative || !shadow) {
      return `<div class="comparisonEmpty">
        <strong>No comparable A/B trials yet</strong>
        <p class="muted">Start testing, use Assist normally, then tell the evaluator who actually spoke. There is no trial limit. Clear saved trials when you are finished.</p>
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
      <thead><tr><th>Metric</th><th>${this._escape(this._formatEngineName(authoritative.engine_id))}<span>Active</span></th><th>${this._escape(this._formatEngineName(shadow.engine_id))}<span>Shadow</span></th></tr></thead>
      <tbody>${rows.map(([label, key]) => `<tr><th>${this._escape(label)}</th><td>${this._escape(this._metricValue(authoritative, key))}</td><td>${this._escape(this._metricValue(shadow, key))}</td></tr>`).join("")}</tbody>
    </table></div>`;
  }

  _renderPrefixComparisonTable(data) {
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
        <thead><tr><th>Metric</th><th>ECAPA ${duration} s (projected)</th><th>ECAPA full (projected)</th><th>Active (measured)</th></tr></thead>
        <tbody>${rows.map(([label, key]) => `<tr><th>${this._escape(label)}</th>${columns.map(column => `<td>${this._escape(this._metricValue(column, key))}</td>`).join("")}</tr>`).join("")}</tbody>
      </table></div>`;
    }).join("");
    return tables ? `<div class="prefixExperiment">
      <h3>ECAPA audio-length experiment</h3>
      <p>Each table compares the same labelled turns with the current profile versions. Sample sizes may differ across durations. Only the active Assist delay was measured.</p>
      ${tables}
    </div>` : "";
  }

  _renderPendingPrefixDiagnostics(pending) {
    const prefixes = pending && pending.shadow_prefixes;
    if (!prefixes || typeof prefixes !== "object" || !Object.keys(prefixes).length) return "";
    const rows = ["1.0", "1.5", "2.0"].filter(key => prefixes[key]).map(key => {
      const engine = prefixes[key];
      return `<tr><th>${this._escape(`${key} s`)}</th><td>${this._escape(this._evaluationUserName(engine.candidate_user_id))}</td><td>${this._escape(Number(engine.similarity).toFixed(3))}</td><td>${this._escape(this._evalMs(engine.backend_processing_seconds))}</td><td>${this._escape(this._pendingLatency(engine))}</td></tr>`;
    }).join("");
    if (!rows) return "";
    return `<div class="prefixPending"><h4>ECAPA early-audio diagnostics</h4><div class="comparisonTableWrap"><table class="comparisonTable pendingTable">
      <thead><tr><th>Audio used</th><th>Candidate</th><th>Similarity</th><th>Backend time</th><th>Projected Assist latency</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div></div>`;
  }

  _renderPendingDiagnostics(data) {
    const pending = data.pending;
    if (!pending) return "";
    if (pending.authoritative_error || pending.shadow_error || !pending.authoritative || !pending.shadow) {
      const error = pending.authoritative_error || pending.shadow_error || "The paired score was incomplete.";
      return `<div class="evaluationPending">
        <h3>Trial could not be scored</h3>
        <p>${this._escape(error)}</p>
        <button id="evaluationDiscardBtn" class="secondary">Discard and wait for another</button>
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
      groundTruth = `<div class="groundTruth"><strong>Was that ${this._escape(name)}?</strong><div class="evaluationButtons">
        <button data-evaluation-user="${this._escape(userId)}">Yes — ${this._escape(name)}</button>
        <button data-evaluation-user="__unknown__" class="secondary">No — someone not enrolled</button>
        <button id="evaluationDiscardBtn" class="secondary">Discard trial</button>
      </div></div>`;
    } else {
      groundTruth = `<div class="groundTruth"><strong>Who actually spoke?</strong><div class="evaluationButtons">
        <select id="evaluationGroundTruthSelect" aria-label="Who actually spoke?">
          <option value="" ${!this._evaluationGroundTruth ? "selected" : ""}>Choose who spoke</option>
          ${configured.map(userId => `<option value="${this._escape(userId)}" ${this._evaluationGroundTruth === userId ? "selected" : ""}>${this._escape(this._evaluationUserName(userId))}</option>`).join("")}
          <option value="__unknown__" ${this._evaluationGroundTruth === "__unknown__" ? "selected" : ""}>Someone not enrolled</option>
        </select>
        <button id="evaluationSaveGroundTruthBtn" ${this._evaluationGroundTruth ? "" : "disabled"}>Save ground truth</button>
        <button id="evaluationDiscardBtn" class="secondary">Discard trial</button>
      </div></div>`;
    }

    return `<div class="evaluationPending">
      <div class="pendingHeading"><div><h3>Utterance scored</h3><p class="muted">Both engines heard the exact same buffered Assist audio.</p></div>${stt}</div>
      <div class="comparisonTableWrap"><table class="comparisonTable pendingTable">
        <thead><tr><th>Diagnostic</th><th>${this._escape(this._formatEngineName(auth.engine_id))}</th><th>${this._escape(this._formatEngineName(shadow.engine_id))}</th></tr></thead>
        <tbody>${diagnostics.map(row => `<tr><th>${this._escape(row[0])}</th><td>${this._escape(row[1])}</td><td>${this._escape(row[2])}</td></tr>`).join("")}</tbody>
      </table></div>
      ${this._renderPendingPrefixDiagnostics(pending)}
      <p class="muted latencyNote">Effective Assist latency accounts for STT and recognition running in parallel. A ≤ value is a conservative upper bound on turns where STT was still running after the current analysis finished.</p>
      ${groundTruth}
    </div>`;
  }

  _evaluationState(data) {
    const status = data && data.shadow_status ? data.shadow_status : {};
    if (!status.enabled) return { label: "Disabled", className: "comparison-disabled", text: "ECAPA shadow evaluation is not enabled." };
    if (!status.ready) return { label: "Preparing profiles", className: "comparison-preparing", text: "Wait for the shadow profile to finish preparing before starting a test." };
    if (data.pending) return { label: "Ground truth needed", className: "comparison-preparing", text: "Review the paired diagnostics below and tell the evaluator who actually spoke." };
    if (data.scoring) return { label: "Scoring utterance", className: "comparison-preparing", text: "The same Assist audio is being scored by both engines and the ECAPA prefix experiment." };
    if (data.running) return { label: "Waiting for utterance", className: "comparison-ready", text: "Use Assist normally. The next Speaker Recognition utterance will become a test trial." };
    return { label: "Ready", className: "comparison-ready", text: "Start testing when you are ready to collect explicitly labelled A/B trials." };
  }

  _renderComparisonCard() {
    const data = this._comparison;
    if (!data) {
      return `<section class="card" id="modelComparisonCard"><h2>Model evaluation</h2>
        ${this._comparisonMessage
          ? `${this._notice(this._comparisonMessage, "warning")}<button id="refreshComparisonBtn">Retry</button>`
          : `<p>Loading live model evaluation…</p>`}
      </section>`;
    }
    const status = data.shadow_status || {};
    const state = this._evaluationState(data);
    const configuredCount = Array.isArray(status.configured_users) ? status.configured_users.length : 0;
    const enrolledCount = Array.isArray(status.enrolled_users) ? status.enrolled_users.length : 0;
    const trials = Number(data.trial_count || 0);
    const known = Number(data.known_trials || 0);
    const unknown = Number(data.unknown_trials || 0);
    const controlsDisabled = this._evaluationBusy ? "disabled" : "";

    return `<div class="card" id="modelComparisonCard">
      <div class="comparisonHeading"><div><h2>Model evaluation</h2><p class="muted">Run Resemblyzer and ECAPA-TDNN against the exact same real Assist utterances, then supply independent ground truth.</p></div><div class="evaluationTopButtons"><button id="refreshComparisonBtn" class="secondary" ${controlsDisabled}>Refresh</button><button id="evaluationStartStopBtn" ${(!data.running && !status.ready) || this._evaluationBusy ? "disabled" : ""}>${data.running ? "Stop testing" : "Start testing"}</button></div></div>
      <div class="comparisonNotice"><strong>Resemblyzer remains authoritative.</strong> ECAPA runs beside it only for measurement and never changes the identity Home Assistant uses.</div>
      ${this._comparisonMessage ? `<div class="message">${this._escape(this._comparisonMessage)}</div>` : ""}
      <div class="comparisonStatusRow"><span class="comparisonBadge ${state.className}">${this._escape(state.label)}</span><span>${this._escape(state.text)}</span></div>
      ${status.enabled ? `<p class="muted">Shadow profiles: ${enrolledCount} of ${configuredCount || enrolledCount} configured users ready.</p>` : `<p class="muted">Set <code>shadow_engine: ecapa_tdnn</code> in the Speaker Recognition app options and restart the app.</p>`}
      ${this._renderPendingDiagnostics(data)}
      <div class="savedTrialsHeading"><div><h3>Saved results</h3><p class="muted">${trials} labelled A/B trial${trials === 1 ? "" : "s"}${trials ? ` · ${known} enrolled speaker · ${unknown} not enrolled` : ""}. ${Number(data.excluded_trial_count || 0)} saved trials excluded because timing, labels or profile versions do not match.</p></div><button id="evaluationClearBtn" class="secondary" ${!(data.saved_trial_count ?? trials) || this._evaluationBusy ? "disabled" : ""}>Clear results</button></div>
      ${this._renderComparisonTable(data)}
      ${this._renderPrefixComparisonTable(data)}
      <p class="muted comparisonFootnote">False identifications are weighted ${Number(data.false_identification_weight || 5)}× versus ${Number(data.false_unknown_weight || 1)}× for false unknowns. Raw similarity values are not comparable between models. Thresholds are in-sample estimates for exploration. Test on independent recordings before making a decision. Active delay is measured. Shadow delay is projected. ${data.authoritative && data.authoritative.effective_latency_contains_upper_bounds || data.shadow && data.shadow.effective_latency_contains_upper_bounds ? "*The latency median includes one or more conservative upper-bound estimates." : ""}</p>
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
      if (window.confirm("Clear all saved model evaluation results?")) this._evaluationAction("evaluation_clear");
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
