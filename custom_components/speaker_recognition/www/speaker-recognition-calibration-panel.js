import "./speaker-recognition-panel.js";

const BasePanel = customElements.get("speaker-recognition-panel");

class SpeakerRecognitionCalibrationPanel extends BasePanel {
  constructor() {
    super();
    this._calibration = null;
    this._calibrationEntryId = "";
    this._calibrationMessage = "";
    this._calibrationBusy = false;
    this._showReviewed = false;
    this._reviewAudioUrls = new Map();
    this._playbackExpiry = new Map();
    this._playbackGeneration = 0;
  }

  _releasePlayback(id) {
    for (const audio of this.shadowRoot.querySelectorAll("audio[data-review-audio]")) {
      if (audio.dataset.reviewAudio === id) this._stopAudio(audio);
    }
    const url = this._reviewAudioUrls.get(id);
    if (url) URL.revokeObjectURL(url);
    this._reviewAudioUrls.delete(id);
    clearTimeout(this._playbackExpiry.get(id));
    this._playbackExpiry.delete(id);
  }

  _clearReviewPlayback() {
    this._playbackGeneration++;
    for (const id of this._reviewAudioUrls.keys()) this._releasePlayback(id);
    this._clearEnhancementPreview?.();
  }

  disconnectedCallback() {
    this._clearReviewPlayback();
    super.disconnectedCallback();
  }

  async _refreshHistory(silent = false) {
    if (!this._hass) return;
    try {
      this._history = await this._call({ type: "speaker_recognition/review_decisions" });
      if (!silent) this._historyMessage = "";
      const activeIds = new Set((this._history.decisions || []).filter(item => item.has_audio).map(item => item.decision_id));
      for (const decisionId of this._reviewAudioUrls.keys()) {
        if (!activeIds.has(decisionId)) this._releasePlayback(decisionId);
      }
      if ((this._enhancementPreview || this._enhancementBusy) &&
          !this._history.decisions?.some(row => row.has_audio &&
            row.utterance_sequence === this._enhancementSequence)) {
        this._clearEnhancementPreview?.("This test recording is no longer available.");
      }
    } catch (err) {
      this._historyMessage = this._errorText(err);
    }
    await this._refreshCalibration(true);
    this._render();
  }

  async _refreshCalibration(silent = false) {
    if (!this._hass) return;
    try {
      this._calibration = await this._call({ type: "speaker_recognition/calibration_analysis" });
      const entries = this._calibration.conversation_entries || [];
      if (!entries.some(item => item.entry_id === this._calibrationEntryId)) {
        this._calibrationEntryId = entries.length ? entries[0].entry_id : "";
      }
      if (!silent) this._calibrationMessage = "";
    } catch (err) {
      this._calibrationMessage = this._errorText(err);
    }
    this._render();
  }

  _selectedCalibrationEntry() {
    const entries = this._calibration && this._calibration.conversation_entries
      ? this._calibration.conversation_entries
      : [];
    return entries.find(item => item.entry_id === this._calibrationEntryId) || entries[0] || null;
  }

  _metricsText(metrics) {
    if (!metrics) return "";
    return `${metrics.wrong_speaker} wrong person · ${metrics.guest_false_accepts} unenrolled accepted · ${metrics.missed_speakers} missed`;
  }

  _renderLiveResult(result) {
    const rendered = super._renderLiveResult(result);
    if (!result || !rendered) return rendered;

    const whisperLabel = result.whisper_pending ? "Analysis pending" : result.whisper_available === false
      ? "Unavailable"
      : (result.whispering ? "Yes" : "No");
    const whisperScore = result.whisper_available === false
      ? ""
      : `<br><small>score ${Number(result.whisper_score || 0).toFixed(2)}</small>`;
    const metric = `<span><b>Whispering Detected</b><br>${whisperLabel}${whisperScore}</span>`;
    let enriched = rendered.replace('<div class="metrics">', `<div class="metrics">${metric}`);

    const diagnostics = result.whisper_diagnostics || {};
    if (result.whisper_available !== false && Object.keys(diagnostics).length) {
      const percentage = value => `${Math.round(Number(value || 0) * 100)}%`;
      const fixed = value => Number(value || 0).toFixed(2);
      const diagnosticsPanel = `<details>
        <summary>Whisper diagnostics</summary>
        <p class="muted">These component measurements are shown for tuning. The overall whisper score is diagnostic, not a calibrated probability. Strong periodic vowel frames can reduce the score when otherwise whisper-like audio still contains convincing normal voicing.</p>
        <div class="metrics">
          <span><b>Voicing evidence</b><br>${fixed(diagnostics.voicing_score)}</span>
          <span><b>Spectral evidence</b><br>${fixed(diagnostics.spectral_score)}</span>
          <span><b>Normal-voice rescue</b><br>${fixed(diagnostics.normal_voicing_rescue)}</span>
          <span><b>Periodicity</b><br>${fixed(diagnostics.periodicity)}</span>
          <span><b>Peak periodicity</b><br>${fixed(diagnostics.peak_periodicity)}</span>
          <span><b>Voiced frames</b><br>${percentage(diagnostics.voiced_fraction)}</span>
          <span><b>Strong voiced frames</b><br>${percentage(diagnostics.strong_voiced_fraction)}</span>
          <span><b>Spectral flatness</b><br>${fixed(diagnostics.spectral_flatness)}</span>
          <span><b>Spectral centroid</b><br>${Math.round(Number(diagnostics.spectral_centroid_hz || 0))} Hz</span>
          <span><b>Low-band energy</b><br>${percentage(diagnostics.low_frequency_ratio)}</span>
          <span><b>High-band energy</b><br>${percentage(diagnostics.high_frequency_ratio)}</span>
          <span><b>Zero crossing rate</b><br>${fixed(diagnostics.zero_crossing_rate)}</span>
          <span><b>Difference ratio</b><br>${fixed(diagnostics.difference_ratio)}</span>
        </div>
      </details>`;
      const closingIndex = enriched.lastIndexOf("</div>");
      if (closingIndex >= 0) {
        enriched = `${enriched.slice(0, closingIndex)}${diagnosticsPanel}${enriched.slice(closingIndex)}`;
      }
    }
    return enriched;
  }

  _reviewWhen(value) {
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return "";
    const now = new Date();
    const sameDay = date.getFullYear() === now.getFullYear()
      && date.getMonth() === now.getMonth()
      && date.getDate() === now.getDate();
    const time = date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    return sameDay ? time : `${date.toLocaleDateString()} ${time}`;
  }

  _base64ToBytes(value) {
    const binary = atob(value);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index++) bytes[index] = binary.charCodeAt(index);
    return bytes;
  }

  _reviewWavUrl(pcmBytes, sampleRate) {
    const buffer = new ArrayBuffer(44 + pcmBytes.length);
    const view = new DataView(buffer);
    const write = (offset, text) => {
      for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
    };
    write(0, "RIFF");
    view.setUint32(4, 36 + pcmBytes.length, true);
    write(8, "WAVE");
    write(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    write(36, "data");
    view.setUint32(40, pcmBytes.length, true);
    new Uint8Array(buffer, 44).set(pcmBytes);
    return URL.createObjectURL(new Blob([buffer], { type: "audio/wav" }));
  }

  async _playReviewAudio(decisionId) {
    let url = this._reviewAudioUrls.get(decisionId);
    if (!url) {
      try {
        const generation = this._playbackGeneration;
        const clip = await this._call({
          type: "speaker_recognition/decision_audio",
          decision_id: decisionId,
        });
        if (generation !== this._playbackGeneration || !this.isConnected) return;
        const item = this._history?.decisions?.find(row => row.decision_id === decisionId);
        if (!item?.has_audio) return;
        const remaining = clip.expires_at ? Date.parse(clip.expires_at) - Date.now() : 60000;
        if (!(remaining > 0)) {
          item.has_audio = false;
          this._render();
          return;
        }
        const sampleRate = Number(clip.sample_rate || 0);
        if (!sampleRate || !clip.pcm_base64) throw new Error("The saved clip is invalid");
        url = this._reviewWavUrl(this._base64ToBytes(clip.pcm_base64), sampleRate);
        this._releasePlayback(decisionId);
        this._reviewAudioUrls.set(decisionId, url);
        this._playbackExpiry.set(decisionId, setTimeout(() => {
          this._releasePlayback(decisionId);
          if (remaining <= 60000 && clip.expires_at) item.has_audio = false;
          this._render();
        }, Math.max(0, Math.min(60000, remaining))));
        this._render();
      } catch (err) {
        this._historyMessage = this._errorText(err);
        this._render();
        return;
      }
    }
    const audio = this.shadowRoot && this.shadowRoot.querySelector(`audio[data-review-audio="${decisionId}"]`);
    if (audio) audio.play().catch(() => {});
  }

  async _submitFeedback(decisionId, feedback, actualUserId) {
    const message = {
      type: "speaker_recognition/review_feedback",
      decision_id: decisionId,
      feedback,
      ...(feedback === "correct" ? this._confirmedSpeaker(decisionId) : { actual_user_id: actualUserId }),
    };
    try {
      await this._call(message);
      this._feedbackSelections.delete(decisionId);
      this._historyMessage = "Feedback saved.";
      await this._refreshHistory(true);
    } catch (err) {
      this._historyMessage = this._errorText(err);
      this._render();
    }
  }

  _renderHistory() {
    const allDecisions = this._history && this._history.decisions ? this._history.decisions : [];
    const decisions = this._showReviewed
      ? allDecisions
      : allDecisions.filter(item => !item.feedback);
    if (!decisions.length) {
      return this._showReviewed
        ? `<p class="muted">No recent recognition results are available.</p>`
        : `<p class="muted">No recognition results are waiting for review.</p>`;
    }
    const enrolled = this._status && Array.isArray(this._status.enrolled_users)
      ? this._status.enrolled_users : [];

    return decisions.slice(0, 10).map(item => {
      const ambiguous = item.feedback === "correct" && item.accepted && item.user_id && !item.identity_eligible && item.actual_user_id !== item.user_id;
      const outcome = item.recognition_status === "insufficient_speech"
        ? "Insufficient speech"
        : item.recognition_status === "timeout"
        ? "Speaker identity timed out"
        : item.recognition_status === "unavailable"
        ? "Recognition unavailable"
        : this._recognitionOutcome(item);
      const when = this._reviewWhen(item.created_at);
      const candidate = this._escape(this._userName(item.candidate_user_id));
      const margin = item.margin == null ? "n/a" : Number(item.margin).toFixed(3);
      const url = this._reviewAudioUrls.get(item.decision_id);
      const audio = item.has_audio
        ? (url
          ? `<audio controls preload="metadata" data-review-audio="${this._escape(item.decision_id)}" src="${this._escape(url)}"></audio>`
          : `<button class="secondary reviewPlay" data-review-play="${this._escape(item.decision_id)}">▶ Play recording</button>`)
        : `<span class="muted">Audio unavailable</span>`;

      const contradictory = ambiguous || item.feedback === "wrong_speaker"
        && item.actual_user_id && item.actual_user_id === item.user_id;
      let actions = this._renderFeedbackActions(item, !item.feedback);
      if (item.feedback) {
        const labels = {
          correct: "Marked correct",
          wrong_speaker: "Marked wrong person",
          missed_speaker: "Marked missed speaker",
        };
        const actual = item.actual_user_id
          ? ` · ${this._escape(this._userName(item.actual_user_id))}`
          : (item.feedback === "wrong_speaker" ? " · someone not enrolled" : "");
        actions = `<span class="feedback-saved">${contradictory
          ? "Feedback needs correction before it can be used"
          : (labels[item.feedback] || this._escape(item.feedback)) + actual}</span>
          <details ${contradictory ? "open" : ""}><summary>Change feedback</summary>${actions}</details>`;
      }

      return `<div class="decision reviewDecision">
        <div class="reviewDecisionTop"><div><strong>${outcome}</strong>${when ? `<span class="decisionTime">${this._escape(when)}</span>` : ""}</div>${audio}</div>
        ${actions}
        ${item.has_audio && item.feedback && !contradictory && !item.promoted_user_id && enrolled.includes(item.feedback === "correct" && item.identity_eligible ? item.user_id : item.actual_user_id) ? `<button class="secondary" data-promote-decision="${this._escape(item.decision_id)}">Add to voice profile</button>` : ""}
        ${item.promoted_user_id ? `<span class="muted">Previously added to profile training material</span>` : ""}
        <details class="decisionDiagnostics">
          <summary>Technical details</summary>
          <div class="muted">Best match ${candidate} · similarity ${Number(item.similarity || 0).toFixed(3)} · margin ${margin}</div>
          <div class="muted">Recognition ${this._formatMs(item.recognition_seconds)} · added delay ${this._formatMs(item.added_latency_seconds)} · speech-to-text ${this._formatMs(item.stt_seconds)}${item.audio_seconds == null ? "" : ` · audio ${Number(item.audio_seconds).toFixed(1)} s`}</div>
        </details>
      </div>`;
    }).join("");
  }

  _forgetDismissedReviews(decisionId = null) {
    // The following history request may fail after the server has already
    // deleted the recordings. Release local players as soon as it confirms.
    this._playbackGeneration++;
    const rows = this._history?.decisions || [];
    const keep = row => decisionId == null ? !!row.feedback : row.decision_id !== decisionId;
    for (const row of rows) {
      if (keep(row)) continue;
      this._releasePlayback(row.decision_id);
      this._feedbackSelections.delete(row.decision_id);
      if (row.utterance_sequence != null && row.utterance_sequence === this._enhancementSequence) {
        this._clearEnhancementPreview?.("This test recording was removed.");
      }
    }
    if (this._history) this._history.decisions = rows.filter(keep);
    this._render();
  }

  async _dismissReview(decisionId) {
    try {
      await this._call({ type: "speaker_recognition/review_dismiss", decision_id: decisionId });
      this._historyMessage = "Recognition result ignored.";
      this._forgetDismissedReviews(decisionId);
      await this._refreshHistory(true);
    } catch (err) {
      this._historyMessage = this._errorText(err);
      this._render();
    }
  }

  async _dismissAllReviews() {
    if (!window.confirm("Ignore all recognition results currently waiting for review?")) return;
    try {
      const result = await this._call({ type: "speaker_recognition/review_dismiss_all" });
      const count = Number(result.dismissed || 0);
      this._historyMessage = count
        ? `${count} recognition result${count === 1 ? "" : "s"} ignored.`
        : "No pending recognition results to ignore.";
      this._forgetDismissedReviews();
      await this._refreshHistory(true);
    } catch (err) {
      this._historyMessage = this._errorText(err);
      this._render();
    }
  }

  _bindEvents() {
    super._bindEvents();
    if (!this.shadowRoot) return;
    for (const button of this.shadowRoot.querySelectorAll("[data-promote-decision]")) {
      button.onclick = async () => {
        button.disabled = true;
        try {
          await this._call({type: "speaker_recognition/promote_decision", decision_id: button.dataset.promoteDecision});
          this._historyMessage = "Recording added. Open Voices when you are ready to update the voice profile.";
          await this._refresh(true);
          await this._refreshHistory(true);
        } catch (err) { this._historyMessage = this._errorText(err); this._render(); }
      };
    }
    for (const button of this.shadowRoot.querySelectorAll("[data-review-play]")) {
      button.onclick = () => this._playReviewAudio(button.dataset.reviewPlay);
    }
    for (const button of this.shadowRoot.querySelectorAll("[data-review-ignore]")) {
      button.onclick = () => this._dismissReview(button.dataset.reviewIgnore);
    }
  }

  _renderEnrollmentStatus() {
    if (!this._status || !this._userId) return "";
    const configured = (this._status.enrolled_users || []).includes(this._userId);
    const enrolled = configured && this._status.backend_loaded !== false &&
      (this._status.backend_profiles || this._status.enrolled_users || []).includes(this._userId) &&
      !this._status.profile_conflicts?.[this._userId];
    const updating = this._trainingBlocked() &&
      (!this._status.training_status?.user_id || this._status.training_status.user_id === this._userId);
    const label = updating ? "Checking voice profile status" : enrolled ? "✓ Voice profile active" :
      configured ? "Voice profile paused" : "No voice profile yet";
    const title = `<strong class="profileChip${enrolled && !updating ? " ready" : ""}">${label}</strong>`;
    const staged = this._readyIndexes();
    const unavailable = this._unavailableIndexes().length > 0;
    const needsRetake = this._stagedIndexes().length > staged.length;
    if (this._replacementIndex != null) {
      const replacement = unavailable ? "The replacement recording is unavailable." :
        needsRetake ? "Retake the replacement with clearer speech." :
        staged.includes(0) ? "Replacement saved as a draft. Train to apply this one change." :
        "Record or import one replacement.";
      return `<div class="result" id="selectedEnrollmentStatus">
        ${title}
        <p>Recording ${Number(this._replacementIndex) + 1} · ${replacement}</p>
      </div>`;
    }
    const minimum = Number(this._status.minimum_samples || 5);
    const total = (this._status.phrases || []).length;
    const remaining = Math.max(0, minimum - staged.length);
    const ready = staged.length >= minimum;
    let guidance;
    if (updating) {
      guidance = "Your draft can be resumed once the backend confirms the result.";
    } else if (unavailable || this._status.unavailable_promotions?.includes(this._userId)) {
      guidance = "Some saved recordings are unavailable. Check the message below.";
    } else if (needsRetake) {
      guidance = "Retake the marked phrases with clearer speech before training.";
    } else if (this._trainingBlocked()) {
      guidance = "Wait for the other profile update to finish.";
    } else if (ready) {
      guidance = `Ready to ${configured ? "update" : "create"} this voice profile.`;
    } else if (staged.length) {
      guidance = `${remaining} more recording${remaining === 1 ? "" : "s"} needed.`;
    } else if (configured && !enrolled) {
      guidance = "Check the profile and backend status below before retraining.";
    } else {
      guidance = enrolled
        ? `${this._status.versioned_profiles && this._status.profile_clips?.[this._userId]?.length ? "Replace one recording or record" : "Record"} at least ${minimum} of the ${total} phrases to retrain.`
        : `Record at least ${minimum} of the ${total} phrases below to create a voice profile.`;
    }
    return `<div class="result" id="selectedEnrollmentStatus">
      ${title}
      <p class="muted">${guidance}${enrolled && staged.length ? " Keep these recordings until training is confirmed. Voice matching may pause during the update." : ""}</p>
    </div>`;
  }

  _renderCalibrationEvidence(analysis, misses) {
    const evidence = analysis.evidence;
    if (!evidence) return "";
    const guidance = {
      need_reviews: `Review at least ${analysis.minimum_labelled} usable results across different recording days.`,
      need_recording_days: "Review your own commands on an earlier day so the app can tune and check settings on separate recordings.",
      need_validation_resident_trials: `Review at least ${evidence.minimum_validation_per_class} enrolled-speaker trials on the later recording days.`,
      need_validation_voices: `Checking a looser setting takes at least ${evidence.minimum_validation_per_class} unenrolled-speaker trials on the later recording days. You can keep using the current settings without collecting them.`,
      validation_failed: "The later recordings favor keeping the current settings.",
    };
    const recoveries = analysis.potential_recoveries;
    return `<p>${analysis.labelled_count} usable reviews · ${evidence.unenrolled_count} unenrolled-speaker trials</p>
      ${analysis.backend_policy ? `<p class="muted">Scored with current similarity ${Number(analysis.backend_policy.min_similarity).toFixed(2)} and margin ${Number(analysis.backend_policy.min_margin).toFixed(2)}.</p>` : ""}
      ${analysis.excluded_count ? `<p class="muted">${Number(analysis.excluded_count)} reviews excluded because the scores, profiles, engine or proxy are no longer comparable.</p>` : ""}
      ${evidence.validation_count ? `<p class="muted">Validation: ${evidence.validation_known} enrolled and ${evidence.validation_unenrolled} unenrolled trials from later recording days.</p>` : ""}
      ${guidance[evidence.status] ? `<p class="muted">${guidance[evidence.status]}</p>` : ""}
      ${evidence.unenrolled_count === 0 ? '<p>False accepts are unmeasured. Reviewing your own commands is enough to diagnose missed matches.</p>' : ""}
      ${!analysis.ready && misses ? `<p>A more permissive setting could have recovered ${recoveries} of ${misses} reviewed misses. Try replacing a weak enrollment recording using your usual satellite.</p>` : ""}`;
  }

  _renderBackendCalibration() {
    const backend = this._calibration?.backend;
    if (!backend) return "";
    const a = backend.analysis;
    const policy = p => `similarity ${Number(p.min_similarity).toFixed(2)} · margin ${Number(p.min_margin).toFixed(2)}`;
    const metrics = m => `${m.correct_identity} correct · ${m.wrong_speaker} wrong person · ${m.false_accepts} unenrolled accepted · ${m.false_unknowns} missed · ${m.correct_rejection} correctly unknown`;
    const recommended = a.recommended_policy;
    const unchanged = recommended && recommended.min_similarity === a.current_policy.min_similarity && recommended.min_margin === a.current_policy.min_margin;
    if (!recommended) {
      return `<div class="result" id="backendCalibration">
        <h3>Recognition settings</h3>
        <strong>Keep current recognition settings</strong>
        ${this._renderCalibrationEvidence(a, a.current_metrics.false_unknowns)}
        <details><summary>Technical details</summary><p>Current: ${policy(a.current_policy)}</p><p>${this._escape(a.summary)}</p></details>
      </div>`;
    }
    return `<div class="result ${unchanged ? "success" : ""}" id="backendCalibration">
      <h3>Recognition settings</h3>
      <strong>${unchanged ? "Current recognition settings fit the reviewed results" : "A settings change may improve recognition"}</strong>
      ${this._renderCalibrationEvidence(a, a.current_metrics.false_unknowns)}
      ${unchanged ? "" : `<button id="applyBackendCalibrationBtn" ${this._calibrationBusy ? "disabled" : ""}>Apply recommendation</button>`}
      <details>
        <summary>Technical details</summary>
        <p>Current: ${policy(a.current_policy)}</p>
        <p>Recommended: ${policy(recommended)}</p>
        <p>Current settings on validation recordings: ${metrics(a.validation_current_metrics)}</p>
        <p>Recommendation on the same recordings: ${metrics(a.recommended_metrics)}</p>
        <p>${this._escape(a.summary)}</p>
      </details>
    </div>`;
  }

  async _applyBackendCalibration() {
    const backend = this._calibration?.backend;
    if (!backend) return;
    this._calibrationBusy = true;
    this._render();
    try {
      await this._call({ type: "speaker_recognition/apply_recommended_backend_thresholds", entry_id: backend.entry_id, analysis_id: this._calibration.analysis_id });
      this._calibrationMessage = "Recognition settings updated using your reviewed results.";
      await this._refreshHistory(true);
    } catch (err) {
      this._calibrationMessage = this._errorText(err);
    } finally {
      this._calibrationBusy = false;
      this._render();
    }
  }

  _renderObservedResults() {
    const data = this._calibration?.observed;
    if (!data?.turns) return "";
    const rate = value => {
      if (!value?.total) return "No examples";
      const percent = n => (100 * Number(n)).toFixed(1) + "%";
      return `${Number(value.events)} of ${Number(value.total)} <span class="muted">(${percent(value.lower)}–${percent(value.upper)})</span>`;
    };
    const rows = [
      ["Unenrolled speakers accepted", "guest_accepts"],
      ["Wrong resident", "wrong_residents"],
      ["Resident missed", "resident_misses"],
    ].map(([label, key]) => `<tr><th scope="row">${label}</th><td data-label="Backend recognition">${rate(data.recognition[key])}</td><td data-label="Voice identity applied in Assist">${rate(data.application[key])}</td></tr>`).join("");
    const hints = (data.wait_hints || []).map(item => {
      const source = this._escape(this._hass?.states?.[item.source]?.attributes?.friendly_name || item.source);
      const advice = item.trial_ms == null
        ? `${Number(item.timeouts)} timed out. If these repeat, try increasing the wait by 50 ms, up to 2000 ms.`
        : `Try a ${Number(item.trial_ms)} ms speaker wait in Settings (95th percentile rounded up plus 50 ms, capped at 2000 ms).`;
      return `<p><strong>${source}</strong> · ${Number(item.count)} evaluated turns. ${advice}</p>`;
    }).join("");
    const delays = data.latency.map(item => {
      const name = this._hass?.states?.[item.source]?.attributes?.friendly_name || item.source;
      return `<tr><th scope="row">${this._escape(name)}</th><td data-label="Turns">${Number(item.count)}</td><td data-label="Median">${Number(item.p50_ms)} ms</td><td data-label="95th percentile">${Number(item.p95_ms)} ms</td></tr>`;
    }).join("");
    return `<details id="observedAssist">
      <summary>Observed performance over ${Number(data.turns)} Assist turns</summary>
      <p>Timeouts ${rate(data.timeouts)} · Insufficient speech ${rate(data.insufficient_speech)} · Other unavailable results ${rate(data.unavailable)}</p>
      ${hints}
      <p>Paired shadow results ${rate(data.shadow_coverage)}. The total includes skipped turns and periods when the experimental engine was off.</p>
      <div style="overflow-x:auto">
        <table><caption>Reviewed, evaluated turns</caption>
          <thead><tr><th scope="col">Outcome</th><th scope="col">Backend recognition</th><th scope="col">Voice identity applied in Assist</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <p class="muted">Assist counts anonymous conversations with a recorded outcome. These are past results across settings and profiles. The 95% Wilson intervals describe this sample. Selected reviews may not represent everyday use.</p>
      ${delays ? `<div style="overflow-x:auto"><table><caption>Added Assist delay</caption>
        <thead><tr><th scope="col">Satellite or STT source</th><th scope="col">Turns</th><th scope="col">Median</th><th scope="col">95th percentile</th></tr></thead>
        <tbody>${delays}</tbody>
      </table></div>` : ""}
    </details>`;
  }

  _renderCalibrationCard() {
    const entries = this._calibration && this._calibration.conversation_entries
      ? this._calibration.conversation_entries
      : [];
    const decisions = this._history && this._history.decisions ? this._history.decisions : [];
    const labelled = decisions.filter(item => item.feedback).length;
    if (!entries.length) {
      return `<div class="card" id="calibrationGuidanceCard">
        <h2>Improve accuracy</h2>
        <p class="muted">Review real recognition results and Speaker Recognition can suggest settings based on how it performs in your home.</p>
        ${this._renderObservedResults()}
        ${this._renderBackendCalibration()}
        ${this._calibrationMessage ? `<div class="message">${this._escape(this._calibrationMessage)}</div>` : ""}
        <p><strong>${labelled} recent result${labelled === 1 ? "" : "s"} reviewed</strong></p>
        <p class="muted">Playback follows your review audio settings. Earlier answers can still inform recommendations.</p>
      </div>`;
    }

    const entry = this._selectedCalibrationEntry();
    const analysis = entry.analysis;
    const options = entries.map(item => {
      const label = item.title || item.conversation_entity || item.entry_id;
      return `<option value="${this._escape(item.entry_id)}" ${item.entry_id === entry.entry_id ? "selected" : ""}>${this._escape(label)}</option>`;
    }).join("");

    let guidance;
    if (!analysis.ready) {
      guidance = `<div class="result">
        <strong>Keep current conversation identity setting</strong>
        ${this._renderCalibrationEvidence(analysis, analysis.current_metrics.missed_speakers)}
      </div>`;
    } else {
      const current = Number(analysis.current_threshold).toFixed(2);
      const recommended = Number(analysis.recommended_threshold).toFixed(2);
      const unchanged = analysis.current_threshold === analysis.recommended_threshold;
      guidance = `<div class="result ${unchanged ? "success" : ""}">
        <strong>${unchanged ? "Current identity setting fits the reviewed results" : "A conversation identity setting may improve recognition"}</strong>
        ${this._renderCalibrationEvidence(analysis, analysis.current_metrics.missed_speakers)}
        ${unchanged ? "" : `<button id="applyCalibrationBtn" ${this._calibrationBusy ? "disabled" : ""}>${this._calibrationBusy ? "Applying…" : "Apply recommendation"}</button>`}
        ${analysis.backend_rejected_misses ? `<p class="muted">Some missed recognitions happened before this identity setting was checked. Updating the affected voice profile or the advanced recognition settings may help those cases.</p>` : ""}
        <details>
          <summary>Technical details</summary>
          <p>Current identity confidence: ${current} · ${this._escape(this._metricsText(analysis.validation_current_metrics))}</p>
          <p>Recommended identity confidence: ${recommended} · ${this._escape(this._metricsText(analysis.recommended_metrics))}</p>
          <p>Wrong-person matches are weighted more heavily than missed recognitions when choosing a recommendation.</p>
          ${analysis.threshold_actionable_misses ? `<p>${analysis.threshold_actionable_misses} missed recognition${analysis.threshold_actionable_misses === 1 ? " may be" : "s may be"} affected by this setting.</p>` : ""}
        </details>
      </div>`;
    }

    return `<div class="card" id="calibrationGuidanceCard">
      <h2>Improve accuracy</h2>
      <p class="muted">Review real recognition results and apply recommendations only when you want to.</p>
      ${this._renderObservedResults()}
      ${this._renderBackendCalibration()}
      ${entries.length > 1 ? `<label for="calibrationEntrySelect">Conversation setup</label><select id="calibrationEntrySelect">${options}</select>` : ""}
      ${this._calibrationMessage ? `<div class="message">${this._escape(this._calibrationMessage)}</div>` : ""}
      ${guidance}
    </div>`;
  }

  async _applyCalibration() {
    const entry = this._selectedCalibrationEntry();
    if (!entry) return;
    this._calibrationBusy = true;
    this._calibrationMessage = "Applying recommendation…";
    this._render();
    try {
      await this._call({
        type: "speaker_recognition/apply_recommended_threshold",
        entry_id: entry.entry_id,
        analysis_id: this._calibration.analysis_id,
      });
      this._calibrationMessage = `Identity setting updated.`;
      await this._refreshCalibration(true);
    } catch (err) {
      this._calibrationMessage = this._errorText(err);
    } finally {
      this._calibrationBusy = false;
      this._render();
    }
  }

  _installReviewStyles() {
    if (!this.shadowRoot || this.shadowRoot.getElementById("calibration-review-style")) return;
    const style = document.createElement("style");
    style.id = "calibration-review-style";
    style.textContent = `
      #observedAssist { margin-block:14px; }
      #observedAssist summary { cursor:pointer; }
      #observedAssist table { width:100%; text-align:start; border-collapse:collapse; }
      #observedAssist th, #observedAssist td { padding:8px; text-align:start; border-bottom:1px solid var(--divider-color); }
      #observedAssist caption { font-weight:600; text-align:start; padding-block:8px; }
      #observedAssist th { overflow-wrap:anywhere; }
      @media (max-width: 580px) {
        #observedAssist :is(table, caption, tbody, tr, th, td) { display:block; }
        #observedAssist thead { position:absolute; width:1px; height:1px; overflow:hidden; clip-path:inset(50%); }
        #observedAssist tr { margin-bottom:12px; }
        #observedAssist th { background:var(--secondary-background-color); }
        #observedAssist td { padding-block:6px; }
        #observedAssist td::before { content:attr(data-label); display:block; font-size:.875rem; color:var(--secondary-text-color); }
      }
      .reviewDecision { padding:14px 0; }
      .reviewDecisionTop { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; }
      .decisionTime { margin-left:9px; color:var(--secondary-text-color); font-size:.88rem; font-weight:400; }
      .reviewDecision audio { width:min(300px, 100%); height:36px; }
      .reviewPlay { padding:7px 11px; }
      .compactFeedback { margin-top:10px; }
      .decisionDiagnostics { margin-top:10px; }
      .decisionDiagnostics summary { cursor:pointer; color:var(--secondary-text-color); }
      .decisionDiagnostics .muted { margin-top:5px; }
      .reviewHeaderActions { display:flex; gap:8px; flex-wrap:wrap; margin:0 0 10px; }
    `;
    this.shadowRoot.append(style);
  }

  _render() {
    super._render();
    if (!this.shadowRoot || !this._status || !this._status.configured) return;
    const wrap = this.shadowRoot.querySelector(".wrap");
    if (!wrap) return;

    const reviewCard = Array.from(wrap.querySelectorAll(".card")).find(card => {
      const heading = card.querySelector("h2");
      return heading && heading.textContent.trim() === "Recognition calibration";
    });
    if (reviewCard) {
      const heading = reviewCard.querySelector("h2");
      if (heading) heading.textContent = "Recent recognition results";
      const allDecisions = this._history?.decisions || [];
      const pendingCount = allDecisions.filter(item => !item.feedback).length;
      const reviewedCount = allDecisions.filter(item => item.feedback).length;
      if ((pendingCount || reviewedCount) && !reviewCard.querySelector(".reviewHeaderActions")) {
        const actions = document.createElement("div");
        actions.className = "reviewHeaderActions";
        actions.innerHTML = `${reviewedCount ? `<button id="toggleReviewedBtn" class="secondary">${this._showReviewed ? "Hide reviewed" : "Show reviewed"}</button>` : ""}${pendingCount ? '<button id="ignoreAllReviewsBtn" class="secondary">Ignore all pending</button>' : ""}`;
        heading.insertAdjacentElement("afterend", actions);
      }
      const intro = reviewCard.querySelector("h2 + p.muted");
      if (intro) {
        const retention = this._history?.retention;
        intro.textContent = retention?.enabled === false
          ? "Review the latest recognition results. Audio retention is off. You can still label decisions."
          : `Review the latest recognition results. Up to ${Number(retention?.max_clips ?? 10)} recordings can be played back. Older labels still help recommendations.`;
      }

    }

    const enrollmentCard = wrap.querySelector(".card");
    if (enrollmentCard) {
      const holder = document.createElement("div");
      holder.innerHTML = this._renderEnrollmentStatus();
      const status = holder.firstElementChild;
      const userSelect = enrollmentCard.querySelector("#userSelect");
      if (status && userSelect) {
        userSelect.insertAdjacentElement("afterend", status);
      }
    }

    const holder = document.createElement("div");
    holder.innerHTML = this._renderCalibrationCard();
    const card = holder.firstElementChild;
    if (card) wrap.appendChild(card);
    this._installReviewStyles();
    this._bindCalibrationEvents();
  }

  _bindCalibrationEvents() {
    if (!this.shadowRoot) return;
    const select = this.shadowRoot.getElementById("calibrationEntrySelect");
    if (select) {
      select.onchange = (event) => {
        this._calibrationEntryId = event.target.value;
        this._calibrationMessage = "";
        this._render();
      };
    }
    const applyBackend = this.shadowRoot.getElementById("applyBackendCalibrationBtn");
    if (applyBackend) applyBackend.onclick = () => this._applyBackendCalibration();
    const apply = this.shadowRoot.getElementById("applyCalibrationBtn");
    if (apply) apply.onclick = () => this._applyCalibration();
    const ignoreAll = this.shadowRoot.getElementById("ignoreAllReviewsBtn");
    if (ignoreAll) ignoreAll.onclick = () => this._dismissAllReviews();
    const toggleReviewed = this.shadowRoot.getElementById("toggleReviewedBtn");
    if (toggleReviewed) {
      toggleReviewed.onclick = () => {
        this._showReviewed = !this._showReviewed;
        this._render();
      };
    }
  }
}

customElements.define("speaker-recognition-calibration-panel", SpeakerRecognitionCalibrationPanel);
import("./speaker-recognition-enhancement-panel.js");
