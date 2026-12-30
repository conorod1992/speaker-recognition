import "./speaker-recognition-panel.js";
import { icon } from "./speaker-recognition-view.js";
import { renderDecision, reasonLabel } from "./speaker-recognition-results.js";

const BasePanel = customElements.get("speaker-recognition-panel");

class SpeakerRecognitionCalibrationPanel extends BasePanel {
  constructor() {
    super();
    this._calibration = null;
    this._calibrationEntryId = "";
    this._calibrationMessage = "";
    this._calibrationBusy = false;
    this._showReviewed = false;
    this._historyTone = "";
    this._cursors = [];
    this._reviewBusy = false;
    this._lastEdit = null;
    this._audioRequests = new Set();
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

  _syncRetention(retention) {
    if (!retention) return;
    if (retention.enabled === false || retention.retained === 0) {
      this._clearReviewPlayback();
      for (const row of this._history?.decisions || []) row.has_audio = false;
    }
    if (this._history) this._history.retention = retention;
    if (this._settings) this._settings.review_audio = retention;
    // A routine refresh must preserve a deliberate, unsaved opt-in. Once
    // mirrored by the server, an old edit must never turn recording back on.
    if (this._settingsDrafts?.get("privacy:enabled") === retention.enabled) {
      this._clearDrafts?.("privacy", ["enabled"]);
    }
  }

  disconnectedCallback() {
    this._unsubscribeReviews();
    this._clearReviewPlayback();
    super.disconnectedCallback();
  }

  _unsubscribeReviews() {
    clearTimeout(this._reviewRefreshTimer);
    this._reviewSubscription = null;
    this._stopReviews?.();
    this._stopReviews = null;
  }

  async _subscribeReviews() {
    this._unsubscribeReviews();
    const connection = this._hass?.connection;
    if (!connection?.subscribeMessage) return;
    const token = this._reviewSubscription = {};
    try {
      const unsubscribe = await connection.subscribeMessage(() => {
        if (this._reviewSubscription !== token) return;
        // The STT decision and its Conversation result often arrive together.
        clearTimeout(this._reviewRefreshTimer);
        this._reviewRefreshTimer = setTimeout(() => {
          if (!this._status?.configured) return;
          this._refreshHistory(true, true);
          if (this._panelSection === "calibration" && !this._calibrationBusy &&
              this.shadowRoot.querySelector("#modelReplay[open], #observedAssist[open]")) {
            this._refreshCalibration(true);
          }
        }, 150);
      }, { type: "speaker_recognition/subscribe_reviews" });
      const stop = async () => {
        try { await unsubscribe(); } catch { /* The old connection may already be closed. */ }
      };
      if (this._reviewSubscription === token) this._stopReviews = stop;
      else stop();
    } catch {
      // Older HA installations still support the manual refresh button.
    }
  }

  _mergeLiveReviews(page) {
    const old = this._history;
    if (!old || !page.pending_ids) return page;
    const baseline = this._pendingBefore || old.pending_ids || old.decisions.map(item => item.decision_id);
    const known = new Set(baseline);
    const count = page.pending_ids.filter(id => !known.has(id)).length;
    const editing = old.decisions.some(item => this._feedbackSelections.has(item.decision_id));
    const reading = this.shadowRoot.querySelector("#reviewRows details[open]") ||
      this.shadowRoot.activeElement?.closest("#reviewRows");
    const defer = count && (this._pendingBefore || editing || reading || this._reviewBusy ||
      this._reviewAudioUrls.size || this._audioRequests.size || this._showReviewed || this._cursors.length);
    this._pendingBefore = defer ? baseline : null;
    this._newRequests = defer ? count : 0;
    if (!defer || this._showReviewed || this._cursors.length) return page;
    // Keep the reader's place, including the last row of a full page.
    // Removed records and expired audio always disappear immediately.
    const ids = new Set(page.pending_ids);
    const retained = new Set(page.retained_ids || page.retained_turns || []);
    const updated = new Map(page.decisions.map(row => [row.decision_id, row]));
    const decisions = old.decisions.filter(row => ids.has(row.decision_id)).map(row =>
      updated.get(row.decision_id) || {
        ...row, has_audio: row.has_audio && retained.has(page.retained_ids ? row.decision_id : row.utterance_sequence),
      });
    return { ...page, decisions, next_cursor: old.next_cursor };
  }

  async _refreshHistory(silent = false, live = false) {
    const after = this._cursors.at(-1);
    const scope = this._showReviewed ? "reviewed" : "pending";
    await this._query("reviews", {
      type: "speaker_recognition/review_decisions", scope, ...(after ? { after } : {}),
    }, page => {
      if (page.cursor_valid === false || (after && !page.decisions.length)) {
        if (page.cursor_valid === false) this._cursors = [];
        else this._cursors.pop();
        this._refreshHistory(silent);
        return;
      }
      if (live) page = this._mergeLiveReviews(page);
      else {
        this._pendingBefore = null;
        this._newRequests = 0;
      }
      if (page.pending_ids && page.reviewed_ids) {
        const present = new Set([...page.pending_ids, ...page.reviewed_ids]);
        for (const id of this._feedbackSelections.keys()) {
          if (!present.has(id)) this._feedbackSelections.delete(id);
        }
        if (!present.has(this._lastEdit?.decision_id)) this._lastEdit = null;
      }
      this._history = page;
      this._syncRetention(page.retention);
      if (!silent) this._historyMessage = "";
      const activeIds = new Set(page.decisions.filter(item => item.has_audio).map(item => item.decision_id));
      for (const id of this._reviewAudioUrls.keys()) {
        if (!activeIds.has(id)) this._releasePlayback(id);
      }
      const retained = page.retained_turns || page.decisions.filter(item => item.has_audio).map(item => item.utterance_sequence);
      if ((this._enhancementPreview || this._enhancementBusy) && !retained.includes(this._enhancementSequence)) {
        this._clearEnhancementPreview?.(this._t("This test recording is no longer available."));
      }
    }, err => {
      this._historyMessage = this._errorText(err);
      this._historyTone = "warning";
    });
  }

  _reviewPage(cursors, reviewed = this._showReviewed) {
    this._pendingBefore = null;
    this._newRequests = 0;
    this._showReviewed = reviewed;
    this._cursors = cursors;
    this._playbackGeneration++;
    for (const id of this._reviewAudioUrls.keys()) this._releasePlayback(id);
    if (this._history) this._history = { ...this._history, decisions: [], next_cursor: null };
    this._refreshHistory();
    this._render();
  }

  async _refreshCalibration(silent = false) {
    return this._query("analysis", { type: "speaker_recognition/calibration_analysis" }, data => {
      this._calibration = data;
      this._calibrationEntryId = this._selectedCalibrationEntry()?.entry_id || "";
      if (!silent) this._calibrationMessage = "";
    }, error => {
      this._calibration = null;
      this._calibrationMessage = this._errorText(error);
      this._calibrationTone = "warning";
    });
  }

  _selectedCalibrationEntry() {
    const entries = this._calibration && this._calibration.conversation_entries
      ? this._calibration.conversation_entries
      : [];
    return entries.find(item => item.entry_id === this._calibrationEntryId) || entries[0] || null;
  }

  _sourceName(item) {
    const id = item.satellite_id || item.stt_entity_id;
    if (!id) return "";
    const satellite = this._status?.satellites?.find(device => device.entity_id === id);
    return satellite?.name || this._hass?.states?.[id]?.attributes?.friendly_name ||
      id.replace(/^[^.]+\./, "").replaceAll("_", " ");
  }

  _reviewWhen(value) {
    if (!value) return "";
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
    if (this._audioRequests.has(decisionId) || ["privacy", "cleanup"].includes(this._settingsBusy) || this._history?.retention?.enabled === false) return;
    let url = this._reviewAudioUrls.get(decisionId);
    if (!url) {
      const generation = this._playbackGeneration;
      this._audioRequests.add(decisionId);
      try {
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
        if (!sampleRate || !clip.pcm_base64) throw new Error(this._t("The saved clip is invalid"));
        url = this._reviewWavUrl(this._base64ToBytes(clip.pcm_base64), sampleRate);
        this._releasePlayback(decisionId);
        this._reviewAudioUrls.set(decisionId, url);
        this._playbackExpiry.set(decisionId, setTimeout(() => {
          this._releasePlayback(decisionId);
          const current = this._history?.decisions.find(row => row.decision_id === decisionId);
          if (current && remaining <= 60000 && clip.expires_at) current.has_audio = false;
          this._render();
        }, Math.max(0, Math.min(60000, remaining))));
        this._render();
      } catch (err) {
        if (generation !== this._playbackGeneration) return;
        this._historyTone = "warning";
        this._historyMessage = this._errorText(err);
        if (err?.code === "audio_expired") {
          const item = this._history?.decisions.find(row => row.decision_id === decisionId);
          if (item) item.has_audio = false;
        }
        this._render();
        return;
      } finally {
        this._audioRequests.delete(decisionId);
      }
    }
    const audio = Array.from(this.shadowRoot.querySelectorAll("audio[data-review-audio]")).find(node => node.dataset.reviewAudio === decisionId);
    if (audio) audio.play().catch(() => {});
  }


  async _reviewWrite(message, saved) {
    if (this._reviewBusy || this._settingsBusy === "cleanup") return;
    if (message.type.includes("/review_dismiss")) {
      // HA can remove a recording from memory before persistence fails.
      this._playbackGeneration++;
      const ids = message.decision_ids || [message.decision_id];
      for (const id of ids) this._releasePlayback(id);
      if (this._history?.decisions.some(row => ids.includes(row.decision_id) &&
          row.utterance_sequence != null && row.utterance_sequence === this._enhancementSequence)) {
        this._clearEnhancementPreview?.();
      }
    }
    this._reviewBusy = true;
    this._render();
    try {
      const result = await this._call(message);
      this._inFlight.delete("reviews");
      this._historyTone = "good";
      saved(result);
      this._calibration = null;
      await Promise.all([this._refreshHistory(true), this._refreshCalibration(true)]);
    } catch (error) {
      this._historyTone = "warning";
      this._historyMessage = this._errorText(error);
      if (error.code === "save_failed") await this._refreshHistory(true);
    } finally {
      this._reviewBusy = false;
      this._render();
    }
  }

  _submitFeedback(decisionId, feedback, actualUserId) {
    return this._reviewWrite({
      type: "speaker_recognition/review_feedback", decision_id: decisionId, feedback,
      ...(feedback === "correct" ? this._confirmedSpeaker(decisionId) : { actual_user_id: actualUserId }),
    }, result => {
      this._feedbackSelections.delete(decisionId);
      this._lastEdit = result?.edit_id ? { decision_id: decisionId, edit_id: result.edit_id } : null;
      this._historyMessage = this._t("Feedback saved.");
    });
  }

  _undoFeedback() {
    if (!this._lastEdit) return;
    return this._reviewWrite({ type: "speaker_recognition/review_undo_feedback", ...this._lastEdit }, () => {
      this._lastEdit = null;
      this._historyMessage = this._t("Last correction undone.");
    });
  }

  _promoteDecision(id) {
    if (!window.confirm(this._t("Queue a separate training copy of this recording? Training copies stay after the review audio expires. You still need to update the profile in Voices."))) return;
    return this._reviewWrite({ type: "speaker_recognition/promote_decision", decision_id: id }, () => {
      if (this._lastEdit?.decision_id === id) this._lastEdit = null;
      this._historyMessage = this._t("Recording queued. Open Voices when you are ready to update the profile.");
      this._refresh(true);
    });
  }

  _forgetDismissedReviews(ids) {
    // Deletion can succeed even when a subsequent history request fails.
    this._playbackGeneration++;
    const rows = this._history?.decisions || [];
    const dismissed = new Set(ids);
    for (const row of rows) {
      if (!dismissed.has(row.decision_id)) continue;
      this._releasePlayback(row.decision_id);
      this._feedbackSelections.delete(row.decision_id);
      if (row.utterance_sequence != null && row.utterance_sequence === this._enhancementSequence) {
        this._clearEnhancementPreview?.(this._t("This test recording was removed."));
      }
    }
    if (this._history) {
      this._history.decisions = rows.filter(row => !dismissed.has(row.decision_id));
      if (this._history.pending_count != null) {
        this._history.pending_count = Math.max(0, this._history.pending_count - dismissed.size);
      }
    }
    this._render();
  }

  _dismissReview(id) {
    const row = this._history?.decisions.find(item => item.decision_id === id);
    if (row?.has_audio && !window.confirm(this._t("Ignore this result and permanently delete its review clip?"))) return;
    return this._reviewWrite({ type: "speaker_recognition/review_dismiss", decision_id: id }, () => {
      this._historyMessage = this._t("Result ignored.");
      this._forgetDismissedReviews([id]);
    });
  }

  _dismissAllReviews() {
    const pending = this._visibleDecisions().filter(item => !item.feedback);
    const ids = pending.map(item => item.decision_id);
    const count = ids.length;
    const clips = pending.filter(item => item.has_audio).length;
    if (!count || !window.confirm(this._t("Ignore these {count} results and permanently delete {clips} review clips?", { count, clips }))) return;
    return this._reviewWrite({ type: "speaker_recognition/review_dismiss_all", decision_ids: ids }, result => {
      this._historyMessage = this._t("{n} results ignored.", { n: Number(result.dismissed || 0) });
      this._forgetDismissedReviews(ids);
    });
  }

  _visibleDecisions() {
    return (this._history?.decisions || []).filter(row => Boolean(row.feedback) === this._showReviewed);
  }

  _renderReview() {
    const t = this._label.bind(this);
    const page = this._history;
    const pending = this._pendingCount();
    const reviewed = page?.reviewed_count ?? page?.feedback_count ?? 0;
    const rows = this._visibleDecisions();
    const retention = page?.retention || this._settings?.review_audio;
    const count = rows.length;
    const busy = this._reviewBusy ? "disabled" : "";
    const loading = this._inFlight.has("reviews");
    return `<div class="grid">
      <section id="reviews" class="card">
        <div class="row between heading">
          <h2>${t(this._showReviewed ? "Reviewed requests" : "Review requests")}</h2>
          <button id="refreshHistoryBtn" class="flat" title="${t("Refresh reviews")}" aria-label="${t("Refresh reviews")}" ${busy}>${icon("refresh")}</button>
        </div>
        <div class="row" id="reviewScope">
          <button data-scope="pending" aria-pressed="${!this._showReviewed}" ${busy}>${t("Pending")} · ${Number(pending)}</button>
          <button data-scope="reviewed" aria-pressed="${this._showReviewed}" ${busy}>${t("Reviewed")} · ${Number(reviewed)}</button>
        </div>
        <p id="retentionNotice" class="meta">${retention?.enabled === false ? t("Audio retention is off. You can still review decisions.")
          : retention ? t("{n} of {max} clips retained. Older results may have no audio.", { n: retention.retained, max: retention.max_clips }) : ""}</p>
        <div id="reviewFeedback" class="row">
          ${this._notice(this._historyMessage, this._historyTone, "feedbackNotice")}
          ${this._lastEdit ? `<button id="undoFeedback" ${busy}>${icon("undo")}${t("Undo")}</button>` : ""}
        </div>
        <div id="reviewUpdates" aria-live="polite">${this._newRequests
          ? `<button id="showNewRequests" ${busy}>${t(this._newRequests === 1 ? "1 new request" : "{n} new requests", { n: this._newRequests })}</button>`
          : ""}</div>
        <div id="reviewRows" aria-busy="${loading}">
          ${count ? rows.map(item => renderDecision(this, item)).join("") :
            `<p>${t(loading ? "Loading…" : this._showReviewed ? "No reviewed requests yet." : "No requests waiting for review.")}</p>`}
        </div>
        <div class="row between" id="reviewPager">
          ${this._cursors.length ? `<button id="previousPage" ${busy}>${icon("back")}${t("Newer")}</button>` : ""}
          ${page?.next_cursor ? `<button id="nextPage" ${busy}>${t("Older")}${icon("next")}</button>` : ""}
        </div>
        ${!this._showReviewed && count > 1 ? `<button class="link danger" id="ignorePage" ${busy}>${t("Ignore these {n}…", { n: count })}</button>` : ""}
      </section>
      <aside class="stack" id="reviewSide">
        <section class="card"><h3>${t("Who spoke?")}</h3>
          <p>${t("Judge the voice match, even if Assist kept a signed-in user. Select Unenrolled guest only when the speaker has no profile.")}</p>
          <p>${t("Ignoring a request permanently removes its review audio. Queued training copies stay in Voices.")}</p>
        </section>
        ${this._renderCalibrationCard()}
        ${this._renderModelReplay()}
        ${this._renderObservedResults()}
      </aside>
    </div>`;
  }

  _renderCalibrationEvidence(analysis) {
    const t = this._label.bind(this);
    const evidence = analysis.evidence;
    if (!evidence) return "";
    const guidance = {
      need_reviews: t("Review at least {n} usable results across different recording days.", { n: analysis.minimum_labelled }),
      need_recording_days: t("Review resident commands from different days so later recordings can verify the setting."),
      need_validation_resident_trials: t("Review at least {n} resident requests on later recording days.", { n: evidence.minimum_validation_per_class }),
      need_validation_voices: t("A looser setting requires at least {n} guest requests on later days. You can keep your current settings.", { n: evidence.minimum_validation_per_class }),
      validation_failed: t("The later recordings favor keeping your settings."),
    };
    return `<p>${t("{n} usable reviews · {guests} guest trials", { n: analysis.labelled_count, guests: evidence.unenrolled_count })}</p>
      ${evidence.unenrolled_count === 0 ? `<p>${t("False accepts are unmeasured. Reviewing your own commands is enough to diagnose missed matches.")}</p>` : ""}
      ${!analysis.ready && analysis.potential_recoveries && analysis.current_metrics ? `<p>${t("A looser setting could have recovered {count} of {total} reviewed misses. Try replacing a weak recording.", {
        count: analysis.potential_recoveries, total: analysis.current_metrics.missed_speakers ?? analysis.current_metrics.false_unknowns,
      })}</p>` : ""}
      ${guidance[evidence.status] ? `<p>${guidance[evidence.status]}</p>` : ""}
      ${evidence.validation_count ? `<p>${t("Checked on {residents} resident and {guests} guest trials from later days.", {
        residents: evidence.validation_known, guests: evidence.validation_unenrolled })}</p>` : ""}
      ${analysis.excluded_count ? `<small>${t("{n} excluded because the scores, profiles, engine or proxy context are not comparable.", { n: analysis.excluded_count })}</small>` : ""}`;
  }

  _renderAnalysis(entry, backend) {
    const t = this._label.bind(this);
    const a = entry?.analysis;
    if (!a) return "";
    const policy = value => backend
      ? t("Similarity {similarity} · lead {margin}", { similarity: Number(value.min_similarity).toFixed(2), margin: Number(value.min_margin).toFixed(2) })
      : t("Identity minimum {n}", { n: Number(value).toFixed(2) });
    const describe = metrics => metrics ? t("{wrong} wrong person · {guests} guests accepted · {misses} missed", {
      wrong: metrics.wrong_speaker ?? 0, guests: metrics.guest_false_accepts ?? metrics.false_accepts ?? 0,
      misses: metrics.false_unknowns ?? metrics.missed_speakers,
    }) : "";
    const current = backend ? a.current_policy : a.current_threshold;
    const next = backend ? a.recommended_policy : a.recommended_threshold;
    const change = a.ready && next != null && (backend ?
      current.min_similarity !== next.min_similarity || current.min_margin !== next.min_margin : current !== next);
    const impacts = (a.proxy_impact || []).map(result => {
      const proxy = this._calibration.conversation_entries?.find(e => e.entry_id === result.entry_id);
      const label = proxy?.title || proxy?.conversation_entity || result.entry_id;
      return `<p><b>${this._escape(label)}</b><br>${t("{n} anonymous trials · correct identities {from} → {to}", {
        n: result.trials, from: result.current.correct_identity, to: result.proposed.correct_identity,
      })}<br>${t("Wrong resident {from} → {to} · guests accepted {a} → {b}", {
        from: result.current.wrong_speaker, to: result.proposed.wrong_speaker,
        a: result.current.false_accepts, b: result.proposed.false_accepts,
      })}</p>`;
    }).join("");
    return `<div class="divider" id="${backend ? "backendCalibration" : "identityCalibration"}">
      <h4>${t(backend ? "Voice matching" : "Assist identity")}</h4>
      ${!backend ? `<p>${t("Only anonymous conversations with a recorded outcome count here.")}</p>` : ""}
      <p class="${change ? "good" : ""}">${t(change ? "A change may help" : "No better setting verified")}</p>
      <p>${policy(current)}${change ? `<br>→ ${policy(next)}` : ""}</p>
      <p>${describe(a.current_metrics)}</p>
      ${this._renderCalibrationEvidence(a)}
      ${a.backend_rejected_misses ? `<p>${t("Some misses happened before Assist checked identity. Try replacing a weak recording.")}</p>` : ""}
      ${a.threshold_actionable_misses ? `<p>${t("This setting could affect {n} misses.", { n: a.threshold_actionable_misses })}</p>` : ""}
      ${a.validation_current_metrics && a.recommended_metrics ? `<details data-key="comparison-${this._escape(entry.entry_id)}">
        <summary>${t("Compare on the same later recordings")}</summary>
        <p><b>${t("Current")}</b><br>${describe(a.validation_current_metrics)}</p>
        <p><b>${t("Proposed")}</b><br>${describe(a.recommended_metrics)}</p>
        ${impacts}
        ${backend && !impacts ? `<p>${t("No eligible anonymous requests to estimate the effect on Assist.")}</p>` : ""}
      </details>` : ""}
      ${change ? `<button id="${backend ? "applyBackendCalibrationBtn" : "applyCalibrationBtn"}"
          ${this._calibrationBusy || this._settingsBusy || this._reviewBusy ? "disabled" : ""}>${t("Apply recommendation")}</button>` : ""}
    </div>`;
  }

  _renderCalibrationCard() {
    const t = this._label.bind(this);
    const entries = this._calibration?.conversation_entries || [];
    const entry = this._selectedCalibrationEntry();
    const backend = this._calibration?.backend;
    return `<section class="card" id="calibrationCard">
      <div class="row between">
        <h3>${t("Improve accuracy")}</h3>
        <button id="refreshCalibrationBtn" class="flat" aria-label="${t("Refresh analysis")}">${icon("refresh")}</button>
      </div>
      ${this._notice(this._calibrationMessage, this._calibrationTone, "calibrationNotice")}
      ${this._inFlight.has("analysis") && !this._calibration ? `<p>${t("Checking reviews…")}</p>` : ""}
      <p>${t("Wrong-person matches are weighted more heavily than misses. Only apply a change after checking the evidence.")}</p>
      ${this._renderAnalysis(backend, true)}
      ${entries.length ? `<label>${t("Conversation proxy")}
        <select id="calibrationEntry" ${this._calibrationBusy ? "disabled" : ""}>
          ${entries.map(item => `<option value="${this._escape(item.entry_id)}" ${item.entry_id === entry.entry_id ? "selected" : ""}>
            ${this._escape(item.title || item.conversation_entity || item.entry_id)}</option>`).join("")}
        </select>
      </label>` : ""}
      ${this._renderAnalysis(entry, false)}
      ${this._calibration && !entry && !backend ? `<p>${t("Review requests to compare settings on different recording days.")}</p>` : ""}
    </section>`;
  }

  _applyCalibration() {
    return this._applyRecommendation(false);
  }

  _applyBackendCalibration() {
    return this._applyRecommendation(true);
  }

  async _applyRecommendation(backend) {
    const entry = backend ? this._calibration?.backend : this._selectedCalibrationEntry();
    if (!entry || this._settingsBusy || this._calibrationBusy || this._reviewBusy) return;
    const field = backend ? "acceptance_thresholds" : "min_confidence";
    if (this._hasDraft(entry.entry_id, field) &&
        !window.confirm(this._t("Replace your unsaved threshold edit for this entry with the recommendation?"))) return;
    const id = this._calibration.analysis_id;
    this._calibrationBusy = true;
    this._render();
    try {
      const result = await this._call({
        type: backend ? "speaker_recognition/apply_recommended_backend_thresholds" : "speaker_recognition/apply_recommended_threshold",
        entry_id: entry.entry_id, analysis_id: id,
      });
      const value = backend ? result?.new_policy : result?.new_threshold;
      if (value == null) throw new Error(this._t("Could not confirm the change. Refresh settings."));
      this._calibrationTone = "good";
      this._calibrationMessage = this._t("Recommendation applied. Settings updated.");
      await this._afterSettingsWrite(entry.entry_id, { [field]: value }, [field]);
    } catch (error) {
      this._calibrationTone = "warning";
      this._calibrationMessage = this._errorText(error);
      await Promise.all([this._refreshCalibration(true), this._refreshSettings(true)]);
    } finally {
      this._calibrationBusy = false;
      this._render();
    }
  }

  _renderModelReplay() {
    const data = this._calibration?.comparison;
    if (!data) return "";
    const t = this._label.bind(this);
    const count = (value, total) => total ? t("{n} of {total}", { n: Number(value), total: Number(total) }) : t("No examples");
    const time = v => v == null ? "—" : Math.round(1000 * Number(v)) + " ms";
    const models = [data.primary, data.shadow];
    const row = (title, format) => `<tr><th scope="row">${t(title)}</th>${models.map(model =>
      `<td>${format(model)}</td>`).join("")}</tr>`;
    return `<details class="card" id="modelReplay">
      <summary>${t("Compare with CAM++")}</summary>
      <p>${t("Both models score the same reviewed requests using their own settings. CAM++ has no effect on Assist.")}</p>
      ${data.residents || data.guests ? `<table aria-label="${t("Compare with CAM++")}">
        <thead><tr><th scope="col">${t("Model")}</th><th scope="col" title="Resemblyzer">${t("Active")}</th><th scope="col">CAM++</th></tr></thead>
        <tbody>
          ${row("Correct resident", m => count(m.correct_identity, data.residents))}
          ${row("Wrong resident", m => count(m.wrong_speaker, data.residents))}
          ${row("Guests accepted", m => count(m.false_accepts, data.guests))}
          ${row("Median backend time", m => time(m.median_latency_seconds))}
          ${row("Minimum similarity", m => Number(m.similarity_threshold))}
          ${row("Minimum lead", m => Number(m.margin_threshold))}
        </tbody></table>` : ""}
      <p class="muted">${t("Only paired results for the current voices count. Review guests and residents on different days before switching models.")}</p>
    </details>`;
  }

  _renderObservedResults() {
    const data = this._calibration?.observed;
    if (!data?.turns) return "";
    const t = this._label.bind(this);
    const rate = value => {
      if (!value?.total) return t("No examples");
      const percent = n => (100 * Number(n)).toFixed(1) + "%";
      return `${t("{n} of {total}", { n: value.events, total: value.total })} <small>(${percent(value.lower)}–${percent(value.upper)})</small>`;
    };
    const metrics = (label, counts) => `<div data-key="${this._escape(label)}">
      <h4>${this._escape(label)}</h4>
      <dl class="facts">${[
        ["Correct resident", "correct"], ["Guests accepted", "guest_accepts"],
        ["Wrong resident", "wrong_residents"], ["Missed resident", "resident_misses"],
      ].filter(([, key]) => counts?.[key]).map(([title, key]) => `<dt>${t(title)}</dt><dd>${rate(counts[key])}</dd>`).join("")}</dl>
    </div>`;
    const speakers = Object.entries(this._calibration.speakers || {}).map(([id, counts]) =>
      `<details data-key="results-${this._escape(id)}"><summary>${this._escape(this._userName(id))}</summary>
        ${metrics(this._t("Voice matching"), counts.recognition)}
        ${metrics(this._t("Assist identity"), counts.application)}
      </details>`).join("");
    const name = source => this._escape(this._hass?.states?.[source]?.attributes?.friendly_name || source);
    const hints = (data.wait_hints || []).map(item => {
      const advice = item.trial_ms == null
        ? t("{n} timed out. Longer requests were cut short. Try increasing the wait by 50 ms only if this repeats.", { n: item.timeouts })
        : t("Try a {n} ms speaker wait in Settings. This uses the 95th percentile plus 50 ms, capped at 2000 ms.", { n: item.trial_ms });
      return `<p><strong>${name(item.source)}</strong> · ${t("{n} evaluated turns", { n: item.count })}<br>${advice}</p>`;
    }).join("");
    return `<details class="card" id="observedAssist">
      <summary>${t("Observed performance · {n} turns", { n: data.turns })}</summary>
      <p>${t("Timeouts")} ${rate(data.timeouts)}<br>${t("Too little speech")} ${rate(data.insufficient_speech)}<br>
        ${t("Other unavailable results")} ${rate(data.unavailable)}</p>
      ${Object.entries(data.reasons || {}).map(([code, n]) => `<p>${reasonLabel(this, code)} · ${Number(n)}</p>`).join("")}
      ${hints}
      <p>${t("Paired shadow results")} ${rate(data.shadow_coverage)}. ${t("Includes skipped turns and time with the experimental engine off.")}</p>
      ${metrics(this._t("Voice matching"), data.recognition)}
      ${metrics(this._t("Assist identity"), data.application)}
      <p>${t("Assist counts anonymous conversations with a recorded outcome. These are past results across settings and profiles. The 95% Wilson intervals describe this sample. Selected reviews may not represent everyday use.")}</p>
      ${speakers ? `<h4>${t("Current profiles only")}</h4>${speakers}` : ""}
      <h4>${t("Added Assist delay")}</h4>
      ${(data.latency || []).map(item => `<p><b>${name(item.source)}</b> · ${t("{n} turns", { n: item.count })}<br>
        ${t("Median {median} ms · 95th percentile {p95} ms", { median: item.p50_ms, p95: item.p95_ms })}</p>`).join("")}
    </details>`;
  }

  _bindEvents() {
    super._bindEvents();
    const $ = id => this.shadowRoot.getElementById(id);
    const on = (id, handler) => { if ($(id)) $(id).onclick = handler; };
    on("refreshHistoryBtn", () => this._refreshHistory());
    on("showNewRequests", () => this._showReviewed || this._cursors.length
      ? this._reviewPage([], false) : this._refreshHistory(true));
    on("refreshCalibrationBtn", () => this._refreshCalibration());
    on("applyBackendCalibrationBtn", () => this._applyBackendCalibration());
    on("applyCalibrationBtn", () => this._applyCalibration());
    on("ignorePage", () => this._dismissAllReviews());
    on("undoFeedback", () => this._undoFeedback());
    on("previousPage", () => this._reviewPage(this._cursors.slice(0, -1)));
    on("nextPage", () => this._reviewPage([...this._cursors, this._history.next_cursor]));
    if ($("calibrationEntry")) $("calibrationEntry").onchange = e => {
      this._calibrationEntryId = e.target.value;
      this._render();
    };
    for (const button of this.shadowRoot.querySelectorAll("[data-scope]")) {
      button.onclick = () => this._reviewPage([], button.dataset.scope === "reviewed");
    }
    for (const row of this.shadowRoot.querySelectorAll("[data-decision-id]")) {
      const id = row.dataset.decisionId;
      const bind = (selector, action) => {
        const button = row.querySelector(selector);
        if (button) button.onclick = action;
      };
      bind("[data-review-play]", () => this._playReviewAudio(id));
      bind("[data-review-ignore]", () => this._dismissReview(id));
      bind("[data-promote-decision]", () => this._promoteDecision(id));
      bind("[data-correct-person]", () => {
        this._feedbackSelections.set(id, "");
        this._render();
        row.querySelector("[data-feedback-speaker]")?.focus();
      });
      bind("[data-cancel-correction]", () => {
        this._feedbackSelections.delete(id);
        this._render();
        row.querySelector("[data-correct-person]")?.focus();
      });
      const select = row.querySelector("[data-feedback-speaker]");
      if (select) select.onchange = () => {
        this._feedbackSelections.set(id, select.value);
        row.querySelector("[data-feedback]").disabled = !select.value;
      };
      for (const button of row.querySelectorAll("[data-feedback]")) {
        button.onclick = () => {
          const feedback = button.dataset.feedback;
          if (feedback !== "correct" && !select?.value) return;
          const item = this._history?.decisions.find(value => value.decision_id === id);
          if (!item) return;
          const guest = select?.value === "__unknown__" || (feedback === "correct" && !item.accepted && !item.identity_eligible);
          if (guest && !window.confirm(this._t("Confirm this was a guest without a voice profile? If you are unsure, ignore this request."))) return;
          this._submitFeedback(id, feedback, select?.value === "__unknown__" ? null : select?.value);
        };
      }
    }
  }
}

customElements.define("speaker-recognition-calibration-panel", SpeakerRecognitionCalibrationPanel);
