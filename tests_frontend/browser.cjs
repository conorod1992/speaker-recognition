// Exercise the registered ES modules and the actual recording and review controls.
// Chrome's generated input is the only microphone. All HA calls stay in this fixture.
const { test, before, after } = require("node:test");
const assert = require("node:assert/strict");
const { mkdirSync, readFileSync } = require("node:fs");
const { join } = require("node:path");
const { chromium } = require("playwright-core");

const component = join(__dirname, "../custom_components/speaker_recognition");
const phrases = [...readFileSync(join(component, "enrollment.py"), "utf8")
  .matchAll(/^    "(.+\.)",/gm)].slice(0, 6).map(match => match[1]);
const screenshots = process.env.PANEL_SCREENSHOTS;
const host = "speaker-recognition-settings-panel";
const html = `<!doctype html><meta charset=utf-8><meta name="viewport" content="width=device-width">
  <style>
    html,body { margin:0; height:100%; font:14px/1.45 Arial,sans-serif; }
    body { --primary-background-color:#f5f7f8; --card-background-color:#fff; --primary-text-color:#172c39; }
    body.dark { --primary-background-color:#111a20; --card-background-color:#1d2a33; --primary-text-color:#eff6f8; }
  </style>
  <${host}></${host}><script type="module" src="/${host}.js"></script>`;

let browser;
before(async () => {
  browser = await chromium.launch({
    ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : { channel: "chrome" }),
    args: ["--use-fake-device-for-media-stream", "--mute-audio"],
  });
  if (screenshots) mkdirSync(screenshots, { recursive: true });
});
after(async () => browser?.close());

function fixture() {
  const satellite = { entity_id: "assist_satellite.kitchen", available: true, name: "Kitchen" };
  const status = {
    configured: true, users: [{ name: "Alice", id: "alice" }, { name: "Ben", id: "ben" }],
    backend_loaded: true, backend_profiles: ["ben"], enrolled_users: ["ben"],
    staged: { alice: [0, 1, 2] }, draft_confirmations: { alice: "take-3" }, minimum_samples: 5, phrases,
    satellites: [satellite], enrollment_satellites: [satellite],
  };
  const policy = { min_similarity: .55, min_margin: .05 };
  const proxy = {
    entry_id: "agent", conversation_entity: "conversation.home_assistant",
    conversation_options: ["conversation.home_assistant", "conversation.other"], min_confidence: .73,
    identity_policy: "non_admins", identity_policy_needs_review: true, speaker_note_enabled: false,
  };
  const settings = {
    main: { entry_id: "main", backend_url: "http://backend:8099", acceptance_thresholds: policy, engine_id: "resemblyzer" },
    stt_entries: [{ entry_id: "stt", stt_entity: "stt.whisper", stt_options: ["stt.whisper"], speaker_wait_ms: 300 }],
    conversation_entries: [proxy],
    review_audio: { enabled: true, max_clips: 10, max_days: 0, retained: 2 },
    local_data: { decisions: 26, clips: 2, drafts: 3, queued: 0, comparisons: 0 },
    local_data_confirmation: "preview",
  };
  const decisions = [0, 1, 2].map(i => ({
    decision_id: String(i), utterance_sequence: i + 1, satellite_id: satellite.entity_id,
    identity_eligible: i === 0, identity_applied: i === 0, signed_in_context: i === 2,
    conversation_entry_id: proxy.entry_id, accepted: i !== 1, user_id: i === 1 ? null : "ben",
    candidate_user_id: "ben", has_audio: i !== 2, similarity: i === 1 ? .48 : .86, confidence: i === 1 ? .48 : .86,
    backend_thresholds: policy, threshold: .73, recognition_seconds: .104, added_latency_seconds: .012,
    created_at: new Date(Date.now() - 60000 * (i + 1)).toISOString(),
  }));
  const calls = [];
  function reply(msg) {
    calls.push(msg);
    switch (msg.type.split("/")[1]) {
      case "status": return status;
      case "settings": return settings;
      case "profile_health": return { available: true, profiles: [{ user_id: "ben", internal_consistency: .87 }] };
      case "review_decisions": {
        const pending = decisions.filter(d => !d.feedback);
        return { decisions: msg.scope === "pending" ? pending : decisions.filter(d => d.feedback),
          pending_ids: pending.map(d => d.decision_id), reviewed_ids: decisions.filter(d => d.feedback).map(d => d.decision_id),
          retained_turns: decisions.filter(d => d.has_audio).map(d => d.utterance_sequence),
          retained_ids: decisions.filter(d => d.has_audio).map(d => d.decision_id),
          pending_count: pending.length, reviewed_count: 26 - pending.length, retention: settings.review_audio };
      }
      case "decision_audio": return { pcm_base64: Buffer.alloc(16000 * 2 * 4).toString("base64"), sample_rate: 16000 };
      case "review_feedback":
        Object.assign(decisions[Number(msg.decision_id)], { feedback: msg.feedback, actual_user_id: msg.actual_user_id });
        return { edit_id: "edit-1" };
      case "review_undo_feedback":
        delete decisions[Number(msg.decision_id)].feedback;
        return {};
      case "calibration_analysis": return {
        comparison: {
          residents: 12, guests: 0,
          primary: { correct_identity: 10, wrong_speaker: 1, median_latency_seconds: .065, similarity_threshold: .55, margin_threshold: .05 },
          shadow: { correct_identity: 11, wrong_speaker: 0, median_latency_seconds: .083, similarity_threshold: .45, margin_threshold: .05 },
        },
        analysis_id: "analysis-1", conversation_entries: [{ ...proxy, title: "Main Assist", analysis: {
          labelled_count: 23, ready: true, current_threshold: proxy.min_confidence,
          recommended_threshold: proxy.min_confidence === .73 ? .84 : null,
          current_metrics: { wrong_speaker: 0, guest_false_accepts: 1, missed_speakers: 2 },
          evidence: { unenrolled_count: 7, validation_count: 10, validation_known: 6, validation_unenrolled: 4 },
        } }],
      };
      case "apply_recommended_threshold":
        proxy.min_confidence = .84;
        return { new_threshold: .84 };
      case "update_settings":
        if ("speaker_note_enabled" in msg) proxy.speaker_note_enabled = msg.speaker_note_enabled;
        if (msg.conversation_entity) proxy.conversation_entity = msg.conversation_entity;
        if (msg.identity_policy) {
          proxy.identity_policy = msg.identity_policy;
          proxy.identity_policy_needs_review = false;
        }
        return { values: proxy };
      case "stage_sample":
        status.staged.alice.push(msg.sample_index);
        status.draft_confirmations.alice = "take-" + status.staged.alice.length;
        return {};
      case "commit_enrollment":
        status.enrolled_users.push("alice");
        status.backend_profiles.push("alice");
        status.staged = {};
        return { committed: true, samples: 5 };
      case "test_sample":
        return { available: true, accepted: true, candidate_user_id: "ben", user_id: "ben",
          similarity: .84, all_scores: { ben: .84 }, backend_thresholds: policy, embedding_seconds: .034 };
      case "start_live_test":
        status.live_test_result = {
          ...decisions[0], session_id: "check", source_confirmed: true, user_id: "alice", candidate_user_id: "alice",
          expected_user_id: msg.expected_user_id, conversation_checked: true, margin: .23,
          all_scores: { alice: .86, ben: .63 }, created_at: new Date().toISOString(),
        };
        return { session_id: "check" };
      default: throw Error("Unexpected request " + msg.type);
    }
  }
  return { calls, reply, status, settings, decisions };
}

async function openPanel(t, width = 390, { dark = false, language = "en", long = false } = {}) {
  const { status, settings, calls, reply, decisions } = fixture();
  if (long) {
    status.users[0].name = "Alexandra von Weiden" + "schneider".repeat(4);
    status.satellites[0].name = "Küchenfenster " + "Sprachassistent".repeat(4);
  }
  const page = await browser.newPage({ viewport: { width, height: 800 }, permissions: ["microphone"] });
  page.setDefaultTimeout(7500);
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  t.after(async () => {
    await page.close();
    assert.deepEqual(errors, []);
  });
  await page.route("**/*", route => {
    const file = new URL(route.request().url()).pathname.slice(1);
    if (!file) return route.fulfill({ contentType: "text/html", body: html });
    if (/^speaker-recognition-[a-z-]+\.js$/.test(file)) {
      return route.fulfill({ contentType: "text/javascript", path: join(component, "www", file) });
    }
    return route.abort();
  });
  await page.exposeFunction("requestHA", msg => {
    try { return reply(msg); }
    catch (error) { errors.push(error.message); throw error; }
  });
  await page.goto("https://panel.test/");
  await page.evaluate(async ({ host, language, dark }) => {
    await customElements.whenDefined(host);
    document.body.classList.toggle("dark", dark);
    const getMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    window.testTracks = [];
    navigator.mediaDevices.getUserMedia = async constraints => {
      const stream = await getMedia(constraints);
      window.testTracks.push(...stream.getTracks());
      return stream;
    };
    document.querySelector(host).hass = {
      language, themes: { darkMode: dark }, states: {}, connection: {
        sendMessagePromise: window.requestHA,
        async subscribeMessage(fn, msg) {
          if (msg.type !== "speaker_recognition/subscribe_reviews") throw new Error("Unexpected subscription");
          window.notifyReviews = fn;
          return () => { window.notifyReviews = null; };
        },
      },
    };
  }, { host, dark, language });
  await page.locator("#recentRequests").waitFor();
  await page.locator("#setupReadiness").waitFor();
  const shot = async name => {
    if (screenshots) await page.screenshot({ path: join(screenshots, name + ".png"), animations: "disabled" });
  };
  return { page, calls, status, settings, shot, decisions };
}

async function checkWidth(page) {
  const spills = await page.locator(host).evaluate(panel => {
    const right = panel.getBoundingClientRect().right;
    const nodes = [...panel.shadowRoot.querySelectorAll("button,input,select,summary,.card,h1,h2,.phrase")];
    return [panel, ...nodes].filter(node => {
      const box = node.getBoundingClientRect();
      return box.right > right + 1 || box.left < -1 || (node === panel && node.scrollWidth > node.clientWidth + 1);
    }).map(node => node.id || node.localName);
  });
  assert.deepEqual(spills, []);
}

test("all four views fit phone, tablet, desktop and zoomed layouts in Chrome", async t => {
  for (const [width, dark, language, long, zoom] of [
    [390, false, "en", false, 1], [1240, false, "en", false, 1],
    [320, true, "de", true, 1], [768, false, "de", true, 1],
    [1280, true, "en", true, 2], [1240, true, "en", false, 1],
  ]) {
    const { page, shot } = await openPanel(t, width, { dark, language, long });
    if (zoom !== 1) await page.evaluate(zoom => { document.body.style.zoom = zoom; }, zoom);
    for (const id of ["enrollment", "calibration", "recognition", "settings"]) {
      await page.locator("#tab-" + id).click();
      if (id === "calibration") await page.locator("#identityCalibration").waitFor();
      await checkWidth(page);
      if (width === 390 && ["enrollment", "calibration"].includes(id)) {
        const button = page.locator(id === "enrollment" ? "#satelliteBtn" : ".reviewDecision [data-feedback]").first();
        const { y, height } = await button.boundingBox();
        assert.ok(y >= 0 && y + height <= 800, "First action must fit on screen");
      }
      await page.mouse.move(0, 0);
      await shot(`${id}-${width}-${language}${dark ? "-dark" : ""}`);
      if (id === "calibration") {
        const replay = page.locator("#modelReplay");
        await replay.locator("summary").click();
        await checkWidth(page);
        assert.match(await replay.innerText(), /83 ms/);
        assert.match(await replay.innerText(), language === "de" ? /Keine Beispiele/ : /No examples/);
      }
    }
    await page.locator("#tab-settings").press("Home");
    assert.ok(await page.locator("#tab-enrollment:focus").count());
    await page.keyboard.press("ArrowRight");
    assert.ok(await page.locator('#tab-calibration[aria-selected="true"]:focus').count());
    await page.close();
  }
});

test("record across tabs, finish a profile and verify the selected voice in Test", async t => {
  const { page, calls, shot } = await openPanel(t);
  const el = selector => page.locator(selector);
  await el('[data-source="mic"]').click();
  await el("#recordBtn").click();
  await el("#stopBtn").waitFor();
  await el("#tab-calibration").click();
  await el("#identityCalibration").waitFor();
  await page.waitForFunction(host => {
    const root = document.querySelector(host).shadowRoot;
    const level = root.querySelector("#level");
    if (level?.value > 0) window.sawSignal = true;
    return window.sawSignal && /2\d s left/.test(root.querySelector("#elapsed").textContent);
  }, host);
  await shot("recording");
  await el("#stopBtn").click();
  await el("#useBtn").waitFor();
  assert.equal(await page.evaluate(() => window.testTracks[0].readyState), "ended");
  await shot("preview");
  await el("#useBtn").click();
  await el("#recordBtn:enabled").waitFor();
  assert.match(await el("#selectedEnrollmentStatus").innerText(), /4 of 5 ready/);
  const take = calls.find(msg => msg.type.endsWith("/stage_sample"));
  assert.equal(take.user_id, "alice");
  assert.equal(take.sample_index, 3);
  assert.equal(take.draft_confirmation, "take-3");
  const wav = Buffer.from(take.wav_base64, "base64");
  assert.equal(wav.toString("ascii", 0, 4), "RIFF");
  assert.ok(wav.length > 16000);
  await el('[data-source="file"]').click();
  await el("#importEnrollmentWav").setInputFiles(join(__dirname, "../example_data/speaker1_2.wav"));
  await el("#useBtn").click();
  await el("#commitBtn:enabled").waitFor();
  await shot("ready");
  await el("#commitBtn").click();
  await el("#testTrainedVoice").click();
  assert.equal(calls.find(msg => msg.type.endsWith("/commit_enrollment")).draft_confirmation, "take-5");
  assert.equal(await el("#liveExpectedUser").inputValue(), "alice");
  await el("#liveTestBtn").click();
  await el("#liveResult").waitFor();
  assert.match(await el("#liveResult").innerText(), /Matched Alice[\s\S]*Assist used Alice[\s\S]*12 ms added/);
  await shot("live-test");
});

test("an active voice without a satellite can check a WAV without starting a draft", async t => {
  const { page, calls, status, shot } = await openPanel(t, 390, { dark: true });
  const el = selector => page.locator(selector);
  status.satellites = status.enrollment_satellites = [];
  await el("#refreshBtn").click();
  await el('[data-user="ben"]').click();
  await el("#openRecordingTest").click();
  assert.equal(await el("#testTrainedVoice, #useBtn, [data-source=sat]").count(), 0);
  await el('[data-source="file"]').click();
  await el("#importEnrollmentWav").setInputFiles(join(__dirname, "../example_data/speaker1_2.wav"));
  await el("#testBtn").click();
  await el("#voiceNotice").filter({ hasText: "Recognised as Ben" }).waitFor();
  await el("#voiceTask .decisionDiagnostics > summary").click();
  const result = await el("#voiceTask").innerText();
  assert.match(result, /Minimum 0.550/);
  assert.match(result, /Embedding[\s\S]*34 ms/);
  assert.doesNotMatch(result, /Lead over runner-up/);
  assert.equal(await el("#useBtn").count(), 0);
  await checkWidth(page);
  await shot("recording-test");
  await el("#endRecordingTest").click();
  assert.ok(await el("#openRecordingTest:focus").count());
  await el("#newDraftBtn").click();
  assert.equal(await el("#playBtn, #testBtn, #useBtn").count(), 0);
  assert.equal(calls.filter(msg => msg.type.endsWith("/test_sample")).length, 1);
  assert.equal(calls.filter(msg => msg.type.endsWith("/stage_sample")).length, 0);
  assert.deepEqual(status.staged, { alice: [0, 1, 2] });
});

test("review playback, keyboard focus, feedback and settings stay attached to their own rows", async t => {
  const { page, calls, shot } = await openPanel(t, 1240);
  const el = selector => page.locator(selector);
  await el("#tab-calibration").click();
  await el("#applyCalibrationBtn").waitFor();
  await el('[data-review-play="0"]').click();
  const audio = el('[data-review-audio="0"]');
  await audio.waitFor();
  await audio.evaluate(async player => {
    if (!player.readyState) await new Promise(resolve => player.onloadedmetadata = resolve);
    player.pause();
    player.currentTime = 1.25;
    window.playback = player;
  });
  const second = el('[data-decision-id="1"]');
  await second.locator(".decisionDiagnostics > summary").click();
  await el("#refreshHistoryBtn").evaluate(button => button.click());
  await el('#reviewRows[aria-busy="false"]').waitFor();
  assert.equal(await el("#reviewRows .decisionDiagnostics[open]").count(), 1);
  assert.ok(await second.locator("summary:focus").count());
  assert.ok(await audio.evaluate(player => player === window.playback && Math.abs(player.currentTime - 1.25) < .05));
  await second.locator("[data-correct-person]").click();
  await second.locator("[data-feedback-speaker]").selectOption("ben");
  await second.locator('[data-feedback="missed_speaker"]').click();
  await el("#undoFeedback:enabled").waitFor();
  assert.equal(await second.count(), 0);
  await el("#undoFeedback").click();
  await second.waitFor();
  assert.equal(calls.find(m => m.type.endsWith("/review_undo_feedback")).edit_id, "edit-1");
  await el("#applyCalibrationBtn").click();
  await el("#calibrationNotice").filter({ hasText: "Recommendation applied" }).waitFor();
  await el("#identityCalibration").filter({ hasText: "0.84" }).waitFor();
  await shot("applied");
  await el("#tab-settings").click();
  await el('[data-conversation-entity="agent"]').selectOption("conversation.other");
  await el('[data-save-conversation="agent"]').click();
  await el("#settingsNotice").filter({ hasText: "Settings saved" }).waitFor();
  const update = calls.find(m => m.type.endsWith("/update_settings"));
  assert.equal(update.conversation_entity, "conversation.other");
  assert.ok(!("min_confidence" in update));
  assert.equal(await el('[data-field="min_confidence"]').inputValue(), "0.84");
});

test("live requests wait for feedback and permission changes require a separate save", async t => {
  const { page, calls, decisions } = await openPanel(t, 360);
  const el = selector => page.locator(selector);
  await el("#tab-calibration").click();
  await el('[data-review-play="0"]').click();
  const player = el('[data-review-audio="0"]');
  await player.evaluate(audio => { audio.pause(); window.beforeUpdate = audio; });
  const row = el('[data-decision-id="1"]');
  await row.locator("[data-correct-person]").click();
  await row.locator("[data-feedback-speaker]").selectOption("ben");
  decisions.unshift({ ...decisions[0], decision_id: "new", utterance_sequence: 4 });
  await page.evaluate(() => window.notifyReviews({}));
  await el("#showNewRequests").waitFor();
  assert.equal(await row.locator("[data-feedback-speaker]").inputValue(), "ben");
  await el("#showNewRequests").click();
  await el('[data-decision-id="new"]').waitFor();
  assert.equal(await el(".reviewDecision").first().getAttribute("data-decision-id"), "new");
  assert.ok(await player.evaluate(audio => audio === window.beforeUpdate));
  assert.equal(await row.locator("[data-feedback-speaker]").inputValue(), "ben");
  await el("#tab-settings").click();
  const policy = el('[data-field="identity_policy"]');
  await policy.selectOption("personalization_only");
  await el(".policy").filter({ hasText: "speaker note" }).waitFor();
  const note = page.getByRole("switch", { name: "Include a speaker note" });
  assert.equal(await note.isChecked(), false);
  await note.press("Space");
  await policy.selectOption("all_users");
  page.once("dialog", dialog => dialog.dismiss());
  await el('[data-save-conversation="agent"]').click();
  assert.equal(calls.filter(msg => msg.type.endsWith("/update_settings")).length, 0);
  await policy.selectOption("non_admins");
  await el('[data-save-conversation="agent"]').click();
  await el("#settingsNotice").filter({ hasText: "Settings saved" }).waitFor();
  assert.equal(calls.find(msg => msg.type.endsWith("/update_settings")).identity_policy, "non_admins");
  assert.equal(calls.find(msg => msg.type.endsWith("/update_settings")).speaker_note_enabled, true);
  assert.equal(await note.isChecked(), true);
  await checkWidth(page);
});

test("denied permission, missing devices and service outages offer recovery actions", async t => {
  const { page, shot, status } = await openPanel(t);
  const el = selector => page.locator(selector);
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => { throw new DOMException("Denied", "NotAllowedError"); };
  });
  await el('[data-source="mic"]').click();
  await el("#recordBtn").click();
  await page.getByText("Could not access the microphone", { exact: false }).waitFor();
  assert.equal(await el("#stopBtn").count(), 0);
  assert.equal(await el("#useBtn").count(), 0);
  await page.evaluate(() => { navigator.mediaDevices.getUserMedia = undefined; });
  status.backend_unavailable = true;
  status.satellites[0].available = false;
  await el("#refreshBtn").click();
  await page.getByText("Microphone unavailable", { exact: false }).waitFor();
  await shot("offline");
  await el('[data-source="sat"]').click();
  assert.ok(await el("#satelliteBtn").isDisabled());
  await el('[data-source="file"]').click();
  assert.ok(await el("#chooseFile").isEnabled());
  status.backend_unavailable = false;
  status.training_status = { state: "training", user_id: "alice", message: "Preparing voice profile" };
  await el("#refreshBtn").click();
  await el("#chooseFile:disabled").waitFor();
  await shot("busy");
});
