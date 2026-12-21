import { initGbaOffice } from "/static/gba_office.js";

(() => {
  const $ = (sel) => document.querySelector(sel);

  // Toolbar / stage
  const appViewport = $("#app-viewport");
  const healthConn = $("#health-conn");
  const healthJob = $("#health-job");
  const officeClock = $("#office-clock");
  const btnNight = $("#btn-night-toggle");
  const btnDropReel = $("#btn-drop-reel");
  const btnToggleSidebar = $("#btn-toggle-sidebar");
  const screenWrap = $("#gba-screen-wrap");
  const canvas = $("#gba-canvas");
  const roster = $("#roster");

  // Story tab
  const templateBar = $("#template-bar");
  const sbTitle = $("#sb-title");
  const sbNight = $("#sb-night");
  const sbChoice = $("#sb-choice");
  const sbDawn = $("#sb-dawn");
  const sbInput = $("#storyboard-input");
  const btnPreviewCompile = $("#btn-preview-compile");
  const btnSubmitSb = $("#btn-submit-storyboard");
  const btnSeed = $("#btn-seed");
  const editorFeedback = $("#editor-feedback");
  const advancedDrawer = $("#advanced-drawer");
  const episodeSelect = $("#episode-select");
  const episodeEditor = $("#episode-editor");
  const btnPreflight = $("#btn-preflight");
  const btnSave = $("#btn-save");
  const btnRender = $("#btn-render");

  // Vault tab
  const vaultDot = $("#vault-dot");
  const exportSelect = $("#export-select");
  const btnToggleSheet = $("#btn-toggle-sheet");
  const previewVideo = $("#preview-video");
  const previewSheet = $("#preview-sheet");
  const previewEmpty = $("#preview-empty");
  const qaVerdict = $("#qa-verdict");
  const qaMetrics = $("#qa-metrics");
  const qaChecks = $("#qa-checks");

  // Drive tab
  const gdStatusPill = $("#gd-status-pill");
  const gdEnabled = $("#gd-enabled");
  const gdMode = $("#gd-mode");
  const gdFolderFields = $("#gd-folder-fields");
  const gdOauthFields = $("#gd-oauth-fields");
  const gdLocalFolder = $("#gd-local-folder");
  const gdFolderId = $("#gd-folder-id");
  const gdSecretJson = $("#gd-secret-json");
  const btnGdSaveSecret = $("#btn-gd-save-secret");
  const btnGdConnect = $("#btn-gd-connect");
  const gdOauthBadge = $("#gd-oauth-badge");
  const btnGdSaveSettings = $("#btn-gd-save-settings");
  const btnGdSyncNow = $("#btn-gd-sync-now");
  const gdFeedback = $("#gd-feedback");
  const btnBatch = $("#btn-batch");

  // Log tab
  const healthTts = $("#health-tts");
  const healthFfmpeg = $("#health-ffmpeg");
  const healthFfprobe = $("#health-ffprobe");
  const studioLog = $("#studio-log");
  const btnClearLog = $("#btn-clear-log");

  let exportsCache = [];
  let showSheet = false;
  let sse = null;
  let nightMode = false;
  let activeTab = "story";

  // ------------------------------------------------------------------
  // Boot the GBA lab engine
  // ------------------------------------------------------------------
  const lab = initGbaOffice(canvas, $("#gba-speaker"), $("#gba-dialog-text"), (empId) => {
    highlightRoster(empId);
  });

  function fitCanvas() {
    const availW = Math.max(200, screenWrap.clientWidth - 28 - 32);
    const availH = Math.max(140, screenWrap.clientHeight - 28 - 32);
    let s = Math.min(availW / 384, availH / 256);
    s = s >= 2 ? Math.floor(s * 2) / 2 : Math.max(1, s);
    canvas.style.width = `${Math.round(384 * s)}px`;
    canvas.style.height = `${Math.round(256 * s)}px`;
  }
  new ResizeObserver(fitCanvas).observe(screenWrap);
  window.addEventListener("resize", fitCanvas);
  fitCanvas();

  // ------------------------------------------------------------------
  // Toolbar, tabs & roster
  // ------------------------------------------------------------------
  function tickClock() {
    officeClock.textContent = new Date().toTimeString().slice(0, 8);
  }

  function switchTab(tab) {
    activeTab = tab;
    document.querySelectorAll(".side-tab").forEach((b) => b.classList.toggle("is-active", b.dataset.tab === tab));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("is-active", p.dataset.pane === tab));
    if (tab === "vault") vaultDot.classList.remove("is-on");
    if (appViewport.classList.contains("sidebar-hidden")) {
      appViewport.classList.remove("sidebar-hidden");
      btnToggleSidebar.innerHTML = "&#8677; Panel";
    }
  }
  document.querySelectorAll(".side-tab").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

  btnToggleSidebar.addEventListener("click", () => {
    const hidden = appViewport.classList.toggle("sidebar-hidden");
    btnToggleSidebar.innerHTML = hidden ? "&#8676; Panel" : "&#8677; Panel";
    setTimeout(fitCanvas, 280);
  });

  btnNight.addEventListener("click", () => {
    nightMode = !nightMode;
    lab.setNightMode(nightMode);
    btnNight.innerHTML = nightMode ? "&#127769; Night Shift" : "&#9728; Day Lab";
  });

  btnDropReel.addEventListener("click", () => lab.triggerStoryboardDrop("Test Cartridge"));

  function highlightRoster(empId) {
    roster.querySelectorAll(".roster-pill").forEach((p) => {
      p.style.outline = p.dataset.emp === empId ? "2px solid #ffd166" : "";
    });
  }
  roster.querySelectorAll(".roster-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      lab.focusEmployee(pill.dataset.emp);
      highlightRoster(pill.dataset.emp);
    });
  });

  function updateRoster(emp) {
    const pill = roster.querySelector(`.roster-pill[data-emp="${emp.employee_id}"]`);
    if (!pill) return;
    pill.classList.remove("is-idle", "is-working", "is-done", "is-error");
    pill.classList.add(`is-${emp.status}`);
    const pct = pill.querySelector(".rp-pct");
    if (emp.status === "working") pct.textContent = `${Math.round(emp.progress || 0)}%`;
    else pct.textContent = emp.status.toUpperCase();
  }

  function setOnAir(active, stem = "") {
    lab.setJobActive(active, stem);
    healthJob.classList.toggle("is-on-air", Boolean(active));
  }

  // ------------------------------------------------------------------
  // Shared helpers
  // ------------------------------------------------------------------
  function setFeedback(text, isError = false) {
    editorFeedback.textContent = text;
    editorFeedback.className = "feedback-line " + (isError ? "feedback-err" : "feedback-ok");
  }

  function appendLog(entry) {
    const row = document.createElement("div");
    row.className = "log-line" + (entry.level === "error" ? " log-err" : "");
    const ts = new Date((entry.timestamp || Date.now() / 1000) * 1000).toTimeString().slice(0, 8);
    row.innerHTML = `<span class="log-ts">${ts}</span><span class="log-src">[${entry.source || "Lab"}]</span><span class="log-msg"></span>`;
    row.querySelector(".log-msg").textContent = entry.message || "";
    studioLog.appendChild(row);
    while (studioLog.childElementCount > 250) studioLog.removeChild(studioLog.firstChild);
    studioLog.scrollTop = studioLog.scrollHeight;
  }

  function applySnapshot(snap) {
    if (!snap) return;
    let anyWorking = false;
    (snap.employees || []).forEach((emp) => {
      if (emp.status === "working") anyWorking = true;
      lab.updateEmployee(emp);
      updateRoster(emp);
    });
    const busy = Boolean(snap.active_episode) || anyWorking;
    setOnAir(busy, snap.active_episode || "");
    const qLen = (snap.queue_pending || []).length;
    if (snap.active_episode) {
      healthJob.textContent = qLen > 0 ? `ON AIR: ${snap.active_episode} (+${qLen})` : `ON AIR: ${snap.active_episode}`;
    } else if (qLen > 0) {
      healthJob.textContent = `Queue: ${qLen} pending`;
    } else {
      healthJob.textContent = "Shift Idle";
    }
    if (studioLog.childElementCount === 0 && Array.isArray(snap.logs)) snap.logs.forEach(appendLog);
  }

  // ------------------------------------------------------------------
  // Story tab
  // ------------------------------------------------------------------
  function getStoryboardPayload() {
    return {
      title: sbTitle.value.trim(),
      night_number: Math.max(1, Number(sbNight.value || 6)),
      continues_from_choice: sbChoice.value || null,
      dawn_countdown_start: sbDawn.value.trim() || "02:30",
      tts_engine: "auto",
      storyboard_text: sbInput.value.trim(),
    };
  }

  function loadTemplate(tpl) {
    sbTitle.value = tpl.title || "";
    sbNight.value = tpl.night_number || 6;
    sbChoice.value = tpl.continues_from_choice || "";
    sbDawn.value = tpl.dawn_countdown_start || "02:30";
    sbInput.value = tpl.storyboard_text || "";
    setFeedback(`Loaded template: ${tpl.label}`);
  }

  async function loadTemplates() {
    const res = await fetch("/api/storyboard/templates");
    if (!res.ok) return;
    const list = await res.json();
    templateBar.innerHTML = "";
    list.forEach((tpl, idx) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "tpl-chip";
      chip.textContent = tpl.label;
      chip.addEventListener("click", () => loadTemplate(tpl));
      templateBar.appendChild(chip);
      if (idx === 0 && !sbInput.value.trim()) loadTemplate(tpl);
    });
  }

  btnPreviewCompile.addEventListener("click", async () => {
    const payload = getStoryboardPayload();
    if (!payload.storyboard_text) { setFeedback("Enter storyboard beats first.", true); return; }
    const res = await fetch("/api/storyboard/compile", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) { setFeedback(`Compile error: ${JSON.stringify(data.detail)}`, true); return; }
    episodeEditor.value = JSON.stringify(data.script, null, 2);
    advancedDrawer.open = true;
    const pf = data.preflight;
    if (pf.passed) {
      setFeedback(`Gate 1 PASS — ${data.script.scenes.length} scenes, ${pf.total_words}w, ~${pf.estimated_duration_sec}s.`);
      lab.say("PROF. DIRECTOR", `Gate 1 PASS! "${data.script.title}" looks ready: ${data.script.scenes.length} scenes, about ${pf.estimated_duration_sec} seconds.`, "director");
    } else {
      setFeedback(`Gate 1 FAIL: ${pf.errors.join(" | ")}`, true);
      lab.say("PROF. DIRECTOR", `Hmm... Gate 1 failed: ${pf.errors[0] || "check the beats"}`, "director");
    }
  });

  btnSubmitSb.addEventListener("click", async () => {
    const payload = getStoryboardPayload();
    if (!payload.storyboard_text) { setFeedback("Enter storyboard beats first.", true); return; }
    lab.triggerStoryboardDrop(payload.title || "New Storyboard");
    const res = await fetch("/api/storyboard/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      setFeedback(`Storyboard rejected: ${JSON.stringify(data.detail)}`, true);
      lab.say("PROF. DIRECTOR", "This storyboard didn't pass Gate 1. Check the STORY tab for details.", "director");
      return;
    }
    episodeEditor.value = JSON.stringify(data.script, null, 2);
    const dNote = data.director_note || "";
    setFeedback(`Dispatched '${data.stem}' to the lab! ${dNote}`, dNote.startsWith("WARNING"));
    await loadEpisodes(data.stem);
  });

  btnSeed.addEventListener("click", async () => {
    const data = await (await fetch("/api/seed", { method: "POST" })).json();
    setFeedback(`Assets refreshed (${data.seeded} created).`);
  });

  async function loadEpisodes(selectStem = null) {
    const list = await (await fetch("/api/episodes")).json();
    episodeSelect.innerHTML = "";
    list.forEach((ep) => {
      const opt = document.createElement("option");
      opt.value = ep.stem;
      opt.textContent = `${ep.stem} (N${ep.night_number || 1} / ${ep.word_count || 0}w)`;
      episodeSelect.appendChild(opt);
    });
    if (list.length > 0) {
      const chosen = selectStem && list.some((e) => e.stem === selectStem) ? selectStem : list[0].stem;
      episodeSelect.value = chosen;
      await loadEpisodeJson(chosen);
    }
  }

  async function loadEpisodeJson(stem) {
    if (!stem) return;
    const res = await fetch(`/api/episodes/${encodeURIComponent(stem)}`);
    if (res.ok) episodeEditor.value = JSON.stringify(await res.json(), null, 2);
  }

  episodeSelect.addEventListener("change", () => loadEpisodeJson(episodeSelect.value));

  btnPreflight.addEventListener("click", async () => {
    let parsed;
    try { parsed = JSON.parse(episodeEditor.value); } catch (e) { setFeedback(`Invalid JSON: ${e.message}`, true); return; }
    const res = await fetch("/api/preflight", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(parsed) });
    const data = await res.json();
    if (!res.ok) { setFeedback(`Schema error: ${JSON.stringify(data.detail)}`, true); return; }
    setFeedback(data.passed ? `Gate 1 PASS — ${data.total_words} words.` : `Gate 1 FAIL: ${data.errors.join(" | ")}`, !data.passed);
  });

  btnSave.addEventListener("click", async () => {
    let parsed;
    try { parsed = JSON.parse(episodeEditor.value); } catch (e) { setFeedback(`Invalid JSON: ${e.message}`, true); return; }
    const res = await fetch("/api/episodes", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(parsed) });
    const data = await res.json();
    if (!res.ok) { setFeedback(`Validation error: ${JSON.stringify(data.detail)}`, true); return; }
    setFeedback(`Saved ./episodes/${data.stem}.json`);
    await loadEpisodes(data.stem);
  });

  btnRender.addEventListener("click", async () => {
    const stem = episodeSelect.value;
    if (!stem) return;
    const res = await fetch(`/api/render/${encodeURIComponent(stem)}`, { method: "POST" });
    const data = await res.json();
    setFeedback(res.ok ? `Dispatched '${stem}' to the lab!` : (data.detail || "Rejected"), !res.ok);
  });

  // ------------------------------------------------------------------
  // Vault tab
  // ------------------------------------------------------------------
  function renderExportDetails(item, bustCache = false) {
    const ts = bustCache ? `?t=${Date.now()}` : "";
    if (!item) {
      previewVideo.style.display = "none";
      previewSheet.style.display = "none";
      previewEmpty.style.display = "block";
      qaVerdict.textContent = "NONE";
      qaVerdict.className = "status-badge status-idle";
      qaMetrics.innerHTML = "";
      qaChecks.innerHTML = "";
      return;
    }
    if (showSheet && item.sheet_url) {
      previewVideo.style.display = "none";
      previewEmpty.style.display = "none";
      previewSheet.src = `${item.sheet_url}${ts}`;
      previewSheet.style.display = "block";
    } else if (item.mp4_url) {
      previewSheet.style.display = "none";
      previewEmpty.style.display = "none";
      previewVideo.src = `${item.mp4_url}${ts}`;
      previewVideo.style.display = "block";
    }

    const qa = item.qa_report;
    if (!qa) return;
    qaVerdict.textContent = qa.passed ? "PASSED" : "FAILED";
    qaVerdict.className = `status-badge ${qa.passed ? "status-passed" : "status-failed"}`;
    const mb = (qa.file_size_bytes / (1024 * 1024)).toFixed(2);
    const driftMs = (qa.av_sync_drift_sec * 1000).toFixed(1);
    const driveCell = qa.gdrive_synced
      ? (qa.gdrive_url && qa.gdrive_url.startsWith("http") ? `<a href="${qa.gdrive_url}" target="_blank" rel="noopener">Open in Drive</a>` : "Synced")
      : "Local only";
    const rows = [
      ["Local Path", item.local_dir],
      ["Resolution", `${qa.width}\u00d7${qa.height} @ ${qa.fps}fps`],
      ["Codecs", `${qa.video_codec} / ${qa.audio_codec}`],
      ["Loudness", `${qa.integrated_lufs ?? "-"} LUFS / ${qa.true_peak_dbtp ?? "-"} dBTP`],
      ["A/V Drift", `${driftMs} ms`],
      ["Glitches", `black=${qa.black_frames_detected ?? 0} | freeze=${qa.unexpected_freezes_detected ?? 0}`],
      ["Cache Reuse", `${qa.cached_scenes_reused ?? 0}/${qa.total_scenes ?? 0}`],
      ["TTS", qa.tts_backend_used],
      ["Size / Time", `${mb} MB / ${qa.render_time_sec}s`],
      ["Google Drive", driveCell],
    ];
    qaMetrics.innerHTML = rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
    qaChecks.innerHTML = Object.entries(qa.checks || {})
      .map(([k, ok]) => `<li class="${ok ? "check-pass" : "check-fail"}">${ok ? "\u2713" : "\u2717"} ${k}</li>`)
      .join("");
  }

  async function loadExports(selectStem = null, bustCache = false) {
    exportsCache = await (await fetch("/api/exports")).json();
    exportSelect.innerHTML = "";
    exportsCache.forEach((item) => {
      const opt = document.createElement("option");
      opt.value = item.episode_stem;
      const badge = item.qa_report ? (item.qa_report.passed ? "PASS" : "FAIL") : "RAW";
      opt.textContent = `${item.episode_stem} [${badge}]`;
      exportSelect.appendChild(opt);
    });
    if (exportsCache.length === 0) { renderExportDetails(null); return; }
    const chosen = selectStem && exportsCache.some((x) => x.episode_stem === selectStem)
      ? exportsCache.find((x) => x.episode_stem === selectStem)
      : exportsCache[0];
    exportSelect.value = chosen.episode_stem;
    renderExportDetails(chosen, bustCache);
  }

  exportSelect.addEventListener("change", () => renderExportDetails(exportsCache.find((x) => x.episode_stem === exportSelect.value), false));
  btnToggleSheet.addEventListener("click", () => {
    showSheet = !showSheet;
    btnToggleSheet.textContent = showSheet ? "Video" : "Contact Sheet";
    renderExportDetails(exportsCache.find((x) => x.episode_stem === exportSelect.value), false);
  });

  // ------------------------------------------------------------------
  // Drive tab
  // ------------------------------------------------------------------
  function toggleGdModeFields() {
    const isFolder = gdMode.value === "folder";
    gdFolderFields.style.display = isFolder ? "flex" : "none";
    gdOauthFields.style.display = isFolder ? "none" : "flex";
  }

  function setGdFeedback(msg, isErr = false) {
    gdFeedback.textContent = msg;
    gdFeedback.className = "feedback-line " + (isErr ? "feedback-err" : "feedback-ok");
  }

  async function loadGDriveStatus() {
    try {
      const data = await (await fetch("/api/gdrive/status")).json();
      const s = data.settings || {};
      const o = data.oauth || {};
      gdEnabled.checked = Boolean(s.enabled);
      gdMode.value = s.mode || "oauth_api";
      gdLocalFolder.value = s.local_sync_folder || "";
      gdFolderId.value = s.drive_folder_id || "";
      toggleGdModeFields();
      gdStatusPill.textContent = s.enabled ? `ON (${s.mode === "folder" ? "FOLDER" : "API"})` : "OFF";
      gdStatusPill.className = "gd-pill" + (s.enabled ? " is-on" : "");
      gdOauthBadge.textContent = o.authorized ? "Connected" : (o.has_client_secret ? "Ready to sign in" : "Not connected");
      gdOauthBadge.className = "gd-pill" + (o.authorized ? " is-on" : "");
    } catch (_) {}
  }

  async function persistGdriveSettings() {
    const res = await fetch("/api/gdrive/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        enabled: gdEnabled.checked,
        mode: gdMode.value,
        local_sync_folder: gdLocalFolder.value.trim(),
        drive_folder_id: gdFolderId.value.trim(),
      }),
    });
    if (res.ok) await loadGDriveStatus();
    return res.ok;
  }

  gdMode.addEventListener("change", toggleGdModeFields);
  btnGdSaveSettings.addEventListener("click", async () => {
    const ok = await persistGdriveSettings();
    setGdFeedback(ok ? "Saved Google Drive settings." : "Failed to save settings.", !ok);
  });
  btnGdSaveSecret.addEventListener("click", async () => {
    const raw = gdSecretJson.value.trim();
    if (!raw) { setGdFeedback("Paste client_secret.json first.", true); return; }
    const res = await fetch("/api/gdrive/client-secret", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ json_text: raw }),
    });
    const d = await res.json();
    if (!res.ok) { setGdFeedback(d.detail || "Invalid OAuth JSON.", true); return; }
    gdSecretJson.value = "";
    setGdFeedback("OAuth client_secret.json saved locally.");
    await loadGDriveStatus();
  });
  btnGdConnect.addEventListener("click", async () => {
    const res = await fetch("/api/gdrive/connect", { method: "POST" });
    const d = await res.json();
    if (!res.ok) { setGdFeedback(d.detail || "Could not launch OAuth.", true); return; }
    setGdFeedback("Browser opened for Google sign-in.");
    setTimeout(loadGDriveStatus, 6000);
  });
  btnGdSyncNow.addEventListener("click", async () => {
    const stem = exportSelect.value;
    if (!stem) { setGdFeedback("Select an export in the VAULT tab first.", true); return; }
    btnGdSyncNow.disabled = true;
    setGdFeedback(`Syncing '${stem}' to Google Drive...`);
    try {
      await persistGdriveSettings();
      const res = await fetch(`/api/gdrive/sync/${encodeURIComponent(stem)}`, { method: "POST" });
      const d = await res.json();
      setGdFeedback(d.message || (d.synced ? "Synced!" : "Sync failed."), !d.synced);
      await loadExports(stem, false);
    } finally {
      btnGdSyncNow.disabled = false;
    }
  });
  btnBatch.addEventListener("click", async () => {
    const res = await fetch("/api/render-batch", { method: "POST" });
    const data = await res.json();
    setGdFeedback(res.ok ? `Queued batch (${data.queued.length} episode(s)).` : (data.detail || "Rejected"), !res.ok);
  });

  // ------------------------------------------------------------------
  // AI tab (Free-tier LLM Cinematographer + FLUX / AI Horde Art)
  // ------------------------------------------------------------------
  const aiStatusPill = $("#ai-status-pill");
  const aiArtMode = $("#ai-art-mode");
  const aiLlmProvider = $("#ai-llm-provider");
  const aiImgProvider = $("#ai-img-provider");
  const aiGeminiKey = $("#ai-gemini-key");
  const aiGroqKey = $("#ai-groq-key");
  const aiHfToken = $("#ai-hf-token");
  const aiCfAccount = $("#ai-cf-account");
  const aiCfToken = $("#ai-cf-token");
  const aiHordeKey = $("#ai-horde-key");
  const btnAiSave = $("#btn-ai-save");
  const btnAiTest = $("#btn-ai-test");
  const aiFeedback = $("#ai-feedback");

  function setAiFeedback(msg, isErr = false) {
    if (!aiFeedback) return;
    aiFeedback.textContent = msg;
    aiFeedback.className = `feedback-line ${isErr ? "is-err" : "is-ok"}`;
  }

  async function loadAiStatus() {
    if (!aiStatusPill) return;
    try {
      const s = await (await fetch("/api/ai/status")).json();
      aiArtMode.value = s.art_mode || "auto_free_ai";
      aiLlmProvider.value = s.llm_provider || "auto";
      aiImgProvider.value = s.image_provider || "auto";
      aiStatusPill.textContent = s.art_mode === "offline_noir" ? "NOIR" : String(s.active_image || "offline").toUpperCase();
      aiStatusPill.classList.toggle("is-on", s.art_mode !== "offline_noir");
      $("#ai-has-gemini").textContent = s.has_gemini ? "(saved)" : "";
      $("#ai-has-groq").textContent = s.has_groq ? "(saved)" : "";
      $("#ai-has-hf").textContent = s.has_hf ? "(saved)" : "";
      $("#ai-has-cf").textContent = s.has_cloudflare ? "(saved)" : "";
    } catch (_) {}
  }

  if (btnAiSave) {
    btnAiSave.addEventListener("click", async () => {
      const res = await fetch("/api/ai/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          art_mode: aiArtMode.value,
          llm_provider: aiLlmProvider.value,
          image_provider: aiImgProvider.value,
          gemini_api_key: aiGeminiKey.value.trim(),
          groq_api_key: aiGroqKey.value.trim(),
          hf_token: aiHfToken.value.trim(),
          cf_account_id: aiCfAccount.value.trim(),
          cf_api_token: aiCfToken.value.trim(),
          aihorde_api_key: aiHordeKey.value.trim() || "0000000000",
        }),
      });
      if (res.ok) {
        const d = await res.json();
        [aiGeminiKey, aiGroqKey, aiHfToken, aiCfAccount, aiCfToken, aiHordeKey].forEach((el) => { el.value = ""; });
        setAiFeedback(`Saved! Active LLM: ${d.status.active_llm}, Art: ${d.status.active_image}.`);
        await loadAiStatus();
      } else {
        setAiFeedback("Failed to save AI settings.", true);
      }
    });
  }

  if (btnAiTest) {
    btnAiTest.addEventListener("click", async () => {
      btnAiTest.disabled = true;
      setAiFeedback("Testing free-tier AI providers...");
      try {
        const d = await (await fetch("/api/ai/test", { method: "POST" })).json();
        const summary = Object.entries(d.checks || {}).map(([k, v]) => `${k}: ${v}`).join(" | ");
        setAiFeedback(summary || "No providers checked.");
      } catch (_) {
        setAiFeedback("Provider test failed.", true);
      } finally {
        btnAiTest.disabled = false;
      }
    });
  }

  // ------------------------------------------------------------------
  // Log tab & health
  // ------------------------------------------------------------------
  btnClearLog.addEventListener("click", () => { studioLog.innerHTML = ""; });

  async function loadHealth() {
    try {
      const h = await (await fetch("/api/health")).json();
      healthTts.textContent = `Sound Booth: ${h.tts_backend}`;
      healthFfmpeg.textContent = `FFmpeg: ${h.ffmpeg.found ? "OK" : "MISSING"}`;
      healthFfprobe.textContent = `FFprobe: ${h.ffprobe.found ? "OK" : "MISSING"}`;
    } catch (_) {
      healthTts.textContent = "Health check error";
    }
  }

  // ------------------------------------------------------------------
  // Live SSE intercom
  // ------------------------------------------------------------------
  function connectSSE() {
    if (sse) { try { sse.close(); } catch (_) {} }
    sse = new EventSource("/api/events");
    sse.onopen = () => {
      healthConn.textContent = "Link OK";
      healthConn.className = "conn-dot conn-live";
    };
    sse.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "snapshot") {
          applySnapshot(msg.data);
        } else if (msg.type === "employee") {
          lab.updateEmployee(msg.data);
          updateRoster(msg.data);
          if (msg.data.status === "working") {
            setOnAir(true, msg.data.episode_stem || "");
            healthJob.textContent = `ON AIR: ${msg.data.episode_stem || "render"}`;
          }
        } else if (msg.type === "log") {
          appendLog(msg.data);
        } else if (msg.type === "job_finished") {
          const rem = msg.data.queue_remaining || 0;
          if (rem === 0) setOnAir(false);
          healthJob.textContent = rem > 0
            ? `Done ${msg.data.episode_stem} (${rem} left)`
            : `Done: ${msg.data.episode_stem} (${msg.data.passed ? "QA PASS" : "check log"})`;
          if (activeTab !== "vault") vaultDot.classList.add("is-on");
          loadExports(msg.data.episode_stem, true);
          if (msg.data.passed) {
            lab.say("QA INSPECTOR", `${msg.data.episode_stem} passed QA and is saved in the VAULT. Nice work, team!`, "qa_inspector");
          } else {
            lab.say("QA INSPECTOR", `Something went wrong with ${msg.data.episode_stem}. Check the LOG tab.`, "qa_inspector");
          }
        }
      } catch (_) {}
    };
    sse.onerror = () => {
      healthConn.textContent = "Reconnecting...";
      healthConn.className = "conn-dot conn-err";
    };
  }

  // ------------------------------------------------------------------
  // Boot
  // ------------------------------------------------------------------
  (async () => {
    tickClock();
    setInterval(tickClock, 1000);
    await Promise.all([loadHealth(), loadTemplates(), loadEpisodes(), loadExports(), loadGDriveStatus(), loadAiStatus()]);
    connectSSE();
    setInterval(async () => {
      if (!sse || sse.readyState !== EventSource.OPEN) {
        try { applySnapshot(await (await fetch("/api/state")).json()); } catch (_) {}
      }
    }, 3000);
  })();
})();
