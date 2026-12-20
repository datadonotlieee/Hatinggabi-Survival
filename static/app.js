import { initCageOffice3D } from "/static/office3d.js";

(() => {
  const $ = (sel) => document.querySelector(sel);

  const healthConn = $("#health-conn");
  const healthTts = $("#health-tts");
  const healthFfmpeg = $("#health-ffmpeg");
  const healthFfprobe = $("#health-ffprobe");
  const healthJob = $("#health-job");
  const officeClock = $("#office-clock");
  const onAirSign = $("#on-air-sign");
  const activeWorkerHint = $("#active-worker-hint");

  const templateBar = $("#template-bar");
  const sbTitle = $("#sb-title");
  const sbNight = $("#sb-night");
  const sbChoice = $("#sb-choice");
  const sbDawn = $("#sb-dawn");
  const sbInput = $("#storyboard-input");
  const btnPreviewCompile = $("#btn-preview-compile");
  const btnSubmitSb = $("#btn-submit-storyboard");
  const btnBatch = $("#btn-batch");
  const btnSeed = $("#btn-seed");
  const btnDropReel = $("#btn-drop-reel");

  const advancedDrawer = $("#advanced-drawer");
  const episodeSelect = $("#episode-select");
  const episodeEditor = $("#episode-editor");
  const btnPreflight = $("#btn-preflight");
  const btnSave = $("#btn-save");
  const btnRender = $("#btn-render");
  const editorFeedback = $("#editor-feedback");

  const exportSelect = $("#export-select");
  const btnToggleSheet = $("#btn-toggle-sheet");
  const previewVideo = $("#preview-video");
  const previewSheet = $("#preview-sheet");
  const previewEmpty = $("#preview-empty");
  const qaVerdict = $("#qa-verdict");
  const qaMetrics = $("#qa-metrics");
  const qaChecks = $("#qa-checks");

  const studioLog = $("#studio-log");
  const btnClearLog = $("#btn-clear-log");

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

  let exportsCache = [];
  let showSheet = false;
  let sse = null;

  // Boot 3D WebGL Cage Office
  const office3d = initCageOffice3D(
    $("#office-3d-canvas"),
    $("#office-3d-overlays"),
    (empId) => {
      activeWorkerHint.textContent = `Camera focused on ${empId.replace("_", " ").toUpperCase()}`;
    }
  );

  // Camera preset buttons
  document.querySelectorAll(".btn-cam[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".btn-cam[data-cam]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      office3d.setCameraPreset(btn.dataset.cam);
    });
  });

  if (btnDropReel) {
    btnDropReel.addEventListener("click", () => {
      office3d.triggerStoryboardDrop();
      activeWorkerHint.textContent = "Dropped a test storyboard reel down the intake chute!";
    });
  }

  function tickClock() {
    officeClock.textContent = new Date().toTimeString().slice(0, 8);
  }

  function setFeedback(text, isError = false) {
    editorFeedback.textContent = text;
    editorFeedback.className = "feedback-line " + (isError ? "feedback-err" : "feedback-ok");
  }

  function appendLog(entry) {
    const row = document.createElement("div");
    row.className = "log-line" + (entry.level === "error" ? " log-err" : "");
    const ts = new Date((entry.timestamp || Date.now() / 1000) * 1000).toTimeString().slice(0, 8);
    row.innerHTML = `<span class="log-ts">${ts}</span><span class="log-src">[${entry.source || "Studio"}]</span><span class="log-msg"></span>`;
    row.querySelector(".log-msg").textContent = entry.message || "";
    studioLog.appendChild(row);
    while (studioLog.childElementCount > 220) studioLog.removeChild(studioLog.firstChild);
    studioLog.scrollTop = studioLog.scrollHeight;
  }

  function applySnapshot(snap) {
    if (!snap) return;
    let anyWorking = false;
    (snap.employees || []).forEach((emp) => {
      if (emp.status === "working") {
        anyWorking = true;
        activeWorkerHint.textContent = `${emp.name} (${Math.round(emp.progress)}%): ${emp.message}`;
      }
      office3d.updateEmployee(emp);
    });
    const busy = Boolean(snap.active_episode) || anyWorking;
    office3d.setJobActive(busy);
    onAirSign.classList.toggle("is-on-air", busy);

    const qLen = (snap.queue_pending || []).length;
    if (snap.active_episode) {
      healthJob.textContent = qLen > 0 ? `ON AIR: ${snap.active_episode} (+${qLen} queued)` : `ON AIR: ${snap.active_episode}`;
    } else if (qLen > 0) {
      healthJob.textContent = `Starting queue (${qLen} pending)`;
    } else {
      healthJob.textContent = "Shift Idle \u2022 Ready for Storyboard";
    }
    if (studioLog.childElementCount === 0 && Array.isArray(snap.logs)) snap.logs.forEach(appendLog);
  }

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
    setFeedback(`Loaded storyboard template: ${tpl.label}`);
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
    if (!res.ok) return;
    episodeEditor.value = JSON.stringify(await res.json(), null, 2);
  }

  function renderExportDetails(item, bustCache = false) {
    const ts = bustCache ? `?t=${Date.now()}` : "";
    if (!item) {
      previewVideo.style.display = "none";
      previewSheet.style.display = "none";
      previewEmpty.style.display = "block";
      qaVerdict.textContent = "NONE";
      qaVerdict.className = "status-badge status-idle";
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
    const rows = [
      ["Local Path", item.local_dir],
      ["Resolution", `${qa.width}\u00d7${qa.height} @ ${qa.fps}fps`],
      ["Codecs", `${qa.video_codec} (${qa.pixel_format}) / ${qa.audio_codec}`],
      ["Loudness", `${qa.integrated_lufs ?? "-"} LUFS / ${qa.true_peak_dbtp ?? "-"} dBTP`],
      ["A/V Drift", `${driftMs} ms`],
      ["Glitches", `black=${qa.black_frames_detected ?? 0} | freeze=${qa.unexpected_freezes_detected ?? 0}`],
      ["Cache Reuse", `${qa.cached_scenes_reused ?? 0}/${qa.total_scenes ?? 0} scenes`],
      ["TTS Backend", qa.tts_backend_used],
      ["Size / Time", `${mb} MB / ${qa.render_time_sec}s`],
      ["Google Drive", qa.gdrive_synced ? (qa.gdrive_url && qa.gdrive_url.startsWith("http") ? `<a href="${qa.gdrive_url}" target="_blank" rel="noopener">Open in Drive</a>` : "Synced") : "Local only"],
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

  function connectSSE() {
    if (sse) { try { sse.close(); } catch (_) {} }
    sse = new EventSource("/api/events");
    sse.onopen = () => {
      healthConn.textContent = "Intercom SSE LIVE";
      healthConn.className = "conn-dot conn-live";
    };
    sse.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "snapshot") applySnapshot(msg.data);
        else if (msg.type === "employee") {
          office3d.updateEmployee(msg.data);
          if (msg.data.status === "working") {
            office3d.setJobActive(true);
            onAirSign.classList.add("is-on-air");
            activeWorkerHint.textContent = `${msg.data.name} (${Math.round(msg.data.progress)}%): ${msg.data.message}`;
          }
        } else if (msg.type === "log") appendLog(msg.data);
        else if (msg.type === "job_finished") {
          const rem = msg.data.queue_remaining || 0;
          if (rem === 0) {
            office3d.setJobActive(false);
            onAirSign.classList.remove("is-on-air");
          }
          healthJob.textContent = rem > 0
            ? `Done ${msg.data.episode_stem} (${rem} left in queue)`
            : `Done: ${msg.data.episode_stem} (${msg.data.passed ? "QA PASS" : "check log"})`;
          loadExports(msg.data.episode_stem, true);
        }
      } catch (_) {}
    };
    sse.onerror = () => {
      healthConn.textContent = "Intercom reconnecting...";
      healthConn.className = "conn-dot conn-err";
    };
  }

  // Storyboard-Only Actions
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
    if (pf.passed) setFeedback(`Gate 1 PASS — Compiled '${data.stem}' (${data.script.scenes.length} scenes, ${pf.total_words}w, ~${pf.estimated_duration_sec}s).`);
    else setFeedback(`Gate 1 FAIL: ${pf.errors.join(" | ")}`, true);
  });

  btnSubmitSb.addEventListener("click", async () => {
    const payload = getStoryboardPayload();
    if (!payload.storyboard_text) { setFeedback("Enter storyboard beats first.", true); return; }
    office3d.triggerStoryboardDrop();
    const res = await fetch("/api/storyboard/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) { setFeedback(`Storyboard rejected: ${JSON.stringify(data.detail)}`, true); return; }
    episodeEditor.value = JSON.stringify(data.script, null, 2);
    setFeedback(`Dropped '${data.stem}' into the 3D Cage Office — watch them work!`);
    await loadEpisodes(data.stem);
  });

  // Advanced / Export Controls
  episodeSelect.addEventListener("change", () => loadEpisodeJson(episodeSelect.value));
  exportSelect.addEventListener("change", () => renderExportDetails(exportsCache.find((x) => x.episode_stem === exportSelect.value), false));
  btnToggleSheet.addEventListener("click", () => {
    showSheet = !showSheet;
    btnToggleSheet.textContent = showSheet ? "Video Player" : "Contact Sheet";
    renderExportDetails(exportsCache.find((x) => x.episode_stem === exportSelect.value), false);
  });
  btnSeed.addEventListener("click", async () => {
    const data = await (await fetch("/api/seed", { method: "POST" })).json();
    setFeedback(`Folklore assets refreshed (${data.seeded} created).`);
  });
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
    setFeedback(res.ok ? `Dispatched '${stem}' to Cage Office!` : (data.detail || "Rejected"), !res.ok);
  });
  btnBatch.addEventListener("click", async () => {
    const res = await fetch("/api/render-batch", { method: "POST" });
    const data = await res.json();
    setFeedback(res.ok ? `Queued batch (${data.queued.length} episode(s)).` : (data.detail || "Rejected"), !res.ok);
  });
  btnClearLog.addEventListener("click", () => { studioLog.innerHTML = ""; });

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

  gdMode.addEventListener("change", toggleGdModeFields);
  btnGdSaveSettings.addEventListener("click", async () => {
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
    if (res.ok) { setGdFeedback("Saved Google Drive settings."); await loadGDriveStatus(); }
    else setGdFeedback("Failed to save settings.", true);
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
    setGdFeedback("Browser opened for Google sign-in — refresh status once approved.");
    setTimeout(loadGDriveStatus, 6000);
  });
  btnGdSyncNow.addEventListener("click", async () => {
    const stem = exportSelect.value;
    if (!stem) { setGdFeedback("Select an exported episode first.", true); return; }
    btnGdSyncNow.disabled = true;
    setGdFeedback(`Syncing '${stem}' to Google Drive...`);
    try {
      const res = await fetch(`/api/gdrive/sync/${encodeURIComponent(stem)}`, { method: "POST" });
      const d = await res.json();
      setGdFeedback(d.message || (d.synced ? "Synced!" : "Sync failed."), !d.synced);
      await loadExports(stem, false);
    } finally {
      btnGdSyncNow.disabled = false;
    }
  });

  (async () => {
    tickClock();
    setInterval(tickClock, 1000);
    await Promise.all([loadHealth(), loadTemplates(), loadEpisodes(), loadExports(), loadGDriveStatus()]);
    connectSSE();
    setInterval(async () => {
      if (!sse || sse.readyState !== EventSource.OPEN) {
        try { applySnapshot(await (await fetch("/api/state")).json()); } catch (_) {}
      }
    }, 3000);
  })();
})();
