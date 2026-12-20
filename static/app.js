(() => {
  const $ = (sel) => document.querySelector(sel);

  const healthConn = $("#health-conn");
  const healthTts = $("#health-tts");
  const healthFfmpeg = $("#health-ffmpeg");
  const healthFfprobe = $("#health-ffprobe");
  const healthJob = $("#health-job");

  const episodeSelect = $("#episode-select");
  const episodeEditor = $("#episode-editor");
  const editorFeedback = $("#editor-feedback");
  const btnSeed = $("#btn-seed");
  const btnPreflight = $("#btn-preflight");
  const btnSave = $("#btn-save");
  const btnRender = $("#btn-render");
  const btnBatch = $("#btn-batch");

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

  let exportsCache = [];
  let showSheet = false;
  let sse = null;

  function setFeedback(text, isError = false) {
    editorFeedback.textContent = text;
    editorFeedback.className = "feedback-line " + (isError ? "feedback-err" : "feedback-ok");
  }

  function updateEmployeeCard(emp) {
    const card = document.querySelector(`.emp-card[data-emp="${emp.employee_id}"]`);
    if (!card) return;
    card.classList.remove("is-idle", "is-working", "is-done", "is-error");
    card.classList.add(`is-${emp.status}`);
    const badge = card.querySelector(".status-badge");
    badge.textContent = emp.status.toUpperCase();
    badge.className = `status-badge status-${emp.status}`;
    card.querySelector(".speech-bubble").textContent = emp.message || "";
    const pct = Math.max(0, Math.min(100, Number(emp.progress || 0)));
    card.querySelector(".progress-fill").style.width = `${pct}%`;
    card.querySelector(".pct").textContent = `${Math.round(pct)}%`;
  }

  function appendLog(entry) {
    const row = document.createElement("div");
    row.className = "log-line" + (entry.level === "error" ? " log-err" : "");
    const dt = new Date((entry.timestamp || Date.now() / 1000) * 1000);
    const ts = dt.toTimeString().slice(0, 8);
    row.innerHTML = `<span class="log-ts">${ts}</span><span class="log-src">[${entry.source || "Studio"}]</span><span class="log-msg"></span>`;
    row.querySelector(".log-msg").textContent = entry.message || "";
    studioLog.appendChild(row);
    while (studioLog.childElementCount > 220) {
      studioLog.removeChild(studioLog.firstChild);
    }
    studioLog.scrollTop = studioLog.scrollHeight;
  }

  function applySnapshot(snap) {
    if (!snap) return;
    (snap.employees || []).forEach(updateEmployeeCard);
    const qLen = (snap.queue_pending || []).length;
    if (snap.active_episode) {
      healthJob.textContent = qLen > 0
        ? `Rendering: ${snap.active_episode} (+${qLen} queued)`
        : `Rendering: ${snap.active_episode}`;
    } else if (qLen > 0) {
      healthJob.textContent = `Starting queue (${qLen} pending)`;
    } else {
      healthJob.textContent = "Idle \u2022 Ready to Dispatch";
    }
    if (studioLog.childElementCount === 0 && Array.isArray(snap.logs)) {
      snap.logs.forEach(appendLog);
    }
  }

  async function loadHealth() {
    try {
      const h = await (await fetch("/api/health")).json();
      healthTts.textContent = `TTS: ${h.tts_backend}`;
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
      const preferred = selectStem && list.some((e) => e.stem === selectStem)
        ? selectStem
        : (list.some((e) => e.stem === "night_05_manananggal_roof") ? "night_05_manananggal_roof" : list[0].stem);
      episodeSelect.value = preferred;
      await loadEpisodeJson(preferred);
    }
  }

  async function loadEpisodeJson(stem) {
    if (!stem) return;
    const res = await fetch(`/api/episodes/${encodeURIComponent(stem)}`);
    if (!res.ok) {
      setFeedback(`Failed to load ${stem}`, true);
      return;
    }
    episodeEditor.value = JSON.stringify(await res.json(), null, 2);
    setFeedback(`Loaded ./episodes/${stem}.json`);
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
    } else {
      previewVideo.style.display = "none";
      previewSheet.style.display = "none";
      previewEmpty.style.display = "block";
    }

    const qa = item.qa_report;
    if (!qa) {
      qaVerdict.textContent = "NO QA";
      qaVerdict.className = "status-badge status-idle";
      qaChecks.innerHTML = "";
      return;
    }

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
    if (exportsCache.length === 0) {
      renderExportDetails(null);
      return;
    }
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
      healthConn.textContent = "Live SSE connected";
      healthConn.className = "conn-dot conn-live";
    };
    sse.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "snapshot") applySnapshot(msg.data);
        else if (msg.type === "employee") updateEmployeeCard(msg.data);
        else if (msg.type === "log") appendLog(msg.data);
        else if (msg.type === "job_finished") {
          const rem = msg.data.queue_remaining || 0;
          healthJob.textContent = rem > 0
            ? `Done ${msg.data.episode_stem} (${rem} left in queue)`
            : `Done: ${msg.data.episode_stem} (${msg.data.passed ? "QA PASS" : "check log"})`;
          loadExports(msg.data.episode_stem, true);
        }
      } catch (_) {}
    };
    sse.onerror = () => {
      healthConn.textContent = "SSE reconnecting...";
      healthConn.className = "conn-dot conn-err";
    };
  }

  episodeSelect.addEventListener("change", () => loadEpisodeJson(episodeSelect.value));
  exportSelect.addEventListener("change", () => {
    renderExportDetails(exportsCache.find((x) => x.episode_stem === exportSelect.value), false);
  });
  btnToggleSheet.addEventListener("click", () => {
    showSheet = !showSheet;
    btnToggleSheet.textContent = showSheet ? "Video Player" : "Contact Sheet";
    renderExportDetails(exportsCache.find((x) => x.episode_stem === exportSelect.value), false);
  });
  btnSeed.addEventListener("click", async () => {
    const data = await (await fetch("/api/seed", { method: "POST" })).json();
    setFeedback(`Assets checked (${data.seeded} created).`);
    await loadEpisodes(episodeSelect.value);
  });
  btnPreflight.addEventListener("click", async () => {
    let parsed;
    try { parsed = JSON.parse(episodeEditor.value); } catch (e) { setFeedback(`Invalid JSON: ${e.message}`, true); return; }
    const res = await fetch("/api/preflight", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(parsed) });
    const data = await res.json();
    if (!res.ok) { setFeedback(`Schema error: ${JSON.stringify(data.detail)}`, true); return; }
    if (data.passed) setFeedback(`Gate 1 PASS — ${data.total_words} words, ~${data.estimated_duration_sec}s.`);
    else setFeedback(`Gate 1 FAIL: ${data.errors.join(" | ")}`, true);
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
    if (!res.ok) { setFeedback(data.detail || "Render rejected.", true); return; }
    setFeedback(`Queued '${stem}' for the 5 Little Employees.`);
  });
  btnBatch.addEventListener("click", async () => {
    const res = await fetch("/api/render-batch", { method: "POST" });
    const data = await res.json();
    if (!res.ok) { setFeedback(data.detail || "Batch rejected.", true); return; }
    setFeedback(`Queued unlimited batch (${data.queued.length} episode(s)).`);
  });
  btnClearLog.addEventListener("click", () => { studioLog.innerHTML = ""; });

  (async () => {
    await Promise.all([loadHealth(), loadEpisodes(), loadExports()]);
    connectSSE();
    setInterval(async () => {
      if (!sse || sse.readyState !== EventSource.OPEN) {
        try { applySnapshot(await (await fetch("/api/state")).json()); } catch (_) {}
      }
    }, 3000);
  })();
})();
