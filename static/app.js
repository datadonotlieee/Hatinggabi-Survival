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
  const btnSave = $("#btn-save");
  const btnRender = $("#btn-render");

  const exportSelect = $("#export-select");
  const previewVideo = $("#preview-video");
  const previewEmpty = $("#preview-empty");
  const qaVerdict = $("#qa-verdict");
  const qaMetrics = $("#qa-metrics");
  const qaChecks = $("#qa-checks");

  const studioLog = $("#studio-log");
  const btnClearLog = $("#btn-clear-log");

  let exportsCache = [];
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
    while (studioLog.childElementCount > 180) {
      studioLog.removeChild(studioLog.firstChild);
    }
    studioLog.scrollTop = studioLog.scrollHeight;
  }

  function applySnapshot(snap) {
    if (!snap) return;
    (snap.employees || []).forEach(updateEmployeeCard);
    if (snap.active_episode) {
      healthJob.textContent = `Rendering: ${snap.active_episode}`;
      btnRender.disabled = true;
    } else {
      healthJob.textContent = "Idle \u2022 Ready to Dispatch";
      btnRender.disabled = false;
    }
    if (studioLog.childElementCount === 0 && Array.isArray(snap.logs)) {
      snap.logs.forEach(appendLog);
    }
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const h = await res.json();
      healthTts.textContent = `TTS: ${h.tts_backend}`;
      healthFfmpeg.textContent = `FFmpeg: ${h.ffmpeg.found ? "OK" : "MISSING"}`;
      healthFfprobe.textContent = `FFprobe: ${h.ffprobe.found ? "OK" : "MISSING"}`;
    } catch (err) {
      healthTts.textContent = "Health check error";
    }
  }

  async function loadEpisodes(selectStem = null) {
    const res = await fetch("/api/episodes");
    const list = await res.json();
    episodeSelect.innerHTML = "";
    list.forEach((ep) => {
      const opt = document.createElement("option");
      opt.value = ep.stem;
      opt.textContent = `${ep.stem} (${ep.scene_count} sc / ${ep.dialogue_count} lines)`;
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
    if (!res.ok) {
      setFeedback(`Failed to load ${stem}`, true);
      return;
    }
    const data = await res.json();
    episodeEditor.value = JSON.stringify(data, null, 2);
    setFeedback(`Loaded episodes/${stem}.json`);
  }

  function renderExportDetails(item, bustCache = false) {
    if (!item) {
      previewVideo.style.display = "none";
      previewVideo.removeAttribute("src");
      previewEmpty.style.display = "block";
      qaVerdict.textContent = "NONE";
      qaVerdict.className = "status-badge status-idle";
      qaChecks.innerHTML = "";
      return;
    }

    if (item.mp4_url) {
      const src = bustCache ? `${item.mp4_url}?t=${Date.now()}` : item.mp4_url;
      previewVideo.src = src;
      previewVideo.style.display = "block";
      previewEmpty.style.display = "none";
    } else {
      previewVideo.style.display = "none";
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
      ["Resolution", `${qa.width}\u00d7${qa.height}`],
      ["Frame Rate", `${qa.fps} fps`],
      ["Codecs", `${qa.video_codec} (${qa.pixel_format}) / ${qa.audio_codec}`],
      ["A/V Drift", `${driftMs} ms`],
      ["Peak Audio", `${qa.peak_dbfs} dBFS`],
      ["File Size", `${mb} MB`],
      ["TTS Backend", qa.tts_backend_used],
      ["Render Time", `${qa.render_time_sec} s`],
    ];
    qaMetrics.innerHTML = rows
      .map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`)
      .join("");

    qaChecks.innerHTML = Object.entries(qa.checks || {})
      .map(
        ([k, ok]) =>
          `<li class="${ok ? "check-pass" : "check-fail"}">${ok ? "\u2713" : "\u2717"} ${k}</li>`
      )
      .join("");
  }

  async function loadExports(selectStem = null, bustCache = false) {
    const res = await fetch("/api/exports");
    exportsCache = await res.json();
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
    const chosen =
      selectStem && exportsCache.some((x) => x.episode_stem === selectStem)
        ? exportsCache.find((x) => x.episode_stem === selectStem)
        : exportsCache[0];
    exportSelect.value = chosen.episode_stem;
    renderExportDetails(chosen, bustCache);
  }

  function connectSSE() {
    if (sse) {
      try { sse.close(); } catch (_) {}
    }
    sse = new EventSource("/api/events");
    sse.onopen = () => {
      healthConn.textContent = "Live SSE connected";
      healthConn.className = "conn-dot conn-live";
    };
    sse.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "snapshot") {
          applySnapshot(msg.data);
        } else if (msg.type === "employee") {
          updateEmployeeCard(msg.data);
          if (msg.data.episode_stem) {
            healthJob.textContent = `Rendering: ${msg.data.episode_stem}`;
          }
        } else if (msg.type === "log") {
          appendLog(msg.data);
        } else if (msg.type === "job_finished") {
          btnRender.disabled = false;
          healthJob.textContent = msg.data.passed
            ? `Done: ${msg.data.episode_stem} (QA PASS)`
            : `Finished: ${msg.data.episode_stem} (check log)`;
          loadExports(msg.data.episode_stem, true);
        }
      } catch (_) {}
    };
    sse.onerror = () => {
      healthConn.textContent = "SSE reconnecting...";
      healthConn.className = "conn-dot conn-err";
    };
  }

  // Event bindings
  episodeSelect.addEventListener("change", () => loadEpisodeJson(episodeSelect.value));
  exportSelect.addEventListener("change", () => {
    const found = exportsCache.find((x) => x.episode_stem === exportSelect.value);
    renderExportDetails(found, false);
  });

  btnSeed.addEventListener("click", async () => {
    const res = await fetch("/api/seed", { method: "POST" });
    const data = await res.json();
    setFeedback(`Demo assets checked (${data.seeded} generated).`);
    await loadEpisodes(episodeSelect.value);
  });

  btnSave.addEventListener("click", async () => {
    let parsed;
    try {
      parsed = JSON.parse(episodeEditor.value);
    } catch (err) {
      setFeedback(`Invalid JSON: ${err.message}`, true);
      return;
    }
    const res = await fetch("/api/episodes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(parsed),
    });
    const data = await res.json();
    if (!res.ok) {
      setFeedback(`Validation error: ${JSON.stringify(data.detail)}`, true);
      return;
    }
    setFeedback(`Saved ./episodes/${data.stem}.json`);
    await loadEpisodes(data.stem);
  });

  btnRender.addEventListener("click", async () => {
    const stem = episodeSelect.value;
    if (!stem) return;
    btnRender.disabled = true;
    const res = await fetch(`/api/render/${encodeURIComponent(stem)}`, { method: "POST" });
    const data = await res.json();
    if (!res.ok) {
      setFeedback(data.detail || "Unable to start render.", true);
      btnRender.disabled = false;
      return;
    }
    healthJob.textContent = `Rendering: ${stem}`;
    setFeedback(`Dispatched Little Employees on '${stem}'.`);
  });

  btnClearLog.addEventListener("click", () => {
    studioLog.innerHTML = "";
  });

  // Boot
  (async () => {
    await Promise.all([loadHealth(), loadEpisodes(), loadExports()]);
    connectSSE();
    // Fallback state refresh in case SSE reconnects
    setInterval(async () => {
      if (!sse || sse.readyState !== EventSource.OPEN) {
        try {
          const res = await fetch("/api/state");
          applySnapshot(await res.json());
        } catch (_) {}
      }
    }, 3000);
  })();
})();
