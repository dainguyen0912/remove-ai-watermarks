const state = {
  config: null,
  files: [],
  queue: [],
  running: false,
  setupRunning: false,
  diagnostics: [],
  totalProgress: 0,
  applyingPreset: false,
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

function api() {
  return window.pywebview && window.pywebview.api;
}

function setText(selector, value) {
  const element = $(selector);
  if (element) element.textContent = value;
}

function setStatus(element, kind, text) {
  element.className = `status-pill ${kind}`;
  element.textContent = text;
  element.title = text;
}

function appendLog(line) {
  const log = $("#logOutput");
  if (!log) return;
  const text = line == null ? "" : String(line);
  log.textContent += `${text}\n`;
  log.scrollTop = log.scrollHeight;
}

function formatBytes(value) {
  const size = Number(value || 0);
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / 1024 / 1024).toFixed(1)} MB`;
}

function clampPercent(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 0;
  return Math.max(0, Math.min(100, number));
}

function collectConfig() {
  const config = {
    outputPath: $("#outputPath").value.trim(),
    hfToken: $("#hfToken").value.trim(),
    mode: $(".segmented button.active")?.dataset.mode || "visible",
    recursive: $("#recursive").checked,
    options: {
      speedPreset: $("#speedPreset").value,
      maxResolution: Number($("#maxResolution").value || 0),
      steps: Number($("#steps").value || 30),
      humanize: Number($("#humanize").value || 0),
      pipeline: $("#pipeline").value,
      device: $("#device").value,
    },
  };
  state.config = config;
  return config;
}

function applyConfig(config) {
  state.config = config;
  $("#outputPath").value = config.outputPath || "";
  $("#hfToken").value = config.hfToken || "";
  $("#recursive").checked = Boolean(config.recursive);

  const options = config.options || {};
  $("#speedPreset").value = options.speedPreset || "custom";
  $("#maxResolution").value = options.maxResolution ?? 0;
  $("#steps").value = options.steps ?? 30;
  $("#humanize").value = options.humanize ?? 0;
  $("#pipeline").value = options.pipeline || "sdxl";
  $("#device").value = options.device || "auto";
  setMode(config.mode || "visible", false);
}

async function persistConfig() {
  if (!api()) return;
  try {
    await api().save_config(collectConfig());
  } catch (error) {
    appendLog(`Could not save config: ${error}`);
  }
}

function setMode(mode, save = true) {
  $$("#modeTabs button").forEach((button) => {
    button.classList.toggle("active", button.dataset.mode === mode);
  });
  const diffusionEnabled = mode === "invisible" || mode === "all";
  $("#diffusionOptions").classList.toggle("disabled", !diffusionEnabled);
  if (save) persistConfig();
}

function renderSetup(diagnostics) {
  state.diagnostics = Array.isArray(diagnostics) ? diagnostics : [];
  const list = $("#setupList");
  list.innerHTML = "";

  const severe = state.diagnostics.filter((item) => item.status === "missing");
  const warnings = state.diagnostics.filter((item) => item.status === "warning");
  if (severe.length) {
    setStatus($("#systemStatus"), "error", `${severe.length} setup item(s) missing`);
  } else if (warnings.length) {
    setStatus($("#systemStatus"), "warning", `${warnings.length} warning(s)`);
  } else {
    setStatus($("#systemStatus"), "ok", "System ready");
  }

  for (const item of state.diagnostics) {
    const row = document.createElement("div");
    row.className = `setup-row ${item.status || "warning"}`;

    const left = document.createElement("div");
    left.className = "setup-copy";
    const title = document.createElement("div");
    title.className = "setup-title";
    title.textContent = item.title || item.id || "Check";
    const message = document.createElement("div");
    message.className = "setup-message";
    message.textContent = item.message || "";
    left.append(title, message);

    const right = document.createElement("div");
    right.className = "setup-actions";
    const badge = document.createElement("span");
    badge.className = `badge ${item.status || "warning"}`;
    badge.textContent = item.status || "warning";
    right.appendChild(badge);

    if (item.action && item.actionLabel) {
      const button = document.createElement("button");
      button.className = "secondary-button setup-button";
      button.textContent = item.actionLabel;
      button.disabled = state.running || state.setupRunning;
      button.addEventListener("click", () => runSetupAction(item.action));
      right.appendChild(button);
    }

    row.append(left, right);
    list.appendChild(row);
  }
}

function renderFiles() {
  const list = $("#fileList");
  const count = state.files.length;
  setText("#inputSummary", count ? `${count} image(s) selected` : "No images selected");
  list.innerHTML = "";

  if (!count) {
    const row = document.createElement("div");
    row.className = "file-row";
    row.innerHTML = `<div><div class="file-name">Queue is empty</div><div class="file-path">Choose images or a folder to start</div></div><span class="file-size">0 B</span>`;
    list.appendChild(row);
    return;
  }

  const visible = state.files.slice(0, 160);
  for (const file of visible) {
    const row = document.createElement("div");
    row.className = "file-row";
    row.title = file.path;
    const left = document.createElement("div");
    left.innerHTML = `<div class="file-name"></div><div class="file-path"></div>`;
    left.querySelector(".file-name").textContent = file.name;
    left.querySelector(".file-path").textContent = file.folder || file.path;
    const size = document.createElement("span");
    size.className = "file-size";
    size.textContent = formatBytes(file.size);
    row.append(left, size);
    list.appendChild(row);
  }

  if (count > visible.length) {
    const row = document.createElement("div");
    row.className = "file-row";
    row.innerHTML = `<div><div class="file-name">+ ${count - visible.length} files</div><div class="file-path">Remaining files are included in the batch</div></div><span class="file-size"></span>`;
    list.appendChild(row);
  }
}

function renderQueue() {
  const body = $("#queueBody");
  body.innerHTML = "";
  setText("#queueTotals", `${state.queue.length} files`);

  for (const [index, item] of state.queue.entries()) {
    const tr = document.createElement("tr");
    const fileCell = document.createElement("td");
    const statusCell = document.createElement("td");
    const outputCell = document.createElement("td");

    fileCell.innerHTML = `<span class="cell-clip"></span>`;
    fileCell.querySelector("span").textContent = item.name || item.path;
    fileCell.title = item.path || "";

    const badge = document.createElement("span");
    badge.className = `badge ${item.status || "pending"}`;
    badge.textContent = statusLabel(item.status || "pending");
    statusCell.appendChild(badge);
    if (item.message) {
      const detail = document.createElement("div");
      detail.className = "file-path";
      detail.textContent = item.message;
      detail.title = item.message;
      statusCell.appendChild(detail);
    }

    const fileProgress = clampPercent(item.progress ?? (item.status === "success" || item.status === "partial" ? 100 : 0));
    const progressWrap = document.createElement("div");
    progressWrap.className = "mini-progress";
    progressWrap.title = item.phase || item.message || `${Math.round(fileProgress)}%`;
    progressWrap.innerHTML = `<div class="mini-progress-meta"><span></span><span></span></div><div class="mini-progress-track"><div class="mini-progress-fill"></div></div>`;
    progressWrap.querySelector(".mini-progress-meta span:first-child").textContent = item.phase || statusLabel(item.status || "pending");
    progressWrap.querySelector(".mini-progress-meta span:last-child").textContent = `${Math.round(fileProgress)}%`;
    progressWrap.querySelector(".mini-progress-fill").style.width = `${fileProgress}%`;
    statusCell.appendChild(progressWrap);

    outputCell.innerHTML = `<span class="cell-clip"></span>`;
    outputCell.querySelector("span").textContent = item.output || "";
    outputCell.title = item.output || "";

    tr.dataset.index = String(index);
    tr.append(fileCell, statusCell, outputCell);
    body.appendChild(tr);
  }
}

function statusLabel(status) {
  return {
    pending: "Pending",
    running: "Running",
    success: "Done",
    partial: "Partial",
    failed: "Error",
    cancelled: "Canceled",
  }[status] || status;
}

function setProgress(done, total, totalPercent = null, phase = "") {
  const safeTotal = Number(total || 0);
  const safeDone = Number(done || 0);
  const explicit = totalPercent === null || totalPercent === undefined ? NaN : Number(totalPercent);
  let percent = Number.isFinite(explicit) ? clampPercent(explicit) : (safeTotal ? clampPercent((safeDone / safeTotal) * 100) : 0);
  percent = Math.max(percent, state.totalProgress || 0);
  state.totalProgress = percent;
  const label = phase ? `Total ${Math.min(safeDone, safeTotal)} / ${safeTotal} - ${phase}` : `Total ${Math.min(safeDone, safeTotal)} / ${safeTotal}`;
  setText("#progressLabel", label);
  setText("#progressPercent", `${percent}%`);
  $("#progressFill").style.width = `${percent}%`;
}

function applySpeedPreset(preset, save = true) {
  const presets = {
    fast: { pipeline: "sdxl", maxResolution: 1536, steps: 30, device: "auto" },
    balanced: { pipeline: "controlnet", maxResolution: 1536, steps: 40, device: "auto" },
    quality: { pipeline: "controlnet", maxResolution: 0, steps: 50, device: "auto" },
  };
  if (!presets[preset]) return;
  state.applyingPreset = true;
  $("#speedPreset").value = preset;
  $("#pipeline").value = presets[preset].pipeline;
  $("#maxResolution").value = presets[preset].maxResolution;
  $("#steps").value = presets[preset].steps;
  $("#device").value = presets[preset].device;
  state.applyingPreset = false;
  if (save) persistConfig();
}

function markCustomPreset() {
  if (state.applyingPreset) return;
  $("#speedPreset").value = "custom";
}

function setRunning(running) {
  state.running = running;
  $("#startJob").disabled = running || state.setupRunning;
  $("#cancelJob").disabled = !running && !state.setupRunning;
  setStatus($("#jobStatus"), running ? "running" : "idle", running ? "Running" : "Ready");
  renderSetup(state.diagnostics);
}

function setSetupRunning(running) {
  state.setupRunning = running;
  $("#startJob").disabled = running || state.running;
  $("#cancelJob").disabled = !running && !state.running;
  $("#refreshSetup").disabled = running;
  setStatus($("#jobStatus"), running ? "running" : "idle", running ? "Setup running" : "Ready");
  renderSetup(state.diagnostics);
}

function addFiles(files, replace = false) {
  const incoming = Array.isArray(files) ? files : [];
  const map = new Map();
  if (!replace) {
    for (const file of state.files) map.set(file.path, file);
  }
  for (const file of incoming) map.set(file.path, file);
  state.files = Array.from(map.values());
  renderFiles();
}

function handleNativeEvent(event) {
  const { type, payload = {} } = event || {};
  if (type === "job-started") {
    setRunning(true);
    state.totalProgress = 0;
    setProgress(0, state.files.length, 0, "Starting");
  }
  if (type === "setup-started") {
    setSetupRunning(true);
  }
  if (type === "setup-finished") {
    setSetupRunning(false);
    if (payload.diagnostics) renderSetup(payload.diagnostics);
    if (!payload.ok && payload.error) appendLog(`SETUP ERROR: ${payload.error}`);
  }
  if (type === "queue") {
    state.queue = (payload.files || []).map((file) => ({
      ...file,
      status: "pending",
      message: "Pending",
      phase: "Pending",
      progress: 0,
    }));
    renderQueue();
  }
  if (type === "file-status") {
    const item = state.queue[payload.index];
    if (item) {
      item.status = payload.status;
      item.message = payload.message || "";
      item.phase = payload.message || item.phase || "";
      if (payload.status === "success" || payload.status === "partial") item.progress = 100;
      item.output = payload.output || item.output || "";
      renderQueue();
    }
  }
  if (type === "progress") {
    const item = state.queue[payload.index];
    if (item) {
      item.progress = Math.max(clampPercent(payload.filePercent ?? item.progress ?? 0), clampPercent(item.progress ?? 0));
      item.phase = payload.phase || item.phase || "";
      if (item.status === "running") item.message = item.phase;
      renderQueue();
    }
    setProgress(payload.done, payload.total, payload.totalPercent ?? payload.percent, payload.phase || "");
  }
  if (type === "log") {
    appendLog(payload.line || "");
  }
  if (type === "job-error") {
    appendLog(`ERROR: ${payload.message}`);
    setRunning(false);
    setStatus($("#jobStatus"), "error", "Job error");
  }
  if (type === "job-finished") {
    setRunning(false);
    const totals = payload.totals || {};
    const failed = Number(totals.failed || 0);
    const partial = Number(totals.partial || 0);
    if (payload.cancelled) {
      setStatus($("#jobStatus"), "warning", "Canceled");
    } else if (failed || partial) {
      setStatus($("#jobStatus"), "warning", `Done with ${failed} errors, ${partial} partial`);
    } else {
      setStatus($("#jobStatus"), "ok", "Finished");
    }
  }
}

async function chooseOutput() {
  const result = await api().choose_output_folder();
  if (!result.ok) return;
  $("#outputPath").value = result.path;
  await persistConfig();
}

async function saveToken() {
  await persistConfig();
  appendLog($("#hfToken").value.trim() ? "HF token saved for this app." : "HF token is empty.");
  await refreshSetup();
}

async function clearToken() {
  $("#hfToken").value = "";
  await persistConfig();
  appendLog("HF token cleared.");
  await refreshSetup();
}

async function chooseFiles() {
  const result = await api().choose_files();
  if (!result.ok) return;
  addFiles(result.files, false);
  if (result.skipped) appendLog(`Skipped ${result.skipped} unsupported file(s).`);
}

async function chooseFolder() {
  const result = await api().choose_input_folder($("#recursive").checked);
  if (!result.ok) return;
  addFiles(result.files, true);
  appendLog(`Selected folder: ${result.folder}`);
  appendLog(`Found ${result.count} supported image(s).`);
}

async function refreshSetup() {
  try {
    const result = await api().get_initial_state();
    if (result.ok) {
      applyConfig(result.config);
      renderSetup(result.diagnostics);
    }
  } catch (error) {
    setStatus($("#systemStatus"), "error", `Setup check failed: ${error}`);
  }
}

async function runSetupAction(action) {
  const result = await api().run_setup_action(action);
  if (!result.ok) {
    appendLog(result.error || "Could not start setup action.");
    setStatus($("#jobStatus"), "error", result.error || "Setup error");
  }
}

async function startJob() {
  if (!state.files.length) {
    setStatus($("#jobStatus"), "warning", "No images selected");
    return;
  }
  $("#queueBody").innerHTML = "";
  state.queue = [];
  state.totalProgress = 0;
  setProgress(0, state.files.length, 0, "Ready");
  const config = collectConfig();
  const payload = {
    config,
    mode: config.mode,
    files: state.files,
  };
  const result = await api().start_job(payload);
  if (!result.ok) {
    setStatus($("#jobStatus"), "error", result.error || "Could not start job");
    appendLog(result.error || "Could not start job");
  }
}

function bindEvents() {
  $("#chooseOutput").addEventListener("click", chooseOutput);
  $("#saveToken").addEventListener("click", saveToken);
  $("#clearToken").addEventListener("click", clearToken);
  $("#chooseFiles").addEventListener("click", chooseFiles);
  $("#chooseFolder").addEventListener("click", chooseFolder);
  $("#refreshSetup").addEventListener("click", refreshSetup);
  $("#clearFiles").addEventListener("click", () => {
    state.files = [];
    state.queue = [];
    state.totalProgress = 0;
    renderFiles();
    renderQueue();
    setProgress(0, 0, 0, "");
  });
  $("#openOutput").addEventListener("click", async () => {
    const result = await api().open_output_folder($("#outputPath").value.trim());
    if (!result.ok) appendLog(result.error || "Cannot open output folder.");
  });
  $("#startJob").addEventListener("click", startJob);
  $("#cancelJob").addEventListener("click", async () => {
    await api().cancel_job();
    setStatus($("#jobStatus"), "warning", "Canceling");
  });
  $("#clearLog").addEventListener("click", () => {
    $("#logOutput").textContent = "";
  });
  $("#outputPath").addEventListener("change", persistConfig);
  $("#hfToken").addEventListener("change", persistConfig);
  $("#recursive").addEventListener("change", persistConfig);
  $("#speedPreset").addEventListener("change", () => {
    const preset = $("#speedPreset").value;
    if (preset === "custom") {
      persistConfig();
    } else {
      applySpeedPreset(preset);
    }
  });
  $("#pipeline").addEventListener("change", () => {
    markCustomPreset();
    persistConfig();
  });
  $("#device").addEventListener("change", () => {
    markCustomPreset();
    persistConfig();
  });
  $("#maxResolution").addEventListener("change", () => {
    markCustomPreset();
    persistConfig();
  });
  $("#steps").addEventListener("change", () => {
    markCustomPreset();
    persistConfig();
  });
  $("#humanize").addEventListener("change", persistConfig);
  $$("#modeTabs button").forEach((button) => {
    button.addEventListener("click", () => setMode(button.dataset.mode));
  });
  window.addEventListener("native-event", (event) => handleNativeEvent(event.detail));
}

async function init() {
  bindEvents();
  renderFiles();
  renderQueue();
  renderSetup([]);
  setProgress(0, 0, 0, "");

  if (!api()) {
    setStatus($("#systemStatus"), "error", "Desktop backend is not ready");
    return;
  }

  try {
    const initial = await api().get_initial_state();
    if (initial.ok) {
      applyConfig(initial.config);
      renderSetup(initial.diagnostics);
    }
  } catch (error) {
    setStatus($("#systemStatus"), "error", `Could not load config: ${error}`);
  }
}

window.addEventListener("pywebviewready", init);
