"use strict";

const STORAGE_KEY = "ecovision_prediction_history";
const MAX_HISTORY_ITEMS = 100;
const VALID_CLASSES = new Set(["cardboard", "glass", "metal", "paper", "plastic", "trash"]);
const VALID_SOURCES = new Set(["upload", "webcam"]);
const ALLOWED_MIME_TYPES = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/webp",
  "image/bmp",
]);
const MAX_FILE_BYTES = 10 * 1024 * 1024;

let inMemoryHistory = [];
let selectedFile = null;
let previewObjectUrl = null;
let isPredicting = false;
let isExplaining = false;
let activeInputMode = "upload";

let webcamStream = null;
let webcamTimerId = null;
let isWebcamRunning = false;
let isWebcamPredicting = false;
let webcamAbortController = null;
let cameraSessionToken = 0;
let lastWebcamHistoryClass = null;
let lastWebcamHistoryTime = 0;
const WEBCAM_HISTORY_COOLDOWN_MS = 10000;

const els = typeof document !== "undefined" ? {
  statusDot: document.getElementById("model-status-dot"),
  statusText: document.getElementById("model-status-text"),
  chipArch: document.getElementById("chip-arch"),
  chipInput: document.getElementById("chip-input"),
  chipThreshold: document.getElementById("chip-threshold"),
  statTotal: document.getElementById("stat-total"),
  statAvgConf: document.getElementById("stat-avg-conf"),
  statTopClass: document.getElementById("stat-top-class"),
  dropZone: document.getElementById("drop-zone"),
  dropPrompt: document.getElementById("drop-zone-prompt"),
  fileInput: document.getElementById("file-input"),
  browseBtn: document.getElementById("browse-btn"),
  previewContainer: document.getElementById("preview-container"),
  imagePreview: document.getElementById("image-preview"),
  previewFilename: document.getElementById("preview-filename"),
  clearImageBtn: document.getElementById("clear-image-btn"),
  uploadError: document.getElementById("upload-error"),
  predictBtn: document.getElementById("predict-btn"),
  predictSpinner: document.getElementById("predict-spinner"),
  predictBtnText: document.getElementById("predict-btn-text"),
  inferenceTimeBadge: document.getElementById("inference-time-badge"),
  resultEmptyState: document.getElementById("result-empty-state"),
  resultContent: document.getElementById("result-content"),
  resultClass: document.getElementById("result-class"),
  resultConfidence: document.getElementById("result-confidence"),
  lowConfWarning: document.getElementById("low-confidence-warning"),
  probabilityBars: document.getElementById("probability-bars"),
  historyEmptyState: document.getElementById("history-empty-state"),
  historyTableWrapper: document.getElementById("history-table-wrapper"),
  historyTbody: document.getElementById("history-tbody"),
  exportCsvBtn: document.getElementById("export-csv-btn"),
  clearHistoryBtn: document.getElementById("clear-history-btn"),
  categoryCards: document.querySelectorAll(".category-card"),
  webcamVideo: document.getElementById("webcam-video"),
  webcamCanvas: document.getElementById("webcam-canvas"),
  webcamPlaceholder: document.getElementById("webcam-placeholder"),
  webcamStatusBadge: document.getElementById("webcam-status-badge"),
  webcamError: document.getElementById("webcam-error"),
  startCameraBtn: document.getElementById("start-camera-btn"),
  stopCameraBtn: document.getElementById("stop-camera-btn"),
  webcamIntervalSelect: document.getElementById("webcam-interval-select"),
  tabUploadBtn: document.getElementById("tab-upload-btn"),
  tabWebcamBtn: document.getElementById("tab-webcam-btn"),
  panelUpload: document.getElementById("panel-upload"),
  panelWebcam: document.getElementById("panel-webcam"),
  gradcamDetails: document.getElementById("gradcam-details"),
  explainBtn: document.getElementById("explain-btn"),
  explainSpinner: document.getElementById("explain-spinner"),
  explainBtnText: document.getElementById("explain-btn-text"),
  gradcamMetaBadge: document.getElementById("gradcam-meta-badge"),
  explainError: document.getElementById("explain-error"),
  explainEmptyState: document.getElementById("explain-empty-state"),
  explainContent: document.getElementById("explain-content"),
  gradcamOriginal: document.getElementById("gradcam-original"),
  gradcamHeatmap: document.getElementById("gradcam-heatmap"),
  gradcamOverlay: document.getElementById("gradcam-overlay"),
  gradcamCaption: document.getElementById("gradcam-caption"),
  perfError: document.getElementById("perf-error"),
  perfContent: document.getElementById("perf-content"),
  perfScopeNote: document.getElementById("perf-scope-note"),
  perfAcc: document.getElementById("perf-acc"),
  perfMacroPrec: document.getElementById("perf-macro-prec"),
  perfMacroRec: document.getElementById("perf-macro-rec"),
  perfMacroF1: document.getElementById("perf-macro-f1"),
  perfWeightedF1: document.getElementById("perf-weighted-f1"),
  perfSamples: document.getElementById("perf-samples"),
  perfSampleSplit: document.getElementById("perf-sample-split"),
  perfPerClassTbody: document.getElementById("perf-per-class-tbody"),
  perfCmTable: document.getElementById("perf-cm-table"),
  infoArch: document.getElementById("info-arch"),
  infoClasses: document.getElementById("info-classes"),
  infoInput: document.getElementById("info-input"),
  infoPrep: document.getElementById("info-prep"),
  infoTrain: document.getElementById("info-train"),
  infoDevice: document.getElementById("info-device"),
  infoExp: document.getElementById("info-exp"),
} : {};

function showUploadError(message) {
  els.uploadError.textContent = message;
  els.uploadError.classList.remove("hidden");
}

function clearUploadError() {
  els.uploadError.textContent = "";
  els.uploadError.classList.add("hidden");
}

function generatePredictionId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `pred_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function formatTimestampDisplay(isoString) {
  const dt = new Date(isoString);
  if (Number.isNaN(dt.getTime())) return String(isoString || "");
  return dt.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function isValidHistoryEntry(entry) {
  if (!entry || typeof entry !== "object" || Array.isArray(entry)) return false;
  if (typeof entry.id !== "string" || !entry.id.trim()) return false;
  if (typeof entry.timestamp !== "string" || Number.isNaN(Date.parse(entry.timestamp))) return false;
  if (!VALID_CLASSES.has(entry.predicted_class)) return false;
  if (!VALID_SOURCES.has(entry.source)) return false;
  const conf = Number(entry.confidence_percent);
  if (!Number.isFinite(conf) || conf < 0 || conf > 100) return false;
  return true;
}

function loadHistory() {
  try {
    if (typeof window === "undefined" || !window.localStorage) {
      return inMemoryHistory.filter(isValidHistoryEntry);
    }
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isValidHistoryEntry).slice(0, MAX_HISTORY_ITEMS);
  } catch (_err) {
    return inMemoryHistory.filter(isValidHistoryEntry);
  }
}

function saveHistory(items) {
  const validItems = items.filter(isValidHistoryEntry).slice(0, MAX_HISTORY_ITEMS);
  inMemoryHistory = validItems;
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(validItems));
    }
  } catch (_err) {
    // Fallback to inMemoryHistory when localStorage is unavailable or full
  }
}

function clearHistoryStorage() {
  inMemoryHistory = [];
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      window.localStorage.removeItem(STORAGE_KEY);
    }
  } catch (_err) {
    // Ignore storage access errors gracefully
  }
}

function escapeCsvCell(value) {
  const str = String(value ?? "");
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

function buildHistoryCsvContent(history) {
  const headers = [
    "id",
    "timestamp",
    "timestamp_local",
    "source",
    "filename",
    "predicted_class",
    "confidence_percent",
    "inference_duration_ms",
  ];
  const lines = [headers.join(",")];
  for (const row of history) {
    if (!isValidHistoryEntry(row)) continue;
    lines.push(
      [
        escapeCsvCell(row.id),
        escapeCsvCell(row.timestamp),
        escapeCsvCell(row.timestamp_display || formatTimestampDisplay(row.timestamp)),
        escapeCsvCell(row.source),
        escapeCsvCell(row.filename || "image"),
        escapeCsvCell(row.predicted_class),
        escapeCsvCell(Number(row.confidence_percent).toFixed(2)),
        escapeCsvCell(Number(row.inference_duration_ms || 0).toFixed(2)),
      ].join(",")
    );
  }
  return lines.join("\n");
}

function updateSessionStats(history) {
  els.statTotal.textContent = String(history.length);
  if (history.length === 0) {
    els.statAvgConf.textContent = "—";
    els.statTopClass.textContent = "—";
    return;
  }
  const sumConf = history.reduce((acc, item) => acc + Number(item.confidence_percent || 0), 0);
  els.statAvgConf.textContent = `${(sumConf / history.length).toFixed(1)}%`;

  const counts = {};
  for (const item of history) {
    const cls = item.predicted_class || "unknown";
    counts[cls] = (counts[cls] || 0) + 1;
  }
  let topClass = "—";
  let topCount = 0;
  for (const [cls, cnt] of Object.entries(counts)) {
    if (cnt > topCount) {
      topCount = cnt;
      topClass = cls;
    }
  }
  els.statTopClass.textContent = topClass;
}

function renderHistory() {
  const history = loadHistory();
  updateSessionStats(history);

  const hasItems = history.length > 0;
  els.exportCsvBtn.disabled = !hasItems;
  els.clearHistoryBtn.disabled = !hasItems;
  els.historyEmptyState.classList.toggle("hidden", hasItems);
  els.historyTableWrapper.classList.toggle("hidden", !hasItems);

  const fragment = document.createDocumentFragment();
  for (const entry of history) {
    const tr = document.createElement("tr");

    const tdTime = document.createElement("td");
    tdTime.textContent = entry.timestamp_display || entry.timestamp || "";

    const tdSource = document.createElement("td");
    tdSource.textContent = entry.source || "upload";

    const tdFile = document.createElement("td");
    tdFile.textContent = entry.filename || "image";

    const tdClass = document.createElement("td");
    const tag = document.createElement("span");
    tag.className = "class-tag";
    tag.textContent = entry.predicted_class || "";
    tdClass.appendChild(tag);

    const tdConf = document.createElement("td");
    tdConf.textContent = `${Number(entry.confidence_percent || 0).toFixed(2)}%`;

    const tdDur = document.createElement("td");
    tdDur.textContent = `${Number(entry.inference_duration_ms || 0).toFixed(1)} ms`;

    tr.append(tdTime, tdSource, tdFile, tdClass, tdConf, tdDur);
    fragment.appendChild(tr);
  }
  els.historyTbody.replaceChildren(fragment);
}

function addHistoryEntry(entry) {
  const history = loadHistory();
  history.unshift(entry);
  saveHistory(history);
  renderHistory();
}

function exportHistoryCsv() {
  const history = loadHistory();
  if (history.length === 0) return;

  const csvContent = buildHistoryCsvContent(history);
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `ecovision_predictions_${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

function clearSelectedFile() {
  selectedFile = null;
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }
  els.fileInput.value = "";
  els.imagePreview.src = "";
  els.previewFilename.textContent = "";
  els.previewContainer.classList.add("hidden");
  els.dropPrompt.classList.remove("hidden");
  els.predictBtn.disabled = true;
  clearUploadError();
  resetGradcamPanel();
  updateExplainButtonState();
}

function handleFileSelection(file) {
  clearUploadError();
  if (!file) return;

  if (file.type && !ALLOWED_MIME_TYPES.has(file.type.toLowerCase())) {
    showUploadError("Unsupported file type. Please select a JPG, PNG, WEBP, or BMP image.");
    return;
  }
  if (file.size === 0) {
    showUploadError("Selected file is empty.");
    return;
  }
  if (file.size > MAX_FILE_BYTES) {
    showUploadError("File exceeds the 10 MB maximum upload limit.");
    return;
  }

  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  selectedFile = file;
  previewObjectUrl = URL.createObjectURL(file);
  els.imagePreview.src = previewObjectUrl;
  els.previewFilename.textContent = file.name;
  els.dropPrompt.classList.add("hidden");
  els.previewContainer.classList.remove("hidden");
  els.predictBtn.disabled = false;
  resetGradcamPanel();
  updateExplainButtonState();
}

function setPredictingState(active) {
  isPredicting = active;
  els.predictBtn.disabled = active || !selectedFile;
  els.clearImageBtn.disabled = active;
  els.predictSpinner.classList.toggle("hidden", !active);
  els.predictBtnText.textContent = active ? "Classifying..." : "Classify Waste Image";
}

function highlightCategoryCard(predictedClass) {
  els.categoryCards.forEach((card) => {
    const matches = card.dataset.category === predictedClass;
    card.classList.toggle("active", matches);
  });
}

function renderPredictionResult(data, filename, options = {}) {
  const { recordHistory = true } = options;
  els.resultEmptyState.classList.add("hidden");
  els.resultContent.classList.remove("hidden");

  els.resultClass.textContent = data.predicted_class || "—";
  els.resultConfidence.textContent = `${Number(data.confidence_percent || 0).toFixed(2)}%`;
  els.inferenceTimeBadge.textContent = `${Number(data.inference_duration_ms || 0).toFixed(1)} ms`;
  highlightCategoryCard(data.predicted_class);

  if (data.low_confidence_warning && data.warning_message) {
    els.lowConfWarning.textContent = data.warning_message;
    els.lowConfWarning.classList.remove("hidden");
  } else {
    els.lowConfWarning.textContent = "";
    els.lowConfWarning.classList.add("hidden");
  }

  const probs = data.probabilities_percent || {};
  const entries = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  const fragment = document.createDocumentFragment();

  for (const [clsName, pct] of entries) {
    const row = document.createElement("div");
    row.className = "prob-row";

    const label = document.createElement("span");
    label.className = "prob-label";
    label.textContent = clsName;

    const track = document.createElement("div");
    track.className = "prob-track";

    const fill = document.createElement("div");
    fill.className = clsName === data.predicted_class ? "prob-fill top" : "prob-fill";
    fill.style.width = `${Math.max(0, Math.min(100, Number(pct)))}%`;
    track.appendChild(fill);

    const val = document.createElement("span");
    val.className = "prob-value";
    val.textContent = `${Number(pct).toFixed(2)}%`;

    row.append(label, track, val);
    fragment.appendChild(row);
  }
  els.probabilityBars.replaceChildren(fragment);

  if (recordHistory) {
    const now = new Date();
    const iso = now.toISOString();
    addHistoryEntry({
      id: generatePredictionId(),
      timestamp: iso,
      timestamp_display: formatTimestampDisplay(iso),
      source: data.source || "upload",
      filename: filename || "uploaded-image",
      predicted_class: data.predicted_class,
      confidence_percent: Number(data.confidence_percent || 0),
      inference_duration_ms: Number(data.inference_duration_ms || 0),
    });
  }
}

async function submitPrediction() {
  if (isPredicting || !selectedFile) return;
  clearUploadError();
  setPredictingState(true);

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();
    if (!response.ok || payload.status === "error") {
      showUploadError(payload.message || "Prediction failed. Please try another image.");
      return;
    }
    renderPredictionResult(payload, selectedFile.name);
  } catch (_err) {
    showUploadError("Network error while contacting the classification API.");
  } finally {
    setPredictingState(false);
  }
}

async function checkModelHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (response.ok && data.model_loaded) {
      els.statusDot.classList.add("online");
      els.statusDot.classList.remove("offline");
      els.statusText.textContent = "Model Ready";
      els.chipArch.textContent = `Architecture: ${data.architecture || "resnet18"}`;
      els.chipInput.textContent = `Input: ${data.image_size || 224}×${data.image_size || 224}`;
      els.chipThreshold.textContent = `Warning Threshold: ${data.confidence_threshold_percent || 50}%`;
    } else {
      els.statusDot.classList.add("offline");
      els.statusText.textContent = "Model Unavailable";
    }
  } catch (_err) {
    els.statusDot.classList.add("offline");
    els.statusText.textContent = "API Offline";
  }
}

function renderModelPerformance(data) {
  if (!els.perfContent) return;
  const ov = data.overall || {};
  els.perfScopeNote.textContent =
    data.evaluation_scope || "Held-out TrashNet test set (not live webcam accuracy)";
  els.perfAcc.textContent = `${Number(ov.test_accuracy_percent || 0).toFixed(2)}%`;
  els.perfMacroPrec.textContent = `${Number(ov.macro_precision_percent || 0).toFixed(2)}%`;
  els.perfMacroRec.textContent = `${Number(ov.macro_recall_percent || 0).toFixed(2)}%`;
  els.perfMacroF1.textContent = `${Number(ov.macro_f1_percent || 0).toFixed(2)}%`;
  els.perfWeightedF1.textContent = `${Number(ov.weighted_f1_percent || 0).toFixed(2)}%`;
  els.perfSamples.textContent = String(ov.total_samples ?? "—");
  els.perfSampleSplit.textContent = `${ov.correct_predictions ?? 0} correct • ${
    ov.misclassified_predictions ?? 0
  } misclassified`;

  // Per-class table
  const perClassFrag = document.createDocumentFragment();
  for (const row of data.per_class || []) {
    const tr = document.createElement("tr");

    const tdName = document.createElement("td");
    const tag = document.createElement("span");
    tag.className = "class-tag";
    tag.textContent = row.class_name;
    tdName.appendChild(tag);

    const tdPrec = document.createElement("td");
    tdPrec.textContent = `${Number(row.precision_percent).toFixed(2)}%`;

    const tdRec = document.createElement("td");
    tdRec.textContent = `${Number(row.recall_percent).toFixed(2)}%`;

    const tdF1 = document.createElement("td");
    const f1Wrap = document.createElement("div");
    f1Wrap.className = "perf-f1-cell";
    const f1Val = document.createElement("span");
    f1Val.textContent = `${Number(row.f1_percent).toFixed(2)}%`;
    const track = document.createElement("div");
    track.className = "perf-mini-track";
    const fill = document.createElement("div");
    fill.className = "perf-mini-fill";
    fill.style.width = `${Math.max(0, Math.min(100, Number(row.f1_percent)))}%`;
    track.appendChild(fill);
    f1Wrap.append(f1Val, track);
    tdF1.appendChild(f1Wrap);

    const tdSup = document.createElement("td");
    tdSup.textContent = String(row.support);

    tr.append(tdName, tdPrec, tdRec, tdF1, tdSup);
    perClassFrag.appendChild(tr);
  }
  els.perfPerClassTbody.replaceChildren(perClassFrag);

  // Confusion matrix table
  const cm = data.confusion_matrix || {};
  const labels = cm.labels || [];
  const matrix = cm.matrix || [];
  const cmFrag = document.createDocumentFragment();

  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  const cornerTh = document.createElement("th");
  cornerTh.scope = "col";
  cornerTh.textContent = "Actual \\ Pred";
  headRow.appendChild(cornerTh);
  for (const predLabel of labels) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = predLabel;
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  cmFrag.appendChild(thead);

  const tbody = document.createElement("tbody");
  matrix.forEach((rowVals, rIdx) => {
    const tr = document.createElement("tr");
    const rowHeader = document.createElement("th");
    rowHeader.scope = "row";
    rowHeader.className = "cm-row-header";
    rowHeader.textContent = labels[rIdx] || "";
    tr.appendChild(rowHeader);

    const rowTotal = rowVals.reduce((acc, v) => acc + Number(v), 0) || 1;
    rowVals.forEach((val, cIdx) => {
      const td = document.createElement("td");
      td.className = "cm-cell";
      td.textContent = String(val);
      const ratio = Number(val) / rowTotal;
      td.title = `Actual: ${labels[rIdx]}, Predicted: ${labels[cIdx]} — ${val} sample(s)`;
      if (val > 0) {
        const alpha = (0.12 + ratio * 0.78).toFixed(2);
        td.style.backgroundColor = `rgba(23, 59, 87, ${alpha})`;
        td.style.color = ratio > 0.55 ? "#ffffff" : "#1E293B";
      } else {
        td.style.backgroundColor = "#ffffff";
        td.style.color = "#94A3B8";
      }
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  cmFrag.appendChild(tbody);
  els.perfCmTable.replaceChildren(cmFrag);

  // Model info
  const info = data.model_info || {};
  els.infoArch.textContent = info.architecture || "—";
  els.infoClasses.textContent = String(info.num_classes ?? "—");
  els.infoInput.textContent = info.input_size || "—";
  els.infoPrep.textContent = info.preprocessing || "—";
  els.infoTrain.textContent = info.training_approach || "—";
  els.infoDevice.textContent = info.inference_device || "—";
  els.infoExp.textContent = info.selected_experiment || "—";
}

async function loadModelPerformance() {
  if (!els.perfContent) return;
  try {
    const response = await fetch("/api/model-performance");
    const data = await response.json();
    if (!response.ok || data.status === "error") {
      els.perfError.textContent =
        data.message || "Model evaluation metrics are currently unavailable.";
      els.perfError.classList.remove("hidden");
      els.perfContent.classList.add("hidden");
      return;
    }
    els.perfError.classList.add("hidden");
    els.perfContent.classList.remove("hidden");
    renderModelPerformance(data);
  } catch (_err) {
    els.perfError.textContent = "Unable to load model performance metrics from the API.";
    els.perfError.classList.remove("hidden");
    els.perfContent.classList.add("hidden");
  }
}

function showWebcamError(message) {
  els.webcamError.textContent = message;
  els.webcamError.classList.remove("hidden");
}

function clearWebcamError() {
  els.webcamError.textContent = "";
  els.webcamError.classList.add("hidden");
}

function setWebcamStatus(text) {
  els.webcamStatusBadge.textContent = text;
}

function shouldRecordWebcamHistory(predictedClass) {
  const nowMs = Date.now();
  if (
    predictedClass !== lastWebcamHistoryClass ||
    nowMs - lastWebcamHistoryTime >= WEBCAM_HISTORY_COOLDOWN_MS
  ) {
    lastWebcamHistoryClass = predictedClass;
    lastWebcamHistoryTime = nowMs;
    return true;
  }
  return false;
}

function stopCamera(statusText = "Camera Inactive") {
  cameraSessionToken += 1;
  isWebcamRunning = false;
  if (webcamTimerId !== null) {
    clearInterval(webcamTimerId);
    webcamTimerId = null;
  }
  if (webcamAbortController) {
    webcamAbortController.abort();
    webcamAbortController = null;
  }
  isWebcamPredicting = false;

  if (webcamStream) {
    webcamStream.getTracks().forEach((track) => track.stop());
    webcamStream = null;
  }

  els.webcamVideo.srcObject = null;
  els.webcamVideo.classList.add("hidden");
  els.webcamPlaceholder.classList.remove("hidden");
  els.startCameraBtn.disabled = false;
  els.stopCameraBtn.disabled = true;
  setWebcamStatus(statusText);
  updateExplainButtonState();
}

async function captureAndPredictFrame() {
  if (!isWebcamRunning || isWebcamPredicting) return;
  if (!els.webcamVideo.videoWidth || !els.webcamVideo.videoHeight) return;

  isWebcamPredicting = true;
  webcamAbortController = new AbortController();

  try {
    const canvas = els.webcamCanvas;
    canvas.width = els.webcamVideo.videoWidth;
    canvas.height = els.webcamVideo.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("Unable to initialize 2D canvas context.");
    }
    ctx.drawImage(els.webcamVideo, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.85);

    const response = await fetch("/api/predict/webcam", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl }),
      signal: webcamAbortController.signal,
    });
    const payload = await response.json();
    if (!isWebcamRunning) return;

    if (!response.ok || payload.status === "error") {
      showWebcamError(payload.message || "Webcam classification failed.");
      return;
    }

    clearWebcamError();
    const recordHistory = shouldRecordWebcamHistory(payload.predicted_class);
    renderPredictionResult(payload, "live-webcam", { recordHistory });
  } catch (err) {
    if (err && err.name === "AbortError") return;
    if (isWebcamRunning) {
      showWebcamError("Error sending webcam frame to classification API.");
    }
  } finally {
    isWebcamPredicting = false;
    webcamAbortController = null;
  }
}

function startWebcamTimer() {
  if (webcamTimerId !== null) {
    clearInterval(webcamTimerId);
  }
  const intervalMs = Number(els.webcamIntervalSelect.value || 1800);
  webcamTimerId = setInterval(captureAndPredictFrame, intervalMs);
}

async function startCamera() {
  clearWebcamError();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setWebcamStatus("Unsupported Browser");
    showWebcamError("Your browser does not support camera access via getUserMedia.");
    return;
  }

  const myToken = ++cameraSessionToken;
  els.startCameraBtn.disabled = true;
  setWebcamStatus("Starting Camera...");

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
      audio: false,
    });

    if (myToken !== cameraSessionToken) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    webcamStream = stream;

    webcamStream.getVideoTracks().forEach((track) => {
      track.addEventListener("ended", () => {
        stopCamera("Camera Disconnected");
        showWebcamError("Camera connection was lost or disconnected.");
      });
    });

    els.webcamVideo.srcObject = webcamStream;
    await els.webcamVideo.play();
    els.webcamVideo.classList.remove("hidden");
    els.webcamPlaceholder.classList.add("hidden");
    els.stopCameraBtn.disabled = false;
    isWebcamRunning = true;
    lastWebcamHistoryClass = null;
    lastWebcamHistoryTime = 0;
    setWebcamStatus("Live");
    updateExplainButtonState();

    captureAndPredictFrame();
    startWebcamTimer();
  } catch (err) {
    stopCamera("Camera Unavailable");
    const name = err && err.name ? err.name : "";
    if (name === "NotAllowedError" || name === "PermissionDeniedError") {
      setWebcamStatus("Permission Denied");
      showWebcamError("Camera permission was denied. Allow camera access in browser settings and retry.");
    } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
      setWebcamStatus("No Camera Found");
      showWebcamError("No webcam device was detected on this system.");
    } else if (name === "NotReadableError" || name === "TrackStartError") {
      setWebcamStatus("Camera Busy");
      showWebcamError("Camera is already in use by another application.");
    } else {
      showWebcamError("Unable to access the webcam.");
    }
  }
}

function showExplainError(message) {
  els.explainError.textContent = message;
  els.explainError.classList.remove("hidden");
}

function clearExplainError() {
  els.explainError.textContent = "";
  els.explainError.classList.add("hidden");
}

function resetGradcamPanel() {
  clearExplainError();
  els.gradcamOriginal.src = "";
  els.gradcamHeatmap.src = "";
  els.gradcamOverlay.src = "";
  els.gradcamCaption.textContent = "";
  els.gradcamMetaBadge.textContent = "";
  els.explainContent.classList.add("hidden");
  els.explainEmptyState.classList.remove("hidden");
}

function updateExplainButtonState() {
  if (!els.explainBtn) return;
  const hasInput =
    activeInputMode === "upload" ? Boolean(selectedFile) : isWebcamRunning;
  els.explainBtn.disabled = isExplaining || !hasInput;
}

function setExplainingState(active) {
  isExplaining = active;
  if (els.explainSpinner) els.explainSpinner.classList.toggle("hidden", !active);
  if (els.explainBtnText) {
    els.explainBtnText.textContent = active
      ? "Generating Explanation..."
      : "Generate Grad-CAM Explanation";
  }
  updateExplainButtonState();
}

function renderGradcamExplanation(payload) {
  const cam = payload.gradcam || {};
  els.explainEmptyState.classList.add("hidden");
  els.explainContent.classList.remove("hidden");

  els.gradcamOriginal.src = cam.original_image || "";
  els.gradcamHeatmap.src = cam.heatmap_image || "";
  els.gradcamOverlay.src = cam.overlay_image || "";
  els.gradcamMetaBadge.textContent = `${cam.target_layer || "layer4"} • ${Number(
    cam.explanation_duration_ms || payload.inference_duration_ms || 0
  ).toFixed(1)} ms`;
  els.gradcamCaption.textContent = `Highlighted regions indicate image areas that contributed most to the model's prediction for "${
    payload.predicted_class
  }" (${Number(payload.confidence_percent || 0).toFixed(
    2
  )}%). Warmer colors represent stronger activation.`;
}

async function requestGradcamExplanation() {
  if (isExplaining) return;
  clearExplainError();

  if (activeInputMode === "upload") {
    if (!selectedFile) {
      showExplainError("Select an image first to generate a Grad-CAM explanation.");
      return;
    }
    setExplainingState(true);
    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      const response = await fetch("/api/explain", { method: "POST", body: formData });
      const payload = await response.json();
      if (!response.ok || payload.status === "error") {
        showExplainError(payload.message || "Failed to generate Grad-CAM explanation.");
        return;
      }
      renderPredictionResult(payload, selectedFile.name, { recordHistory: false });
      renderGradcamExplanation(payload);
    } catch (_err) {
      showExplainError("Network error while requesting Grad-CAM explanation.");
    } finally {
      setExplainingState(false);
    }
    return;
  }

  if (!isWebcamRunning || !els.webcamVideo.videoWidth || !els.webcamVideo.videoHeight) {
    showExplainError("Start the webcam first to explain a live frame.");
    return;
  }

  setExplainingState(true);
  try {
    const canvas = els.webcamCanvas;
    canvas.width = els.webcamVideo.videoWidth;
    canvas.height = els.webcamVideo.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas context unavailable.");
    ctx.drawImage(els.webcamVideo, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.85);

    const response = await fetch("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl }),
    });
    const payload = await response.json();
    if (!response.ok || payload.status === "error") {
      showExplainError(payload.message || "Failed to generate webcam Grad-CAM explanation.");
      return;
    }
    renderPredictionResult(payload, "live-webcam", { recordHistory: false });
    renderGradcamExplanation(payload);
  } catch (_err) {
    showExplainError("Network error while requesting webcam Grad-CAM explanation.");
  } finally {
    setExplainingState(false);
  }
}

function switchInputMode(mode) {
  const isUpload = mode === "upload";
  activeInputMode = isUpload ? "upload" : "webcam";
  els.tabUploadBtn.classList.toggle("active", isUpload);
  els.tabWebcamBtn.classList.toggle("active", !isUpload);
  els.tabUploadBtn.setAttribute("aria-selected", String(isUpload));
  els.tabWebcamBtn.setAttribute("aria-selected", String(!isUpload));
  els.panelUpload.classList.toggle("hidden", !isUpload);
  els.panelWebcam.classList.toggle("hidden", isUpload);

  if (isUpload && isWebcamRunning) {
    stopCamera("Camera Stopped");
  }
  updateExplainButtonState();
}

function bindEvents() {
  els.tabUploadBtn.addEventListener("click", () => switchInputMode("upload"));
  els.tabWebcamBtn.addEventListener("click", () => switchInputMode("webcam"));
  if (els.explainBtn) {
    els.explainBtn.addEventListener("click", requestGradcamExplanation);
  }
  els.browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    els.fileInput.click();
  });

  els.dropZone.addEventListener("click", (e) => {
    if (e.target === els.clearImageBtn) return;
    els.fileInput.click();
  });

  els.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });

  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files && els.fileInput.files[0];
    if (file) handleFileSelection(file);
  });

  els.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropZone.classList.add("drag-over");
  });

  els.dropZone.addEventListener("dragleave", () => {
    els.dropZone.classList.remove("drag-over");
  });

  els.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropZone.classList.remove("drag-over");
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) handleFileSelection(file);
  });

  els.clearImageBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    clearSelectedFile();
  });

  els.predictBtn.addEventListener("click", submitPrediction);
  els.exportCsvBtn.addEventListener("click", exportHistoryCsv);
  els.clearHistoryBtn.addEventListener("click", () => {
    const history = loadHistory();
    if (history.length === 0) return;
    const confirmed = window.confirm(
      `Clear all ${history.length} prediction history record(s)? This cannot be undone.`
    );
    if (!confirmed) return;
    clearHistoryStorage();
    renderHistory();
  });

  els.startCameraBtn.addEventListener("click", startCamera);
  els.stopCameraBtn.addEventListener("click", () => stopCamera("Camera Stopped"));
  els.webcamIntervalSelect.addEventListener("change", () => {
    if (isWebcamRunning) {
      startWebcamTimer();
    }
  });

  window.addEventListener("beforeunload", () => stopCamera("Camera Stopped"));
  window.addEventListener("pagehide", () => stopCamera("Camera Stopped"));
}

if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    renderHistory();
    checkModelHealth();
    loadModelPerformance();
  });
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    STORAGE_KEY,
    generatePredictionId,
    formatTimestampDisplay,
    isValidHistoryEntry,
    loadHistory,
    saveHistory,
    clearHistoryStorage,
    escapeCsvCell,
    buildHistoryCsvContent,
    shouldRecordWebcamHistory,
  };
}
