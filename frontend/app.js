const state = {
  metadata: null,
  lastBatchResults: null,
};

const LIGHT_BG_COLORS = new Set(["#FFDE33", "#FF9933"]);
const GAUGE_ARC_LENGTH = 282.74;

document.addEventListener("DOMContentLoaded", () => {
  initDashboard();
  bindEvents();
});

async function initDashboard() {
  await checkApiHealth();
  await loadMetadata();
}

function bindEvents() {
  const tabCity = document.getElementById("tab-city");
  const tabManual = document.getElementById("tab-manual");
  const cityForm = document.getElementById("city-form");
  const stateSelect = document.getElementById("input-state");
  const predictForm = document.getElementById("predict-form");
  const batchForm = document.getElementById("batch-form");
  const sampleBtn = document.getElementById("download-sample-btn");
  const downloadResultsBtn = document.getElementById("download-results-btn");

  tabCity.addEventListener("click", () => switchInputTab("city"));
  tabManual.addEventListener("click", () => switchInputTab("manual"));

  document.querySelectorAll(".chip-btn[data-city]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("input-city").value = btn.dataset.city;
      cityForm.requestSubmit();
    });
  });

  stateSelect.addEventListener("change", () => {
    populateAreasForState(stateSelect.value);
  });

  cityForm.addEventListener("submit", handleCityPredict);
  predictForm.addEventListener("submit", handleSinglePredict);
  batchForm.addEventListener("submit", handleBatchPredict);
  sampleBtn.addEventListener("click", downloadSampleCsv);
  downloadResultsBtn.addEventListener("click", downloadBatchResultsCsv);
}

function switchInputTab(mode) {
  const isCity = mode === "city";
  document.getElementById("tab-city").classList.toggle("active", isCity);
  document.getElementById("tab-city").setAttribute("aria-selected", String(isCity));
  document.getElementById("tab-manual").classList.toggle("active", !isCity);
  document.getElementById("tab-manual").setAttribute("aria-selected", String(!isCity));

  document.getElementById("panel-city").classList.toggle("hidden", !isCity);
  document.getElementById("panel-manual").classList.toggle("hidden", isCity);
  hideGlobalError();
}

async function checkApiHealth() {
  const dot = document.getElementById("health-dot");
  const text = document.getElementById("health-text");
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data.model_loaded) {
      dot.className = "status-dot healthy";
      text.textContent = `API Ready (v${data.model_version || "1.0"})`;
    } else {
      dot.className = "status-dot error";
      text.textContent = "Model Not Loaded";
    }
  } catch (err) {
    dot.className = "status-dot error";
    text.textContent = "Backend Unavailable";
    showGlobalError("Unable to reach the prediction backend. Ensure the FastAPI server is running.");
  }
}

async function loadMetadata() {
  try {
    const res = await fetch("/metadata");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const meta = await res.json();
    state.metadata = meta;

    populateStates(meta.states || []);
    renderModelInfo(meta);
  } catch (err) {
    showGlobalError("Could not load model metadata from backend.");
  }
}

function populateStates(states) {
  const stateSelect = document.getElementById("input-state");
  stateSelect.innerHTML = "";
  if (!states.length) {
    stateSelect.innerHTML = '<option value="">No states available</option>';
    return;
  }
  for (const s of states) {
    const opt = document.createElement("option");
    opt.value = s;
    opt.textContent = s;
    stateSelect.appendChild(opt);
  }
  const defaultState = states.includes("Maharashtra") ? "Maharashtra" : states[0];
  stateSelect.value = defaultState;
  populateAreasForState(defaultState);
}

function populateAreasForState(selectedState) {
  const areaSelect = document.getElementById("input-area");
  areaSelect.innerHTML = "";
  const map = state.metadata?.state_to_areas || {};
  const areas = map[selectedState] || [];
  if (!areas.length) {
    areaSelect.innerHTML = '<option value="">No areas available</option>';
    return;
  }
  for (const area of areas) {
    const opt = document.createElement("option");
    opt.value = area;
    opt.textContent = area;
    areaSelect.appendChild(opt);
  }
}

function renderModelInfo(meta) {
  document.getElementById("info-arch").textContent =
    `${meta.architecture} (${meta.framework})`;

  const nn = meta.nn_test_metrics;
  document.getElementById("info-nn-metrics").textContent =
    `MAE: ${nn.mae} | RMSE: ${nn.rmse} | R²: ${nn.r2}`;

  const base = meta.baseline_metrics?.test;
  document.getElementById("info-baseline-metrics").textContent = base
    ? `MAE: ${base.mae} | RMSE: ${base.rmse} | R²: ${base.r2}`
    : "Unavailable";

  const sd = meta.split_dates;
  document.getElementById("info-split-dates").textContent =
    `Train: ${sd.train_start} to ${sd.train_end} | Test: ${sd.test_start} to ${sd.test_end}`;
}

function clearFormErrors() {
  for (const id of ["error-date", "error-state", "error-area", "error-stations", "error-pollutants"]) {
    document.getElementById(id).textContent = "";
  }
  hideGlobalError();
}

function getSelectedPollutants() {
  const checked = document.querySelectorAll('input[name="pollutants"]:checked');
  return Array.from(checked).map((el) => el.value);
}

async function handleCityPredict(event) {
  event.preventDefault();
  document.getElementById("error-city").textContent = "";
  hideGlobalError();

  const cityVal = document.getElementById("input-city").value.trim();
  if (!cityVal) {
    document.getElementById("error-city").textContent = "Please enter a city name.";
    return;
  }

  setLoading("city-predict-btn", "city-spinner", true);
  try {
    const response = await fetch("/predict/city", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ city: cityVal }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || `City prediction failed (HTTP ${response.status})`);
    }
    renderPredictionResult(data, true);
  } catch (err) {
    showGlobalError(err.message || "Failed to fetch live air quality or predict AQI.");
  } finally {
    setLoading("city-predict-btn", "city-spinner", false);
  }
}

async function handleSinglePredict(event) {
  event.preventDefault();
  clearFormErrors();

  const dateVal = document.getElementById("input-date").value.trim();
  const stateVal = document.getElementById("input-state").value.trim();
  const areaVal = document.getElementById("input-area").value.trim();
  const stationsRaw = document.getElementById("input-stations").value.trim();
  const pollutants = getSelectedPollutants();

  let hasError = false;
  if (!dateVal) {
    document.getElementById("error-date").textContent = "Please select a valid date.";
    hasError = true;
  }
  if (!stateVal) {
    document.getElementById("error-state").textContent = "Please select a state.";
    hasError = true;
  }
  if (!areaVal) {
    document.getElementById("error-area").textContent = "Please select an area.";
    hasError = true;
  }
  const stationsNum = Number(stationsRaw);
  if (!stationsRaw || !Number.isInteger(stationsNum) || stationsNum < 1 || stationsNum > 200) {
    document.getElementById("error-stations").textContent = "Enter a whole number between 1 and 200.";
    hasError = true;
  }
  if (pollutants.length === 0) {
    document.getElementById("error-pollutants").textContent = "Select at least one prominent pollutant.";
    hasError = true;
  }

  if (hasError) return;

  setLoading("predict-btn", "predict-spinner", true);
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        date: dateVal,
        state: stateVal,
        area: areaVal,
        number_of_monitoring_stations: stationsNum,
        prominent_pollutants: pollutants.join(","),
      }),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || `Prediction failed (HTTP ${response.status})`);
    }
    renderPredictionResult(data, false);
  } catch (err) {
    showGlobalError(err.message || "Failed to get AQI prediction.");
  } finally {
    setLoading("predict-btn", "predict-spinner", false);
  }
}

function renderPredictionResult(data, isCityLive = false) {
  document.getElementById("result-placeholder").classList.add("hidden");
  document.getElementById("result-content").classList.remove("hidden");

  const aqi = Number(data.predicted_aqi);
  const clamped = Math.max(0, Math.min(500, aqi));
  const fraction = clamped / 500;
  const offset = GAUGE_ARC_LENGTH * (1 - fraction);

  const arc = document.getElementById("gauge-arc");
  arc.style.strokeDashoffset = offset.toFixed(2);
  arc.style.stroke = data.category_color;

  document.getElementById("result-aqi-value").textContent = aqi.toFixed(1);

  const badge = document.getElementById("result-category-badge");
  badge.textContent = data.aqi_category;
  badge.style.backgroundColor = data.category_color;
  badge.classList.toggle("dark-text", LIGHT_BG_COLORS.has(data.category_color));

  document.getElementById("result-implication").textContent = data.health_implication;
  document.getElementById("result-model-version").textContent = `v${data.model_version}`;

  const liveBox = document.getElementById("live-pollutants-box");
  if (isCityLive && data.pollutants) {
    const locParts = [data.city, data.state, data.country].filter(Boolean);
    document.getElementById("live-location-name").textContent = locParts.join(", ");
    document.getElementById("live-prominent-tag").textContent =
      `Prominent: ${data.prominent_pollutants}`;

    const grid = document.getElementById("live-pollutants-grid");
    grid.innerHTML = "";
    for (const [name, val] of Object.entries(data.pollutants)) {
      if (val === null || val === undefined) continue;
      const cell = document.createElement("div");
      cell.className = "pollutant-metric";
      cell.innerHTML = `<span>${escapeHtml(name)}</span><strong>${val} µg/m³</strong>`;
      grid.appendChild(cell);
    }
    liveBox.classList.remove("hidden");
  } else {
    liveBox.classList.add("hidden");
  }
}

async function handleBatchPredict(event) {
  event.preventDefault();
  const errorBox = document.getElementById("batch-error");
  errorBox.classList.add("hidden");
  errorBox.textContent = "";

  const fileInput = document.getElementById("csv-file-input");
  const file = fileInput.files?.[0];
  if (!file) {
    errorBox.textContent = "Please select a .csv file to upload.";
    errorBox.classList.remove("hidden");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  setLoading("batch-btn", "batch-spinner", true);
  try {
    const response = await fetch("/predict/batch", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || `Batch upload failed (HTTP ${response.status})`);
    }
    state.lastBatchResults = data.results;
    renderBatchResults(data);
  } catch (err) {
    errorBox.textContent = err.message || "Batch prediction failed.";
    errorBox.classList.remove("hidden");
  } finally {
    setLoading("batch-btn", "batch-spinner", false);
  }
}

function renderBatchResults(data) {
  const container = document.getElementById("batch-results-container");
  const stats = document.getElementById("batch-summary-stats");
  const tbody = document.getElementById("batch-table-body");

  stats.textContent = `Total: ${data.total_rows} | Succeeded: ${data.successful_rows} | Failed: ${data.failed_rows}`;
  tbody.innerHTML = "";

  const displayRows = data.results.slice(0, 200);
  for (const row of displayRows) {
    const tr = document.createElement("tr");
    const isError = Boolean(row.error);
    const darkText = LIGHT_BG_COLORS.has(row.category_color || "");

    const statusCell = isError
      ? `<span class="row-error">${escapeHtml(row.error)}</span>`
      : `<span class="table-badge ${darkText ? "dark-text" : ""}" style="background-color: ${row.category_color}">${escapeHtml(row.aqi_category)}</span>`;

    tr.innerHTML = `
      <td>${row.row_index}</td>
      <td>${escapeHtml(row.date)}</td>
      <td>${escapeHtml(row.state)}</td>
      <td>${escapeHtml(row.area)}</td>
      <td>${row.number_of_monitoring_stations ?? "-"}</td>
      <td>${escapeHtml(row.prominent_pollutants)}</td>
      <td>${isError ? "-" : row.predicted_aqi.toFixed(1)}</td>
      <td>${statusCell}</td>
    `;
    tbody.appendChild(tr);
  }

  container.classList.remove("hidden");
}

function downloadSampleCsv() {
  const sample = [
    "date,state,area,number_of_monitoring_stations,prominent_pollutants",
    "30-04-2025,Maharashtra,Amravati,2,PM10",
    "30-04-2025,Delhi,Delhi,37,\"PM2.5,PM10\"",
    "30-04-2025,Assam,Nalbari,1,PM10",
    "30-04-2025,Bihar,Purnia,1,CO",
  ].join("\n");
  triggerCsvDownload(sample, "sample_aqi_input.csv");
}

function downloadBatchResultsCsv() {
  if (!state.lastBatchResults || !state.lastBatchResults.length) return;
  const header = "row_index,date,state,area,number_of_monitoring_stations,prominent_pollutants,predicted_aqi,aqi_category,error";
  const lines = state.lastBatchResults.map((r) =>
    [
      r.row_index,
      csvEscape(r.date),
      csvEscape(r.state),
      csvEscape(r.area),
      r.number_of_monitoring_stations ?? "",
      csvEscape(r.prominent_pollutants),
      r.predicted_aqi ?? "",
      csvEscape(r.aqi_category ?? ""),
      csvEscape(r.error ?? ""),
    ].join(",")
  );
  triggerCsvDownload([header, ...lines].join("\n"), "aqi_batch_predictions.csv");
}

function triggerCsvDownload(content, filename) {
  const blob = new Blob([content], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function csvEscape(value) {
  const str = String(value ?? "");
  if (str.includes(",") || str.includes('"') || str.includes("\n")) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setLoading(btnId, spinnerId, isLoading) {
  const btn = document.getElementById(btnId);
  const spinner = document.getElementById(spinnerId);
  btn.disabled = isLoading;
  spinner.classList.toggle("hidden", !isLoading);
}

function showGlobalError(msg) {
  const el = document.getElementById("global-error");
  el.textContent = msg;
  el.classList.remove("hidden");
}

function hideGlobalError() {
  const el = document.getElementById("global-error");
  el.textContent = "";
  el.classList.add("hidden");
}
