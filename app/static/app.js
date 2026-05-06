const els = {
  apiStatus: document.querySelector("#apiStatus"),
  datasetStatus: document.querySelector("#datasetStatus"),
  registryStatus: document.querySelector("#registryStatus"),
  latestArtifact: document.querySelector("#latestArtifact"),
  serviceLabel: document.querySelector("#serviceLabel"),
  trainedAtBadge: document.querySelector("#trainedAtBadge"),
  stateSelect: document.querySelector("#stateSelect"),
  predictButton: document.querySelector("#predictButton"),
  trainButton: document.querySelector("#trainButton"),
  heroRefreshButton: document.querySelector("#heroRefreshButton"),
  rowsValue: document.querySelector("#rowsValue"),
  statesValue: document.querySelector("#statesValue"),
  rangeValue: document.querySelector("#rangeValue"),
  modelMixValue: document.querySelector("#modelMixValue"),
  chartTitle: document.querySelector("#chartTitle"),
  chartSubtitle: document.querySelector("#chartSubtitle"),
  selectedModel: document.querySelector("#selectedModel"),
  comparisonStatus: document.querySelector("#comparisonStatus"),
  comparisonBody: document.querySelector("#comparisonBody"),
  apiResponseStatus: document.querySelector("#apiResponseStatus"),
  apiPreview: document.querySelector("#apiPreview"),
  message: document.querySelector("#message"),
  canvas: document.querySelector("#forecastChart"),
};

const state = {
  registryReady: false,
  latestForecast: [],
};

async function getJson(url, options) {
  const response = await fetch(url, options);
  const text = await response.text();
  const payload = text ? JSON.parse(text) : {};
  if (!response.ok) {
    throw new Error(payload.detail || response.statusText);
  }
  return payload;
}

function formatNumber(value, digits = 0) {
  if (value === undefined || value === null || Number.isNaN(Number(value))) return "-";
  return Number(value).toLocaleString("en-US", { maximumFractionDigits: digits });
}

function formatMetric(value) {
  return formatNumber(value, 2);
}

function formatDateTime(value) {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function setMessage(text, tone = "warn") {
  els.message.textContent = text || "";
  const colors = { good: "#1c7c54", warn: "#b5652b", bad: "#b42318" };
  els.message.style.color = colors[tone] || colors.warn;
}

function setBadge(el, text, tone = "neutral") {
  const styles = {
    good: ["#e8f6ef", "#1c7c54"],
    warn: ["#fff3e8", "#b5652b"],
    bad: ["#fdeceb", "#b42318"],
    neutral: ["#eaf5f6", "#0f5763"],
  };
  const [bg, color] = styles[tone] || styles.neutral;
  el.textContent = text;
  el.style.background = bg;
  el.style.color = color;
}

async function loadDashboard() {
  setMessage("Refreshing dashboard status...");
  els.heroRefreshButton.disabled = true;
  const [health, summary, status] = await Promise.all([
    getJson("/health"),
    getJson("/data-summary"),
    getJson("/training-status"),
  ]);

  state.registryReady = Boolean(status.registry_exists);

  els.apiStatus.textContent = health.status.toUpperCase();
  els.serviceLabel.textContent = health.status === "ok" ? "FastAPI service online" : "Service unavailable";
  els.datasetStatus.textContent = `${summary.states_count} states`;
  els.rowsValue.textContent = formatNumber(summary.rows);
  els.statesValue.textContent = formatNumber(summary.states_count);
  els.rangeValue.textContent = `${summary.start_date} to ${summary.end_date}`;

  const trainedCount = status.registry_exists ? health.states_count : status.trained_states_count;
  els.registryStatus.textContent = status.registry_exists ? "Ready" : `${trainedCount}/${summary.states_count}`;
  els.latestArtifact.textContent = status.latest_artifact_state || "-";

  setBadge(
    els.trainedAtBadge,
    status.registry_exists ? `Trained ${formatDateTime(health.trained_at)}` : "Registry pending",
    status.registry_exists ? "good" : "warn",
  );

  await populateStates(summary.sample_states, status.registry_exists);

  if (status.registry_exists) {
    await loadMetrics();
  } else {
    els.comparisonStatus.textContent = "Pending";
    els.modelMixValue.textContent = "-";
  }
  setMessage("Dashboard status refreshed.", "good");
  els.heroRefreshButton.disabled = false;
}

async function populateStates(fallbackStates, registryExists) {
  let states = fallbackStates;
  if (registryExists) {
    try {
      states = (await getJson("/states")).states;
    } catch {
      states = fallbackStates;
    }
  }

  const current = els.stateSelect.value;
  els.stateSelect.innerHTML = states.map((item) => `<option value="${item}">${item}</option>`).join("");
  if (states.includes(current)) {
    els.stateSelect.value = current;
  }
}

async function loadMetrics() {
  const metrics = await getJson("/metrics");
  const mix = Object.entries(metrics.model_counts || {})
    .sort((a, b) => b[1] - a[1])
    .map(([name, count]) => `${labelModel(name)} ${count}`)
    .join(", ");

  els.modelMixValue.textContent = mix || "-";
  setBadge(els.comparisonStatus, "Ready", "good");

  const rows = Object.entries(metrics.comparison || {})
    .map(([stateName, meta]) => {
      const best = (meta.models || []).find((item) => item.name === meta.best_model);
      const m = best?.metrics || {};
      return { stateName, model: meta.best_model, rmse: m.rmse, mae: m.mae, mape: m.mape };
    })
    .sort((a, b) => Number(a.rmse ?? Infinity) - Number(b.rmse ?? Infinity))
    .slice(0, 14)
    .map(
      (row) => `<tr>
        <td>${row.stateName}</td>
        <td>${labelModel(row.model)}</td>
        <td>${formatMetric(row.rmse)}</td>
        <td>${formatMetric(row.mae)}</td>
        <td>${formatMetric(row.mape)}</td>
      </tr>`,
    )
    .join("");

  els.comparisonBody.innerHTML = rows || `<tr><td colspan="5">No model metrics available.</td></tr>`;
}

function labelModel(name) {
  const labels = {
    sarima: "SARIMA",
    prophet: "Prophet",
    xgboost: "XGBoost",
    lstm: "LSTM",
    seasonal_naive: "Seasonal naive",
  };
  return labels[name] || name || "-";
}

async function runPrediction() {
  const selectedState = els.stateSelect.value;
  if (!selectedState) {
    setMessage("Choose a state before running the forecast.", "warn");
    return;
  }

  els.predictButton.disabled = true;
  els.apiResponseStatus.textContent = "Requesting";
  setMessage("Requesting forecast from the REST API...");
  document.querySelector("#api").scrollIntoView({ behavior: "smooth", block: "start" });

  try {
    const payload = await getJson("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ state: selectedState }),
    });
    state.latestForecast = payload.forecast;
    els.chartTitle.textContent = `${payload.state} 8 Week Forecast`;
    els.chartSubtitle.textContent = "Prediction returned by the saved best model artifact.";
    els.selectedModel.textContent = labelModel(payload.model);
    els.apiResponseStatus.textContent = "200 OK";
    els.apiPreview.textContent = JSON.stringify(payload, null, 2);
    drawChart(payload.forecast);
    setMessage("Forecast loaded. This is the exact API response your frontend is visualizing.", "good");
  } catch (error) {
    clearChart();
    els.apiResponseStatus.textContent = "Error";
    els.apiPreview.textContent = JSON.stringify({ error: error.message }, null, 2);
    setMessage(error.message, "bad");
  } finally {
    els.predictButton.disabled = false;
  }
}

async function runTraining() {
  els.trainButton.disabled = true;
  setMessage("Training started. Full SARIMA, Prophet, XGBoost, and LSTM runs can take a while.");
  try {
    const payload = await getJson("/train", { method: "POST" });
    els.apiPreview.textContent = JSON.stringify(
      {
        status: payload.status,
        states_trained: payload.states_trained,
        registry_path: payload.registry_path,
        model_counts: payload.model_counts,
      },
      null,
      2,
    );
    setMessage("Training complete. Registry and forecast artifacts were refreshed.", "good");
    await loadDashboard();
  } catch (error) {
    setMessage(error.message, "bad");
  } finally {
    els.trainButton.disabled = false;
  }
}

function drawChart(rows) {
  const ctx = els.canvas.getContext("2d");
  const width = els.canvas.width;
  const height = els.canvas.height;
  const pad = { top: 34, right: 28, bottom: 58, left: 70 };
  ctx.clearRect(0, 0, width, height);

  const values = rows.map((row) => Number(row.predicted_sales));
  const minValue = Math.min(...values);
  const maxValue = Math.max(...values);
  const padding = Math.max((maxValue - minValue) * 0.12, maxValue * 0.03, 1);
  const min = Math.max(0, minValue - padding);
  const max = maxValue + padding;
  const span = max - min || 1;

  ctx.strokeStyle = "#d7e1e4";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#61717d";
  ctx.font = "13px Segoe UI, sans-serif";

  for (let i = 0; i <= 4; i += 1) {
    const y = pad.top + ((height - pad.top - pad.bottom) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    const label = formatNumber(max - (span * i) / 4);
    ctx.fillText(label, 10, y + 4);
  }

  const points = rows.map((row, index) => {
    const x = pad.left + ((width - pad.left - pad.right) * index) / Math.max(rows.length - 1, 1);
    const y = height - pad.bottom - ((Number(row.predicted_sales) - min) / span) * (height - pad.top - pad.bottom);
    return { x, y, date: row.date, value: row.predicted_sales };
  });

  const gradient = ctx.createLinearGradient(0, pad.top, 0, height - pad.bottom);
  gradient.addColorStop(0, "rgba(20, 115, 126, 0.28)");
  gradient.addColorStop(1, "rgba(20, 115, 126, 0.02)");

  ctx.beginPath();
  points.forEach((point, index) => {
    if (index === 0) ctx.moveTo(point.x, point.y);
    else ctx.lineTo(point.x, point.y);
  });
  ctx.lineTo(points[points.length - 1].x, height - pad.bottom);
  ctx.lineTo(points[0].x, height - pad.bottom);
  ctx.closePath();
  ctx.fillStyle = gradient;
  ctx.fill();

  ctx.strokeStyle = "#14737e";
  ctx.lineWidth = 4;
  ctx.beginPath();
  points.forEach((point, index) => {
    if (index === 0) ctx.moveTo(point.x, point.y);
    else ctx.lineTo(point.x, point.y);
  });
  ctx.stroke();

  points.forEach((point) => {
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#14737e";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(point.x, point.y, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#18222d";
    ctx.font = "12px Segoe UI, sans-serif";
    ctx.fillText(point.date.slice(5), point.x - 18, height - 24);
  });
}

function clearChart() {
  const ctx = els.canvas.getContext("2d");
  ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
  ctx.fillStyle = "#61717d";
  ctx.font = "15px Segoe UI, sans-serif";
  ctx.fillText("Forecast chart will render here after /predict returns.", 28, 48);
}

els.heroRefreshButton.addEventListener("click", () => {
  loadDashboard().catch((error) => {
    els.heroRefreshButton.disabled = false;
    setMessage(error.message, "bad");
  });
});
els.predictButton.addEventListener("click", runPrediction);
els.trainButton.addEventListener("click", runTraining);

clearChart();
loadDashboard()
  .then(() => setMessage("Ready. Choose a state and press Forecast.", "good"))
  .catch((error) => {
    els.heroRefreshButton.disabled = false;
    els.apiStatus.textContent = "Offline";
    els.serviceLabel.textContent = "Service check failed";
    setMessage(error.message, "bad");
  });
