const state = { crop: "all", stage: "all", health: "all", offset: 0, total: 0 };
const $ = (selector) => document.querySelector(selector);
const formatNumber = (value, digits = 0) => value == null ? "—" : Number(value).toLocaleString(undefined, { maximumFractionDigits: digits });

async function request(path) {
  const response = await fetch(path);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

function filterQuery(extra = {}) {
  const params = new URLSearchParams({ crop: state.crop, stage: state.stage, health: state.health, ...extra });
  return params.toString();
}

function showError(error) {
  const toast = $("#toast");
  toast.textContent = error.message || "Something went wrong.";
  toast.classList.add("show");
  window.setTimeout(() => toast.classList.remove("show"), 4200);
}

function renderOverview(data) {
  $("#kpi-rows").textContent = formatNumber(data.rows);
  $("#kpi-review").textContent = formatNumber(data.review_count);
  $("#kpi-yield").textContent = formatNumber(data.mean_yield, 1);
  $("#kpi-temp").textContent = formatNumber(data.mean_temp, 1);
  renderCrops(data.crops);
  const stageSelect = $("#stage-filter");
  const previous = stageSelect.value;
  stageSelect.innerHTML = '<option value="all">All stages</option>' +
    data.stages.map((stage) => `<option value="${escapeHtml(stage)}">${escapeHtml(stage)}</option>`).join("");
  if ([...stageSelect.options].some((option) => option.value === previous)) stageSelect.value = previous;
}

async function refreshFollowups() {
  const data = await request(`/api/fields?${filterQuery({ health: "0", offset: 0, limit: 100 })}`);
  $("#followup-total").textContent = `${formatNumber(data.total)} records`;
  const list = $("#followup-list");
  if (!data.rows.length) {
    list.innerHTML = '<div class="empty-state">No records are marked for follow-up in this selection.</div>';
    return;
  }
  const selectedRows = [];
  const seenCrops = new Set();
  for (const row of data.rows) {
    if (state.crop === "all" && seenCrops.has(row.crop)) continue;
    selectedRows.push(row);
    seenCrops.add(row.crop);
    if (selectedRows.length === 3) break;
  }
  list.innerHTML = selectedRows.map((row) => `
    <article class="followup-item">
      <div class="followup-record">
        <span class="followup-crop">${escapeHtml(row.crop)}</span>
        <span class="followup-meta">Stage ${escapeHtml(row.stage)} · record #${formatNumber(row.id)}</span>
      </div>
      <div class="followup-cues">${row.review_cues.slice(0, 2).map((cue) =>
        `<span class="cue-tag">${escapeHtml(cue)}</span>`).join("")}</div>
      <button class="followup-open" data-crop="${escapeHtml(row.crop)}" data-stage="${escapeHtml(row.stage)}">See records</button>
    </article>`).join("");
  list.querySelectorAll(".followup-open").forEach((button) => {
    button.addEventListener("click", () => {
      state.crop = button.dataset.crop;
      state.stage = button.dataset.stage;
      state.health = "0";
      state.offset = 0;
      $("#crop-filter").value = state.crop;
      $("#stage-filter").value = state.stage;
      $("#health-filter").value = state.health;
      refreshAll().then(() => $("#field-data").scrollIntoView({ behavior: "smooth" })).catch(showError);
    });
  });
}

function renderCrops(crops) {
  const chart = $("#crop-chart");
  if (!crops.length) {
    chart.innerHTML = '<div class="empty-state">No crop records match these filters.</div>';
    return;
  }
  chart.innerHTML = crops.map((item) => `
    <div class="crop-row">
      <span class="crop-name">${escapeHtml(item.crop)}</span>
      <div class="bar-track" aria-label="${item.healthy}% healthy">
        <div class="bar-healthy" style="width:${item.healthy}%"></div>
        <div class="bar-risk" style="width:${item.unhealthy}%"></div>
      </div>
      <span class="crop-share">${item.healthy}% healthy</span>
    </div>`).join("");
}

function renderScenario(data) {
  const rows = data.crops;
  const chart = $("#scenario-chart");
  if (!rows.length) {
    chart.innerHTML = '<div class="empty-state">No crops match the selected filter.</div>';
    $("#stress-cards").innerHTML = "";
    $("#uncertainty-value").textContent = "—";
    $("#yield-change-value").textContent = "—";
    return;
  }
  chart.innerHTML = rows.map((row) => `
    <div class="scenario-row">
      <span class="scenario-crop">${escapeHtml(row.crop)}</span>
      <div class="scenario-bars">
        <div class="scenario-bar-track"><div class="scenario-bar base" style="width:${row.baseline}%"></div></div>
        <div class="scenario-bar-track"><div class="scenario-bar changed" style="width:${row.scenario}%"></div></div>
      </div>
      <span class="scenario-pct">${row.scenario.toFixed(1)}%<small class="scenario-delta">${row.change > 0 ? "+" : ""}${row.change.toFixed(1)} pp</small></span>
    </div>`).join("");
  const average = (key) => rows.reduce((sum, row) => sum + row[key], 0) / rows.length;
  $("#stress-cards").innerHTML = [
    ["MEAN VPD", `${average("vpd").toFixed(2)} kPa`],
    ["THERMAL DEV.", `${average("thermal_deviation").toFixed(1)}°C`],
    ["ARIDITY INDEX", average("aridity").toFixed(2)],
    ["WATER-HEAT", average("water_heat_stress").toFixed(1)],
  ].map(([label, value]) => `<div class="stress-card"><span>${label}</span><strong>${value}</strong></div>`).join("");
  $("#uncertainty-value").textContent = `${average("spread").toFixed(2)} pp`;
  const yieldChange = average("yield_change");
  $("#yield-change-value").textContent = `${yieldChange > 0 ? "+" : ""}${yieldChange.toFixed(1)} kg/ha`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

async function refreshOverview() {
  const query = new URLSearchParams({ crop: state.crop, stage: state.stage });
  const data = await request(`/api/overview?${query}`);
  renderOverview(data);
}

async function refreshFields() {
  const data = await request(`/api/fields?${filterQuery({ offset: state.offset, limit: 10 })}`);
  state.total = data.total;
  const body = $("#field-table");
  if (!data.rows.length) {
    body.innerHTML = '<tr><td class="loading-cell" colspan="10">No records match these filters.</td></tr>';
  } else {
    body.innerHTML = data.rows.map((row) => `
      <tr>
        <td class="record-id">#${formatNumber(row.id)}</td><td class="crop-cell">${escapeHtml(row.crop)}</td>
        <td>Stage ${escapeHtml(row.stage)}</td>
        <td><span class="health-badge ${row.health ? "healthy" : "risk"}"><i></i>${row.health ? "Healthy label" : "Follow-up"}</span></td>
        <td class="review-cue-cell">${escapeHtml(row.review_cues[0])}</td>
        <td>${formatNumber(row.Temperature, 1)}°C</td>
        <td>${formatNumber(row.Soil_Moisture, 1)}</td>
        <td>${formatNumber(row.Pest_Damage, 0)}</td>
        <td>${formatNumber(row.NDVI, 2)}</td>
        <td>${formatNumber(row.Expected_Yield, 0)}</td>
      </tr>`).join("");
  }
  $("#table-count").textContent = `${formatNumber(state.total)} records`;
  $("#page-label").textContent = `${Math.floor(state.offset / 10) + 1} / ${Math.max(1, Math.ceil(state.total / 10))}`;
  $("#page-prev").disabled = state.offset <= 0;
  $("#page-next").disabled = state.offset + 10 >= state.total;
}

async function runScenario() {
  const button = $("#run-scenario");
  button.disabled = true;
  button.textContent = "Comparing…";
  const delta = Number($("#temp-range").value);
  const rainFactor = 1 + Number($("#rain-range").value) / 100;
  try {
    const data = await request(`/api/scenario?${new URLSearchParams({
      crop: state.crop, stage: state.stage, temp: delta, rain: rainFactor,
    })}`);
    renderScenario(data);
  } catch (error) {
    showError(error);
  } finally {
    button.disabled = false;
    button.textContent = "Compare seasons";
  }
}

async function refreshAll() {
  try {
    await Promise.all([refreshOverview(), refreshFields(), refreshFollowups()]);
    await runScenario();
  } catch (error) {
    showError(error);
  }
}

$("#crop-filter").addEventListener("change", (event) => {
  state.crop = event.target.value;
  state.offset = 0;
  refreshAll();
});
$("#stage-filter").addEventListener("change", (event) => {
  state.stage = event.target.value;
  state.offset = 0;
  refreshAll();
});
$("#health-filter").addEventListener("change", (event) => {
  state.health = event.target.value;
  state.offset = 0;
  Promise.all([refreshOverview(), refreshFields()]).catch(showError);
});
$("#run-scenario").addEventListener("click", runScenario);
$("#show-reviews").addEventListener("click", () => {
  state.health = "0";
  state.offset = 0;
  $("#health-filter").value = "0";
  refreshFields().then(() => $("#field-data").scrollIntoView({ behavior: "smooth" })).catch(showError);
});
document.querySelectorAll(".preset-button").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".preset-button").forEach((item) => item.classList.remove("active"));
    $("#temp-range").value = button.dataset.temp;
    $("#rain-range").value = button.dataset.rain;
    $("#temp-range").dispatchEvent(new Event("input"));
    $("#rain-range").dispatchEvent(new Event("input"));
    button.classList.add("active");
    runScenario();
  });
});
$("#temp-range").addEventListener("input", (event) => {
  const value = Number(event.target.value);
  $("#temp-value").textContent = `${value > 0 ? "+" : ""}${value}°C`;
  if (event.isTrusted) document.querySelectorAll(".preset-button").forEach((button) => button.classList.remove("active"));
});
$("#rain-range").addEventListener("input", (event) => {
  const value = Number(event.target.value);
  $("#rain-value").textContent = `${value < 0 ? "−" : "+"}${Math.abs(value)}%`;
  if (event.isTrusted) document.querySelectorAll(".preset-button").forEach((button) => button.classList.remove("active"));
});
$("#page-prev").addEventListener("click", () => {
  state.offset = Math.max(0, state.offset - 10);
  refreshFields().catch(showError);
});
$("#page-next").addEventListener("click", () => {
  state.offset += 10;
  refreshFields().catch(showError);
});
$("#export-button").addEventListener("click", () => {
  window.location.href = `/api/export?${filterQuery()}`;
});

request("/api/health").then(() => refreshAll()).catch(showError);
