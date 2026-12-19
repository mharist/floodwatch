const LEVEL_COLORS = {
  SEVERE: "#991b1b",
  HIGH: "#dc2626",
  MODERATE: "#d97706",
  LOW: "#eab308",
  NONE: "#64748b",
};
const LEVEL_RANK = { SEVERE: 4, HIGH: 3, MODERATE: 2, LOW: 1, NONE: 0 };

const $ = (id) => document.getElementById(id);

const map = L.map("map").setView([33.52, 72.90], 11);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution: "&copy; OpenStreetMap contributors",
}).addTo(map);

let currentJob = null;
let overlayLayer = null;
let currentBounds = null;
let villagesData = [];
let sortCol = "level";
let sortAsc = false;
const markersLayer = L.layerGroup().addTo(map);

// Tab switching
$("tab-forecast").onclick = () => {
  $("tab-forecast").classList.add("active");
  $("tab-perf").classList.remove("active");
  $("perf-panel").hidden = true;
};
$("tab-perf").onclick = () => {
  $("tab-perf").classList.add("active");
  $("tab-forecast").classList.remove("active");
  $("perf-panel").hidden = false;
  loadBenchmarks();
};

function updateOverlay() {
  if (!currentJob || !currentBounds) return;
  const mode = document.querySelector('input[name="layer"]:checked').value;
  $("slider-wrap").hidden = mode !== "hourly";

  let file = "max_depth.png";
  if (mode === "hourly") {
    const hr = String($("hour-slider").value).padStart(2, "0");
    $("hour-lbl").textContent = $("hour-slider").value;
    file = `depth_h${hr}.png`;
  } else if (mode === "arrival") {
    file = "arrival.png";
  }

  if (overlayLayer) map.removeLayer(overlayLayer);
  overlayLayer = L.imageOverlay(`/files/${currentJob}/${file}?t=${Date.now()}`, currentBounds, {
    opacity: 0.85,
  }).addTo(map);
}

function renderTimings(timings, runtimeS) {
  const grid = $("timings-grid");
  grid.innerHTML = "";
  const items = [
    ["Total", runtimeS],
    ["Compute", timings?.compute ?? 0],
    ["Halo", timings?.halo ?? 0],
    ["Reduce", timings?.reduce ?? 0],
    ["I/O", timings?.io ?? 0],
    ["Preproc", timings?.preprocess ?? 0],
  ];
  items.forEach(([lbl, val]) => {
    grid.insertAdjacentHTML(
      "beforeend",
      `<div class="timing-box"><div class="lbl">${lbl}</div><div class="val">${val.toFixed(2)} s</div></div>`
    );
  });
  $("timings-card").hidden = false;
}

function renderVillages() {
  const sorted = [...villagesData].sort((a, b) => {
    let va = a[sortCol], vb = b[sortCol];
    if (sortCol === "level") {
      va = LEVEL_RANK[va] ?? 0;
      vb = LEVEL_RANK[vb] ?? 0;
    } else if (sortCol === "arrival_min") {
      va = va == null ? 1e9 : va;
      vb = vb == null ? 1e9 : vb;
    }
    if (va < vb) return sortAsc ? -1 : 1;
    if (va > vb) return sortAsc ? 1 : -1;
    return 0;
  });

  const tb = $("village-tbody");
  tb.innerHTML = "";
  markersLayer.clearLayers();
  let atRiskPop = 0;

  sorted.forEach((v) => {
    if (v.level !== "NONE") atRiskPop += v.population;
    const arrTxt = v.arrival_min == null ? "–" : `${Math.round(v.arrival_min)}m`;
    const tr = document.createElement("tr");
    tr.className = "vrow";
    tr.innerHTML = `
      <td>${v.name}</td>
      <td><span class="badge ${v.level}">${v.level}</span></td>
      <td>${v.max_depth_m.toFixed(2)} m</td>
      <td>${arrTxt}</td>
    `;
    tr.onclick = () => map.setView([v.lat, v.lon], 13);
    tb.appendChild(tr);

    L.circleMarker([v.lat, v.lon], {
      radius: 7,
      color: "#fff",
      weight: 1.5,
      fillColor: LEVEL_COLORS[v.level] || "#64748b",
      fillOpacity: 0.9,
    })
      .bindPopup(
        `<b>${v.name}</b><br>Risk: <b>${v.level}</b><br>Pop: ${v.population.toLocaleString()}<br>Max Depth: ${v.max_depth_m.toFixed(2)} m<br>Hazard: ${v.hazard.toFixed(2)} m&sup2;/s`
      )
      .addTo(markersLayer);
  });

  $("pop-at-risk").textContent = atRiskPop.toLocaleString();
  $("villages-card").hidden = false;
}

async function finishJob(status) {
  $("prog").hidden = true;
  $("run-btn").disabled = false;
  $("status-msg").textContent = `Done in ${status.runtime_s.toFixed(2)} s (${status.grid[1]}x${status.grid[0]} grid, ${status.steps} steps)`;

  renderTimings(status.timings, status.runtime_s);

  const bResp = await fetch(`/files/${currentJob}/bounds.json`);
  const bJson = await bResp.json();
  currentBounds = bJson.bounds;
  map.fitBounds(currentBounds);
  $("layer-card").hidden = false;
  updateOverlay();

  const vResp = await fetch(`/api/forecasts/${currentJob}/villages`);
  villagesData = await vResp.json();
  renderVillages();
}

async function pollStatus() {
  const resp = await fetch(`/api/forecasts/${currentJob}`);
  const s = await resp.json();
  if (s.state === "done") {
    return finishJob(s);
  }
  if (s.state === "failed") {
    $("prog").hidden = true;
    $("run-btn").disabled = false;
    $("status-msg").textContent = `Failed: ${s.error || "unknown error"}`;
    return;
  }
  const pct = Math.round((s.progress || 0) * 100);
  $("prog").value = s.progress || 0;
  $("status-msg").textContent = `State: ${s.state} (${pct}%)...`;
  setTimeout(pollStatus, 1000);
}

$("run-btn").onclick = async () => {
  $("run-btn").disabled = true;
  $("prog").hidden = false;
  $("prog").value = 0;
  $("layer-card").hidden = true;
  $("villages-card").hidden = true;
  $("timings-card").hidden = true;
  $("status-msg").textContent = "Submitting forecast job...";

  const body = {
    backend: $("backend").value,
    ranks: parseInt($("ranks").value, 10) || 1,
    threads: parseInt($("threads").value, 10) || 1,
    gpus: parseInt($("threads").value, 10) || 1,
    grid_scale: parseFloat($("grid-scale").value) || 1.0,
  };
  const resp = await fetch("/api/forecasts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await resp.json();
  currentJob = data.job_id;
  pollStatus();
};

$("hour-slider").oninput = updateOverlay;
document.querySelectorAll('input[name="layer"]').forEach((el) => {
  el.onchange = updateOverlay;
});

document.querySelectorAll("th[data-sort]").forEach((th) => {
  th.onclick = () => {
    const col = th.dataset.sort;
    if (sortCol === col) sortAsc = !sortAsc;
    else { sortCol = col; sortAsc = false; }
    renderVillages();
  };
});

$("dl-csv").onclick = () => {
  if (!currentJob) return;
  window.location.href = `/files/${currentJob}/villages.csv`;
};

async function loadBenchmarks() {
  const resp = await fetch("/api/benchmarks");
  const data = await resp.json();
  const container = $("bench-content");
  if (!data.available || !data.runs || data.runs.length === 0) {
    container.innerHTML = `<div class="card">No benchmark data found yet. Run <code>bench/run_scaling.ps1</code> or <code>bench/run_scaling.sh</code>.</div>`;
    return;
  }
  const rows = data.runs.map((r) => `
    <tr>
      <td>${r.backend}</td>
      <td>${r.ranks}</td>
      <td>${r.threads}</td>
      <td>${r.grid}</td>
      <td><b>${r.runtime_s.toFixed(2)} s</b></td>
      <td>${r.speedup.toFixed(2)}x</td>
      <td>${(r.efficiency * 100).toFixed(0)}%</td>
      <td>${r.runtime_s <= 300 ? '<span class="badge LOW">PASS</span>' : '<span class="badge HIGH">OVER</span>'}</td>
    </tr>
  `).join("");
  container.innerHTML = `
    <div class="card" style="grid-column:1/-1;">
      <table>
        <thead><tr><th>Backend</th><th>Ranks</th><th>Threads</th><th>Grid</th><th>Runtime</th><th>Speedup</th><th>Efficiency</th><th>300s Gate</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

$("refresh-bench").onclick = loadBenchmarks;
