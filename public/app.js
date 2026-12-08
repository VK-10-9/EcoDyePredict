"use strict";

let BUNDLE = null;
let ACTIVE_DYE = null;
let CURRENT_VALS = {};

const $ = (id) => document.getElementById(id);

function titleCase(str) {
  return str
    .split(" ")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

function clamp(v, lo, hi) {
  return Math.min(Math.max(v, lo), hi);
}

function evalDecisionTree(tree, row) {
  let nid = 0;
  const left = tree.l;
  const right = tree.r;
  const featIdx = tree.i;
  const cond = tree.c;
  const vals = tree.v;
  while (left[nid] !== -1) {
    nid = row[featIdx[nid]] <= cond[nid] ? left[nid] : right[nid];
  }
  return vals[nid];
}

function predictExportedModel(exported, featureOrder, valsObj) {
  const row = featureOrder.map((f) => Number(valsObj[f]));

  if (exported.type === "xgboost") {
    let total = exported.base_score;
    const trees = exported.trees;
    for (let k = 0; k < trees.length; k++) {
      const t = trees[k];
      let nid = 0;
      const left = t.l;
      const right = t.r;
      const sind = t.i;
      const scond = t.c;
      const weights = t.w;
      while (left[nid] !== -1) {
        const val = Math.fround(row[sind[nid]]);
        const thr = Math.fround(scond[nid]);
        nid = val < thr ? left[nid] : right[nid];
      }
      total += weights[nid];
    }
    return clamp(total, 0, 100);
  }

  if (exported.type === "decision_tree") {
    return clamp(evalDecisionTree(exported.tree, row), 0, 100);
  }

  if (exported.type === "random_forest") {
    let sum = 0;
    for (let k = 0; k < exported.trees.length; k++) {
      sum += evalDecisionTree(exported.trees[k], row);
    }
    return clamp(sum / exported.trees.length, 0, 100);
  }

  if (exported.type === "linear") {
    let total = exported.intercept;
    for (let j = 0; j < row.length; j++) {
      const scaled = (row[j] - exported.mean[j]) / exported.scale[j];
      total += scaled * exported.coef[j];
    }
    return clamp(total, 0, 100);
  }

  return 0;
}

function setMidpointValues() {
  const dyeObj = BUNDLE.dyes[ACTIVE_DYE];
  const ranges = dyeObj.metrics.ranges;
  BUNDLE.features.forEach((f) => {
    const [lo, hi] = ranges[f];
    CURRENT_VALS[f] = Number(((lo + hi) / 2).toFixed(2));
  });
}

function setOptimalPresetValues() {
  const dyeObj = BUNDLE.dyes[ACTIVE_DYE];
  const ranges = dyeObj.metrics.ranges;
  let bestRow = dyeObj.rows[0];
  for (const r of dyeObj.rows) {
    if (r.removal_pct > bestRow.removal_pct) {
      bestRow = r;
    }
  }
  BUNDLE.features.forEach((f) => {
    const [lo, hi] = ranges[f];
    CURRENT_VALS[f] = clamp(Number(bestRow[f]), lo, hi);
  });
}

function renderSliders() {
  const grid = $("sliders-grid");
  grid.innerHTML = "";
  const dyeObj = BUNDLE.dyes[ACTIVE_DYE];
  const ranges = dyeObj.metrics.ranges;

  BUNDLE.features.forEach((feat) => {
    const [lo, hi] = ranges[feat];
    const step = Math.max(Number(((hi - lo) / 100).toFixed(2)), 0.01);
    const val = CURRENT_VALS[feat];

    const card = document.createElement("div");
    card.className = "slider-card";

    const top = document.createElement("div");
    top.className = "slider-top";
    const label = document.createElement("label");
    label.setAttribute("for", `slider-${feat}`);
    label.textContent = BUNDLE.feature_labels[feat];

    const pill = document.createElement("span");
    pill.className = "val-pill";
    pill.id = `val-${feat}`;
    pill.textContent = Number(val).toFixed(2);

    top.appendChild(label);
    top.appendChild(pill);

    const input = document.createElement("input");
    input.type = "range";
    input.id = `slider-${feat}`;
    input.min = lo;
    input.max = hi;
    input.step = step;
    input.value = val;

    input.addEventListener("input", () => {
      const next = Number(input.value);
      CURRENT_VALS[feat] = next;
      pill.textContent = next.toFixed(2);
      updatePredictionAndCurves();
    });

    const bounds = document.createElement("div");
    bounds.className = "range-bounds";
    bounds.innerHTML = `<span>${lo}</span><span>${hi}</span>`;

    card.appendChild(top);
    card.appendChild(input);
    card.appendChild(bounds);
    grid.appendChild(card);
  });
}

function updatePredictionAndCurves() {
  const dyeObj = BUNDLE.dyes[ACTIVE_DYE];
  const pred = predictExportedModel(dyeObj.model, BUNDLE.features, CURRENT_VALS);

  $("pred-value").textContent = `${pred.toFixed(2)} %`;
  $("pred-bar").style.width = `${pred.toFixed(1)}%`;

  let tag = "Low Removal";
  if (pred >= 70) tag = "High Efficiency";
  else if (pred >= 45) tag = "Moderate Efficiency";
  $("gauge-tag").textContent = tag;

  // Dosage optimization sweep
  const target = Number($("target-slider").value);
  $("target-val").textContent = `${target}%`;
  const [loDose, hiDose] = dyeObj.metrics.ranges.dosage_g_L;
  const grid = [];
  const preds = [];
  const steps = 150;
  let optimal = null;

  for (let i = 0; i < steps; i++) {
    const d = loDose + ((hiDose - loDose) * i) / (steps - 1);
    const p = predictExportedModel(dyeObj.model, BUNDLE.features, {
      ...CURRENT_VALS,
      dosage_g_L: d,
    });
    grid.push(d);
    preds.push(p);
    if (optimal === null && p >= target) {
      optimal = { d, p };
    }
  }

  const statusBox = $("optimizer-status");
  if (optimal) {
    statusBox.className = "status-box status-ok";
    statusBox.innerHTML = `Minimum optimal PSH dosage: <strong>${optimal.d.toFixed(2)} g/L</strong> (predicted removal: <strong>${optimal.p.toFixed(1)}%</strong>, target ≥ <strong>${target}%</strong>).`;
  } else {
    statusBox.className = "status-box status-warn";
    statusBox.textContent = `No dosage in the tested range (${loDose} – ${hiDose} g/L) reaches ${target}% under current conditions. Try adjusting pH, contact time, or concentration.`;
  }

  const shapes = [
    {
      type: "line",
      x0: loDose,
      x1: hiDose,
      y0: target,
      y1: target,
      line: { color: "#dc2626", width: 2, dash: "dash" },
    },
  ];
  const annotations = [
    {
      x: hiDose,
      y: target,
      xanchor: "right",
      yanchor: "bottom",
      text: `Target ${target}%`,
      showarrow: false,
      font: { color: "#dc2626", size: 12 },
    },
  ];

  if (optimal) {
    shapes.push({
      type: "line",
      x0: optimal.d,
      x1: optimal.d,
      y0: 0,
      y1: 100,
      line: { color: "#15803d", width: 2, dash: "dot" },
    });
    annotations.push({
      x: optimal.d,
      y: 95,
      xanchor: "left",
      text: ` Min Optimal: ${optimal.d.toFixed(2)} g/L`,
      showarrow: false,
      font: { color: "#15803d", size: 12 },
    });
  }

  if (window.Plotly) {
    Plotly.react(
      "chart-dosage",
      [
        {
          x: grid,
          y: preds,
          type: "scatter",
          mode: "lines",
          line: { color: "#0ea5e9", width: 3 },
          name: "Predicted Removal (%)",
        },
      ],
      {
        title: `Predicted Removal vs. PSH Dosage (${titleCase(ACTIVE_DYE)})`,
        xaxis: { title: BUNDLE.feature_labels.dosage_g_L },
        yaxis: { title: "Predicted Removal (%)", range: [0, 102] },
        margin: { t: 48, r: 24, b: 52, l: 58 },
        shapes,
        annotations,
      },
      { responsive: true }
    );

    // Update pH sensitivity curve
    const [loPh, hiPh] = dyeObj.metrics.ranges.pH;
    const phGrid = [];
    const phPreds = [];
    const phSteps = 120;
    for (let i = 0; i < phSteps; i++) {
      const phVal = loPh + ((hiPh - loPh) * i) / (phSteps - 1);
      phGrid.push(phVal);
      phPreds.push(
        predictExportedModel(dyeObj.model, BUNDLE.features, {
          ...CURRENT_VALS,
          pH: phVal,
        })
      );
    }

    Plotly.react(
      "chart-ph",
      [
        {
          x: phGrid,
          y: phPreds,
          type: "scatter",
          mode: "lines",
          line: { color: "#15803d", width: 3 },
          name: "Removal vs. pH",
        },
      ],
      {
        title: `Effect of Solution pH on ${titleCase(ACTIVE_DYE)} Removal`,
        xaxis: { title: BUNDLE.feature_labels.pH },
        yaxis: { title: "Predicted Removal (%)", range: [0, 102] },
        margin: { t: 48, r: 24, b: 52, l: 58 },
        shapes: [
          {
            type: "line",
            x0: CURRENT_VALS.pH,
            x1: CURRENT_VALS.pH,
            y0: 0,
            y1: 100,
            line: { color: "#ea580c", width: 2, dash: "dot" },
          },
        ],
        annotations: [
          {
            x: CURRENT_VALS.pH,
            y: 95,
            xanchor: "left",
            text: ` Selected pH: ${CURRENT_VALS.pH.toFixed(2)}`,
            showarrow: false,
            font: { color: "#ea580c", size: 12 },
          },
        ],
      },
      { responsive: true }
    );
  }
}

function renderStaticDyeChartsAndTables() {
  const dyeObj = BUNDLE.dyes[ACTIVE_DYE];
  const M = dyeObj.metrics;
  const info = dyeObj.info;
  const title = titleCase(ACTIVE_DYE);

  // Sidebar & Header
  $("meta-class").textContent = info.class;
  $("meta-ph").textContent = info.optimal_pH;
  $("kpi-r2").textContent = `R² = ${M.models[M.best].test_r2.toFixed(3)}`;
  $("kpi-sub").textContent = `${M.best} · ${M.n_rows} clean rows · MAE ±${M.models[M.best].test_mae.toFixed(2)}%`;

  $("header-caption").innerHTML = `Predicting wastewater dye removal (%) using <strong>Pumpkin Seed Husk (PSH)</strong> · Active Dye: <strong>${ACTIVE_DYE.toUpperCase()}</strong> · Best Algorithm: <strong>${M.best}</strong>`;
  $("badge-dye").textContent = title;
  $("badge-algo").textContent = M.best;

  $("predict-title").textContent = `Screen Adsorption Conditions for ${title}`;
  $("mechanism-text").innerHTML = `<strong>Adsorption Mechanism:</strong> ${info.mechanism}`;
  $("compare-title").textContent = `Algorithm Benchmarks for ${title}`;
  $("split-caption").textContent = `Trained on ${M.n_train} split rows and evaluated on ${M.n_test} held-out test rows (total clean rows: ${M.n_rows}). Best model chosen by 5-fold CV R².`;

  // Benchmark Table
  const benchBody = $("bench-table").querySelector("tbody");
  benchBody.innerHTML = "";
  const modelNames = Object.keys(M.models);
  const cvVals = [];
  const testVals = [];

  modelNames.forEach((name) => {
    const v = M.models[name];
    cvVals.push(Number(v.cv_r2.toFixed(3)));
    testVals.push(Number(v.test_r2.toFixed(3)));
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${name}</strong></td>
      <td>${v.cv_r2.toFixed(3)}</td>
      <td>${v.test_r2.toFixed(3)}</td>
      <td>${v.test_rmse.toFixed(2)}</td>
      <td>${v.test_mae.toFixed(2)}</td>
      <td>${name === M.best ? "🏆 Active Best" : ""}</td>
    `;
    benchBody.appendChild(tr);
  });

  if (window.Plotly) {
    Plotly.react(
      "chart-bench",
      [
        { x: modelNames, y: cvVals, name: "CV R² (5-Fold Train)", type: "bar", marker: { color: "#0ea5e9" } },
        { x: modelNames, y: testVals, name: "Test R² (Held-out)", type: "bar", marker: { color: "#15803d" } },
      ],
      {
        title: `Cross-Validation vs. Held-Out Test R² (${title})`,
        barmode: "group",
        yaxis: { title: "R² Score", range: [0, 1.05] },
        margin: { t: 48, r: 24, b: 52, l: 54 },
      },
      { responsive: true }
    );

    // Feature Importance
    const pairs = BUNDLE.features
      .map((f) => ({ label: BUNDLE.feature_labels[f], val: M.importance[f] || 0 }))
      .sort((a, b) => a.val - b.val);

    Plotly.react(
      "chart-importance",
      [
        {
          x: pairs.map((p) => p.val),
          y: pairs.map((p) => p.label),
          type: "bar",
          orientation: "h",
          marker: { color: "#10b981" },
        },
      ],
      {
        title: "Permutation Importance (Drop in R²)",
        xaxis: { title: "Drop in R²" },
        margin: { t: 44, r: 20, b: 48, l: 195 },
      },
      { responsive: true }
    );

    // Parity Plot
    const act = M.test_predictions.actual;
    const prd = M.test_predictions.predicted;
    Plotly.react(
      "chart-parity",
      [
        {
          x: act,
          y: prd,
          mode: "markers",
          type: "scatter",
          name: "Held-out Test Points",
          marker: { size: 8, color: "#10b981", opacity: 0.85 },
        },
        {
          x: [0, 100],
          y: [0, 100],
          mode: "lines",
          type: "scatter",
          name: "1:1 Perfect Fit",
          line: { dash: "dash", color: "#ef4444", width: 2 },
        },
      ],
      {
        title: "Predicted vs. Actual Removal Efficiency",
        xaxis: { title: "Actual Removal (%)", range: [0, 100] },
        yaxis: { title: "Predicted Removal (%)", range: [0, 100] },
        margin: { t: 44, r: 20, b: 48, l: 58 },
      },
      { responsive: true }
    );
  }

  // Tab 4 Profile & Stats
  $("profile-list").innerHTML = `
    <li><strong>Active Dye:</strong> ${title}</li>
    <li><strong>Dye Class:</strong> ${info.class}</li>
    <li><strong>Optimal pH Window:</strong> ${info.optimal_pH}</li>
    <li><strong>Adsorption Mechanism:</strong> ${info.mechanism}</li>
    <li><strong>Observed Behavior:</strong> ${info.notes}</li>
    <li><strong>Dataset Rows:</strong> ${M.n_rows} clean rows (${M.n_train} train / ${M.n_test} held-out test)</li>
    <li><strong>Algorithms Benchmarked:</strong> ${modelNames.join(", ")}</li>
    <li><strong>Validation Strategy:</strong> 80/20 train/test split with 5-fold GridSearchCV restricted to training folds.</li>
  `;

  $("stats-title").textContent = `Feature Statistics (${title})`;
  const statsOrder = ["count", "mean", "std", "min", "50%", "max"];
  const colsOrder = [...BUNDLE.features, "removal_pct"];
  const statsBody = $("stats-table").querySelector("tbody");
  statsBody.innerHTML = "";
  statsOrder.forEach((stat) => {
    const tr = document.createElement("tr");
    const cells = colsOrder
      .map((col) => {
        const val = dyeObj.stats[col][stat];
        return `<td>${stat === "count" ? Number(val).toFixed(0) : Number(val).toFixed(2)}</td>`;
      })
      .join("");
    tr.innerHTML = `<td><strong>${stat}</strong></td>${cells}`;
    statsBody.appendChild(tr);
  });

  // Preview rows (first 50)
  const prevBody = $("preview-table").querySelector("tbody");
  prevBody.innerHTML = "";
  dyeObj.rows.slice(0, 50).forEach((r, idx) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${idx + 1}</td>
      <td>${Number(r.pH).toFixed(2)}</td>
      <td>${Number(r.dosage_g_L).toFixed(2)}</td>
      <td>${Number(r.conc_mg_L).toFixed(0)}</td>
      <td>${Number(r.time_min).toFixed(0)}</td>
      <td>${Number(r.temp_C).toFixed(0)}</td>
      <td><strong>${Number(r.removal_pct).toFixed(2)}</strong></td>
    `;
    prevBody.appendChild(tr);
  });
}

function downloadActiveCsv() {
  const dyeObj = BUNDLE.dyes[ACTIVE_DYE];
  const cols = [...BUNDLE.features, "removal_pct"];
  const lines = [cols.join(",")];
  dyeObj.rows.forEach((r) => {
    lines.push(cols.map((c) => r[c]).join(","));
  });
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `dataset_${dyeObj.slug}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

function selectDye(dye) {
  ACTIVE_DYE = dye;
  setMidpointValues();
  renderSliders();
  renderStaticDyeChartsAndTables();
  updatePredictionAndCurves();
}

function setupTabs() {
  const tabs = document.querySelectorAll(".tab");
  const panels = document.querySelectorAll(".tab-panel");

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((t) => {
        t.classList.remove("active");
        t.setAttribute("aria-selected", "false");
      });
      panels.forEach((p) => p.classList.remove("active"));

      tab.classList.add("active");
      tab.setAttribute("aria-selected", "true");
      const targetId = tab.getAttribute("data-tab");
      $(targetId).classList.add("active");

      if (window.Plotly) {
        ["chart-dosage", "chart-bench", "chart-importance", "chart-parity", "chart-ph"].forEach((cid) => {
          const el = $(cid);
          if (el && el.data) {
            Plotly.Plots.resize(el);
          }
        });
      }
    });
  });
}

async function init() {
  setupTabs();

  try {
    const resp = await fetch("data/models_bundle.json");
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} while fetching models_bundle.json`);
    }
    BUNDLE = await resp.json();
    $("loading-banner").classList.add("hidden");

    const select = $("dye-select");
    const dyeNames = Object.keys(BUNDLE.registry);
    dyeNames.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d;
      opt.textContent = titleCase(d);
      select.appendChild(opt);
    });

    select.addEventListener("change", () => selectDye(select.value));
    $("target-slider").addEventListener("input", updatePredictionAndCurves);
    $("btn-midpoint").addEventListener("click", () => {
      setMidpointValues();
      renderSliders();
      updatePredictionAndCurves();
    });
    $("btn-optimal").addEventListener("click", () => {
      setOptimalPresetValues();
      renderSliders();
      updatePredictionAndCurves();
    });
    $("btn-download-csv").addEventListener("click", downloadActiveCsv);

    selectDye(dyeNames[0]);
  } catch (err) {
    $("loading-banner").classList.add("hidden");
    const errEl = $("error-banner");
    errEl.textContent = `Failed to load EcoDyePredict model bundle: ${err.message}`;
    errEl.classList.remove("hidden");
  }
}

window.addEventListener("DOMContentLoaded", init);
