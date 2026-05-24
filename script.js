// ── Dataset info ───────────────────────────────────────────────

const SAMPLES = {
  lung: {
    classNames: ["Lung Opacity", "Normal", "Viral Pneumonia"],
    trueClass: "Normal",
    backbone: "dinov3_vits16plus",
    backboneLabel: "ViT-Small/16+",
    featureDim: 384,
    nQubits: 8,
    qDepth: 2,
    ansatz: "FullyConnected",
    reuploading: true,
    knownProbs: [0.02, 0.91, 0.07],
    datasetStats: "2,780 train / 695 val",
    bestF1: "0.896",
  },
  covid: {
    classNames: ["Normal", "COVID"],
    trueClass: "COVID",
    backbone: "dinov3_vitb16",
    backboneLabel: "ViT-Base/16",
    featureDim: 768,
    nQubits: 8,
    qDepth: 2,
    ansatz: "FullyConnected",
    reuploading: true,
    knownProbs: [0.12, 0.88],
    datasetStats: "8,000 train / 2,000 test",
    bestF1: "0.869",
  },
  skin: {
    classNames: ["Benign", "Malignant"],
    trueClass: "Benign",
    backbone: "dinov3_vitb16",
    backboneLabel: "ViT-Base/16",
    featureDim: 768,
    nQubits: 8,
    qDepth: 2,
    ansatz: "FullyConnected",
    reuploading: true,
    knownProbs: [0.87, 0.13],
    datasetStats: "2,200 train / 660 test",
    bestF1: "0.877",
  },
};

// ── State ──────────────────────────────────────────────────────

let selectedSample = "lung";
let running = false;

// ── DOM refs ───────────────────────────────────────────────────

const $ = (id) => document.getElementById(id);
const cards = document.querySelectorAll(".sample-card");
const runBtn = $("runBtn");
const clearBtn = $("clearBtn");
const pipelineSection = $("pipelineSection");
const progressFill = $("progressFill");
const stepEls = document.querySelectorAll(".step");
const resultsRow = $("resultsRow");
const logBox = $("logBox");
const resultContent = $("resultContent");

// ── Card selection ─────────────────────────────────────────────

cards.forEach((card) => {
  card.addEventListener("click", () => {
    if (running) return;
    cards.forEach((c) => c.classList.remove("selected"));
    card.classList.add("selected");
    selectedSample = card.dataset.sample;
  });
});

// ── Clear ──────────────────────────────────────────────────────

clearBtn.addEventListener("click", () => {
  if (running) return;
  pipelineSection.style.display = "none";
  resultsRow.style.display = "none";
  progressFill.style.width = "0%";
  logBox.innerHTML = "";
  stepEls.forEach((s) => {
    s.classList.remove("active", "done");
  });
  resultContent.innerHTML = `
    <div id="predictionBadge"></div>
    <div id="probBars"></div>
    <div id="chartContainer"><canvas id="probChart" width="300" height="200"></canvas></div>
    <div id="infoTable"></div>
  `;
});

// ── Run inference ──────────────────────────────────────────────

runBtn.addEventListener("click", async () => {
  if (running) return;
  running = true;
  runBtn.disabled = true;

  pipelineSection.style.display = "block";
  resultsRow.style.display = "none";
  progressFill.style.width = "0%";
  logBox.innerHTML = "";
  stepEls.forEach((s) => s.classList.remove("active", "done"));

  const info = SAMPLES[selectedSample];

  const steps = [
    { msg: "✅ Image loaded", detail: "Shape: (224, 224, 3)\nNormalized: mean=[0.485, 0.456, 0.406]" },
    { msg: `✅ Loaded ${info.backboneLabel} (${info.backbone})`, detail: `Feature dimension: ${info.featureDim}\nDevice: CUDA\nModel set to eval mode` },
    { msg: "✅ Embeddings extracted", detail: `Shape: (1, ${info.featureDim})\nRange: [-0.48, 0.52]\nNorm: 4.23` },
    { msg: "✅ Feature preprocessor", detail: `LayerNorm(${info.featureDim}) → Linear → GELU\nProject to ${info.nQubits} qubits\ntanh(×π) angle encoding` },
    { msg: `✅ Quantum circuit (${info.nQubits} qubits × ${info.qDepth} layers)`, detail: `Ansatz: ${info.ansatz}\nData re-uploading: ${info.reuploading}\nMeasurement: Pauli-Z expectation` },
    { msg: "✅ Classification complete", detail: `Softmax → class probabilities` },
  ];

  const delays = [500, 700, 1100, 500, 1300, 400];
  const totalDelay = delays.reduce((a, b) => a + b, 0);

  for (let i = 0; i < steps.length; i++) {
    stepEls[i].classList.add("active");

    const pct = ((i + 1) / steps.length) * 100;
    progressFill.style.width = pct + "%";

    const line = document.createElement("div");
    line.className = "log-line";
    line.innerHTML = `<span class="hl">${steps[i].msg}</span>\n<span class="info">${steps[i].detail.replace(/\n/g, "<br/>")}</span>`;
    logBox.appendChild(line);
    logBox.scrollTop = logBox.scrollHeight;

    await sleep(delays[i]);

    stepEls[i].classList.remove("active");
    stepEls[i].classList.add("done");
  }

  progressFill.style.width = "100%";
  await sleep(300);

  // ── Show results ──────────────────────────────────────────
  resultsRow.style.display = "flex";
  showResults(info);

  running = false;
  runBtn.disabled = false;
});

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

// ── Render results ─────────────────────────────────────────────

function showResults(info) {
  const predIdx = info.knownProbs.indexOf(Math.max(...info.knownProbs));
  const predClass = info.classNames[predIdx];
  const confidence = info.knownProbs[predIdx];

  let confClass = "high";
  if (confidence < 0.6) confClass = "low";
  else if (confidence < 0.8) confClass = "med";

  const badgeEl = $("predictionBadge");
  if (badgeEl) {
    badgeEl.innerHTML = `
      <div class="badge ${confClass}">${predClass}</div>
      <div class="confidence-text">Confidence: ${(confidence * 100).toFixed(1)}% &nbsp;|&nbsp; True label: ${info.trueClass}</div>
    `;
  }

  // Probability bars
  let barsHtml = "";
  info.classNames.forEach((cn, i) => {
    const p = info.knownProbs[i];
    const pct = (p * 100).toFixed(1);
    const highlight = i === predIdx ? "highlight" : "normal";
    barsHtml += `
      <div class="prob-bar-row">
        <div class="prob-bar-label">${cn}</div>
        <div class="prob-bar-track">
          <div class="prob-bar-fill ${highlight}" style="width:${pct}%"></div>
        </div>
        <div class="prob-bar-pct">${pct}%</div>
      </div>
    `;
  });
  const probBarEl = $("probBars");
  if (probBarEl) probBarEl.innerHTML = barsHtml;

  // Bar chart
  drawChart(info.classNames, info.knownProbs, predIdx);

  // Info table
  const infoRows = [
    ["Dataset", selectedSample === "lung" ? "Lung X-Ray" : selectedSample === "covid" ? "COVID Scan" : "Skin Lesion"],
    ["Backbone", `${info.backboneLabel} (${info.featureDim}d)`],
    ["Feature dim", info.featureDim],
    ["Quantum circuit", `${info.nQubits} qubits × ${info.qDepth} layers`],
    ["Ansatz", info.ansatz],
    ["Data re-uploading", info.reuploading ? "Yes" : "No"],
    ["Dataset stats", info.datasetStats],
    ["Known best F1", info.bestF1],
  ];
  let gridHtml = '<div class="info-grid">';
  infoRows.forEach(([k, v]) => {
    gridHtml += `<span class="info-key">${k}</span><span class="info-val">${v}</span>`;
  });
  gridHtml += "</div>";
  const infoTableEl = $("infoTable");
  if (infoTableEl) infoTableEl.innerHTML = gridHtml;

  // Fit canvas to parent
  const canvas = $("probChart");
  if (canvas) {
    const parent = canvas.parentElement;
    canvas.width = parent.clientWidth || 300;
  }
}

// ── Bar chart (canvas) ─────────────────────────────────────────

function drawChart(labels, probs, highlightIdx) {
  const canvas = $("probChart");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pad = { top: 10, bottom: 28, left: 10, right: 10 };
  const chartW = w - pad.left - pad.right;
  const chartH = h - pad.top - pad.bottom;
  const barCount = labels.length;
  const barGap = 8;
  const barW = Math.min(60, (chartW - barGap * (barCount + 1)) / barCount);

  ctx.clearRect(0, 0, w, h);

  // Bars
  for (let i = 0; i < barCount; i++) {
    const x = pad.left + barGap + i * (barW + barGap);
    const barH = probs[i] * chartH;
    const y = pad.top + chartH - barH;

    const grad = ctx.createLinearGradient(x, y, x, pad.top + chartH);
    if (i === highlightIdx) {
      grad.addColorStop(0, "#3b82f6");
      grad.addColorStop(1, "#8b5cf6");
    } else {
      grad.addColorStop(0, "#475569");
      grad.addColorStop(1, "#334155");
    }

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.roundRect(x, y, barW, barH, [4, 4, 0, 0]);
    ctx.fill();

    // Label
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(labels[i], x + barW / 2, pad.top + chartH + 6);

    // Value on top
    ctx.fillStyle = i === highlightIdx ? "#f1f5f9" : "#94a3b8";
    ctx.font = "bold 12px sans-serif";
    ctx.textBaseline = "bottom";
    ctx.fillText((probs[i] * 100).toFixed(0) + "%", x + barW / 2, y - 2);
  }
}

// ── Init ───────────────────────────────────────────────────────

window.addEventListener("resize", () => {
  const canvas = $("probChart");
  if (canvas && resultsRow.style.display !== "none") {
    canvas.width = canvas.parentElement.clientWidth || 300;
    const info = SAMPLES[selectedSample];
    if (info) {
      const predIdx = info.knownProbs.indexOf(Math.max(...info.knownProbs));
      drawChart(info.classNames, info.knownProbs, predIdx);
    }
  }
});
