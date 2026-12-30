/* NeuroGenesis Brain Studio — Interactive Frontend Controller */

const REGION_META = {
  vis_in:    { label: "Retina",     color: "#3b82f6", cx: 0.09, cy: 0.135, rx: 0.055, ry: 0.068 },
  touch_in:  { label: "Touch In",   color: "#d97706", cx: 0.09, cy: 0.378, rx: 0.050, ry: 0.062 },
  taste_in:  { label: "Taste In",   color: "#dc2626", cx: 0.09, cy: 0.622, rx: 0.050, ry: 0.062 },
  sound_in:  { label: "Sound In",   color: "#7c3aed", cx: 0.09, cy: 0.865, rx: 0.050, ry: 0.060 },
  V_IT:      { label: "V1 → IT Visual", color: "#2563eb", cx: 0.30, cy: 0.135, rx: 0.085, ry: 0.068 },
  S1_TOUCH:  { label: "S1 Touch",   color: "#b45309", cx: 0.30, cy: 0.378, rx: 0.075, ry: 0.064 },
  GC_TASTE:  { label: "GC Taste",   color: "#c8372d", cx: 0.30, cy: 0.622, rx: 0.075, ry: 0.064 },
  A1_SOUND:  { label: "A1 Sound",   color: "#6d28d9", cx: 0.30, cy: 0.865, rx: 0.070, ry: 0.062 },
  MAC_HUB:   { label: "MAC Association Hub", color: "#0f766e", cx: 0.56, cy: 0.50, rx: 0.115, ry: 0.24 },
  LANG_NOUN: { label: "LANG Nouns", color: "#1e293b", cx: 0.81, cy: 0.30, rx: 0.075, ry: 0.11 },
  LANG_ATTR: { label: "LANG Attrs", color: "#047857", cx: 0.81, cy: 0.70, rx: 0.075, ry: 0.11 },
  noun_in:   { label: "Noun Ear",   color: "#475569", cx: 0.94, cy: 0.30, rx: 0.036, ry: 0.095 },
  attr_in:   { label: "Attr Ear",   color: "#059669", cx: 0.94, cy: 0.70, rx: 0.036, ry: 0.095 },
};

const INH_PARENT = {
  V_IT_inh: "V_IT",
  S1_inh: "S1_TOUCH",
  GC_inh: "GC_TASTE",
  A1_inh: "A1_SOUND",
  MAC_inh: "MAC_HUB",
  LANG_noun_inh: "LANG_NOUN",
  LANG_attr_inh: "LANG_ATTR",
};

const ANATOMICAL_TRACTS = [
  ["vis_in", "V_IT"], ["touch_in", "S1_TOUCH"], ["taste_in", "GC_TASTE"], ["sound_in", "A1_SOUND"],
  ["V_IT", "MAC_HUB"], ["S1_TOUCH", "MAC_HUB"], ["GC_TASTE", "MAC_HUB"], ["A1_SOUND", "MAC_HUB"],
  ["MAC_HUB", "LANG_NOUN"], ["MAC_HUB", "LANG_ATTR"],
  ["V_IT", "LANG_NOUN"], ["S1_TOUCH", "LANG_ATTR"], ["GC_TASTE", "LANG_ATTR"], ["A1_SOUND", "LANG_ATTR"],
  ["noun_in", "LANG_NOUN"], ["attr_in", "LANG_ATTR"],
];

const RASTER_ROWS = ["vis_in", "touch_in", "taste_in", "sound_in", "V_IT", "S1_TOUCH", "GC_TASTE", "A1_SOUND", "MAC_HUB", "LANG_NOUN", "LANG_ATTR"];

const PAINT_SWATCHES = [
  "#e02424", "#f59e0b", "#facc15", "#22c55e",
  "#38bdf8", "#2563eb", "#7c2d12", "#f8fafc",
  "#94a3b8", "#f472b6", "#fb923c", "#0d1016",
];

const state = {
  info: null,
  concepts: [],
  conceptMap: {},
  selectedConcept: "apple",
  paintGrid: createBlankGrid(),
  paintColor: PAINT_SWATCHES[0],
  painting: false,
  customTouch: null,
  customTaste: null,
  customSound: null,
  neuronPos: [],
  trace: null,
  playing: true,
  playSpeed: 0.35,
  cursorIdx: 0,
  simClockMs: 0,
  lastFrameTs: null,
  lastTaughtWord: null,
};

function createBlankGrid() {
  return Array.from({ length: 24 }, () =>
    Array.from({ length: 24 }, () => [0.05, 0.06, 0.09])
  );
}

function cloneGrid(g) {
  return g.map(row => row.map(px => [px[0], px[1], px[2]]));
}

function hexToRgb01(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function drawGrid24(canvas, grid) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(24, 24);
  if (!grid) {
    for (let i = 0; i < img.data.length; i += 4) {
      img.data[i] = 16; img.data[i + 1] = 19; img.data[i + 2] = 26; img.data[i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return;
  }
  let p = 0;
  for (let y = 0; y < 24; y++) {
    for (let x = 0; x < 24; x++) {
      const rgb = grid[y][x];
      img.data[p++] = Math.round(Math.max(0, Math.min(1, rgb[0])) * 255);
      img.data[p++] = Math.round(Math.max(0, Math.min(1, rgb[1])) * 255);
      img.data[p++] = Math.round(Math.max(0, Math.min(1, rgb[2])) * 255);
      img.data[p++] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function buildNeuronLayout(populations) {
  const pos = [];
  for (const pop of populations) {
    const parentKey = INH_PARENT[pop.name] || pop.name;
    const meta = REGION_META[parentKey] || { cx: 0.5, cy: 0.5, rx: 0.05, ry: 0.05, color: "#64748b" };
    const isInh = pop.is_inhibitory;
    const n = pop.size;
    const cols = Math.max(2, Math.ceil(Math.sqrt(n * (meta.rx / Math.max(0.01, meta.ry)))));
    const rows = Math.max(1, Math.ceil(n / cols));
    for (let k = 0; k < n; k++) {
      const idx = pop.start + k;
      let nx, ny;
      if (isInh) {
        const ang = (k / Math.max(1, n)) * Math.PI * 2;
        nx = meta.cx + Math.cos(ang) * meta.rx * 0.96;
        ny = meta.cy + Math.sin(ang) * meta.ry * 0.96;
      } else {
        const c = k % cols;
        const r = Math.floor(k / cols);
        const fx = cols > 1 ? (c / (cols - 1)) * 2 - 1 : 0;
        const fy = rows > 1 ? (r / (rows - 1)) * 2 - 1 : 0;
        nx = meta.cx + fx * meta.rx * 0.78;
        ny = meta.cy + fy * meta.ry * 0.78;
      }
      pos[idx] = { x: nx, y: ny, pop: pop.name, parent: parentKey, color: meta.color, inh: isInh };
    }
  }
  state.neuronPos = pos;
}

// ---------------------------------------------------------------------------
// API Helpers
// ---------------------------------------------------------------------------

async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json();
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json();
}

// ---------------------------------------------------------------------------
// UI Rendering
// ---------------------------------------------------------------------------

function renderStageBar() {
  const strip = document.getElementById("stageStrip");
  strip.innerHTML = "";
  const active = state.info.active_stage;
  for (const st of state.info.stages) {
    const btn = document.createElement("button");
    btn.className = "stage-btn" + (st.stage_id === active ? " active" : "");
    btn.disabled = !st.available;
    btn.innerHTML = `
      <div class="st-num">Stage ${st.stage_id}</div>
      <div class="st-name">${st.name}</div>
      <div class="st-age">${st.age_label.split("(")[0].trim()}</div>
    `;
    btn.addEventListener("click", async () => {
      state.info = await apiPost("/api/stage", { stage_id: st.stage_id });
      renderStageBar();
      updateHeaderStatus();
      await runPerception();
    });
    strip.appendChild(btn);
  }
  const cur = state.info.stages.find(s => s.stage_id === active);
  if (cur) {
    document.getElementById("stageDesc").innerHTML =
      `<strong>Stage ${cur.stage_id} · ${cur.name} (${cur.age_label}):</strong> ${cur.description}`;
  }
  document.getElementById("readoutStageTag").textContent = `Stage ${active}`;
}

function updateHeaderStatus() {
  const sum = state.info.summary;
  document.getElementById("pillStats").textContent =
    `${sum.n_neurons} neurons · ${(sum.n_synapses / 1000).toFixed(0)}k synapses`;
  document.getElementById("freeSlotsPill").textContent = `${sum.free_neurogenesis_slots} spare slots`;
  document.getElementById("sleepLog").textContent =
    `Sleep cycles completed: ${sum.sleep_cycles_completed} · Known nouns: ${sum.known_nouns.length}`;
  const lp = document.getElementById("lesionPill");
  if (state.info.lesion_fraction > 0) {
    lp.style.display = "inline-block";
    lp.textContent = `Lesion: ${Math.round(state.info.lesion_fraction * 100)}% (${state.info.lesioned_count} neurons)`;
  } else {
    lp.style.display = "none";
  }
}

function renderConceptGrid() {
  const grid = document.getElementById("conceptGrid");
  grid.innerHTML = "";
  for (const item of state.concepts) {
    const btn = document.createElement("button");
    btn.className = "concept-chip" + (item.name === state.selectedConcept ? " active" : "");
    btn.title = `${item.name}${item.is_novel ? " (unseen novel)" : ""}: ${item.description}`;
    const cv = document.createElement("canvas");
    cv.width = 24; cv.height = 24;
    drawGrid24(cv, item.image);
    const lbl = document.createElement("span");
    lbl.textContent = item.is_novel ? `${item.name}*` : item.name;
    btn.appendChild(cv);
    btn.appendChild(lbl);
    btn.addEventListener("click", () => selectConcept(item.name, true));
    grid.appendChild(btn);
  }
}

function selectConcept(name, triggerPerceive = false) {
  const item = state.conceptMap[name];
  if (!item) return;
  state.selectedConcept = name;
  state.paintGrid = cloneGrid(item.image);
  state.customTouch = [...item.touch];
  state.customTaste = [...item.taste];
  state.customSound = [...item.sound];
  document.getElementById("activeConceptBadge").textContent = name;
  drawGrid24(document.getElementById("paintCanvas"), state.paintGrid);
  syncSlidersFromState();
  renderConceptGrid();
  if (triggerPerceive) runPerception();
}

function initPaintCanvas() {
  const pal = document.getElementById("paintPalette");
  pal.innerHTML = "";
  PAINT_SWATCHES.forEach((hex, idx) => {
    const sw = document.createElement("button");
    sw.className = "swatch" + (idx === 0 ? " active" : "");
    sw.style.background = hex;
    sw.title = hex;
    sw.addEventListener("click", () => {
      state.paintColor = hex;
      pal.querySelectorAll(".swatch").forEach(s => s.classList.remove("active"));
      sw.classList.add("active");
    });
    pal.appendChild(sw);
  });

  const cv = document.getElementById("paintCanvas");
  const paintAt = (ev) => {
    const rect = cv.getBoundingClientRect();
    const x = Math.floor(((ev.clientX - rect.left) / rect.width) * 24);
    const y = Math.floor(((ev.clientY - rect.top) / rect.height) * 24);
    const rgb = hexToRgb01(state.paintColor);
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (dx * dx + dy * dy <= 1) {
          const xx = x + dx, yy = y + dy;
          if (xx >= 0 && xx < 24 && yy >= 0 && yy < 24) {
            state.paintGrid[yy][xx] = [...rgb];
          }
        }
      }
    }
    drawGrid24(cv, state.paintGrid);
  };

  cv.addEventListener("pointerdown", (e) => { state.painting = true; paintAt(e); });
  cv.addEventListener("pointermove", (e) => { if (state.painting) paintAt(e); });
  window.addEventListener("pointerup", () => { state.painting = false; });

  document.getElementById("btnPaintClear").addEventListener("click", () => {
    state.paintGrid = createBlankGrid();
    drawGrid24(cv, state.paintGrid);
  });
  document.getElementById("btnPaintReload").addEventListener("click", () => {
    selectConcept(state.selectedConcept, false);
  });
}

function initSliders() {
  const container = document.getElementById("sliderContainer");
  container.innerHTML = "";
  const groups = [
    { key: "touch", title: "Touch (8D)", dims: state.info.dimensions.touch, arrKey: "customTouch" },
    { key: "taste", title: "Taste & Smell (10D)", dims: state.info.dimensions.taste, arrKey: "customTaste" },
    { key: "sound", title: "Sound (6D)", dims: state.info.dimensions.sound, arrKey: "customSound" },
  ];
  for (const g of groups) {
    const h = document.createElement("div");
    h.style.cssText = "font-size:11px;font-weight:700;margin-top:8px;color:var(--ink);";
    h.textContent = g.title;
    container.appendChild(h);
    const grid = document.createElement("div");
    grid.className = "slider-grid";
    g.dims.forEach((dim, i) => {
      const wrap = document.createElement("div");
      wrap.className = "slider-item";
      wrap.innerHTML = `
        <label><span>${dim.replace(/_/g, " ")}</span><span class="mono" id="sv-${g.key}-${i}">0.50</span></label>
        <input type="range" id="sl-${g.key}-${i}" min="0" max="1" step="0.02" value="0.5" />
      `;
      const input = wrap.querySelector("input");
      input.addEventListener("input", () => {
        const v = parseFloat(input.value);
        state[g.arrKey][i] = v;
        document.getElementById(`sv-${g.key}-${i}`).textContent = v.toFixed(2);
      });
      grid.appendChild(wrap);
    });
    container.appendChild(grid);
  }
}

function syncSlidersFromState() {
  [["touch", state.customTouch], ["taste", state.customTaste], ["sound", state.customSound]].forEach(([k, arr]) => {
    if (!arr) return;
    arr.forEach((v, i) => {
      const el = document.getElementById(`sl-${k}-${i}`);
      const lb = document.getElementById(`sv-${k}-${i}`);
      if (el) el.value = v;
      if (lb) lb.textContent = Number(v).toFixed(2);
    });
  });
}

// ---------------------------------------------------------------------------
// Perception & Readout Rendering
// ---------------------------------------------------------------------------

async function runPerception() {
  const useVis = document.getElementById("modVision").checked;
  const useTouch = document.getElementById("modTouch").checked;
  const useTaste = document.getElementById("modTaste").checked;
  const useSound = document.getElementById("modSound").checked;
  const useWord = document.getElementById("modWord").checked;
  const rawWords = document.getElementById("wordInput").value.trim();

  const payload = {};
  if (useVis) payload.image = state.paintGrid;
  if (useTouch) payload.touch = state.customTouch;
  if (useTaste) payload.taste = state.customTaste;
  if (useSound) payload.sound = state.customSound;
  if (useWord) {
    const tokens = rawWords ? rawWords.split(/[\s,]+/).filter(Boolean) : [state.selectedConcept];
    payload.words = tokens;
  }

  if (!useVis && !useTouch && !useTaste && !useSound && !useWord) {
    document.getElementById("modVision").checked = true;
    payload.image = state.paintGrid;
  }

  const data = await apiPost("/api/perceive", payload);
  loadTrace(data);
}

function loadTrace(data) {
  state.trace = data;
  state.cursorIdx = 0;
  state.simClockMs = 0;
  state.playing = true;
  state.lastFrameTs = null;
  document.getElementById("btnPlayPause").textContent = "Pause";

  // Telemetry boxes
  document.getElementById("mTotalSpikes").textContent = data.total_spikes.toLocaleString();
  document.getElementById("mActiveFrac").textContent =
    `${(data.active_neuron_fraction * 100).toFixed(1)}% (${data.active_neuron_count}/${data.n_neurons})`;
  document.getElementById("mSynOps").textContent = data.synaptic_ops.toLocaleString();
  document.getElementById("mSimul").textContent = data.simultaneous_count;

  const badge = document.getElementById("auditBadge");
  badge.textContent = data.strictly_sequential
    ? `0 simultaneous · 100% 1-at-a-time`
    : `${data.simultaneous_count} simultaneous`;

  // Spoken nouns
  const nounEl = document.getElementById("nounPredictions");
  if (data.stage_id < 5) {
    nounEl.innerHTML = `<span class="empty-note">Pre-verbal developmental stage (Stage ${data.stage_id}): language cortex not yet myelinated.</span>`;
  } else if (!data.predicted_nouns.length) {
    nounEl.innerHTML = `<span class="empty-note">No object noun crossed firing threshold.</span>`;
  } else {
    nounEl.innerHTML = data.predicted_nouns.slice(0, 5).map((item, idx) => `
      <div class="bar-row">
        <span style="font-weight:${idx === 0 ? 700 : 500};">${item.word}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.round(item.confidence * 100)}%;background:${idx === 0 ? "var(--accent)" : "#64748b"};"></div></div>
        <span class="mono" style="text-align:right;">${Math.round(item.confidence * 100)}%</span>
      </div>
    `).join("");
  }

  // Attributes
  const attrEl = document.getElementById("attrPredictions");
  if (!data.predicted_attributes.length) {
    attrEl.innerHTML = `<span class="empty-note">${data.stage_id < 5 ? "Pre-verbal stage." : "None evoked."}</span>`;
  } else {
    attrEl.innerHTML = data.predicted_attributes.slice(0, 10)
      .map(a => `<span class="attr-tag">${a.word}</span>`).join("");
  }

  // Visual Imagery comparison
  drawGrid24(document.getElementById("inputThumb"), data.input_image);
  drawGrid24(document.getElementById("imaginedThumb"), data.imagined_image);

  // Sensory decoded bars
  renderSensoryBars("touchBars", state.info.dimensions.touch, data.imagined_touch, "var(--touch)", "S1_TOUCH silent at this stage.");
  renderSensoryBars("tasteBars", state.info.dimensions.taste, data.imagined_taste, "var(--taste)", "GC_TASTE silent at this stage.");
  renderSensoryBars("soundBars", state.info.dimensions.sound, data.imagined_sound, "var(--sound)", "A1_SOUND silent at this stage.");

  drawBrainFrame();
  drawRaster();
}

function renderSensoryBars(elId, dims, values, color, emptyMsg) {
  const el = document.getElementById(elId);
  if (!values) {
    el.innerHTML = `<span class="empty-note">${emptyMsg}</span>`;
    return;
  }
  // Show top 6 most informative or key dimensions cleanly
  const pairs = dims.map((d, i) => ({ name: d.replace(/_/g, " "), val: values[i] }));
  el.innerHTML = pairs.map(p => `
    <div class="bar-row">
      <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${p.name}">${p.name}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.round(p.val * 100)}%;background:${color};"></div></div>
      <span class="mono" style="text-align:right;">${p.val.toFixed(2)}</span>
    </div>
  `).join("");
}

// ---------------------------------------------------------------------------
// Real-Time Strictly Sequential Canvas & Spike Raster Rendering
// ---------------------------------------------------------------------------

function resizeHiDpi(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(100, Math.round(rect.width * dpr));
  const h = Math.max(100, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

function drawBrainFrame() {
  const canvas = document.getElementById("brainCanvas");
  const { ctx, w, h } = resizeHiDpi(canvas);

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#fbfaf7";
  ctx.fillRect(0, 0, w, h);

  // 1. Subtle anatomical tract guides
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = "rgba(100, 116, 139, 0.14)";
  for (const [a, b] of ANATOMICAL_TRACTS) {
    const ma = REGION_META[a], mb = REGION_META[b];
    if (!ma || !mb) continue;
    ctx.beginPath();
    ctx.moveTo(ma.cx * w, ma.cy * h);
    ctx.quadraticCurveTo(((ma.cx + mb.cx) * 0.5) * w, ((ma.cy + mb.cy) * 0.5 - 0.03) * h, mb.cx * w, mb.cy * h);
    ctx.stroke();
  }

  // 2. Cortical region envelopes & labels
  for (const [key, m] of Object.entries(REGION_META)) {
    const cx = m.cx * w, cy = m.cy * h, rx = m.rx * w, ry = m.ry * h;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
    ctx.fill();
    ctx.strokeStyle = m.color + "55";
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.fillStyle = "#334155";
    ctx.font = "600 11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(m.label, cx, cy - ry - 5);

    if (state.trace && state.trace.region_spike_counts && state.trace.region_spike_counts[key] !== undefined) {
      const cnt = state.trace.region_spike_counts[key];
      ctx.fillStyle = cnt > 0 ? m.color : "#94a3b8";
      ctx.font = "600 10px ui-monospace, SFMono-Regular, monospace";
      ctx.fillText(`${cnt} spk`, cx, cy + ry + 12);
    }
  }

  // 3. One dot per neuron in the loaded checkpoint
  for (let i = 0; i < state.neuronPos.length; i++) {
    const p = state.neuronPos[i];
    if (!p) continue;
    ctx.beginPath();
    ctx.arc(p.x * w, p.y * h, p.inh ? 1.8 : 2.1, 0, Math.PI * 2);
    ctx.fillStyle = p.inh ? "rgba(148, 163, 184, 0.35)" : "rgba(100, 116, 139, 0.22)";
    ctx.fill();
  }

  const trace = state.trace;
  if (!trace || !trace.events.length) return;

  const evs = trace.events;
  const maxIdx = Math.min(state.cursorIdx, evs.length);
  const nowMs = state.simClockMs;

  // 4. Recent spike afterglow & causal axonal rays
  const startWin = Math.max(0, maxIdx - 80);
  for (let i = startWin; i < maxIdx; i++) {
    const ev = evs[i];
    const age = nowMs - ev.t;
    if (age < 0 || age > 16.0) continue;
    const alpha = Math.max(0.06, 1.0 - age / 16.0);
    const dst = state.neuronPos[ev.n];
    if (!dst) continue;

    if (ev.src >= 0 && state.neuronPos[ev.src] && age < 6.0) {
      const src = state.neuronPos[ev.src];
      const rayAlpha = Math.max(0.08, (1.0 - age / 6.0) * 0.65);
      ctx.beginPath();
      ctx.moveTo(src.x * w, src.y * h);
      ctx.lineTo(dst.x * w, dst.y * h);
      ctx.strokeStyle = hexAlpha(dst.color, rayAlpha);
      ctx.lineWidth = i === maxIdx - 1 ? 2.2 : 1.0;
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(dst.x * w, dst.y * h, (i === maxIdx - 1 ? 5.6 : 2.6 + alpha * 2.0), 0, Math.PI * 2);
    ctx.fillStyle = hexAlpha(dst.color, alpha);
    ctx.fill();
  }

  // 5. Highlight the EXACT SINGLE active spike right now (strict 1-at-a-time!)
  if (maxIdx > 0) {
    const cur = evs[maxIdx - 1];
    const p = state.neuronPos[cur.n];
    if (p) {
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, 9.5, 0, Math.PI * 2);
      ctx.strokeStyle = p.color;
      ctx.lineWidth = 2.0;
      ctx.stroke();
    }
    const srcPop = cur.src >= 0 && state.neuronPos[cur.src]
      ? `${state.neuronPos[cur.src].pop}#${cur.src}`
      : "External Sensory Receptor";
    document.getElementById("eventInspectorLeft").textContent =
      `Firing NOW (1-at-a-time): ${cur.pop} #${cur.n} @ t=${cur.t.toFixed(3)} ms · V=${cur.v.toFixed(2)} ≥ θ=${cur.th.toFixed(2)}`;
    document.getElementById("eventInspectorRight").textContent = `Causal source: ${srcPop}`;
  }

  document.getElementById("clockMs").textContent = `${nowMs.toFixed(2)} ms`;
  document.getElementById("spikeCounter").textContent = `${maxIdx} / ${evs.length}`;
}

function drawRaster() {
  const canvas = document.getElementById("rasterCanvas");
  const { ctx, w, h } = resizeHiDpi(canvas);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  const leftPad = 76, rightPad = 14, topPad = 10, botPad = 20;
  const plotW = w - leftPad - rightPad;
  const plotH = h - topPad - botPad;
  const rowH = plotH / RASTER_ROWS.length;
  const tMax = state.trace ? state.trace.t_max : 92.0;

  // Row labels & subtle gridlines
  ctx.font = "600 10px ui-monospace, SFMono-Regular, monospace";
  ctx.textAlign = "right";
  RASTER_ROWS.forEach((rk, ri) => {
    const y = topPad + (ri + 0.5) * rowH;
    ctx.fillStyle = "#475569";
    ctx.fillText(rk, leftPad - 6, y + 3);
    ctx.strokeStyle = "#f1f5f9";
    ctx.beginPath();
    ctx.moveTo(leftPad, topPad + (ri + 1) * rowH);
    ctx.lineTo(w - rightPad, topPad + (ri + 1) * rowH);
    ctx.stroke();
  });

  // Time axis ticks
  ctx.textAlign = "center";
  ctx.fillStyle = "#64748b";
  for (let ms = 0; ms <= tMax; ms += 15) {
    const x = leftPad + (ms / tMax) * plotW;
    ctx.fillText(`${ms}ms`, x, h - 5);
  }

  if (!state.trace) return;
  const evs = state.trace.events;
  const maxIdx = Math.min(state.cursorIdx, evs.length);
  const rowMap = Object.fromEntries(RASTER_ROWS.map((r, i) => [r, i]));

  for (let i = 0; i < evs.length; i++) {
    const ev = evs[i];
    const parent = INH_PARENT[ev.pop] || ev.pop;
    const ri = rowMap[parent];
    if (ri === undefined) continue;
    const x = leftPad + (ev.t / tMax) * plotW;
    const jitter = ((ev.n * 17) % 10) / 10 - 0.5;
    const y = topPad + (ri + 0.5 + jitter * 0.65) * rowH;
    const col = (REGION_META[parent] || { color: "#334155" }).color;
    ctx.fillStyle = i < maxIdx ? col : col + "28";
    ctx.fillRect(x - 1, y - 1.5, 2.2, 3.0);
  }

  // Playhead cursor
  const cx = leftPad + (Math.min(state.simClockMs, tMax) / tMax) * plotW;
  ctx.strokeStyle = "#0f766e";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(cx, topPad);
  ctx.lineTo(cx, topPad + plotH);
  ctx.stroke();
}

function hexAlpha(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha.toFixed(3)})`;
}

function animationLoop(ts) {
  if (state.playing && state.trace && state.trace.events.length > 0) {
    if (state.lastFrameTs === null) state.lastFrameTs = ts;
    const dtSec = Math.min(0.05, (ts - state.lastFrameTs) / 1000);
    state.lastFrameTs = ts;
    // Advance continuous simulation time smoothly (1.0x = 24 ms sim per 1s real so user sees waves clearly)
    state.simClockMs += dtSec * 24.0 * state.playSpeed;
    const evs = state.trace.events;
    while (state.cursorIdx < evs.length && evs[state.cursorIdx].t <= state.simClockMs) {
      state.cursorIdx++;
    }
    if (state.cursorIdx >= evs.length && state.simClockMs >= state.trace.t_max) {
      state.playing = false;
      document.getElementById("btnPlayPause").textContent = "Play";
    }
    drawBrainFrame();
    drawRaster();
  } else {
    state.lastFrameTs = null;
  }
  requestAnimationFrame(animationLoop);
}

// ---------------------------------------------------------------------------
// Benchmarks Tab Renderer
// ---------------------------------------------------------------------------

async function loadBenchmarks() {
  const res = await apiGet("/api/benchmarks");
  if (!res.available) {
    document.getElementById("benchMeta").textContent = "Benchmark report not yet generated.";
    return;
  }
  const rep = res.report;
  const dev = rep.ablations.developmental;
  const ann = rep.ablations.synchronous_ann;
  const cl = rep.continual_learning;
  const par = rep.engine_parity;

  document.getElementById("benchMeta").textContent =
    `Evaluated on ${dev.n_test_trials} unseen noisy trials · C++17 speedup ${par.speedup_factor}× (exact parity: ${par.exact_parity ? "YES" : "NO"})`;

  document.getElementById("benchKpis").innerHTML = [
    { k: "Strict 1-at-a-Time", v: dev.strictly_sequential ? "100% (0 ties)" : "Failed" },
    { k: "Active Neurons vs ANN", v: `${(dev.mean_active_neuron_fraction * 100).toFixed(1)}% vs 100%` },
    { k: "4-Sense Naming (Noisy)", v: `${(dev.four_sense_naming_top1 * 100).toFixed(1)}%` },
    { k: "Word → Sensory Imagery", v: `${(dev.word_to_touch_cos * 100).toFixed(1)}% cos` },
    { k: "Continual Retention", v: `${(cl.neurogenesis_with_sleep.core_retention_acc * 100).toFixed(1)}% vs ${(cl.synchronous_ann_finetune.core_retention_acc * 100).toFixed(0)}% ANN` },
  ].map(x => `<div class="metric-box"><div class="mk">${x.k}</div><div class="mv mono">${x.v}</div></div>`).join("");

  const rows = [
    ["NeuroGenesis Developmental (Ours)", rep.ablations.developmental, true],
    ["Simultaneous Flat SNN (No Critical Periods)", rep.ablations.simultaneous_snn, false],
    ["Word-First SNN (Language Before Senses)", rep.ablations.word_first_snn, false],
    ["Synchronous Dense ANN (Backprop MLP)", ann, false],
  ];
  const pct = (v) => v == null ? "—" : `${(v * 100).toFixed(1)}%`;
  document.getElementById("ablationTable").innerHTML = `
    <thead><tr>
      <th>Model / Curriculum</th><th>4-Sense→Word</th><th>Vision→Word (Top-1 / Top-3)</th>
      <th>Touch+Taste→Word</th><th>Word→Vis Cos</th><th>Word→Touch Cos</th>
      <th>1-at-a-Time?</th><th>Active %</th><th>Synaptic Ops</th>
    </tr></thead>
    <tbody>
      ${rows.map(([label, m, hi]) => `
        <tr class="${hi ? "highlight" : ""}">
          <td>${label}</td>
          <td class="mono">${pct(m.four_sense_naming_top1)}</td>
          <td class="mono">${pct(m.vision_naming_top1)} / ${pct(m.vision_naming_top3)}</td>
          <td class="mono">${pct(m.touch_taste_naming_top1)}</td>
          <td class="mono">${m.word_to_vision_cos != null ? m.word_to_vision_cos.toFixed(3) : "N/A"}</td>
          <td class="mono">${m.word_to_touch_cos != null ? m.word_to_touch_cos.toFixed(3) : "N/A"}</td>
          <td class="mono">${m.strictly_sequential ? "YES (0)" : "NO"}</td>
          <td class="mono">${pct(m.mean_active_neuron_fraction)}</td>
          <td class="mono">${m.mean_synaptic_ops.toLocaleString()}</td>
        </tr>
      `).join("")}
    </tbody>
  `;

  document.getElementById("phraseTable").innerHTML = `
    <thead><tr><th>Novel Phrase</th><th>Evoked Object Nouns</th><th>Temp</th><th>Sweet</th><th>Bitter</th><th>Loud</th></tr></thead>
    <tbody>
      ${rep.compositional_phrases.map(p => `
        <tr>
          <td><strong>"${p.phrase}"</strong></td>
          <td>${p.evoked_nouns.map(([w, s]) => `${w} (${Math.round(s * 100)}%)`).join(", ") || "—"}</td>
          <td class="mono">${p.touch.temperature !== undefined ? p.touch.temperature.toFixed(2) : "—"}</td>
          <td class="mono">${p.taste.sweet !== undefined ? p.taste.sweet.toFixed(2) : "—"}</td>
          <td class="mono">${p.taste.bitter !== undefined ? p.taste.bitter.toFixed(2) : "—"}</td>
          <td class="mono">${p.sound.loudness !== undefined ? p.sound.loudness.toFixed(2) : "—"}</td>
        </tr>
      `).join("")}
    </tbody>
  `;

  document.getElementById("continualTable").innerHTML = `
    <thead><tr><th>Continual Learning Protocol (3 Unseen Concepts)</th><th>Old 24-Concept Retention</th><th>New 3-Concept Acc</th><th>New Word→Vis Cos</th></tr></thead>
    <tbody>
      <tr class="highlight"><td>NeuroGenesis + Sleep Replay</td><td class="mono">${pct(cl.neurogenesis_with_sleep.core_retention_acc)}</td><td class="mono">${pct(cl.neurogenesis_with_sleep.novel_four_sense_acc)}</td><td class="mono">${cl.neurogenesis_with_sleep.novel_word_to_vis_cos.toFixed(3)}</td></tr>
      <tr><td>NeuroGenesis (No Sleep)</td><td class="mono">${pct(cl.neurogenesis_without_sleep.core_retention_acc)}</td><td class="mono">${pct(cl.neurogenesis_without_sleep.novel_four_sense_acc)}</td><td class="mono">${cl.neurogenesis_without_sleep.novel_word_to_vis_cos.toFixed(3)}</td></tr>
      <tr><td>Synchronous Dense ANN (Fine-Tuned)</td><td class="mono">${pct(cl.synchronous_ann_finetune.core_retention_acc)}</td><td class="mono">${pct(cl.synchronous_ann_finetune.novel_four_sense_acc)}</td><td class="mono">N/A</td></tr>
    </tbody>
  `;

  document.getElementById("lesionTable").innerHTML = `
    <thead><tr><th>Cortical Lesion % (V_IT + MAC)</th><th>4-Sense Naming</th><th>Vision-Only Naming</th><th>Word→Vision Imagery Cos</th></tr></thead>
    <tbody>
      ${rep.lesion_tolerance.map(r => `
        <tr>
          <td class="mono">${Math.round(r.lesion_fraction * 100)}%</td>
          <td class="mono">${pct(r.four_sense_naming_top1)}</td>
          <td class="mono">${pct(r.vision_naming_top1)}</td>
          <td class="mono">${r.word_to_vision_cos.toFixed(3)}</td>
        </tr>
      `).join("")}
    </tbody>
  `;
}

// ---------------------------------------------------------------------------
// Event Wiring & Bootstrap
// ---------------------------------------------------------------------------

function wireEvents() {
  // Navigation tabs
  document.querySelectorAll(".nav-tab").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "lab") {
        drawBrainFrame();
        drawRaster();
      }
    });
  });

  // Presets
  document.querySelectorAll("[data-preset]").forEach(btn => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.preset;
      document.getElementById("modVision").checked = (p === "vision" || p === "all4");
      document.getElementById("modTouch").checked = (p === "all4" || p === "touchtaste");
      document.getElementById("modTaste").checked = (p === "all4" || p === "touchtaste");
      document.getElementById("modSound").checked = (p === "all4");
      document.getElementById("modWord").checked = (p === "word");
      if (p === "word" && !document.getElementById("wordInput").value.trim()) {
        document.getElementById("wordInput").value = state.selectedConcept;
      }
      runPerception();
    });
  });

  // Phrase chips
  document.querySelectorAll("[data-phrase]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.getElementById("wordInput").value = btn.dataset.phrase;
      document.getElementById("modVision").checked = false;
      document.getElementById("modTouch").checked = false;
      document.getElementById("modTaste").checked = false;
      document.getElementById("modSound").checked = false;
      document.getElementById("modWord").checked = true;
      runPerception();
    });
  });

  document.getElementById("btnPerceive").addEventListener("click", runPerception);
  document.getElementById("wordInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      document.getElementById("modWord").checked = true;
      runPerception();
    }
  });

  // Playback controls
  document.getElementById("btnPlayPause").addEventListener("click", () => {
    if (!state.trace) return;
    if (!state.playing && state.cursorIdx >= state.trace.events.length) {
      state.cursorIdx = 0;
      state.simClockMs = 0;
    }
    state.playing = !state.playing;
    document.getElementById("btnPlayPause").textContent = state.playing ? "Pause" : "Play";
  });

  document.getElementById("btnStepOne").addEventListener("click", () => {
    if (!state.trace || !state.trace.events.length) return;
    state.playing = false;
    document.getElementById("btnPlayPause").textContent = "Play";
    if (state.cursorIdx < state.trace.events.length) {
      state.cursorIdx += 1;
      state.simClockMs = state.trace.events[state.cursorIdx - 1].t;
      drawBrainFrame();
      drawRaster();
    }
  });

  document.getElementById("btnReplay").addEventListener("click", () => {
    state.cursorIdx = 0;
    state.simClockMs = 0;
    state.playing = true;
    document.getElementById("btnPlayPause").textContent = "Pause";
    drawBrainFrame();
    drawRaster();
  });

  document.getElementById("btnJumpEnd").addEventListener("click", () => {
    if (!state.trace) return;
    state.playing = false;
    document.getElementById("btnPlayPause").textContent = "Play";
    state.cursorIdx = state.trace.events.length;
    state.simClockMs = state.trace.t_max;
    drawBrainFrame();
    drawRaster();
  });

  document.getElementById("speedSlider").addEventListener("input", (e) => {
    state.playSpeed = parseFloat(e.target.value);
    document.getElementById("speedLabel").textContent = `${state.playSpeed.toFixed(2)}×`;
  });

  document.getElementById("btnResetStage").addEventListener("click", async () => {
    state.info = await apiPost("/api/reset", {});
    document.getElementById("lesionSlider").value = 0;
    document.getElementById("lesionVal").textContent = "0%";
    document.getElementById("lesionLog").textContent = "Intact cortex (0 neurons silenced).";
    updateHeaderStatus();
    await runPerception();
  });

  // Tab 2: Neurogenesis, Sleep & Lesions
  document.getElementById("teachTemplate").addEventListener("change", (e) => {
    if (e.target.value !== "__custom__") {
      document.getElementById("teachWord").value = e.target.value;
    }
  });

  document.getElementById("btnTeachNow").addEventListener("click", async () => {
    const tpl = document.getElementById("teachTemplate").value;
    const word = document.getElementById("teachWord").value.trim();
    const exposures = parseInt(document.getElementById("teachExposures").value, 10) || 6;
    if (!word) return;
    const log = document.getElementById("teachLog");
    log.textContent = `Recruiting silent MAC_HUB neurons & teaching "${word}" (${exposures} exposures + sleep replay)…`;

    const body = { word, n_exposures: exposures, sleep_after: true };
    if (tpl === "__custom__") {
      body.image = state.paintGrid;
      body.touch = state.customTouch;
      body.taste = state.customTaste;
      body.sound = state.customSound;
    } else {
      body.from_novel = tpl;
    }
    try {
      const res = await apiPost("/api/teach", body);
      state.info.summary = res.summary;
      state.lastTaughtWord = res.teach.word;
      updateHeaderStatus();
      document.getElementById("btnTestTaught").disabled = false;
      log.textContent =
        `Learned "${res.teach.word}" -> LANG_NOUN slot #${res.teach.slot}\n` +
        `Recruited reserve MAC_HUB neurons: [${res.teach.recruited_mac_neurons.join(", ")}]\n` +
        `Total learning spikes: ${res.teach.total_spikes.toLocaleString()} | Sleep replayed: ${res.teach.sleep_info?.replayed_episodes ?? 0} episodes.\n` +
        `Click "Test Word → Mental Imagery" to watch the brain imagine "${res.teach.word}" from the word alone!`;
    } catch (err) {
      log.textContent = `Error: ${err.message}`;
    }
  });

  document.getElementById("btnTestTaught").addEventListener("click", async () => {
    if (!state.lastTaughtWord) return;
    document.querySelector('[data-tab="lab"]').click();
    document.getElementById("wordInput").value = state.lastTaughtWord;
    document.getElementById("modVision").checked = false;
    document.getElementById("modTouch").checked = false;
    document.getElementById("modTaste").checked = false;
    document.getElementById("modSound").checked = false;
    document.getElementById("modWord").checked = true;
    await runPerception();
  });

  const runSleep = async (cycles) => {
    document.getElementById("sleepLog").textContent = `Running ${cycles} offline NREM sleep cycle(s)…`;
    const res = await apiPost("/api/sleep", { cycles });
    state.info.summary = res.summary;
    updateHeaderStatus();
    document.getElementById("sleepLog").textContent =
      `Completed ${cycles} NREM sleep cycle(s) (total: ${res.sleep.sleep_cycles}).\n` +
      `Replayed ${res.sleep.replayed_episodes} multimodal episodes (${(res.sleep.total_replay_spikes || 0).toLocaleString()} replay spikes) + SHY downscaling.`;
  };
  document.getElementById("btnSleep1").addEventListener("click", () => runSleep(1));
  document.getElementById("btnSleep2").addEventListener("click", () => runSleep(2));

  document.getElementById("lesionSlider").addEventListener("input", (e) => {
    document.getElementById("lesionVal").textContent = `${e.target.value}%`;
  });
  document.getElementById("btnApplyLesion").addEventListener("click", async () => {
    const pct = parseInt(document.getElementById("lesionSlider").value, 10) / 100;
    const res = await apiPost("/api/lesion", { fraction: pct, seed: 42 });
    state.info.lesion_fraction = res.lesion_fraction;
    state.info.lesioned_count = res.lesioned_count;
    updateHeaderStatus();
    document.getElementById("lesionLog").textContent =
      `Silenced ${res.lesioned_count} cortical neurons (${Math.round(pct * 100)}% of V_IT + MAC_HUB). Switch to Live Spike Lab to observe graceful degradation!`;
  });
  document.getElementById("btnClearLesion").addEventListener("click", async () => {
    document.getElementById("lesionSlider").value = 0;
    document.getElementById("lesionVal").textContent = "0%";
    const res = await apiPost("/api/lesion", { fraction: 0.0, seed: 42 });
    state.info.lesion_fraction = 0;
    state.info.lesioned_count = 0;
    updateHeaderStatus();
    document.getElementById("lesionLog").textContent = "Intact cortex (0 neurons silenced).";
  });

  window.addEventListener("resize", () => {
    drawBrainFrame();
    drawRaster();
  });
}

/* ==================== TAB 4: NEUROGENESIS-GPT CONTROLLER ==================== */
async function loadGptInfo() {
  try {
    const info = await apiGet("/api/gpt/info");
    const pill = document.getElementById("gptStatusPill");
    if (!pill) return;
    if (!info.available) {
      pill.textContent = "GPT checkpoint not trained yet";
      return;
    }
    pill.textContent = `${info.total_neurons.toLocaleString()} neurons · ${info.attention_heads} heads · Stage ${info.stage} · ${info.known_nouns.length} nouns`;
  } catch (err) {
    const status = document.getElementById("gptStatusPill");
    if (status) status.textContent = "Speech checkpoint unavailable";
    console.warn("GPT info unavailable:", err);
  }
}

async function runGptThink() {
  const inp = document.getElementById("gptPromptInput");
  if (!inp) return;
  const prompt = inp.value.trim();
  if (!prompt) return;

  document.getElementById("gptGeneratedText").textContent = "Thinking 1-neuron-at-a-time…";
  try {
    const res = await apiPost("/api/gpt/think", { prompt, max_gen_tokens: 13 });
    renderGptResult(res);
  } catch (err) {
    document.getElementById("gptGeneratedText").textContent = `Error: ${err.message}`;
  }
}

function renderGptResult(res) {
  document.getElementById("gptGeneratedText").textContent = `"${res.generated_text || "(silent)"}"`;
  document.getElementById("gptTelemetryLine").textContent =
    `Attended: [${res.attended_slot}] ${res.attended_entity} · Action: ${res.action_mode} · ` +
    `Spikes: ${res.total_spikes.toLocaleString()} · Active: ${(res.active_neuron_fraction * 100).toFixed(1)}% (${res.active_neuron_count}/${res.total_neurons}) · SOPs: ${res.synaptic_ops.toLocaleString()}`;

  const seqPill = document.getElementById("gptSeqPill");
  seqPill.textContent = res.strictly_sequential
    ? `${res.simultaneous_count} ties · 100% 1-at-a-time`
    : `${res.simultaneous_count} simultaneous`;
  document.getElementById("gptAttnSummary").textContent =
    `TRN Winner: Slot ${res.attended_slot} (${res.attended_entity}) · ${(res.slot_attention[res.attended_slot] * 100).toFixed(0)}%`;

  // 1. Render Working-Memory Slots with live 24x24 mental imagery
  const wmGrid = document.getElementById("gptWmGrid");
  wmGrid.innerHTML = "";
  res.wm_slots.forEach((slot, idx) => {
    const isWin = idx === res.attended_slot;
    const attnPct = ((res.slot_attention[idx] || 0) * 100).toFixed(0);
    const card = document.createElement("div");
    card.className = `wm-card${isWin ? " winner" : ""}`;
    const temp = slot.imagined_touch ? slot.imagined_touch[0] : 0;
    const hard = slot.imagined_touch ? slot.imagined_touch[1] : 0;
    const sweet = slot.imagined_taste ? slot.imagined_taste[0] : 0;
    const loud = slot.imagined_sound ? slot.imagined_sound[0] : 0;

    card.innerHTML = `
      <div class="wm-card-head">
        <span>Slot ${idx}: ${slot.entity_name.toUpperCase()}</span>
        <span class="mono" style="color:${isWin ? "var(--accent)" : "var(--ink-muted)"};">${isWin ? "ATTENDED " : ""}${attnPct}%</span>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <canvas width="24" height="24" style="width:52px;height:52px;image-rendering:pixelated;border-radius:6px;border:1px solid var(--border);flex-shrink:0;"></canvas>
        <div class="mono" style="font-size:10.5px;line-height:1.45;color:var(--ink-muted);">
          <div>temp:  <b>${temp.toFixed(2)}</b></div>
          <div>hard:  <b>${hard.toFixed(2)}</b></div>
          <div>sweet: <b>${sweet.toFixed(2)}</b></div>
          <div>loud:  <b>${loud.toFixed(2)}</b></div>
        </div>
      </div>
    `;
    const c = card.querySelector("canvas");
    drawGrid24(c, slot.imagined_image);
    wmGrid.appendChild(card);
  });

  // 2. Render 6-Head x Slot Spiking Attention Heatmap
  const heatEl = document.getElementById("gptAttnHeatmap");
  const heads = [
    ["H0 Visual", "visual"],
    ["H1 Tactile", "tactile"],
    ["H2 Taste", "taste"],
    ["H3 Acoustic", "acoustic"],
    ["H4 Position", "position"],
  ];
  let tbl = `<table class="data-table"><thead><tr><th>Spiking Head</th>`;
  res.wm_slots.forEach((s, i) => {
    tbl += `<th style="text-align:center;">Slot ${i}: ${s.entity_name}</th>`;
  });
  tbl += `</tr></thead><tbody>`;
  heads.forEach(([label, key]) => {
    const vals = res.head_attention[key] || [];
    tbl += `<tr><td><strong>${label}</strong></td>`;
    res.wm_slots.forEach((_, i) => {
      const v = vals[i] || 0;
      const alpha = Math.min(0.92, v * 0.85 + 0.04);
      const bg = v > 0.01 ? `rgba(15, 118, 110, ${alpha.toFixed(2)})` : "transparent";
      const fg = v > 0.50 ? "#ffffff" : "var(--ink)";
      tbl += `<td style="text-align:center;"><span class="attn-cell mono" style="background:${bg};color:${fg};">${v.toFixed(2)}</span></td>`;
    });
    tbl += `</tr>`;
  });
  tbl += `<tr><td><strong>TRN Fused Gate</strong></td>`;
  res.slot_attention.forEach((v) => {
    const bg = v > 0.5 ? "rgba(37, 99, 235, 0.85)" : "rgba(100, 116, 139, 0.12)";
    const fg = v > 0.5 ? "#ffffff" : "var(--ink)";
    tbl += `<td style="text-align:center;"><span class="attn-cell mono" style="background:${bg};color:${fg};">${v.toFixed(2)}</span></td>`;
  });
  tbl += `</tr></tbody></table>`;
  heatEl.innerHTML = tbl;

  // 3. Token-by-Token Autoregressive Firing Timeline
  const tl = document.getElementById("gptTokenTimeline");
  tl.innerHTML = "";
  const highlightSet = new Set([res.attended_entity, ...(res.thought_attributes || [])]);
  (res.generation_steps || []).forEach((st) => {
    const chip = document.createElement("span");
    const isContent = highlightSet.has(st.token);
    chip.className = `token-chip mono${isContent ? " content-tok" : ""}`;
    const tokEsc = String(st.token).replace(/</g, "&lt;").replace(/>/g, "&gt;");
    chip.innerHTML = `<span>${tokEsc}</span><span style="font-size:10px;opacity:0.7;">${st.spike_time_ms >= 0 ? st.spike_time_ms.toFixed(1) + "ms" : "eos"}</span>`;
    tl.appendChild(chip);
  });

  // 4. Thought Mental Imagery + Layer-2 FFN Attributes
  drawGrid24(document.getElementById("gptThoughtThumb"), res.thought_image);
  document.getElementById("gptThoughtLabel").textContent = `Thought: ${res.attended_entity}`;
  const attrBox = document.getElementById("gptThoughtAttrs");
  attrBox.innerHTML = "";
  (res.thought_attributes || []).forEach((a) => {
    const b = document.createElement("span");
    b.className = "pill pill-ok mono";
    b.textContent = a;
    attrBox.appendChild(b);
  });

  const barsEl = document.getElementById("gptThoughtBars");
  const rows = [];
  if (res.thought_touch) {
    rows.push(["Temperature (S1)", res.thought_touch[0], "#d97706"]);
    rows.push(["Hardness (S1)", res.thought_touch[1], "#b45309"]);
  }
  if (res.thought_taste) {
    rows.push(["Sweetness (GC)", res.thought_taste[0], "#dc2626"]);
    rows.push(["Edibility (GC)", res.thought_taste[9], "#0f766e"]);
  }
  if (res.thought_sound) {
    rows.push(["Crunch/Attack (A1)", res.thought_sound[2], "#7c3aed"]);
  }
  barsEl.innerHTML = rows.map(([lbl, val, col]) => `
    <div style="display:grid;grid-template-columns:130px 1fr 38px;gap:6px;align-items:center;">
      <span>${lbl}</span>
      <div style="height:7px;background:var(--border);border-radius:4px;overflow:hidden;">
        <div style="height:100%;width:${Math.round(val * 100)}%;background:${col};"></div>
      </div>
      <span style="text-align:right;font-weight:700;">${val.toFixed(2)}</span>
    </div>
  `).join("");
}

async function loadGptBenchmarks() {
  const tbl = document.getElementById("gptAblationTable");
  if (!tbl) return;
  try {
    const data = await apiGet("/api/gpt/benchmarks");
    if (!data.available) {
      document.getElementById("gptBenchMeta").textContent = "Run `python -m neurogenesis gpt-benchmark` to generate report.";
      return;
    }
    const r = data.report;
    const ab = r.ablation_4way;
    const cl = r.continual_learning;
    document.getElementById("gptBenchMeta").textContent =
      `80 unseen-pair test episodes · ${r.architecture.total_neurons.toLocaleString()} neurons · ${r.architecture.total_synapses.toLocaleString()} synapses`;

    const rows = [
      ["NeuroGenesis-GPT (Ours — Human Spiking)", "neurogenesis_gpt", true],
      ["Word-First Spiking GPT (No Sensory-First)", "word_first_spiking_gpt", false],
      ["Multimodal Mini-GPT (Backprop + AdamW)", "multimodal_mini_gpt", false],
      ["Text-Only Mini-GPT (Backprop + AdamW)", "text_only_mini_gpt", false],
    ];

    let html = `<thead><tr>
      <th>Architecture</th>
      <th>Entity Coref</th>
      <th>Sensory Attr Hit</th>
      <th>Grounded Sentence</th>
      <th>Hallucination</th>
      <th>Continual Old → New</th>
      <th>1-at-a-Time?</th>
      <th>Active Neurons</th>
    </tr></thead><tbody>`;

    rows.forEach(([label, key, hl]) => {
      const m = ab[key];
      const cInfo = cl[key];
      const clStr = cInfo
        ? `${(cInfo.old_unseen_pair_entity_acc * 100).toFixed(0)}% → ${(cInfo.novel_reasoning_entity_acc * 100).toFixed(0)}%`
        : "—";
      html += `<tr class="${hl ? "highlight-row" : ""}">
        <td><strong>${label}</strong></td>
        <td class="mono">${(m.entity_coref_acc * 100).toFixed(1)}%</td>
        <td class="mono">${(m.attr_hit_rate * 100).toFixed(1)}%</td>
        <td class="mono">${(m.grounded_sentence_acc * 100).toFixed(1)}%</td>
        <td class="mono">${(m.hallucination_rate * 100).toFixed(1)}%</td>
        <td class="mono">${clStr}</td>
        <td class="mono">${m.strictly_sequential ? "YES (0 ties)" : "NO (sync)"}</td>
        <td class="mono">${(m.mean_active_neuron_fraction * 100).toFixed(1)}%</td>
      </tr>`;
    });
    html += `</tbody>`;
    tbl.innerHTML = html;

    const fig = document.getElementById("gptBenchFigure");
    if (fig) {
      fig.style.display = "block";
      fig.src = `/api/gpt/benchmarks/figure?t=${Date.now()}`;
    }
  } catch (err) {
    console.warn("Failed to load GPT benchmarks:", err);
  }
}

function wireGptEvents() {
  const btn = document.getElementById("btnGptThink");
  if (!btn) return;
  btn.addEventListener("click", runGptThink);
  document.getElementById("gptPromptInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runGptThink();
  });
  document.getElementById("btnGptReset").addEventListener("click", async () => {
    await apiPost("/api/gpt/reset", {});
    document.getElementById("gptTeachStatus").textContent = "Restored clean Stage-7 checkpoint.";
    await loadGptInfo();
    await runGptThink();
  });
  document.querySelectorAll(".gpt-preset").forEach((b) => {
    b.addEventListener("click", () => {
      document.getElementById("gptPromptInput").value = b.dataset.prompt;
      runGptThink();
    });
  });
  document.querySelectorAll(".gpt-teach-btn").forEach((b) => {
    b.addEventListener("click", async () => {
      const word = b.dataset.word;
      const testPrompt = b.dataset.test;
      const st = document.getElementById("gptTeachStatus");
      st.textContent = `Teaching "${word}" via Stage-8 neurogenesis (6 exposures, 0 backprop)…`;
      try {
        const res = await apiPost("/api/gpt/teach", { word, n_exposures: 6, run_sleep: false });
        st.textContent = `Learned "${word}" (slot #${res.teach.slot}, 0 Transformer retraining)! Testing zero-shot reasoning…`;
        await loadGptInfo();
        document.getElementById("gptPromptInput").value = testPrompt;
        await runGptThink();
      } catch (err) {
        st.textContent = `Error: ${err.message}`;
      }
    });
  });
}

async function bootstrap() {
  state.info = await apiGet("/api/info");
  const cdata = await apiGet("/api/concepts");
  state.concepts = cdata.concepts;
  state.conceptMap = Object.fromEntries(cdata.concepts.map(c => [c.name, c]));

  buildNeuronLayout(state.info.populations);
  renderStageBar();
  updateHeaderStatus();
  initPaintCanvas();
  initSliders();
  wireEvents();
  wireGptEvents();

  selectConcept("apple", false);
  await runPerception();
  await loadBenchmarks();
  await loadGptInfo();
  await runGptThink();
  await loadGptBenchmarks();
  requestAnimationFrame(animationLoop);
}

bootstrap().catch(err => {
  console.error("NeuroGenesis bootstrap failed:", err);
  document.getElementById("stageDesc").textContent = `Bootstrap error: ${err.message}`;
});
