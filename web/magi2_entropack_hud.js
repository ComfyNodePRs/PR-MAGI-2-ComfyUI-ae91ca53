import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Realtime glassmorphic HUD for MAGI-2 EntroPack live telemetry & what-if speedup curves.
// Opens automatically only when show_simulations=True emits `magi2.entropack.telemetry`.

const HUD_ID = "magi2-entropack-live-hud";

function createHud() {
  let el = document.getElementById(HUD_ID);
  if (el) return el;

  el = document.createElement("div");
  el.id = HUD_ID;
  el.style.cssText = [
    "position:fixed",
    "right:18px",
    "bottom:18px",
    "width:480px",
    "z-index:9999",
    "background:rgba(15,23,42,0.92)",
    "backdrop-filter:blur(14px)",
    "-webkit-backdrop-filter:blur(14px)",
    "border:1px solid rgba(56,189,248,0.35)",
    "border-radius:14px",
    "box-shadow:0 18px 48px rgba(0,0,0,0.55)",
    "color:#e2e8f0",
    "font-family:ui-monospace,SFMono-Regular,Menlo,monospace",
    "font-size:11px",
    "overflow:hidden",
    "user-select:none",
  ].join(";");

  el.innerHTML = `
    <div id="${HUD_ID}-hdr" style="display:flex;align-items:center;justify-content:space-between;padding:10px 14px;background:rgba(30,41,59,0.75);cursor:move;border-bottom:1px solid rgba(148,163,184,0.18)">
      <div style="display:flex;align-items:center;gap:8px">
        <span style="width:8px;height:8px;border-radius:99px;background:#22c55e;box-shadow:0 0 10px #22c55e;display:inline-block"></span>
        <strong style="color:#f8fafc;letter-spacing:0.3px">MAGI-2 EntroPack Live</strong>
        <span id="${HUD_ID}-badge" style="padding:1px 6px;border-radius:99px;background:rgba(56,189,248,0.18);color:#38bdf8;font-size:10px"></span>
      </div>
      <div style="display:flex;gap:6px">
        <button id="${HUD_ID}-min" style="background:transparent;border:none;color:#94a3b8;cursor:pointer;font-size:13px" title="Minimize">_</button>
        <button id="${HUD_ID}-cls" style="background:transparent;border:none;color:#94a3b8;cursor:pointer;font-size:13px" title="Close">✕</button>
      </div>
    </div>
    <div id="${HUD_ID}-body" style="padding:12px 14px;display:flex;flex-direction:column;gap:10px">
      <div id="${HUD_ID}-pills" style="display:flex;flex-wrap:wrap;gap:6px"></div>
      <div>
        <div style="display:flex;justify-content:space-between;color:#94a3b8;margin-bottom:4px;font-size:10px">
          <span>LIVE LAYER LATENCY (ms)</span>
          <span id="${HUD_ID}-layer-meta"></span>
        </div>
        <canvas id="${HUD_ID}-layer-cv" width="452" height="92" style="width:100%;height:92px;border-radius:8px;background:rgba(2,6,23,0.65)"></canvas>
      </div>
      <div>
        <div style="display:flex;justify-content:space-between;color:#94a3b8;margin-bottom:4px;font-size:10px">
          <span>WHAT-IF SPEEDUP CURVE (s/step ↓)</span>
          <span id="${HUD_ID}-best-meta" style="color:#22c55e"></span>
        </div>
        <canvas id="${HUD_ID}-sim-cv" width="452" height="142" style="width:100%;height:142px;border-radius:8px;background:rgba(2,6,23,0.65)"></canvas>
      </div>
      <div id="${HUD_ID}-bar" style="height:10px;border-radius:99px;overflow:hidden;display:flex;background:#1e293b"></div>
      <div id="${HUD_ID}-tip" style="padding:7px 10px;border-radius:8px;background:rgba(34,197,94,0.12);border:1px solid rgba(34,197,94,0.28);color:#bbf7d0;line-height:1.35"></div>
    </div>
  `;

  document.body.appendChild(el);

  // Drag support
  const hdr = document.getElementById(`${HUD_ID}-hdr`);
  let dragging = false, ox = 0, oy = 0;
  hdr.addEventListener("mousedown", (e) => {
    if (e.target.tagName === "BUTTON") return;
    dragging = true;
    const r = el.getBoundingClientRect();
    ox = e.clientX - r.left;
    oy = e.clientY - r.top;
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    el.style.left = `${Math.max(8, e.clientX - ox)}px`;
    el.style.top = `${Math.max(8, e.clientY - oy)}px`;
    el.style.right = "auto";
    el.style.bottom = "auto";
  });
  window.addEventListener("mouseup", () => { dragging = false; });

  const body = document.getElementById(`${HUD_ID}-body`);
  document.getElementById(`${HUD_ID}-min`).addEventListener("click", () => {
    body.style.display = body.style.display === "none" ? "flex" : "none";
  });
  document.getElementById(`${HUD_ID}-cls`).addEventListener("click", () => el.remove());

  return el;
}

function pill(label, color) {
  return `<span style="padding:2px 7px;border-radius:99px;background:${color}22;border:1px solid ${color}55;color:${color};font-size:10px">${label}</span>`;
}

function drawLayerChart(cv, layers) {
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  if (!layers || layers.length === 0) return;

  const vals = layers.map((x) => x.total_ms);
  const ssdVals = layers.map((x) => x.ssd_ms || 0);
  const maxY = Math.max(10, ...vals) * 1.18;
  const px = (i) => 8 + (w - 16) * (layers.length === 1 ? 0.5 : i / (layers.length - 1));
  const py = (v) => h - 14 - (h - 24) * (v / maxY);

  ctx.strokeStyle = "rgba(148,163,184,0.12)";
  ctx.lineWidth = 1;
  for (let g = 0; g < 3; g++) {
    const gy = 10 + (h - 24) * (g / 2);
    ctx.beginPath(); ctx.moveTo(6, gy); ctx.lineTo(w - 6, gy); ctx.stroke();
  }

  // SSD fill area (orange)
  ctx.beginPath();
  ctx.moveTo(px(0), h - 14);
  ssdVals.forEach((v, i) => ctx.lineTo(px(i), py(v)));
  ctx.lineTo(px(ssdVals.length - 1), h - 14);
  ctx.closePath();
  ctx.fillStyle = "rgba(249,115,22,0.22)";
  ctx.fill();

  // Total latency line (cyan)
  ctx.beginPath();
  vals.forEach((v, i) => (i === 0 ? ctx.moveTo(px(i), py(v)) : ctx.lineTo(px(i), py(v))));
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2;
  ctx.stroke();

  const last = vals[vals.length - 1];
  ctx.fillStyle = "#f8fafc";
  ctx.font = "10px monospace";
  ctx.fillText(`${maxY.toFixed(0)}ms`, 8, 12);
  ctx.fillStyle = "#38bdf8";
  ctx.fillText(`last ${last.toFixed(0)}ms`, w - 82, 12);
}

function drawSimChart(cv, sims) {
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  if (!sims || sims.length === 0) return;

  const padL = 36, padR = 14, padT = 18, padB = 42;
  const pw = w - padL - padR, ph = h - padT - padB;
  const maxY = Math.max(1, ...sims.map((s) => s.step_s)) * 1.18;
  const px = (i) => padL + pw * (sims.length === 1 ? 0.5 : i / (sims.length - 1));
  const py = (v) => padT + ph * (1 - v / maxY);

  ctx.strokeStyle = "rgba(148,163,184,0.12)";
  ctx.fillStyle = "#64748b";
  ctx.font = "9px monospace";
  for (let g = 0; g < 3; g++) {
    const gy = padT + ph * (g / 2);
    const gv = maxY * (1 - g / 2);
    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padR, gy); ctx.stroke();
    ctx.fillText(`${gv.toFixed(0)}s`, 4, gy + 3);
  }

  ctx.beginPath();
  sims.forEach((s, i) => (i === 0 ? ctx.moveTo(px(i), py(s.step_s)) : ctx.lineTo(px(i), py(s.step_s))));
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2.4;
  ctx.stroke();

  sims.forEach((s, i) => {
    const x = px(i), y = py(s.step_s);
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fillStyle = i === 0 ? "#f97316" : "#22c55e";
    ctx.fill();
    ctx.fillStyle = "#f8fafc";
    ctx.font = "9px monospace";
    ctx.textAlign = "center";
    ctx.fillText(`${s.speedup_vs_current.toFixed(1)}x`, x, y - 7);

    ctx.save();
    ctx.translate(x, h - padB + 10);
    ctx.rotate(-0.38);
    ctx.fillStyle = "#cbd5e1";
    ctx.textAlign = "right";
    ctx.fillText(s.name.replace(/^\+\s*/, "").slice(0, 14), 6, 4);
    ctx.restore();
  });
}

function updateHud(data) {
  createHud();
  document.getElementById(`${HUD_ID}-badge`).textContent =
    `${data.target_bpp}b · S${data.step_idx}/${data.total_steps} · L${data.layer_idx + 1}/${data.total_layers}`;

  const latest = data.latest || {};
  const pills = [
    pill(data.device_name || "GPU", "#38bdf8"),
    pill(`SSD ${data.ssd_mb_s || 0} MB/s`, "#f97316"),
    pill(`VRAM hits ${latest.vram_hits || 0}`, "#a855f7"),
    pill(`RAM hits ${latest.ram_hits || 0}`, "#22c55e"),
    pill(`Cold ${latest.ssd_reads || 0}`, "#94a3b8"),
  ];
  if (data.ping_pong) pills.push(pill("Ping-Pong ON", "#06b6d4"));
  if (data.supports_int8_tc) pills.push(pill("INT8 TC", "#eab308"));
  document.getElementById(`${HUD_ID}-pills`).innerHTML = pills.join("");

  document.getElementById(`${HUD_ID}-layer-meta`).textContent =
    `Model ${data.moe_total_gb}G · Free RAM ${data.ram_avail_gb}G · VRAM ${data.vram_free_gb}G`;
  drawLayerChart(document.getElementById(`${HUD_ID}-layer-cv`), data.layers || []);

  const sims = data.sims || [];
  const best = sims.length > 1 ? sims.reduce((a, b) => (b.speedup_vs_current > a.speedup_vs_current ? b : a)) : null;
  document.getElementById(`${HUD_ID}-best-meta`).textContent = best
    ? `Best: ${best.name} (${best.speedup_vs_current.toFixed(1)}x)`
    : "";
  drawSimChart(document.getElementById(`${HUD_ID}-sim-cv`), sims);

  // Stacked bottleneck bar
  const tot = Math.max(1, latest.total_ms || 1);
  const segs = [
    ["SSD", latest.ssd_ms || 0, "#f97316"],
    ["H2D", latest.h2d_ms || 0, "#38bdf8"],
    ["rANS", latest.decode_ms || 0, "#a855f7"],
    ["GEMM", latest.gemm_ms || 0, "#22c55e"],
    ["Other", latest.other_ms || 0, "#475569"],
  ];
  document.getElementById(`${HUD_ID}-bar`).innerHTML = segs
    .map(([name, ms, col]) => {
      const pct = Math.max(0, Math.min(100, (ms / tot) * 100));
      return pct > 0.5 ? `<div title="${name}: ${pct.toFixed(1)}%" style="width:${pct}%;background:${col}"></div>` : "";
    })
    .join("");

  document.getElementById(`${HUD_ID}-tip`).textContent = data.tip || "Collecting live timing samples…";
}

app.registerExtension({
  name: "magi2.entropack.live_hud",
  setup() {
    api.addEventListener("magi2.entropack.telemetry", (ev) => {
      if (ev?.detail) updateHud(ev.detail);
    });
  },
});
