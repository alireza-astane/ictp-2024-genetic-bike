/* Genetic Bike web player — no dependencies.
 *
 * Reads data/index.json (list of runs) and one run JSON produced by
 * `genetic-bike export-web`, then replays the selected champions as ghosts on
 * the same track and charts any metric over the generations.
 *
 * Run JSON (format 1):
 *   meta      {name, algorithm, seed, population, generations, best_fitness, frame_dt, metrics}
 *   terrain   {dx, heights[]}
 *   history   {generation[], <metric>_<stat>[] ...}
 *   champions [{generation, fitness, status, radius[2], stiffness[6], genes{}, frames[[x0,y0,..,x3,y3,a0,a1]]}]
 */
(() => {
  "use strict";

  const EDGES = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
  const GRADIENT = ["#E69F00", "#D55E00", "#CC79A7", "#7B3294", "#0072B2"];
  const VIEW_WIDTH = 20; // metres visible horizontally

  const $ = (id) => document.getElementById(id);
  const world = $("world");
  const mini = $("minimap");
  const chart = $("chart");
  const ui = {
    run: $("run"), play: $("play"), restart: $("restart"), scrub: $("scrub"), speed: $("speed"),
    follow: $("follow"), chips: $("chips"), metric: $("metric"), board: $("board"), clock: $("clock"),
    genes: $("genes"), meta: $("meta"),
  };

  const state = {
    data: null, selected: new Set(), focus: null, colors: [],
    t: 0, playing: false, last: null, cam: { x: 0, y: 0 }, duration: 0,
  };

  // ------------------------------------------------------------------ utils
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  function hexToRgb(h) {
    const n = parseInt(h.slice(1), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function gradient(i, n) {
    if (n <= 1) return GRADIENT[GRADIENT.length - 1];
    const u = (i / (n - 1)) * (GRADIENT.length - 1);
    const k = Math.min(Math.floor(u), GRADIENT.length - 2);
    const f = u - k;
    const a = hexToRgb(GRADIENT[k]);
    const b = hexToRgb(GRADIENT[k + 1]);
    const c = a.map((v, j) => Math.round(v + (b[j] - v) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  function fitCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const r = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(r.width * dpr));
    const h = Math.max(1, Math.round(r.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: r.width, h: r.height };
  }

  function groundAt(x) {
    const { dx, heights } = state.data.terrain;
    const u = Math.min(Math.max(x / dx, 0), heights.length - 1.000001);
    const i = Math.floor(u);
    return heights[i] + (heights[i + 1] - heights[i]) * (u - i);
  }

  function frameOf(champ, t) {
    const dt = state.data.meta.frame_dt;
    const f = champ.frames;
    const u = Math.min(t / dt, f.length - 1);
    const i = Math.floor(u);
    const j = Math.min(i + 1, f.length - 1);
    const a = u - i;
    return { frame: f[i].map((v, k) => v + (f[j][k] - v) * a), alive: t / dt < f.length - 1 };
  }

  const centreX = (fr) => (fr[0] + fr[2] + fr[4] + fr[6]) / 4;
  const centreY = (fr) => (fr[1] + fr[3] + fr[5] + fr[7]) / 4;

  // URL parameters (handy for sharing a view, and for recording the README animation):
  //   ?run=showcase.json&preset=spread&metric=total_mass&t=12.5&theme=dark&follow=0
  const PARAMS = new URLSearchParams(location.search);
  if (PARAMS.get("theme")) document.documentElement.dataset.theme = PARAMS.get("theme");

  function applyUrlParams() {
    if (PARAMS.get("preset")) applyPreset(PARAMS.get("preset"));
    if (PARAMS.get("metric")) { ui.metric.value = PARAMS.get("metric"); drawChart(); }
    if (PARAMS.get("follow") === "0") ui.follow.checked = false;
    if (PARAMS.get("t") !== null) {
      state.t = Math.min(Number(PARAMS.get("t")), state.duration);
      ui.scrub.value = Math.round((state.t / state.duration) * 1000);
    }
  }

  // ---------------------------------------------------------------- loading
  async function loadIndex() {
    try {
      const res = await fetch("data/index.json");
      const idx = await res.json();
      ui.run.innerHTML = "";
      idx.runs.forEach((r, i) => {
        const o = document.createElement("option");
        o.value = r.file;
        const tracks = r.tracks || 1;
        o.textContent = `${r.name} — ${r.algorithm}, best ${r.best_fitness.toFixed(0)} m (mean of ${tracks} track${tracks > 1 ? "s" : ""})`;
        if (i === 0) o.selected = true;
        ui.run.appendChild(o);
      });
      const fromUrl = PARAMS.get("run");
      if (fromUrl) ui.run.value = fromUrl;
      await loadRun(ui.run.value);
      applyUrlParams();
    } catch (err) {
      ui.meta.textContent = "Could not load data/index.json — serve this folder over HTTP (e.g. python -m http.server).";
      console.error(err);
    }
  }

  async function loadRun(file) {
    const res = await fetch(`data/${file}`);
    state.data = await res.json();
    const champs = state.data.champions;
    state.colors = champs.map((_, i) => gradient(i, champs.length));
    state.duration = Math.max(...champs.map((c) => (c.frames.length - 1) * state.data.meta.frame_dt));
    buildChips();
    buildMetricSelect();
    applyPreset("firstlast");
    const m = state.data.meta;
    ui.meta.textContent = `${m.name} · ${m.algorithm} · seed ${m.seed} · population ${m.population} · ${m.generations} generations · ${m.tracks || 1} training track(s); replays on track 0`;
    restart();
  }

  // --------------------------------------------------------------- controls
  function buildChips() {
    ui.chips.innerHTML = "";
    state.data.champions.forEach((c, i) => {
      const el = document.createElement("span");
      el.className = "chip";
      el.dataset.index = i;
      el.innerHTML = `<span class="dot" style="background:${state.colors[i]}"></span>gen ${c.generation} · ${c.fitness.toFixed(0)} m`;
      el.title = "click: show/hide · double-click: inspect";
      el.addEventListener("click", () => {
        if (state.selected.has(i)) state.selected.delete(i);
        else state.selected.add(i);
        if (state.selected.size === 0) state.selected.add(i);
        syncChips();
      });
      el.addEventListener("dblclick", () => {
        state.focus = i;
        state.selected.add(i);
        syncChips();
      });
      ui.chips.appendChild(el);
    });
  }

  function syncChips() {
    [...ui.chips.children].forEach((el) => {
      const i = Number(el.dataset.index);
      el.classList.toggle("off", !state.selected.has(i));
      el.classList.toggle("focus", i === state.focus);
    });
    if (state.focus === null || !state.selected.has(state.focus)) {
      state.focus = Math.max(...state.selected);
    }
    showGenes();
    drawChart();
  }

  function applyPreset(name) {
    const n = state.data.champions.length;
    const best = state.data.champions.reduce((b, c, i, a) => (c.fitness > a[b].fitness ? i : b), 0);
    state.selected.clear();
    if (name === "all") for (let i = 0; i < n; i++) state.selected.add(i);
    else if (name === "best") state.selected.add(best);
    else if (name === "spread") [0, Math.round((n - 1) / 3), Math.round((2 * (n - 1)) / 3), n - 1].forEach((i) => state.selected.add(i));
    else { state.selected.add(0); state.selected.add(n - 1); }
    state.focus = name === "best" ? best : n - 1;
    syncChips();
  }

  function buildMetricSelect() {
    const metrics = state.data.meta.metrics;
    ui.metric.innerHTML = "";
    const add = (key, label) => {
      const o = document.createElement("option");
      o.value = key;
      o.textContent = label;
      ui.metric.appendChild(o);
    };
    Object.entries(metrics).forEach(([k, v]) => {
      if (state.data.history[`${k}_mean`]) add(k, v.unit ? `${v.label} [${v.unit}]` : v.label);
    });
    if (state.data.history.diversity) add("diversity", "genetic diversity");
    ["crashed", "stalled", "timeout"].forEach((s) => {
      if (state.data.history[`frac_${s}`]) add(`frac_${s}`, `share ${s}`);
    });
  }

  function showGenes() {
    const c = state.data.champions[state.focus];
    if (!c) return;
    ui.genes.innerHTML = `<div><b>generation ${c.generation}</b><span>${c.fitness.toFixed(1)} m · ${c.status}</span></div>` +
      Object.entries(c.genes).map(([k, v]) => `<div><span>${k.replaceAll("_", " ")}</span><span>${v.toFixed(2)}</span></div>`).join("");
  }

  function restart() {
    state.t = 0;
    const first = state.data.champions[0].frames[0];
    state.cam.x = centreX(first);
    state.cam.y = centreY(first);
  }

  function setPlaying(p) {
    state.playing = p;
    ui.play.textContent = p ? "❚❚ Pause" : "▶ Play";
    state.last = null;
  }

  // ---------------------------------------------------------------- drawing
  function drawWorld() {
    const { ctx, w, h } = fitCanvas(world);
    const champs = state.data.champions;
    const sel = [...state.selected].sort((a, b) => a - b);
    const frames = sel.map((i) => ({ i, ...frameOf(champs[i], state.t) }));

    // camera follows the leader (or the focused bike)
    let target = frames.find((f) => f.i === state.focus) || frames[0];
    if (ui.follow.checked) target = frames.reduce((a, b) => (centreX(b.frame) > centreX(a.frame) ? b : a), frames[0]);
    const tx = centreX(target.frame);
    const ty = centreY(target.frame);
    const k = state.playing ? 0.12 : 1;
    state.cam.x += (tx - state.cam.x) * k;
    const scale = w / VIEW_WIDTH;
    const halfH = h / scale / 2;
    let groundMid = 0;
    let gmin = Infinity;
    let gmax = -Infinity;
    for (let x = state.cam.x - VIEW_WIDTH / 2; x <= state.cam.x + VIEW_WIDTH / 2; x += 0.5) {
      const g = groundAt(x);
      gmin = Math.min(gmin, g);
      gmax = Math.max(gmax, g);
    }
    groundMid = (gmin + gmax) / 2 + 2;
    let wantY = 0.5 * groundMid + 0.5 * ty;
    wantY = Math.min(Math.max(wantY, ty - 0.3 * halfH), ty + 0.3 * halfH);
    state.cam.y += (wantY - state.cam.y) * k;
    const x0 = state.cam.x - 0.45 * VIEW_WIDTH;
    const sx = (x) => (x - x0) * scale;
    const sy = (y) => h / 2 - (y - state.cam.y) * scale;

    // sky
    const sky = ctx.createLinearGradient(0, 0, 0, h);
    sky.addColorStop(0, css("--sky-top"));
    sky.addColorStop(1, css("--sky-bottom"));
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, h);

    // ground
    ctx.beginPath();
    ctx.moveTo(0, h);
    for (let px = 0; px <= w; px += 3) ctx.lineTo(px, sy(groundAt(x0 + px / scale)));
    ctx.lineTo(w, h);
    ctx.closePath();
    const soil = ctx.createLinearGradient(0, h * 0.4, 0, h);
    soil.addColorStop(0, css("--ground-fill-top"));
    soil.addColorStop(1, css("--ground-fill-bottom"));
    ctx.fillStyle = soil;
    ctx.fill();
    ctx.beginPath();
    for (let px = 0; px <= w; px += 3) {
      const y = sy(groundAt(x0 + px / scale));
      if (px === 0) ctx.moveTo(px, y); else ctx.lineTo(px, y);
    }
    ctx.strokeStyle = css("--ground");
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // distance markers
    ctx.fillStyle = css("--ground");
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    for (let m = Math.ceil(x0 / 10) * 10; m < x0 + VIEW_WIDTH; m += 10) {
      const gx = sx(m);
      const gy = sy(groundAt(m));
      ctx.fillRect(gx - 0.75, gy, 1.5, 10);
      ctx.fillText(`${m} m`, gx, gy + 24);
    }

    // bikes: earliest generation first so the newest is drawn on top
    frames.forEach(({ i, frame, alive }) => {
      const c = champs[i];
      const color = state.colors[i];
      ctx.globalAlpha = alive ? 1 : 0.4;
      ctx.lineCap = "round";
      EDGES.forEach(([a, b], e) => {
        ctx.beginPath();
        ctx.moveTo(sx(frame[2 * a]), sy(frame[2 * a + 1]));
        ctx.lineTo(sx(frame[2 * b]), sy(frame[2 * b + 1]));
        ctx.strokeStyle = color;
        ctx.lineWidth = 1 + 3 * (c.stiffness[e] / 5000);
        ctx.stroke();
      });
      for (let wh = 0; wh < 2; wh++) {
        const cx = sx(frame[2 * wh]);
        const cy = sy(frame[2 * wh + 1]);
        const r = c.radius[wh] * scale;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, 2 * Math.PI);
        ctx.fillStyle = "rgba(255,255,255,0.18)";
        ctx.fill();
        ctx.lineWidth = 3;
        ctx.strokeStyle = color;
        ctx.stroke();
        const ang = frame[8 + wh];
        ctx.lineWidth = 1.4;
        for (let s = 0; s < 3; s++) {
          const th = -ang + (s * Math.PI) / 3;
          ctx.beginPath();
          ctx.moveTo(cx - r * Math.cos(th), cy - r * Math.sin(th));
          ctx.lineTo(cx + r * Math.cos(th), cy + r * Math.sin(th));
          ctx.stroke();
        }
      }
      ctx.fillStyle = color;
      for (let b = 2; b < 4; b++) {
        ctx.beginPath();
        ctx.arc(sx(frame[2 * b]), sy(frame[2 * b + 1]), 5, 0, 2 * Math.PI);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    });

    // leaderboard + clock
    const start = centreX(champs[0].frames[0]);
    const rows = frames
      .map(({ i, frame, alive }) => ({ i, d: centreX(frame) - start, alive }))
      .sort((a, b) => b.d - a.d);
    ui.board.innerHTML = rows.map((r) =>
      `<li class="${r.alive ? "" : "out"}"><span class="dot" style="background:${state.colors[r.i]}"></span>gen ${champs[r.i].generation}<span class="dist">${Math.max(0, r.d).toFixed(1)} m</span></li>`
    ).join("");
    ui.clock.textContent = `t = ${state.t.toFixed(1)} s`;
    drawMinimap(frames, x0);
  }

  function drawMinimap(frames, x0) {
    const { ctx, w, h } = fitCanvas(mini);
    const { dx, heights } = state.data.terrain;
    const L = dx * (heights.length - 1);
    let lo = Infinity;
    let hi = -Infinity;
    heights.forEach((v) => { lo = Math.min(lo, v); hi = Math.max(hi, v); });
    const pad = 4;
    const mx = (x) => (x / L) * w;
    const my = (y) => h - pad - ((y - lo) / Math.max(1e-6, hi - lo)) * (h - 2 * pad);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = css("--line");
    ctx.globalAlpha = 0.6;
    ctx.fillRect(mx(x0), 0, mx(VIEW_WIDTH), h);
    ctx.globalAlpha = 1;
    ctx.beginPath();
    for (let px = 0; px <= w; px += 2) {
      const y = my(groundAt((px / w) * L));
      if (px === 0) ctx.moveTo(px, y); else ctx.lineTo(px, y);
    }
    ctx.strokeStyle = css("--ground");
    ctx.lineWidth = 1.2;
    ctx.stroke();
    frames.forEach(({ i, frame }) => {
      ctx.beginPath();
      ctx.arc(mx(centreX(frame)), my(centreY(frame)), 4, 0, 2 * Math.PI);
      ctx.fillStyle = state.colors[i];
      ctx.fill();
    });
  }

  function drawChart() {
    if (!state.data) return;
    const { ctx, w, h } = fitCanvas(chart);
    const hist = state.data.history;
    const key = ui.metric.value || "fitness";
    const gens = hist.generation;
    const isFrac = key.startsWith("frac_") || key === "diversity";
    const series = {
      mean: isFrac ? hist[key] : hist[`${key}_mean`],
      lo: isFrac ? null : hist[`${key}_q10`],
      hi: isFrac ? null : hist[`${key}_q90`],
      champ: isFrac ? null : hist[`${key}_champion`],
    };
    const all = [series.mean, series.lo, series.hi, series.champ].filter(Boolean).flat();
    let ymin = Math.min(...all);
    let ymax = Math.max(...all);
    if (ymax - ymin < 1e-9) { ymin -= 1; ymax += 1; }
    const padY = 0.06 * (ymax - ymin);
    const nonNegative = Math.min(...all) >= 0;
    ymin -= padY;
    ymax += padY;
    if (nonNegative) ymin = Math.max(0, ymin);
    const L = 46;
    const R = 10;
    const T = 10;
    const B = 28;
    const px = (g) => L + ((g - gens[0]) / Math.max(1, gens[gens.length - 1] - gens[0])) * (w - L - R);
    const py = (v) => T + (1 - (v - ymin) / (ymax - ymin)) * (h - T - B);
    ctx.clearRect(0, 0, w, h);

    // axes and grid
    ctx.strokeStyle = css("--line");
    ctx.fillStyle = css("--muted");
    ctx.font = "11px system-ui, sans-serif";
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    // "nice" round tick values: 1, 2 or 5 times a power of ten
    const raw = (ymax - ymin) / 4;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const yStep = [1, 2, 5, 10].map((m) => m * mag).find((v) => v >= raw);
    const digits = Math.max(0, -Math.floor(Math.log10(yStep)));
    for (let v = Math.ceil(ymin / yStep) * yStep; v <= ymax + 1e-9; v += yStep) {
      const y = py(v);
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke();
      ctx.fillText(v.toFixed(digits), L - 6, y + 4);
    }
    ctx.textAlign = "center";
    const step = Math.max(1, Math.round(gens.length / 8));
    for (let k = 0; k < gens.length; k += step) ctx.fillText(gens[k], px(gens[k]), h - 10);

    // band, mean, champion
    if (series.lo) {
      ctx.beginPath();
      gens.forEach((g, k) => (k ? ctx.lineTo(px(g), py(series.hi[k])) : ctx.moveTo(px(g), py(series.hi[k]))));
      for (let k = gens.length - 1; k >= 0; k--) ctx.lineTo(px(gens[k]), py(series.lo[k]));
      ctx.closePath();
      ctx.fillStyle = css("--chart-band");
      ctx.fill();
    }
    const line = (vals, color, width, dash) => {
      ctx.beginPath();
      gens.forEach((g, k) => (k ? ctx.lineTo(px(g), py(vals[k])) : ctx.moveTo(px(g), py(vals[k]))));
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash || []);
      ctx.stroke();
      ctx.setLineDash([]);
    };
    line(series.mean, css("--chart-mean"), 1.8);
    if (series.champ) line(series.champ, css("--chart-champ"), 2.2);

    // markers for the selected champions
    state.selected.forEach((i) => {
      const c = state.data.champions[i];
      const k = gens.indexOf(c.generation);
      if (k < 0) return;
      const v = series.champ ? series.champ[k] : series.mean[k];
      ctx.beginPath();
      ctx.arc(px(c.generation), py(v), i === state.focus ? 6 : 4.5, 0, 2 * Math.PI);
      ctx.fillStyle = state.colors[i];
      ctx.fill();
      ctx.strokeStyle = css("--panel");
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });
  }

  // ------------------------------------------------------------------- loop
  function tick(now) {
    if (state.data) {
      if (state.playing) {
        if (state.last !== null) state.t += ((now - state.last) / 1000) * Number(ui.speed.value);
        state.last = now;
        if (state.t >= state.duration) { state.t = state.duration; setPlaying(false); }
        ui.scrub.value = Math.round((state.t / state.duration) * 1000);
      }
      drawWorld();
    }
    requestAnimationFrame(tick);
  }

  // ----------------------------------------------------------------- events
  ui.run.addEventListener("change", () => loadRun(ui.run.value));
  ui.play.addEventListener("click", () => {
    if (state.t >= state.duration) restart();
    setPlaying(!state.playing);
  });
  ui.restart.addEventListener("click", () => { restart(); setPlaying(true); });
  ui.scrub.addEventListener("input", () => {
    state.t = (Number(ui.scrub.value) / 1000) * state.duration;
    state.last = null;
  });
  ui.metric.addEventListener("change", drawChart);
  document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => applyPreset(b.dataset.preset)));
  window.addEventListener("resize", drawChart);
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
    if (e.code === "Space") { e.preventDefault(); ui.play.click(); }
    if (e.key === "r") ui.restart.click();
  });

  loadIndex();
  requestAnimationFrame(tick);
})();
