const state = {
  spectra: [],
  fileName: null,
  index: 0,
  waterLibrary: null,
  highlight: null,
};

const els = {
  select: document.getElementById("spectrum-select"),
  selectRight: document.getElementById("spectrum-select-right"),
  normalize: document.getElementById("normalize-mode"),
  smooth: document.getElementById("smooth-window"),
  smoothLabel: document.getElementById("smooth-window-label"),
  ppmMin: document.getElementById("ppm-min"),
  ppmMax: document.getElementById("ppm-max"),
  toggleWater: document.getElementById("toggle-water"),
  metaSummary: document.getElementById("meta-summary"),
  metaMetabolites: document.getElementById("meta-metabolites"),
  metaPanel: document.getElementById("meta-panel"),
  plot: document.getElementById("plot"),
  plotPlaceholder: document.getElementById("plot-placeholder"),
  waterPlot: document.getElementById("water-plot"),
  waterWrap: document.getElementById("water-plot-wrap"),
  waterTitle: document.getElementById("water-title"),
  genCount: document.getElementById("gen-count"),
  genSeed: document.getElementById("gen-seed"),
  genPpmMin: document.getElementById("gen-ppm-min"),
  genPpmMax: document.getElementById("gen-ppm-max"),
  genNPoints: document.getElementById("gen-npoints"),
  genDownsample: document.getElementById("gen-downsample"),
  genNoise: document.getElementById("gen-noise"),
  genShift: document.getElementById("gen-shift"),
  genGammaMin: document.getElementById("gen-gamma-min"),
  genGammaMax: document.getElementById("gen-gamma-max"),
  genSigmaMin: document.getElementById("gen-sigma-min"),
  genSigmaMax: document.getElementById("gen-sigma-max"),
  genFreq: document.getElementById("gen-freq"),
  genRefAmp: document.getElementById("gen-ref-amp"),
  genUseProfiles: document.getElementById("gen-use-profiles"),
  genRun: document.getElementById("gen-run"),
  genStatus: document.getElementById("gen-status"),
  themeToggle: document.getElementById("theme-toggle"),
};

function movingAverage(arr, window) {
  if (window <= 1) return arr.slice();
  const out = new Array(arr.length).fill(0);
  const half = Math.floor(window / 2);
  for (let i = 0; i < arr.length; i++) {
    let sum = 0;
    let count = 0;
    for (let j = i - half; j <= i + half; j++) {
      if (j >= 0 && j < arr.length) {
        sum += arr[j];
        count += 1;
      }
    }
    out[i] = sum / (count || 1);
  }
  return out;
}

function normalizeSpectrum(ppm, intensity, mode) {
  if (mode === "none") return intensity;
  if (mode === "max") {
    const max = Math.max(...intensity.map((v) => Math.abs(v))) || 1;
    return intensity.map((v) => v / max);
  }
  if (mode === "area") {
    let area = 0;
    for (let i = 1; i < ppm.length; i++) {
      area += Math.abs(intensity[i]) * Math.abs(ppm[i] - ppm[i - 1]);
    }
    area = area || 1;
    return intensity.map((v) => v / area);
  }
  return intensity;
}

function filterWindow(ppm, intensity, min, max) {
  const x = [];
  const y = [];
  for (let i = 0; i < ppm.length; i++) {
    if (ppm[i] >= min && ppm[i] <= max) {
      x.push(ppm[i]);
      y.push(intensity[i]);
    }
  }
  return { x, y };
}

function flattenSignals(signals) {
  if (!signals) return [];
  const out = [];
  const stack = Array.isArray(signals) ? signals.slice() : [signals];
  while (stack.length) {
    const item = stack.shift();
    if (!item) continue;
    if (Array.isArray(item)) {
      stack.push(...item);
      continue;
    }
    if (typeof item === "object") {
      out.push(item);
    }
  }
  return out;
}

function extractPositions(signals, refShift = 0) {
  const positions = [];
  const sigs = flattenSignals(signals);
  sigs.forEach((sig) => {
    if (!sig || typeof sig !== "object") return;
    if (Array.isArray(sig.positions)) {
      sig.positions.forEach((p) => positions.push(Number(p)));
    } else if (sig.center != null) {
      positions.push(Number(sig.center));
    } else if (sig.ppm != null) {
      positions.push(Number(sig.ppm));
    }
  });
  const shifted = positions
    .filter((p) => Number.isFinite(p))
    .map((p) => p - refShift);
  return Array.from(new Set(shifted));
}

function nearestIndex(arr, value) {
  if (!arr.length) return -1;
  let lo = 0;
  let hi = arr.length - 1;
  const descending = arr[0] > arr[arr.length - 1];
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    const midVal = arr[mid];
    if ((descending && midVal > value) || (!descending && midVal < value)) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return Math.abs(arr[lo] - value) <= Math.abs(arr[hi] - value) ? lo : hi;
}

function setMeta(metadata) {
  if (!metadata) {
    els.metaSummary.innerHTML = `<p class="muted">Load a dataset to view metadata.</p>`;
    els.metaMetabolites.innerHTML = `<p class="muted">No metabolites loaded.</p>`;
    return;
  }
  const lines = [
    `reference_shift: ${metadata.reference_shift ?? "-"}`,
    `reference_scale_factor: ${metadata.reference_scale_factor ?? "-"}`,
    `reference_scale_mode: ${metadata.reference_scale_mode ?? "-"}`,
    `concentration_mode: ${metadata.concentration_mode ?? "-"}`,
    `spectrum_id: ${metadata.spectrum_id ?? "-"}`,
  ];
  els.metaSummary.innerHTML = `<pre>${lines.join("\n")}</pre>`;

  const metabolites = metadata.metabolites_used || [];
  if (!metabolites.length) {
    els.metaMetabolites.innerHTML = `<p class="muted">No metabolites in metadata.</p>`;
    return;
  }
  const formatNumber = (value, digits = 2) => {
    const num = Number(value);
    if (!Number.isFinite(num)) return value ?? "";
    return num.toFixed(digits);
  };

  const rows = [];
  if (metadata?.standard_alias) {
    rows.push(`
      <tr>
        <td>${metadata.standard_alias}</td>
        <td>${metadata.standard_alias}</td>
        <td>${metadata.standard_concentration ?? ""}</td>
        <td>${formatNumber(metadata.reference_target_amp, 2)}</td>
      </tr>
    `);
  }

  const metaboliteRows = metabolites.map((m) => {
    const conc = m.concentration ?? m.value ?? "";
    const name = m.name ?? "";
    const peak = formatNumber(m.peak_max, 2);
    return `
      <tr class="met-row" data-hmdb="${m.hmdb_id || ""}">
        <td>${m.hmdb_id || ""}</td>
        <td>${name}</td>
        <td>${conc}</td>
        <td>${peak}</td>
      </tr>
    `;
  });
  rows.push(...metaboliteRows);
  els.metaMetabolites.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>HMDB</th>
          <th>Name</th>
          <th>Concentration (μM)</th>
          <th>Peak</th>
        </tr>
      </thead>
      <tbody>
        ${rows.join("")}
      </tbody>
    </table>
  `;
  bindMetaboliteRows(metadata);
}

function bindMetaboliteRows(metadata) {
  const rows = els.metaMetabolites.querySelectorAll("tr.met-row");
  rows.forEach((row) => {
    row.addEventListener("click", () => {
      const hmdbId = row.dataset.hmdb;
      const spec = state.spectra[state.index];
      if (!hmdbId || !spec?.metadata) return;
      const metabolites = spec.metadata.metabolites_used || [];
      const match = metabolites.find((m) => String(m.hmdb_id) === hmdbId);
      if (!match) return;
      if (state.highlight?.hmdbId === hmdbId) {
        state.highlight = null;
      } else {
        const positions = extractPositions(match.signals || [], 0);
        const profiles = spec.metabolite_profiles || {};
        const profile = profiles[hmdbId];
        state.highlight = {
          hmdbId,
          name: match.name || hmdbId,
          positions,
          profile,
        };
      }
      rows.forEach((r) => r.classList.remove("active"));
      if (state.highlight?.hmdbId === hmdbId) {
        row.classList.add("active");
      }
      updatePlot();
    });
  });

  if (state.highlight?.hmdbId) {
    rows.forEach((row) => {
      if (row.dataset.hmdb === state.highlight.hmdbId) {
        row.classList.add("active");
      }
    });
  }
}

function updatePlot() {
  if (!state.spectra.length) return;
  els.plotPlaceholder.classList.add("hidden");
  els.plot.classList.remove("hidden");
  const min = Number(els.ppmMin.value);
  const max = Number(els.ppmMax.value);
  const traces = [];
  const smoothWindow = Number(els.smooth.value);
  const normMode = els.normalize.value;
  const activeSpec = state.spectra[state.index] || state.spectra[0];
  if (state.highlight?.hmdbId && activeSpec?.metabolite_profiles) {
    state.highlight.profile = activeSpec.metabolite_profiles[state.highlight.hmdbId] || null;
  }
  const palette = [
    "#00D2FF",
    "#FF2E63",
    "#7CFF6B",
    "#FFD93D",
    "#B349FF",
    "#FF7A00",
    "#00F5A0",
    "#FF4D6D",
    "#3D5AFE",
    "#FFB700",
  ];

  state.spectra.forEach((spec, idx) => {
    const ppm = spec.ppm;
    let intensity = normalizeSpectrum(ppm, spec.intensity, normMode);
    intensity = movingAverage(intensity, smoothWindow);
    const filtered = filterWindow(ppm, intensity, min, max);
    const color = palette[idx % palette.length];
    traces.push({
      x: filtered.x,
      y: filtered.y,
      mode: "lines",
      name: `Spectrum ${idx + 1}`,
      line: {
        color,
        width: 1.4,
      },
      opacity: 0.85,
    });
  });

  const shapes = [];
  if (els.toggleWater.checked) {
    shapes.push({
      type: "line",
      x0: 4.7,
      x1: 4.7,
      y0: 0,
      y1: 1,
      yref: "paper",
      line: { color: "#6ce5e8", width: 1, dash: "dot" },
    });
  }

  if (state.highlight?.profile) {
    const highlightColor = "#ff2e63";
    const spec = state.spectra[state.index] || state.spectra[0];
    let profile = normalizeSpectrum(spec.ppm, state.highlight.profile, normMode);
    profile = movingAverage(profile, smoothWindow);
    const filtered = filterWindow(spec.ppm, profile, min, max);
    traces.push({
      x: filtered.x,
      y: filtered.y,
      mode: "lines",
      name: `${state.highlight.name} profile`,
      line: { color: highlightColor, width: 2.4 },
      opacity: 0.95,
    });
    if (state.highlight?.positions?.length) {
      const refShift = Number(spec?.metadata?.reference_shift || 0);
      const activePpm = spec.ppm;
      const shiftedPositions = state.highlight.positions.map((p) => p - refShift);
      const filteredPositions = shiftedPositions.filter((p) => p >= min && p <= max);
      filteredPositions.forEach((pos) => {
        shapes.push({
          type: "line",
          x0: pos,
          x1: pos,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: highlightColor, width: 1.1, dash: "dot" },
        });
      });
      const xs = [];
      const ys = [];
      let activeIntensity = normalizeSpectrum(spec.ppm, spec.intensity, normMode);
      activeIntensity = movingAverage(activeIntensity, smoothWindow);
      filteredPositions.forEach((pos) => {
        const idx = nearestIndex(activePpm, pos);
        if (idx >= 0) {
          xs.push(activePpm[idx]);
          ys.push(activeIntensity[idx]);
        }
      });
      if (xs.length) {
        traces.push({
          x: xs,
          y: ys,
          mode: "markers",
          name: `${state.highlight.name} peaks`,
          marker: { color: highlightColor, size: 6, symbol: "x" },
        });
      }
    }
  } else if (state.highlight?.positions?.length) {
    const highlightColor = "#ff2e63";
    const spec = state.spectra[state.index] || state.spectra[0];
    const refShift = Number(spec?.metadata?.reference_shift || 0);
    let activeIntensity = normalizeSpectrum(spec.ppm, spec.intensity, normMode);
    activeIntensity = movingAverage(activeIntensity, smoothWindow);
    const activePpm = spec.ppm;
    const shiftedPositions = state.highlight.positions.map((p) => p - refShift);
    const filteredPositions = shiftedPositions.filter((p) => p >= min && p <= max);
    filteredPositions.forEach((pos) => {
      shapes.push({
        type: "line",
        x0: pos,
        x1: pos,
        y0: 0,
        y1: 1,
        yref: "paper",
        line: { color: highlightColor, width: 1.2, dash: "dot" },
      });
    });
    const xs = [];
    const ys = [];
    filteredPositions.forEach((pos) => {
      const idx = nearestIndex(activePpm, pos);
      if (idx >= 0) {
        xs.push(activePpm[idx]);
        ys.push(activeIntensity[idx]);
      }
    });
    if (xs.length) {
      traces.push({
        x: xs,
        y: ys,
        mode: "markers",
        name: `${state.highlight.name} peaks`,
        marker: { color: highlightColor, size: 7, symbol: "x" },
      });
    }
  }

  const fontColor = getComputedStyle(document.body).color || "#111";
  Plotly.react(
    "plot",
    traces,
    {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: fontColor },
      margin: { l: 50, r: 20, t: 20, b: 40 },
      xaxis: { title: "ppm", autorange: "reversed", gridcolor: "rgba(90,100,120,0.35)", gridwidth: 0.5 },
      yaxis: { title: "Intensity", gridcolor: "rgba(90,100,120,0.35)", gridwidth: 0.5 },
      shapes,
    },
    { displaylogo: false }
  );

  const spec = activeSpec;
  setMeta(spec?.metadata || {});
  updateWaterPlot();
}

function updateWaterPlot() {
  if (!els.waterPlot || !els.waterWrap) return;
  if (!state.spectra.length) {
    els.waterWrap.classList.add("hidden");
    return;
  }
  const spec = state.spectra[state.index] || state.spectra[0];
  const min = Number(els.ppmMin.value);
  const max = Number(els.ppmMax.value);
  const smoothWindow = Number(els.smooth.value);
  const normMode = els.normalize.value;
  const fontColor = getComputedStyle(document.body).color || "#111";

  if (state.waterLibrary?.traces?.length) {
    els.waterWrap.classList.remove("hidden");
    els.waterPlot.innerHTML = "";
    if (els.waterTitle) {
      els.waterTitle.textContent = `Water base (4.2–5.5 ppm) · ${state.waterLibrary.traces.length} traces`;
    }
    const palette = [
      "#00D2FF",
      "#FF2E63",
      "#7CFF6B",
      "#FFD93D",
      "#B349FF",
      "#FF7A00",
      "#00F5A0",
      "#FF4D6D",
      "#3D5AFE",
      "#FFB700",
    ];
    const ppm = state.waterLibrary.ppm || spec.ppm;
    const traces = state.waterLibrary.traces.map((trace, idx) => {
      let water = normalizeSpectrum(ppm, trace.water, normMode);
      water = movingAverage(water, smoothWindow);
      const filtered = filterWindow(ppm, water, min, max);
      return {
        x: filtered.x,
        y: filtered.y,
        mode: "lines",
        name: trace.id,
        line: { color: palette[idx % palette.length], width: 1.2 },
        opacity: 0.85,
      };
    });
    Plotly.react(
      "water-plot",
      traces,
      {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { color: fontColor },
        margin: { l: 50, r: 20, t: 10, b: 30 },
        xaxis: { title: "ppm", autorange: "reversed", gridcolor: "rgba(90,100,120,0.35)", gridwidth: 0.5 },
        yaxis: { title: "Intensity", gridcolor: "rgba(90,100,120,0.35)", gridwidth: 0.5 },
      },
      { displaylogo: false }
    );
    return;
  }

  if (!spec || !spec.water) {
    els.waterWrap.classList.remove("hidden");
    if (els.waterTitle) {
      els.waterTitle.textContent = "Water base (4.2–5.5 ppm)";
    }
    els.waterPlot.innerHTML = `
      <div class="water-empty">
        No water data in spectra. Re-generate after building the water library.
      </div>
    `;
    return;
  }
  els.waterWrap.classList.remove("hidden");
  els.waterPlot.innerHTML = "";
  const ppm = spec.ppm;
  let water = normalizeSpectrum(ppm, spec.water, normMode);
  water = movingAverage(water, smoothWindow);
  const filtered = filterWindow(ppm, water, min, max);
  Plotly.react(
    "water-plot",
    [
      {
        x: filtered.x,
        y: filtered.y,
        mode: "lines",
        name: "Water",
        line: { color: "#6ce5e8", width: 1.4 },
        opacity: 0.9,
      },
    ],
    {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: fontColor },
      margin: { l: 50, r: 20, t: 10, b: 30 },
      xaxis: { title: "ppm", autorange: "reversed", gridcolor: "rgba(90,100,120,0.35)", gridwidth: 0.5 },
      yaxis: { title: "Intensity", gridcolor: "rgba(90,100,120,0.35)", gridwidth: 0.5 },
    },
    { displaylogo: false }
  );
}

function setSpectra(spectra, fileName) {
  state.spectra = spectra;
  state.fileName = fileName;
  state.index = 0;
  if (els.metaPanel) {
    els.metaPanel.classList.remove("hidden");
  }
  // hero stats removed
  const options = spectra.map((_, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `Spectrum ${idx + 1}`;
    return opt;
  });
  els.select.innerHTML = "";
  els.selectRight.innerHTML = "";
  options.forEach((opt) => {
    els.select.appendChild(opt.cloneNode(true));
    els.selectRight.appendChild(opt);
  });
  els.select.value = "0";
  els.selectRight.value = "0";
  updatePlot();
}

async function generateSpectra() {
  els.genStatus.textContent = "Generating...";
  els.genRun.disabled = true;
  const payload = {
    num_spectra: Number(els.genCount.value || 1),
    seed_rng: Number(els.genSeed.value || 0),
    ppm_min: Number(els.genPpmMin.value || -1),
    ppm_max: Number(els.genPpmMax.value || 11),
    n_points: Number(els.genNPoints.value || 30000),
    downsample: Number(els.genDownsample.value || 1),
    noise_level: Number(els.genNoise.value || 0),
    shift_random: Number(els.genShift.value || 0),
    gamma_range: [Number(els.genGammaMin.value), Number(els.genGammaMax.value)],
    sigma_range: [Number(els.genSigmaMin.value), Number(els.genSigmaMax.value)],
    freq_mhz: Number(els.genFreq.value || 500.0),
    reference_target_amp: Number(els.genRefAmp.value || 200000),
    use_synthetic_profiles: els.genUseProfiles.checked,
  };

  try {
    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      if (res.status === 501 || res.status === 404) {
        throw new Error("Server does not support generation. Run: python3 app/server.py --port 8010");
      }
      const msg = await res.text();
      throw new Error(msg || "Generation failed.");
    }
    const data = await res.json();
    const spectra = data.spectra || [];
    state.waterLibrary = data.water_library || null;
    setSpectra(spectra, "Generated");
    els.genStatus.textContent = `Loaded ${spectra.length} spectra`;
  } catch (err) {
    els.genStatus.textContent = `Error: ${err.message}`;
  } finally {
    els.genRun.disabled = false;
  }
}

els.genRun.addEventListener("click", () => {
  generateSpectra();
});

document.querySelectorAll(".help-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const field = btn.closest(".field");
    const text = field?.querySelector(".help-text");
    if (text) {
      const isActive = text.classList.toggle("active");
      btn.classList.toggle("active", isActive);
    }
  });
});

function applyTheme(theme) {
  if (theme === "light") {
    document.body.classList.add("light");
    els.themeToggle.textContent = "Dark mode";
  } else {
    document.body.classList.remove("light");
    els.themeToggle.textContent = "Light mode";
  }
  if (state.spectra.length) {
    updatePlot();
  }
}

const savedTheme = localStorage.getItem("csf_theme") || "dark";
applyTheme(savedTheme);

els.themeToggle.addEventListener("click", () => {
  const next = document.body.classList.contains("light") ? "dark" : "light";
  localStorage.setItem("csf_theme", next);
  applyTheme(next);
});

els.select.addEventListener("change", (event) => {
  state.index = Number(event.target.value);
  els.selectRight.value = String(state.index);
  setMeta(state.spectra[state.index]?.metadata || {});
  updateWaterPlot();
});

els.selectRight.addEventListener("change", (event) => {
  state.index = Number(event.target.value);
  els.select.value = String(state.index);
  setMeta(state.spectra[state.index]?.metadata || {});
  updateWaterPlot();
});

[
  els.normalize,
  els.smooth,
  els.ppmMin,
  els.ppmMax,
  els.toggleWater,
].forEach((el) => {
  el.addEventListener("input", () => {
    if (el === els.smooth) {
      els.smoothLabel.textContent = el.value;
    }
    updatePlot();
  });
});

els.smoothLabel.textContent = els.smooth.value;
