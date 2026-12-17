"use strict";

async function openEditor() {
  const bundle = window.prismGateBundle ??
    await fetch("manifest.json").then(response => {
      if (!response.ok) throw new Error("Open the editor from an exported folder or a gate server.");
      return response.json();
    });
  const el = id => document.getElementById(id);
  const canvas = el("overlay");
  const ink = canvas.getContext("2d");
  let gates = [];
  const review = bundle.review;
  const problems = bundle.diagnostics?.flags ?? {};
  const flagged = probe => problems[probe] && !["ok", "transferred"].includes(problems[probe]);
  const onLayer = probe => !review || review.slot_layers[probe] === layer();
  let vertices = [];
  let editing = -1;
  let gesture;
  let pointer;
  let dirty = false;
  let busy = false;
  let zoom = 1;
  let offset = [0, 0];
  let previewTimer;
  let previewRequest;
  let previewOK = false;
  let hasOverlay = false;
  let countsShown = [];
  let listKey = "";
  let layerCuts = null;
  const layer = () => Number(el("layer").value);
  const target = () => Number(el("target").value);
  const status = message => { el("status").textContent = message; };
  const clamp = (v, low = 0, high = 1) => Math.min(high, Math.max(low, v));
  const [xmin, xmax] = bundle.x_range;
  const [ymin, ymax] = bundle.y_range;
  const toUnit = ([x, y]) => [(x - xmin) / (xmax - xmin), (ymax - y) / (ymax - ymin)];
  const fromUnit = ([u, v]) => [xmin + u * (xmax - xmin), ymax - v * (ymax - ymin)];
  const pointOnCanvas = point => toUnit(point).map((value, i) => (value - offset[i]) * zoom
    * [canvas.clientWidth, canvas.clientHeight][i]);

  // Render raw counts locally. Display settings never enter the gate document.
  const raster = el("density-canvas");
  const rangePanel = el("density-range");
  const low = el("density-low");
  const high = el("density-high");
  const scale = el("density-scale");
  const levels = new Map();
  let values;
  let peak = 0;
  let blackPoint = 0, whitePoint = 1;
  const blackField = el("black-value"), whiteField = el("white-value");
  let frame;
  let rendered = null;

  function paintDensity() {
    if (!values || raster.hidden) return;
    const lo = blackPoint, hi = whitePoint;
    const log = scale.value === "log";
    const span = log ? Math.log1p(hi - lo) : hi - lo;
    const brush = raster.getContext("2d");
    const pixels = brush.createImageData(raster.width, raster.height);
    let saturated = 0;
    for (let i = 0; i < values.length; i++) {
      const value = values[i];
      if (value > hi) saturated++;
      const delta = Math.max(0, Math.min(value, hi) - lo);
      const level = (log ? Math.log1p(delta) : delta) / span;
      const rgb = bundle.density.palette[Math.round(level * 255)];
      pixels.data[i * 4] = rgb[0];
      pixels.data[i * 4 + 1] = rgb[1];
      pixels.data[i * 4 + 2] = rgb[2];
      pixels.data[i * 4 + 3] = 255;
    }
    brush.putImageData(pixels, 0, 0);
    el("density-info").textContent = "Peak " + peak.toLocaleString() +
      " spots/bin · " + saturated.toLocaleString() + " bins above white";
  }

  function setLevels(black, white) {
    const limit = Math.max(peak, 1);
    blackPoint = clamp(Math.round(black), 0, limit - 1);
    whitePoint = clamp(Math.round(white), blackPoint + 1, limit);
    blackField.max = limit - 1;
    whiteField.max = limit;
    blackField.value = blackPoint;
    whiteField.value = whitePoint;
    for (const [slider, point] of [[low, blackPoint], [high, whitePoint]]) {
      slider.value = Math.round(1000 * Math.log1p(point) / Math.log1p(limit));
      slider.setAttribute("aria-valuetext", point.toLocaleString() + " spots per bin");
    }
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(paintDensity);
  }

  function displayDensity(data) {
    const show = Boolean(data) && el("view").value === "1";
    rangePanel.hidden = raster.hidden = !show;
    el("background").hidden = show || Boolean(layerCuts);
    if (!show) return;
    if (rendered === data) {
      paintDensity();
      return;
    }
    rendered = data;
    raster.width = data.width;
    raster.height = data.height;
    const bytes = Uint8Array.from(atob(data.counts), c => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    values = new Uint32Array(data.width * data.height);
    peak = 0;
    for (let i = 0; i < values.length; i++) {
      values[i] = view.getUint32(4 * i, true);
      peak = Math.max(peak, values[i]);
    }
    const saved = levels.get(layer());
    setLevels(saved?.black ?? 0, saved?.white ?? peak);
  }

  function adjustRange(event) {
    const input = event.target;
    let value = input.valueAsNumber;
    if (input.type === "range") {
      value = Math.expm1(value / 1000 * Math.log1p(Math.max(1, peak)));
    }
    if (!Number.isFinite(value)) return setLevels(blackPoint, whitePoint);
    if (input === low || input === blackField) {
      setLevels(Math.min(value, whitePoint - 1), whitePoint);
    } else {
      setLevels(blackPoint, value);
    }
    levels.set(layer(), {black: blackPoint, white: whitePoint});
  }
  for (const slider of [low, high]) slider.addEventListener("input", adjustRange);
  for (const field of [blackField, whiteField]) field.addEventListener("change", adjustRange);
  scale.addEventListener("change", paintDensity);
  el("density-reset").addEventListener("click", () => {
    levels.delete(layer());
    scale.value = "log";
    setLevels(0, peak);
  });

  function addOption(select, value, text) {
    const option = new Option(text, value);
    select.add(option);
  }

  function pointerPosition(event) {
    const box = canvas.getBoundingClientRect();
    return [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height];
  }

  function pointInData(position) {
    return fromUnit(position.map((value, i) => clamp(offset[i] + value / zoom)));
  }

  function moveViewport() {
    const bound = 1 - 1 / zoom;
    offset = offset.map(value => clamp(value, 0, bound));
    for (const asset of [el("background"), raster, el("selection")]) {
      asset.style.width = asset.style.height = zoom * 100 + "%";
      asset.style.left = -offset[0] * zoom * 100 + "%";
      asset.style.top = -offset[1] * zoom * 100 + "%";
    }
    drawCanvas();
  }

  function setZoom(scale, center = [.5, .5]) {
    const newZoom = clamp(scale, 1, 8);
    offset = offset.map((value, i) => value + center[i] / zoom - center[i] / newZoom);
    zoom = newZoom;
    moveViewport();
  }

  function drawPolygon(points, closed, shade, label = null) {
    if (!points.length) return;
    const pixels = points.map(pointOnCanvas);
    ink.beginPath();
    ink.moveTo(...pixels[0]);
    pixels.slice(1).forEach(point => ink.lineTo(...point));
    if (closed) {
      ink.closePath();
    }
    ink.lineWidth = 2;
    ink.strokeStyle = shade;
    ink.stroke();
    if (label) {
      ink.font = "bold 12px sans-serif";
      ink.lineWidth = 3;
      ink.strokeStyle = "#10171b";
      ink.strokeText(label, pixels[0][0] + 4, pixels[0][1] - 6);
      ink.fillStyle = "#ffffff";
      ink.fillText(label, pixels[0][0] + 4, pixels[0][1] - 6);
    } else {
      ink.fillStyle = shade;
      for (const [x, y] of pixels) ink.fillRect(x - 3, y - 3, 6, 6);
    }
  }

  function drawCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    ink.setTransform(dpr, 0, 0, dpr, 0, 0);
    ink.clearRect(0, 0, width, height);
    gates.forEach((gate, index) => {
      if (index !== editing && gate.layer === layer()) {
        drawPolygon(gate.vertices, true, "#8fada7", "PR" + gate.probe);
      }
    });
    drawPolygon(vertices, editing >= 0, "#a8e64c");
    if (vertices.length && pointer && el("tool").value === "polygon" && !gesture) {
      ink.beginPath();
      ink.moveTo(...pointOnCanvas(vertices.at(-1)));
      ink.lineTo(...pointOnCanvas(pointer));
      ink.setLineDash([4, 4]);
      ink.stroke();
      ink.setLineDash([]);
    }
  }

  function envelope(forPreview = false) {
    const polygons = [...gates];
    if (forPreview && vertices.length >= 3) {
      polygons.splice(editing >= 0 ? editing : polygons.length, editing >= 0 ? 1 : 0,
        {layer: layer(), probe: target(), vertices});
    }
    return {schema: "prism_gates_v1", source: bundle.source, mode: el("mode").value,
      baseline_mapping_sha256: bundle.baseline_mapping_sha256, layer_cuts: layerCuts, gates: polygons};
  }

  function updateButtons() {
    const draft = editing >= 0 || vertices.length > 0;
    el("finish").disabled = vertices.length < 3 || !target();
    el("undo").disabled = !vertices.length;
    el("clear").disabled = !draft;
    el("export").disabled = (!gates.length && !layerCuts) || draft;
    el("download").disabled = !gates.length || draft || !previewOK || busy;
  }

  async function post(path, value, signal) {
    const response = await fetch(path, {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(value), signal
    });
    if (!response.ok) throw new Error((await response.json()).error);
    return response;
  }

  function queuePreview() {
    if (!bundle.server) return;
    clearTimeout(previewTimer);
    previewRequest?.abort();
    el("selection").hidden = true;
    hasOverlay = false;
    previewOK = false;
    updateButtons();
    const document = {...envelope(true), view_layer: layer()};
    if (!document.gates.length && !layerCuts) {
      el("preview-status").textContent = "Draw a gate to preview selected spots.";
      el("preview-status").removeAttribute("data-error");
      return;
    }
    const controller = new AbortController();
    previewRequest = controller;
    previewTimer = setTimeout(async () => {
      try {
        const response = await post("preview", document, controller.signal);
        const result = await response.json();
        if (controller.signal.aborted) return;
        if (result.density) displayDensity(result.density);
        el("selection").src = "data:image/png;base64," + result.overlay_png;
        hasOverlay = result.selected > 0;
        el("selection").hidden = !hasOverlay || !el("show-selection").checked;
        let message = result.selected.toLocaleString() + " selected on this layer · " +
          result.visible.toLocaleString() + " visible";
        if (result.outside) message += " · " + result.outside.toLocaleString() + " outside this plot";
        if (result.conflicts.length) {
          message = result.conflicts.map(item => "Layer " + (item.layer + 1) + ", PR" +
            item.probes.join(" / PR") + ": " + item.count.toLocaleString() + " shared spots").join("; ");
        }
        el("preview-status").textContent = message;
        el("preview-status").toggleAttribute("data-error", result.conflicts.length > 0);
        previewOK = !result.conflicts.length && result.counts.some(item => item.count);
        refreshList(result.counts);
      } catch (error) {
        if (error.name !== "AbortError") {
          el("preview-status").textContent = error.message;
          el("preview-status").setAttribute("data-error", "");
        }
      } finally {
        if (!controller.signal.aborted) updateButtons();
      }
    }, 140);
  }

  function startEdit(index) {
    const gate = gates[index];
    if (vertices.length && !confirm("Discard the unfinished gate?")) return;
    editing = index;
    el("layer").value = gate.layer;
    el("target").value = gate.probe;
    el("tool").value = "polygon";
    vertices = gate.vertices.map(point => [...point]);
    updateImage();
    status("Drag a vertex or pick another target, then close the polygon.");
  }

  function refreshList(counts = countsShown) {
    countsShown = counts;
    const list = el("gates");
    el("active-target").textContent = target() ?
      "Active target · PR" + target() + " " + bundle.panel[target()] : "No printed targets on this layer";
    const query = el("target-search").value.trim().toLowerCase();
    const flagsOnly = el("flag-only").checked;
    const current = layer();
    const key = JSON.stringify([current, target(), query, flagsOnly, editing, gates.length,
      gates.map(gate => [gate.layer, gate.probe]), counts.map(item => item.count)]);
    if (key === listKey) return;
    listKey = key;
    const top = list.scrollTop;
    list.replaceChildren();
    function rowFor(probe, gene, index = -1) {
      const row = document.createElement("li");
      const button = document.createElement("button");
      button.className = "gate-row";
      button.setAttribute("aria-pressed", String(index >= 0 ? editing === index : target() === probe));
      const name = document.createElement("span");
      name.className = "gene";
      name.textContent = "PR" + probe + "  " + gene;
      name.title = name.textContent;
      if (flagged(probe)) {
        row.classList.add("flagged");
        const reason = document.createElement("span");
        reason.className = "flag";
        reason.textContent = problems[probe];
        name.append(reason);
      }
      const count = document.createElement("span");
      count.className = "count";
      count.textContent = index >= 0 ? (counts[index]?.count?.toLocaleString() ?? "Gated") : "—";
      button.append(name, count);
      button.onclick = () => {
        if (index >= 0 && editing < 0) startEdit(index);
        else {
          el("target").value = probe;
          refresh();
        }
      };
      row.append(button);
      if (index < 0 || editing >= 0) return row;
      const remove = document.createElement("button");
      remove.className = "remove";
      remove.textContent = "×";
      remove.setAttribute("aria-label", "Remove gate for PR" + probe);
      remove.addEventListener("click", () => {
        gates.splice(index, 1);
        countsShown = [];
        dirty = true;
        refresh();
      });
      row.append(remove);
      return row;
    }
    const match = (id, gene) => ("pr" + id + " " + gene).toLowerCase().includes(query);
    const gated = new Set();
    gates.forEach((gate, index) => {
      if (gate.layer === current) {
        gated.add(gate.probe);
        if ((!flagsOnly || flagged(gate.probe)) && match(gate.probe, bundle.panel[gate.probe])) {
          list.append(rowFor(gate.probe, bundle.panel[gate.probe], index));
        }
      }
    });
    Object.entries(bundle.panel).forEach(([id, gene]) => {
      const probe = Number(id);
      if (onLayer(probe) && (!flagsOnly || flagged(probe)) &&
          match(id, gene) && !gated.has(probe)) list.append(rowFor(probe, gene));
    });
    list.scrollTop = top;
  }

  function refresh() {
    drawCanvas();
    refreshList();
    updateButtons();
    queuePreview();
  }

  function updateImage() {
    if (!onLayer(target())) {
      el("target").value = Object.keys(bundle.panel).find(onLayer) ?? "";
    }
    el("background").src = bundle.layers[layer()][Number(el("view").value)];
    displayDensity(layerCuts ? bundle.adjusted_density?.[layer()] : bundle.density?.layers[layer()]);
    refresh();
  }

  function layerControls() {
    if (!bundle.layer_score) return;
    const info = bundle.layer_score;
    const histogram = el("layer-histogram");
    const brush = histogram.getContext("2d");
    const [min, max] = info.range;
    // A rare extreme G/A value must not clamp small typed cuts near zero.
    // This is a separation guard only. Numeric inputs keep step="any".
    const separation = Math.min((max - min) / 1000, 1e-6);
    let dragging = -1;
    const displayedCuts = () => layerCuts ?? info.cuts;
    const inputs = info.cuts.map((_, index) => {
      const label = document.createElement("label");
      const names = info.cuts.length === 2 ? ["Low G ≤", "High G ≥"]
        : ["Low G ≤", "Middle G ≥", "Middle G ≤", "High G ≥"];
      label.textContent = info.band ? names[index] : "Cut " + (index + 1);
      const input = document.createElement("input");
      input.type = "number";
      input.step = "any";
      input.min = min;
      if (!info.band) input.max = max;
      input.addEventListener("change", () => change(index, Number(input.value)));
      label.append(input);
      el("layer-fields").append(label);
      return input;
    });
    function repaint() {
      const width = histogram.width;
      const height = histogram.height;
      brush.clearRect(0, 0, width, height);
      const peak = Math.max(...info.histogram.map(Math.log1p));
      brush.fillStyle = "#508da1";
      info.histogram.forEach((count, i) => {
        const bar = Math.log1p(count) * (height - 5) / peak;
        brush.fillRect(i * width / info.histogram.length, height - bar,
          Math.max(1, width / info.histogram.length - .4), bar);
      });
      if (info.band) {
        const boundaries = displayedCuts();
        brush.fillStyle = "rgba(255, 161, 69, .30)";
        for (let i = 0; i < boundaries.length; i += 2) {
          const x = (boundaries[i] - min) * width / (max - min);
          const span = (boundaries[i + 1] - boundaries[i]) * width / (max - min);
          brush.fillRect(x, 0, span, height);
        }
      }
      brush.strokeStyle = "#a8e64c";
      brush.lineWidth = 2;
      displayedCuts().forEach((cut, i) => {
        inputs[i].value = Number(cut.toPrecision(7));
        const x = (cut - min) * width / (max - min);
        brush.beginPath();
        brush.moveTo(x, 0);
        brush.lineTo(x, height);
        brush.stroke();
      });
    }
    function change(index, value) {
      const next = [...displayedCuts()];
      if (!Number.isFinite(value)) { repaint(); return; }
      const low = info.band && !index ? 0 : (next[index - 1] ?? min) + separation;
      const high = info.band && index === next.length - 1 ? Infinity : (next[index + 1] ?? max) - separation;
      if (low >= high) { repaint(); return; }
      next[index] = clamp(value, low, high);
      layerCuts = next;
      if (review) status("Layer membership changed. Recheck all layers.");
      dirty = true;
      el("view").value = "1";
      el("view").disabled = true;
      displayDensity(null);
      repaint();
      queuePreview();
    }
    function score(event) {
      const rect = histogram.getBoundingClientRect();
      return min + clamp((event.clientX - rect.left) / rect.width) * (max - min);
    }
    histogram.addEventListener("pointerdown", event => {
      const value = score(event);
      const closest = displayedCuts().map(cut => Math.abs(cut - value));
      dragging = closest.indexOf(Math.min(...closest));
      histogram.setPointerCapture(event.pointerId);
      change(dragging, value);
    });
    histogram.addEventListener("pointermove", event => {
      if (dragging >= 0) change(dragging, score(event));
    });
    histogram.addEventListener("pointerup", () => { dragging = -1; });
    histogram.addEventListener("pointercancel", () => { dragging = -1; });
    el("reset-layers").addEventListener("click", () => {
      layerCuts = null;
      el("view").disabled = false;
      dirty = true;
      repaint();
      updateImage();
    });
    el("layer-adjust").hidden = false;
    repaint();
    return repaint;
  }

  function save(blob, name) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  el("run").textContent = bundle.source.run_id;
  const refreshLayers = layerControls();
  el("plot").style.aspectRatio = bundle.width + " / " + bundle.height;
  Object.keys(bundle.layers).forEach(id => addOption(el("layer"), id, "Layer " + (Number(id) + 1)));
  Object.entries(bundle.panel).forEach(([id, gene]) => addOption(el("target"), id, "PR" + id + " " + gene));
  el("download").hidden = el("preview-status").hidden = !bundle.server;
  el("selection-control").hidden = !bundle.server;
  el("show-selection").addEventListener("change", () => {
    el("selection").hidden = !hasOverlay || !el("show-selection").checked;
  });
  el("mode-control").hidden = !bundle.baseline_mapping_sha256;
  el("background").addEventListener("error", () => status("The colour-space image is missing."));
  new ResizeObserver(drawCanvas).observe(canvas);
  window.addEventListener("beforeunload", event => { if (dirty || vertices.length) event.preventDefault(); });
  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    setZoom(zoom * (event.deltaY < 0 ? 1.25 : .8), pointerPosition(event));
  }, {passive: false});
  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    const position = pointerPosition(event);
    const tool = el("tool").value;
    const [x, y] = [position[0] * canvas.clientWidth, position[1] * canvas.clientHeight];
    const vertex = editing >= 0 && tool === "polygon" ? vertices.findIndex(point => {
      const [px, py] = pointOnCanvas(point);
      return Math.hypot(px - x, py - y) <= 10;
    }) : -1;
    if (tool === "pan" || tool === "lasso" || vertex >= 0) {
      gesture = {tool, vertex, position, offset: [...offset]};
      canvas.setPointerCapture(event.pointerId);
      if (tool === "lasso") vertices = [pointInData(position)];
    } else {
      if (vertices.length < 256) vertices.push(pointInData(position));
      refresh();
    }
  });
  canvas.addEventListener("pointermove", event => {
    const position = pointerPosition(event);
    pointer = pointInData(position);
    el("position").textContent = "CD₁ " + pointer[0].toFixed(3) + "   CD₂ " + pointer[1].toFixed(3);
    if (gesture?.tool === "pan") {
      offset = gesture.offset.map((value, i) => value + (gesture.position[i] - position[i]) / zoom);
      moveViewport();
    } else if (gesture?.tool === "lasso") {
      const [x, y] = pointOnCanvas(pointer);
      const [lastX, lastY] = pointOnCanvas(vertices.at(-1));
      if (Math.hypot(x - lastX, y - lastY) >= 5 && vertices.length < 256) vertices.push(pointer);
    } else if (gesture && gesture.vertex >= 0) {
      vertices[gesture.vertex] = pointer;
    }
    drawCanvas();
  });
  const endGesture = () => {
    if (!gesture) return;
    gesture = undefined;
    refresh();
  };
  canvas.addEventListener("pointerup", endGesture);
  canvas.addEventListener("pointercancel", endGesture);
  canvas.addEventListener("pointerleave", () => { pointer = undefined; drawCanvas(); });
  canvas.addEventListener("keydown", event => {
    if (event.key === "Enter" && vertices.length >= 3) el("finish").click();
    if (event.key === "Escape") el("clear").click();
  });
  el("zoom-in").addEventListener("click", () => setZoom(zoom * 1.25));
  el("zoom-out").addEventListener("click", () => setZoom(zoom * .8));
  el("fit").addEventListener("click", () => setZoom(1));
  el("layer").addEventListener("change", () => {
    if (vertices.length) status("Unclosed edits were cleared.");
    vertices = [];
    editing = -1;
    updateImage();
  });
  el("view").addEventListener("change", updateImage);
  el("mode").addEventListener("change", () => { dirty = true; refresh(); });
  el("target").addEventListener("change", queuePreview);
  el("target-search").addEventListener("input", () => refreshList());
  el("undo").addEventListener("click", () => { vertices.pop(); refresh(); });
  el("clear").addEventListener("click", () => { vertices = []; editing = -1; refresh(); });
  el("finish").addEventListener("click", () => {
    gates.splice(editing >= 0 ? editing : gates.length, editing >= 0 ? 1 : 0,
      {layer: layer(), probe: target(), vertices});
    countsShown = [];
    vertices = [];
    editing = -1;
    dirty = true;
    status("Gate saved in this session.");
    refresh();
  });
  el("import").addEventListener("change", async event => {
    try {
      const file = event.target.files[0];
      if (!file) return;
      if (file.size > 384 * 1024) throw new Error("Gate document is too large.");
      const data = JSON.parse(await file.text());
      const source = data.source;
      if (data.schema !== "prism_gates_v1" || !source ||
          Object.keys(bundle.source).some(key => JSON.stringify(source[key]) !== JSON.stringify(bundle.source[key])) ||
          !Array.isArray(data.gates) || data.gates.some(gate =>
            !bundle.layers[gate.layer] || !bundle.panel[gate.probe] ||
            (review && review.slot_layers[gate.probe] !== gate.layer) ||
            !Array.isArray(gate.vertices) || gate.vertices.some(point =>
              !Array.isArray(point) || point.length !== 2 || point.some(value => !Number.isFinite(value))))) {
        throw new Error("The gate document does not match this run.");
      }
      if (data.mode && data.mode !== "gates_only" &&
          (!bundle.baseline_mapping_sha256 || bundle.baseline_mapping_sha256 !== data.baseline_mapping_sha256)) {
        throw new Error("The gate document needs its original automatic mapping.");
      }
      const matchesStatic = bundle.adjusted_density &&
        JSON.stringify(data.layer_cuts) === JSON.stringify(bundle.suggestions?.layer_cuts);
      if (data.layer_cuts != null && !matchesStatic && (!bundle.layer_score || !Array.isArray(data.layer_cuts)
          || data.layer_cuts.length !== bundle.layer_score.cuts.length
          || data.layer_cuts.some((cut, index, cuts) => !Number.isFinite(cut)
            || (bundle.layer_score.band ? cut < 0 :
                cut <= bundle.layer_score.range[0] || cut >= bundle.layer_score.range[1])
            || index > 0 && cut <= cuts[index - 1]))) {
        throw new Error("The gate document's layer cuts are invalid for this run.");
      }
      if ((dirty || vertices.length) && !confirm("Replace the unsaved gates?")) return;
      gates = data.gates;
      countsShown = [];
      layerCuts = data.layer_cuts ?? null;
      el("view").disabled = Boolean(layerCuts);
      if (layerCuts) el("view").value = "1";
      refreshLayers?.();
      el("mode").value = data.mode || "gates_only";
      vertices = [];
      editing = -1;
      dirty = false;
      status("Gate document reopened.");
      updateImage();
    } catch (error) {
      status(error.message);
    } finally {
      event.target.value = "";
    }
  });
  el("export").addEventListener("click", () => {
    save(new Blob([JSON.stringify(envelope(), null, 2)], {type: "application/json"}), "prism_gates.json");
    dirty = false;
  });
  el("download").addEventListener("click", async () => {
    busy = true;
    updateButtons();
    status("Applying gates…");
    try {
      const response = await post("mapping", envelope());
      save(await response.blob(), "mapping_manual.zip");
      status("Mapping and receipt downloaded.");
      dirty = false;
    } catch (error) {
      status(error.message);
    } finally {
      busy = false;
      updateButtons();
    }
  });
  function loadProposals(blank) {
    if ((dirty || vertices.length) && !confirm("Discard unsaved edits?")) return;
    const proposal = blank ? null : bundle.suggestions;
    gates = structuredClone(proposal?.gates ?? []);
    layerCuts = proposal?.layer_cuts ?? null;
    el("view").disabled = Boolean(layerCuts);
    if (layerCuts) el("view").value = "1";
    vertices = [];
    countsShown = [];
    editing = -1;
    dirty = false;
    el("flag-only").checked = false;
    refreshLayers?.();
    updateImage();
    status(blank ? "Draw gates on the unclassified layers." :
           "Review the proposed gates before applying them.");
  }
  moveViewport();
  if (review) {
    el("review-tools").hidden = false;
    el("review-title").textContent = "PRISM" + bundle.panel_size + " · " + review.mode;
    el("review-hint").textContent = "Amber bands are excluded. Unselected grid spots become Other. " +
      (review.pure_layer == null ? "" : "Separate pure-G detections: " + review.pure_layer.toLocaleString() + ". ") +
      (bundle.diagnostics ? "Flags describe the original draft." : "");
    el("flag-filter").hidden = !bundle.suggestions;
    el("restore-proposals").hidden = !bundle.suggestions;
    el("restore-proposals").onclick = () => loadProposals(false);
    el("start-blank").onclick = () => loadProposals(true);
    el("flag-only").onchange = () => refreshList();
    loadProposals(!bundle.suggestions);
  } else {
    updateImage();
  }
}

openEditor().catch(error => {
  document.getElementById("status").textContent = error.message;
  document.querySelectorAll("button, select").forEach(control => { control.disabled = true; });
});
