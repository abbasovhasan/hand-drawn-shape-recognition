import * as ort from "./runtime/ort.wasm.min.mjs";

const $ = (id) => document.getElementById(id);
const labels = ["circle", "square", "triangle", "plus"];
const arms = ["real_only", "augmented"];
const names = { real_only: "Real only", augmented: "With cVAE samples" };
const palette = { circle: "#3158bd", square: "#068272", triangle: "#c45624", plus: "#7a3ea8" };
const labelName = (label) => label[0].toUpperCase() + label.slice(1);
const percent = (value) => (value * 100).toFixed(1) + "%";

const pad = $("pad");
const pen = pad.getContext("2d", { alpha: false });
const yoloPad = $("yolo-pad");
const yoloPen = yoloPad.getContext("2d", { alpha: false });

let mode = "example";
let ymode = "example";
let selectedPhoto = null;
let objectUrl = null;
let yoloUploadUrl = null;
let camStream = null;
let hasCamSnap = false;
let hasDrawing = false;
let hasYoloDrawing = false;
let models;
let cvaeRecon = null;
let cvaeDecoder = null;
let yoloSession = null;
let lastYoloCache = null; // { source, sw, sh, scale, padX, padY, nAnchors, vals }
let lastYoloSummary = null; // { total, counts, conf }
let bundle;
let oodCalibration = null;
let cvaePca = null;
let liveSeed = 0;
let revision = 0;

function initPad(canvas, ctx, markEmpty) {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#172542";
  ctx.fillStyle = "#172542";
  ctx.lineWidth = 6;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  markEmpty();
}

function wireDrawingPad(canvas, ctx, onStart) {
  let pointer = null;
  const coords = (event) => {
    const b = canvas.getBoundingClientRect();
    return [(event.clientX - b.left) * canvas.width / b.width, (event.clientY - b.top) * canvas.height / b.height];
  };
  canvas.addEventListener("pointerdown", (event) => {
    if (pointer !== null || (event.pointerType === "mouse" && event.button !== 0)) return;
    pointer = event.pointerId;
    canvas.setPointerCapture(pointer);
    const [x, y] = coords(event);
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, 2 * Math.PI);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(x, y);
    onStart();
  });
  canvas.addEventListener("pointermove", (event) => {
    if (event.pointerId !== pointer) return;
    ctx.lineTo(...coords(event));
    ctx.stroke();
  });
  for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(name, (event) => { if (event.pointerId === pointer) pointer = null; });
  }
}

function stopCamera() {
  if (camStream) {
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
  }
  $("cam-video").srcObject = null;
  $("cam-video").hidden = true;
  $("cam-capture").disabled = true;
  $("cam-stop").disabled = true;
}

function status(message, kind = "") {
  const node = $("prediction-status");
  node.textContent = message;
  node.className = "result-status " + kind;
}

function resetPrediction() {
  revision++;
  $("result").hidden = true;
  $("ood-reasons").hidden = true;
  status(models ? "Analyze a shape to see both predictions." : "Waiting for models…");
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("The browser could not read this photo. Try a JPEG or PNG, or open HEIC in the local Streamlit app."));
    image.src = url;
  });
}

function grayPixels(ctx, width, height) {
  const { data } = ctx.getImageData(0, 0, width, height);
  const gray = new Uint8Array(width * height);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = Math.round(data[4 * i] * .299 + data[4 * i + 1] * .587 + data[4 * i + 2] * .114);
  }
  return gray;
}

function boxBlur(input, width, height, radius) {
  const stride = width + 1;
  const integral = new Float64Array(stride * (height + 1));
  for (let y = 0; y < height; y++) {
    let row = 0;
    for (let x = 0; x < width; x++) {
      row += input[y * width + x];
      integral[(y + 1) * stride + x + 1] = integral[y * stride + x + 1] + row;
    }
  }
  const output = new Float32Array(input.length);
  for (let y = 0; y < height; y++) {
    const a = Math.max(0, y - radius), b = Math.min(height, y + radius + 1);
    for (let x = 0; x < width; x++) {
      const c = Math.max(0, x - radius), d = Math.min(width, x + radius + 1);
      output[y * width + x] = (integral[b * stride + d] - integral[b * stride + c]
        - integral[a * stride + d] + integral[a * stride + c]) / ((b - a) * (d - c));
    }
  }
  return output;
}

function threshold(signal) {
  const counts = new Uint32Array(256);
  let total = 0;
  for (const sample of signal) { counts[sample]++; total += sample; }
  let lowerCount = 0, lowerSum = 0, best = 0, split = 12;
  for (let value = 0; value < 255; value++) {
    lowerCount += counts[value];
    lowerSum += counts[value] * value;
    const upper = signal.length - lowerCount;
    if (!lowerCount || !upper) continue;
    const delta = lowerSum / lowerCount - (total - lowerSum) / upper;
    const score = lowerCount * upper * delta * delta;
    if (score > best) { best = score; split = value; }
  }
  return Math.max(7, Math.min(32, split));
}

function findComponents(linked, width, height) {
  const assigned = new Int32Array(linked.length);
  const queue = new Int32Array(linked.length);
  const minimum = Math.max(8, Math.round(linked.length * .00006));
  const boxes = [];
  let id = 0;
  for (let root = 0; root < linked.length; root++) {
    if (!linked[root] || assigned[root]) continue;
    id++;
    queue[0] = root;
    assigned[root] = id;
    let length = 1, x0 = width, y0 = height, x1 = -1, y1 = -1;
    for (let offset = 0; offset < length; offset++) {
      const n = queue[offset], x = n % width, y = (n / width) | 0;
      x0 = Math.min(x, x0); x1 = Math.max(x, x1);
      y0 = Math.min(y, y0); y1 = Math.max(y, y1);
      for (let yy = Math.max(0, y - 1); yy <= Math.min(height - 1, y + 1); yy++) {
        for (let xx = Math.max(0, x - 1); xx <= Math.min(width - 1, x + 1); xx++) {
          const next = yy * width + xx;
          if (!linked[next] || assigned[next]) continue;
          assigned[next] = id;
          queue[length++] = next;
        }
      }
    }
    if (length >= minimum && Math.max(x1 - x0, y1 - y0) >= 12
        && Math.min(x0, y0, width - 1 - x1, height - 1 - y1) >= 2) {
      boxes.push({ id, x0, y0, x1, y1, area: length });
    }
  }
  return { assigned, boxes: boxes.sort((a, b) => b.area - a.area) };
}

// --- Browser-side geometric sanity check (mirrors shape_lab/ood.py) ---
function convexHull(pts) {
  if (pts.length < 3) return pts;
  const sorted = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  upper.pop(); lower.pop();
  return lower.concat(upper);
}

function polyArea(poly) {
  let s = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i], [x2, y2] = poly[(i + 1) % poly.length];
    s += x1 * y2 - x2 * y1;
  }
  return Math.abs(s) / 2;
}

function polyPerim(poly) {
  let p = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    p += Math.hypot(b[0] - a[0], b[1] - a[1]);
  }
  return p;
}

function simplifyClosed(poly, eps) {
  if (poly.length <= 3) return poly;
  const distToSeg = (p, a, b) => {
    const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
    if (l2 < 1e-9) return Math.hypot(p[0] - a[0], p[1] - a[1]);
    const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2));
    return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
  };
  const dp = (pts) => {
    let maxD = 0, idx = 0;
    for (let i = 1; i < pts.length - 1; i++) {
      const d = distToSeg(pts[i], pts[0], pts[pts.length - 1]);
      if (d > maxD) { maxD = d; idx = i; }
    }
    if (maxD > eps) {
      const l = dp(pts.slice(0, idx + 1));
      const r = dp(pts.slice(idx));
      return l.slice(0, -1).concat(r);
    }
    return [pts[0], pts[pts.length - 1]];
  };
  let i0 = 0, i1 = 0, bestD = -1;
  for (let i = 0; i < poly.length; i++) {
    for (let j = i + 1; j < poly.length; j++) {
      const d = Math.hypot(poly[i][0] - poly[j][0], poly[i][1] - poly[j][1]);
      if (d > bestD) { bestD = d; i0 = i; i1 = j; }
    }
  }
  const a = dp(poly.slice(i0, i1 + 1));
  const b = dp(poly.slice(i1).concat(poly.slice(0, i0 + 1)));
  return a.slice(0, -1).concat(b.slice(0, -1));
}

function countArms(inkGrid, gw, gh, cx, cy, radius) {
  const counts = [];
  for (const factor of [0.55, 0.7, 0.85]) {
    const r = radius * factor;
    let prev = false, runs = 0, first = false;
    for (let deg = 0; deg < 360; deg++) {
      const rad = deg * Math.PI / 180;
      const x = Math.max(0, Math.min(gw - 1, Math.round(cx + r * Math.cos(rad))));
      const y = Math.max(0, Math.min(gh - 1, Math.round(cy + r * Math.sin(rad))));
      const hit = inkGrid[y * gw + x] > 0;
      if (deg === 0) first = hit;
      if (hit && !prev) runs++;
      prev = hit;
    }
    if (first && prev && runs > 0) runs--;
    counts.push(runs);
  }
  counts.sort((a, b) => a - b);
  return counts[1];
}

function checkBrowserGeometry(label, pts, inkW, inkH, inkGrid, gw, gh, x0, y0) {
  if (pts.length < 25) return [];
  const hull = convexHull(pts);
  const area = polyArea(hull), perim = polyPerim(hull);
  if (area < 50 || perim < 10) return [];
  const circ = 4 * Math.PI * area / (perim * perim);
  const aspect = Math.min(inkW, inkH) / Math.max(inkW, inkH);
  const reasons = [];

  let quad = null;
  for (let f = 0.015; f <= 0.14; f += 0.006) {
    const simp = simplifyClosed(hull, f * perim);
    if (simp.length === 4) { quad = simp; break; }
    if (simp.length < 4) break;
  }

  if (label === "square") {
    if (!quad || polyArea(quad) / area < 0.87) {
      reasons.push("The outline does not fit a four-sided polygon.");
    } else {
      const sides = quad.map((p, i) => Math.hypot(quad[(i + 1) % 4][0] - p[0], quad[(i + 1) % 4][1] - p[1]));
      const opp = Math.min(Math.min(sides[0], sides[2]) / Math.max(sides[0], sides[2]),
                           Math.min(sides[1], sides[3]) / Math.max(sides[1], sides[3]));
      const quadAspect = Math.min(sides[0] + sides[2], sides[1] + sides[3]) / Math.max(sides[0] + sides[2], sides[1] + sides[3]);
      let maxAngErr = 0;
      for (let i = 0; i < 4; i++) {
        const a = quad[(i + 3) % 4], b = quad[i], c = quad[(i + 1) % 4];
        const ux = a[0] - b[0], uy = a[1] - b[1], vx = c[0] - b[0], vy = c[1] - b[1];
        const cos = Math.max(-1, Math.min(1, (ux * vx + uy * vy) / Math.max(Math.hypot(ux, uy) * Math.hypot(vx, vy), 1e-9)));
        maxAngErr = Math.max(maxAngErr, Math.abs(Math.acos(cos) * 180 / Math.PI - 90));
      }
      if (maxAngErr > 21) reasons.push(`A corner is ${Math.round(maxAngErr)}° away from a right angle (slanted sides like a trapezoid or parallelogram).`);
      if (opp < 0.75) reasons.push(`Opposite sides differ in length (ratio ${opp.toFixed(2)}); this looks like a trapezoid, not a square.`);
      if (quadAspect < 0.62) reasons.push(`Sides are too unequal for a square (aspect ${quadAspect.toFixed(2)}).`);
    }
  } else if (label === "circle") {
    if (circ < 0.84) reasons.push(`The outline is not round enough for a circle (circularity ${circ.toFixed(2)}).`);
    if (aspect < 0.52) reasons.push(`The loop is too elongated for a circle (aspect ${aspect.toFixed(2)}).`);
  } else if (label === "triangle") {
    let tri = null;
    for (let f = 0.02; f <= 0.18; f += 0.008) {
      const simp = simplifyClosed(hull, f * perim);
      if (simp.length === 3) { tri = simp; break; }
    }
    const triFit = tri ? polyArea(tri) / area : 0;
    if (!tri || triFit < 0.85) {
      reasons.push("The outline does not cleanly fit a 3-sided triangle.");
    } else if (quad) {
      const sides = quad.map((p, i) => Math.hypot(quad[(i + 1) % 4][0] - p[0], quad[(i + 1) % 4][1] - p[1]));
      const minRatio = Math.min(...sides) / Math.max(...sides);
      if (minRatio >= 0.28 && polyArea(quad) / area > 0.94 && triFit < 0.92) {
        reasons.push("The outline has four clear sides (like a trapezoid), not a triangle.");
      }
    }
  } else if (label === "plus") {
    if (pts.length / area > 0.50) reasons.push("The ink fills too much of its outline for two crossing lines.");
    let cx = 0, cy = 0;
    for (const p of hull) { cx += p[0]; cy += p[1]; }
    cx /= hull.length; cy /= hull.length;
    const arms = countArms(inkGrid, gw, gh, cx - x0, cy - y0, Math.sqrt(area / Math.PI));
    if (arms < 4 || arms > 5) reasons.push(`The drawing has ${arms} arms around its centre; a plus has four.`);
  }
  return reasons;
}

function preparedTensor(source) {
  const sw = source.naturalWidth || source.width, sh = source.naturalHeight || source.height;
  if (Math.min(sw, sh) < 24 || sw * sh > 28000000) throw new Error("Choose a photo between 24 pixels and 28 megapixels.");
  const scale = Math.min(1, 540 / Math.max(sw, sh));
  const sourceCanvas = document.createElement("canvas");
  sourceCanvas.width = Math.round(sw * scale);
  sourceCanvas.height = Math.round(sh * scale);
  const { width, height } = sourceCanvas;
  const ctx = sourceCanvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(source, 0, 0, width, height);
  const gray = grayPixels(ctx, width, height);
  const smooth = boxBlur(gray, width, height, 1);
  const radius = Math.max(4, Math.round(Math.min(width, height) * .06));
  const local = boxBlur(smooth, width, height, radius);
  const signal = Uint8Array.from(local, (value, index) => Math.max(0, Math.round(value - smooth[index])));
  const cutoff = threshold(signal);
  const mask = Uint8Array.from(signal, (value) => Number(value >= cutoff));
  const spread = boxBlur(mask, width, height, Math.max(1, Math.round(Math.min(width, height) * .006)));
  const { assigned, boxes } = findComponents(spread, width, height);
  const largest = boxes[0];
  if (!largest) throw new Error("No clear shape found. Use darker strokes or a closer photo.");
  const chosen = new Set([largest.id]);
  const gap = Math.max(4, Math.round(Math.min(largest.x1 - largest.x0, largest.y1 - largest.y0) * .22));
  for (const other of boxes.slice(1)) {
    if (other.area < largest.area * .085) break;
    const distance = Math.max(largest.x0 - other.x1, other.x0 - largest.x1, largest.y0 - other.y1, other.y0 - largest.y1);
    if (distance <= gap) chosen.add(other.id);
    else if (other.area >= largest.area * .25) throw new Error("More than one mark stands out. Frame a single shape or use the Multi-shape YOLO tab.");
  }
  let x0 = width, y0 = height, x1 = -1, y1 = -1;
  const strengths = [];
  const inkPts = [];
  for (let index = 0; index < mask.length; index++) {
    if (!mask[index] || !chosen.has(assigned[index])) continue;
    const x = index % width, y = (index / width) | 0;
    x0 = Math.min(x, x0); x1 = Math.max(x, x1); y0 = Math.min(y, y0); y1 = Math.max(y, y1);
    strengths.push(signal[index]);
    inkPts.push([x, y]);
  }
  const inkWidth = x1 - x0 + 1, inkHeight = y1 - y0 + 1;
  if (Math.min(inkWidth, inkHeight) < 4 || Math.min(inkWidth, inkHeight) / Math.max(inkWidth, inkHeight) < .18) {
    throw new Error("Draw a complete circle, square, triangle, or plus.");
  }
  const inkGrid = new Uint8Array(inkWidth * inkHeight);
  for (const [px, py] of inkPts) inkGrid[(py - y0) * inkWidth + (px - x0)] = 1;

  strengths.sort((a, b) => a - b);
  const reference = Math.max(15, strengths[Math.floor(strengths.length * .9)]);
  const pixels = ctx.createImageData(width, height);
  for (let index = 0; index < mask.length; index++) {
    const ink = mask[index] && chosen.has(assigned[index]) ? Math.min(255, signal[index] * 255 / reference) : 0;
    pixels.data.set([255 - ink, 255 - ink, 255 - ink, 255], index * 4);
  }
  ctx.putImageData(pixels, 0, 0);
  const cropCtx = $("crop").getContext("2d", { willReadFrequently: true });
  cropCtx.fillStyle = "white";
  cropCtx.fillRect(0, 0, 32, 32);
  const outW = Math.round(inkWidth * 24 / Math.max(inkHeight, inkWidth));
  const outH = Math.round(inkHeight * 24 / Math.max(inkHeight, inkWidth));
  cropCtx.imageSmoothingQuality = "high";
  cropCtx.drawImage(sourceCanvas, x0, y0, inkWidth, inkHeight, Math.floor((32 - outW) / 2),
    Math.floor((32 - outH) / 2), outW, outH);
  const tensorData = Float32Array.from(grayPixels(cropCtx, 32, 32), (value) => 1 - value / 255);
  return { tensorData, inkPts, inkWidth, inkHeight, inkGrid, x0, y0 };
}

async function sourceImage() {
  if (mode === "example") return loadImage("examples/" + $("example-choice").value + ".png");
  if (mode === "draw" && hasDrawing) return pad;
  if (mode === "upload" && selectedPhoto) return loadImage(objectUrl);
  if (mode === "webcam" && hasCamSnap) return $("cam-snap");
  throw new Error("Upload a photo, capture via webcam, or draw a shape first.");
}

function softmax(logits) {
  const maximum = Math.max(...logits);
  const exponential = Array.from(logits, (value) => Math.exp(value - maximum));
  const sum = exponential.reduce((a, b) => a + b);
  return exponential.map((value) => value / sum);
}

function dihedralViews32(data) {
  const views = [];
  for (const flip of [false, true]) {
    for (let k = 0; k < 4; k++) {
      const out = new Float32Array(1024);
      for (let y = 0; y < 32; y++) {
        for (let x = 0; x < 32; x++) {
          const sx = flip ? 31 - x : x;
          let rx = sx, ry = y;
          if (k === 1) { rx = y; ry = 31 - sx; }
          else if (k === 2) { rx = 31 - sx; ry = 31 - y; }
          else if (k === 3) { rx = 31 - y; ry = sx; }
          out[ry * 32 + rx] = data[y * 32 + x];
        }
      }
      views.push(out);
    }
  }
  return views;
}

async function assessBrowserOOD(label, tensorData, features, minConf, geomArgs) {
  const reasons = checkBrowserGeometry(
    label, geomArgs.inkPts, geomArgs.inkWidth, geomArgs.inkHeight,
    geomArgs.inkGrid, geomArgs.inkWidth, geomArgs.inkHeight, geomArgs.x0, geomArgs.y0,
  );
  const diag = [];
  let statFlags = 0;
  const clsCal = oodCalibration?.classes?.[label];
  const views = (cvaeRecon || (features && clsCal?.centroid)) ? dihedralViews32(tensorData) : [];
  if (cvaeRecon && clsCal) {
    try {
      const cond = new Float32Array(4);
      cond[labels.indexOf(label)] = 1;
      const condTensor = new ort.Tensor("float32", cond, [1, 4]);
      let bestErr = Infinity;
      for (const v of views) {
        const out = await cvaeRecon.run({
          image: new ort.Tensor("float32", v, [1, 1, 32, 32]),
          condition: condTensor,
        });
        const rec = out.reconstruction.data;
        let sum = 0;
        for (let i = 0; i < v.length; i++) {
          const w = v[i] > 0.2 ? 3.0 : 1.0;
          const d = v[i] - rec[i];
          sum += d * d * w;
        }
        const err = sum / v.length;
        if (err < bestErr) bestErr = err;
      }
      diag.push(`cVAE recon ${bestErr.toFixed(3)} / ${clsCal.reconstruction.toFixed(3)}`);
      if (bestErr > clsCal.reconstruction) statFlags++;
    } catch (err) {
      console.warn("Optional cVAE recon OOD check skipped:", err);
    }
  }
  if (features && clsCal?.centroid && models?.[0]) {
    try {
      let nc = 0;
      for (let i = 0; i < clsCal.centroid.length; i++) nc += clsCal.centroid[i] * clsCal.centroid[i];
      const normC = Math.sqrt(nc);
      let bestDist = Infinity;
      for (const v of views) {
        const out = await models[0].run({ image: new ort.Tensor("float32", v, [1, 1, 32, 32]) });
        const feat = out.features?.data || features;
        let dot = 0, nf = 0;
        for (let i = 0; i < feat.length; i++) {
          dot += feat[i] * clsCal.centroid[i];
          nf += feat[i] * feat[i];
        }
        const dist = 1 - dot / Math.max(Math.sqrt(nf) * normC, 1e-8);
        if (dist < bestDist) bestDist = dist;
      }
      diag.push(`CNN feat dist ${bestDist.toFixed(2)} / ${clsCal.feature_distance.toFixed(2)}`);
      if (bestDist > clsCal.feature_distance) statFlags++;
    } catch (err) {
      console.warn("Optional CNN feature-distance OOD check skipped:", err);
    }
  }
  if (oodCalibration?.confidence && minConf < oodCalibration.confidence) statFlags++;
  if (statFlags >= 2) {
    reasons.push("Statistical OOD signals (cVAE reconstruction + CNN feature distance / low confidence) exceed real-shape bounds.");
  }
  return { known: reasons.length === 0, reasons, diag: diag.join(" · ") };
}

let lastBrowserAnalysis = null;

async function analyze() {
  if (!models) return null;
  const request = ++revision;
  $("analyze").disabled = true;
  $("result").hidden = true;
  $("ood-reasons").hidden = true;
  status("Running both classifiers…");
  try {
    const image = await sourceImage();
    if (request !== revision) return null;
    const geom = preparedTensor(image);
    const tensor = new ort.Tensor("float32", geom.tensorData, [1, 1, 32, 32]);
    const outputs = await Promise.all(models.map((model) => model.run({ image: tensor })));
    if (request !== revision) return null;
    const predictions = outputs.map((out) => softmax(out.logits.data));
    const top = predictions.map((list) => list.indexOf(Math.max(...list)));
    for (const [i, prefix] of ["base", "aug"].entries()) {
      $(prefix + "-label").textContent = labelName(labels[top[i]]);
      $(prefix + "-confidence").textContent = percent(predictions[i][top[i]]) + " model confidence";
    }
    $("scores").replaceChildren(...labels.map((label, i) => {
      const tr = document.createElement("tr"), th = document.createElement("th");
      th.scope = "row"; th.textContent = labelName(label); tr.append(th);
      for (const model of predictions) {
        const td = document.createElement("td"); td.textContent = percent(model[i]); tr.append(td);
      }
      return tr;
    }));
    const minConf = Math.min(predictions[0][top[0]], predictions[1][top[1]]);
    const baseFeats = outputs[0].features?.data ?? null;
    const oodOn = $("ood-toggle").checked;
    const ood = oodOn
      ? await assessBrowserOOD(labels[top[0]], geom.tensorData, baseFeats, minConf, geom)
      : { known: true, reasons: [], diag: "" };
    lastBrowserAnalysis = {
      realLabel: labelName(labels[top[0]]),
      realConf: predictions[0][top[0]],
      augLabel: labelName(labels[top[1]]),
      augConf: predictions[1][top[1]],
      known: ood.known,
      reasons: ood.reasons,
      diag: ood.diag,
    };
    $("ood-diag").textContent = ood.diag ? "OOD signals — " + ood.diag : "";
    let summaryText;
    if (oodOn && !ood.known) {
      status("⚠ Unknown shape — not a circle, square, triangle, or plus (raw CNN scores shown below).", "unknown");
      $("ood-reasons").replaceChildren(...ood.reasons.map((r) => { const li = document.createElement("li"); li.textContent = r; return li; }));
      $("ood-reasons").hidden = false;
      summaryText = `Unknown shape (${ood.reasons[0]})`;
    } else {
      const same = top[0] === top[1];
      const guardSuffix = oodOn ? " · Passed OOD Guard." : " · OOD Guard off.";
      status((same ? "Both models predict the same shape" : "Predicted labels differ") + guardSuffix, same ? "ok" : "mismatch");
      summaryText = `Real only: ${labelName(labels[top[0]])} (${percent(predictions[0][top[0]])}), With cVAE: ${labelName(labels[top[1]])} (${percent(predictions[1][top[1]])})`;
    }
    $("result").hidden = false;
    return summaryText;
  } catch (error) {
    if (request === revision) status(error.message, "error");
    return `Error: ${error.message}`;
  } finally {
    $("analyze").disabled = !models;
  }
}

// --- Live cVAE Generator & Morphing ---
async function renderLiveCVAE() {
  if (!cvaeDecoder || !cvaePca) return;
  const clsA = $("live-a").value, clsB = $("live-b").value;
  const alpha = parseFloat($("morph-alpha").value);
  const s0 = parseFloat($("pca-0").value), s1 = parseFloat($("pca-1").value);
  $("morph-val").textContent = alpha.toFixed(2);
  $("pca-0-val").textContent = s0.toFixed(1);
  $("pca-1-val").textContent = s1.toFixed(1);

  const infoA = cvaePca.classes[clsA], infoB = cvaePca.classes[clsB];
  const z = new Float32Array(cvaePca.latent_size);
  for (let i = 0; i < z.length; i++) {
    const baseA = infoA.mean[i] + s0 * infoA.stds[0] * infoA.components[0][i] + s1 * infoA.stds[1] * infoA.components[1][i];
    const baseB = infoB.mean[i] + s0 * infoB.stds[0] * infoB.components[0][i] + s1 * infoB.stds[1] * infoB.components[1][i];
    const jitter = liveSeed > 0 ? Math.sin((liveSeed * 31 + i * 17) * 1.618) * 0.45 : 0;
    z[i] = (1 - alpha) * baseA + alpha * baseB + jitter;
  }
  const cond = new Float32Array(4);
  cond[labels.indexOf(clsA)] += 1 - alpha;
  cond[labels.indexOf(clsB)] += alpha;
  const out = await cvaeDecoder.run({
    latent: new ort.Tensor("float32", z, [1, z.length]),
    condition: new ort.Tensor("float32", cond, [1, 4]),
  });
  const px = out.pixels.data;
  const ctx = $("live-canvas").getContext("2d");
  const img = ctx.createImageData(32, 32);
  for (let i = 0; i < 1024; i++) {
    const v = Math.max(0, Math.min(255, 255 - Math.round(px[i] * 255)));
    img.data.set([v, v, v, 255], i * 4);
  }
  ctx.putImageData(img, 0, 0);
  $("live-caption").textContent = alpha === 0 ? `Live ${labelName(clsA)}` : `${labelName(clsA)} (${Math.round((1 - alpha) * 100)}%) → ${labelName(clsB)} (${Math.round(alpha * 100)}%)`;
}

// --- Multi-shape YOLO11n ---
function nms(boxes, scores, iouThr) {
  const order = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).map((x) => x[1]);
  const keep = [];
  while (order.length) {
    const i = order.shift();
    keep.push(i);
    const a = boxes[i], areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
    for (let k = order.length - 1; k >= 0; k--) {
      const b = boxes[order[k]];
      const xx1 = Math.max(a[0], b[0]), yy1 = Math.max(a[1], b[1]);
      const xx2 = Math.min(a[2], b[2]), yy2 = Math.min(a[3], b[3]);
      const inter = Math.max(0, xx2 - xx1) * Math.max(0, yy2 - yy1);
      const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
      if (inter / Math.max(areaA + areaB - inter, 1e-9) > iouThr) order.splice(k, 1);
    }
  }
  return keep;
}

function drawYoloFromCache() {
  if (!lastYoloCache) return 0;
  const { source, sw, sh, scale, padX, padY, nAnchors, vals } = lastYoloCache;
  const confThr = parseFloat($("yolo-conf").value);
  const boxes = [], scores = [], cids = [];
  for (let i = 0; i < nAnchors; i++) {
    let bestC = 0, bestS = vals[4 * nAnchors + i];
    for (let c = 1; c < 4; c++) {
      const s = vals[(4 + c) * nAnchors + i];
      if (s > bestS) { bestS = s; bestC = c; }
    }
    if (bestS < confThr) continue;
    const xc = vals[i], yc = vals[nAnchors + i], bw = vals[2 * nAnchors + i], bh = vals[3 * nAnchors + i];
    boxes.push([
      Math.max(0, (xc - bw / 2 - padX) / scale), Math.max(0, (yc - bh / 2 - padY) / scale),
      Math.min(sw, (xc + bw / 2 - padX) / scale), Math.min(sh, (yc + bh / 2 - padY) / scale),
    ]);
    scores.push(bestS); cids.push(bestC);
  }
  const keep = nms(boxes, scores, 0.45);
  const outCanvas = $("yolo-out");
  outCanvas.width = sw; outCanvas.height = sh; outCanvas.hidden = false;
  const octx = outCanvas.getContext("2d");
  octx.drawImage(source, 0, 0, sw, sh);
  const counts = { circle: 0, square: 0, triangle: 0, plus: 0 };
  const lw = Math.max(2, Math.round(Math.min(sw, sh) * 0.005));
  const fs = Math.max(14, Math.round(Math.min(sw, sh) * 0.028));
  octx.font = `bold ${fs}px system-ui, sans-serif`;
  for (const k of keep) {
    const [x1, y1, x2, y2] = boxes[k], lbl = labels[cids[k]];
    counts[lbl]++;
    octx.strokeStyle = palette[lbl]; octx.lineWidth = lw;
    octx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const txt = `${labelName(lbl)} ${Math.round(scores[k] * 100)}%`;
    const tw = octx.measureText(txt).width + 10, th = fs + 8;
    const ty = Math.max(0, y1 - th);
    octx.fillStyle = palette[lbl]; octx.fillRect(x1, ty, tw, th);
    octx.fillStyle = "#fff"; octx.fillText(txt, x1 + 5, ty + fs);
  }
  $("yolo-badges").replaceChildren(
    ...[`Total: ${keep.length}`, ...labels.map((l) => `${labelName(l)}: ${counts[l]}`)].map((t) => {
      const s = document.createElement("span"); s.className = "count-badge"; s.textContent = t; return s;
    })
  );
  lastYoloSummary = { total: keep.length, counts, conf: confThr };
  $("yolo-status").textContent = `Detected ${keep.length} shape(s) on-device with YOLO11n (conf ≥ ${confThr.toFixed(2)}).`;
  $("yolo-status").className = "result-status ok";
  return keep.length;
}

async function runYolo() {
  const stNode = $("yolo-status");
  $("yolo-run").disabled = true;
  try {
    let source;
    if (ymode === "example") source = await loadImage("examples/multi_shape_example.jpg");
    else if (ymode === "draw") {
      if (!hasYoloDrawing) throw new Error("Draw 2 or more shapes on the canvas first.");
      source = yoloPad;
    } else {
      if (!yoloUploadUrl) throw new Error("Upload a multi-shape JPEG or PNG photo first.");
      source = await loadImage(yoloUploadUrl);
    }
    if (!yoloSession) {
      stNode.textContent = "Loading YOLO11n ONNX weights (~10 MB, first time only)…";
      yoloSession = await ort.InferenceSession.create("model_bundle/yolo_shapes.onnx", { executionProviders: ["wasm"] });
    }
    stNode.textContent = "Detecting shapes…";
    const sw = source.naturalWidth || source.width, sh = source.naturalHeight || source.height;
    const S = 640, scale = Math.min(S / sw, S / sh);
    const nw = Math.round(sw * scale), nh = Math.round(sh * scale);
    const padX = Math.floor((S - nw) / 2), padY = Math.floor((S - nh) / 2);
    const lb = document.createElement("canvas"); lb.width = S; lb.height = S;
    const lctx = lb.getContext("2d", { willReadFrequently: true });
    lctx.fillStyle = "rgb(114,114,114)"; lctx.fillRect(0, 0, S, S);
    lctx.drawImage(source, padX, padY, nw, nh);
    const { data } = lctx.getImageData(0, 0, S, S);
    const chw = new Float32Array(3 * S * S);
    const plane = S * S;
    for (let i = 0; i < plane; i++) {
      chw[i] = data[4 * i] / 255;
      chw[plane + i] = data[4 * i + 1] / 255;
      chw[2 * plane + i] = data[4 * i + 2] / 255;
    }
    const inputName = yoloSession.inputNames[0];
    const out = await yoloSession.run({ [inputName]: new ort.Tensor("float32", chw, [1, 3, S, S]) });
    const raw = out[yoloSession.outputNames[0]];
    lastYoloCache = { source, sw, sh, scale, padX, padY, nAnchors: raw.dims[2], vals: raw.data };
    return drawYoloFromCache();
  } catch (err) {
    stNode.textContent = err.message;
    stNode.className = "result-status error";
    return 0;
  } finally {
    $("yolo-run").disabled = false;
  }
}

// --- Shape Lab AI Assistant (Chat + Fixed Start/Stop Voice Input) ---
function appendChatMessage(role, text, kind = "") {
  const log = $("chat-log");
  if (!log) return;
  const div = document.createElement("div");
  div.className = "chat-msg " + (role === "user" ? "user" : (kind || "bot"));
  div.textContent = text;
  log.append(div);
  log.scrollTop = log.scrollHeight;
}

function isBrowserQuestion(rawText) {
  const t = rawText.trim().toLowerCase();
  if (!t) return false;
  if (t.includes("?")) return true;
  return /^(why|what|how|which|who|explain|tell me|niyə|niye|nə|ne |necə|nece|hansı|hansi|izah)\b/.test(t)
    || /(why |rejected|better|difference|grad.?cam|niyə|niye|rədd|fərq|izah)/.test(t);
}

function answerBrowserQuestion(rawText) {
  const q = rawText.toLowerCase();
  const isAz = /(niyə|niye|nə|hansı|hansi|necə|nece|rədd|fərq|trapesiya|fiqur|kvadrat|üçbucaq|dairə|üstəgəl)/.test(q);
  if (/(reject|unknown|ood|trapezoid|trapesiya|guard|why|niyə|niye|rədd)/.test(q)) {
    if (lastBrowserAnalysis && !lastBrowserAnalysis.known) {
      const reasonText = lastBrowserAnalysis.reasons.join("; ");
      return isAz
        ? `Naməlum Fiqur Qoruyucusu bu şəkli rədd etdi (CNN təxmini: ${lastBrowserAnalysis.realLabel}): ${reasonText}`
        : `The Unknown-Shape Guard rejected this drawing (raw CNN guess: ${lastBrowserAnalysis.realLabel}) because: ${reasonText}`;
    }
    if (/(trapezoid|trapesiya)/.test(q)) {
      return isAz
        ? "4 sinifli CNN trapesiyanı məcburən kvadrat sayır; buna görə 3 siqnallı OOD qoruyucumuz bucaq xətasını, qarşı tərəflərin nisbətini, D4 cVAE bərpa xətasını və CNN məsafəsini yoxlayaraq trapesiyaların 100%-ni rədd edir."
        : "A closed-world 4-class CNN forces trapezoids into 'square', so our 3-signal OOD Guard checks polygon angles, opposite-side ratios, D4-symmetric cVAE recon, and CNN feature distance — rejecting 100% of trapezoids and 98.9% of 22 unseen shapes.";
    }
    if (lastBrowserAnalysis) {
      return isAz
        ? `Cari şəkil tanındı: Real-only ${lastBrowserAnalysis.realLabel} (${percent(lastBrowserAnalysis.realConf)}), cVAE ilə ${lastBrowserAnalysis.augLabel} (${percent(lastBrowserAnalysis.augConf)}).`
        : `The current drawing passed the OOD Guard: Real-only predicts ${lastBrowserAnalysis.realLabel} (${percent(lastBrowserAnalysis.realConf)}), With-cVAE predicts ${lastBrowserAnalysis.augLabel} (${percent(lastBrowserAnalysis.augConf)}).`;
    }
  }
  if (/(grad.?cam|heatmap|attention|looking|baxır)/.test(q)) {
    return isAz
      ? "Grad-CAM / LayerCAM son 8×8 konvolyusiya qatında modelin qərarına ən çox təsir edən pikselləri (dairədə qövslər, üçbucaqda künclər, üstəgəldə kəsişmə) işıqlandırır."
      : "Grad-CAM / LayerCAM highlights the 8×8 final conv-layer regions most supporting each CNN's prediction (curved arcs for circles, corners for triangles/squares, crossing center for plus).";
  }
  if (/(yolo|how many|count|detected|neçə|nece|tap)/.test(q)) {
    if (lastYoloSummary) {
      const breakdown = labels.filter((l) => lastYoloSummary.counts[l]).map((l) => `${lastYoloSummary.counts[l]} ${labelName(l)}`).join(", ");
      return isAz
        ? `YOLO11n hazırda ${lastYoloSummary.total} fiqur aşkar edib (${breakdown || "yoxdur"}, hədd ≥ ${lastYoloSummary.conf.toFixed(2)}).`
        : `YOLO11n detected ${lastYoloSummary.total} shape(s) (${breakdown || "none"}) at confidence ≥ ${lastYoloSummary.conf.toFixed(2)}.`;
    }
    return isAz
      ? "YOLO11n detektoru real vərəqlərdə 1.000 mAP@0.5 (0.976 mAP@50-95) və sərbəst səhifələrdə 1.000 mAP@0.5 (0.991 mAP@50-95) nəticə göstərib."
      : "Our +5 bonus YOLO11n detector achieved 1.000 mAP@0.5 (0.976 mAP@50-95) on held-out real sheets and 1.000 mAP@0.5 (0.991 mAP@50-95) on free-form pages.";
  }
  if (/(better|ablation|accuracy|f1|cvae|difference|yaxşı|yaxsi|fərq|ferq|nəticə)/.test(q)) {
    return isAz
      ? "İlkin sınaqda Real-only 99.3% (0.993 F1), bulanıq cVAE isə 95.8% verdi. Option 4 ablasiyasında Sharp+Dice Low-β cVAE (β=0.0004, 100 epoch) ilə 3 seed-in hamısında 100.0% dəqiqlik / 1.000 Macro F1 əldə olundu."
      : "Real-only reached 99.3% Acc (0.993 F1) vs 95.8% with default blurry cVAE; in Option 4 ablation, Sharp+Dice Low-β cVAE (β=0.0004, 100 ep) reached 100.0% Acc / 1.000 Macro F1 across all 3 seeds.";
  }
  if (lastBrowserAnalysis) {
    return isAz
      ? `Cari nəticə: Real-only ${lastBrowserAnalysis.realLabel} (${percent(lastBrowserAnalysis.realConf)}), cVAE ilə ${lastBrowserAnalysis.augLabel} (${percent(lastBrowserAnalysis.augConf)}).`
      : `Current shape: Real-only ${lastBrowserAnalysis.realLabel} (${percent(lastBrowserAnalysis.realConf)}), With-cVAE ${lastBrowserAnalysis.augLabel} (${percent(lastBrowserAnalysis.augConf)}).`;
  }
  return "";
}

function parseBrowserVoiceCommand(rawText) {
  const text = rawText.toLowerCase().replace(/[^a-z\u00c0-\u024f\u018f\u0259\s]+/g, " ").replace(/\s+/g, " ").trim();
  if (!text || isBrowserQuestion(rawText)) return null;
  const classMap = {
    circle: ["circle", "round", "oval", "daire", "dairə"],
    square: ["square", "box", "kvadrat"],
    triangle: ["triangle", "dry angle", "try and pull", "ucbucaq", "üçbucaq"],
    plus: ["plus", "cross", "pilus", "üstəgəl", "ustegel"],
  };
  const found = [];
  for (const [lbl, words] of Object.entries(classMap)) {
    let bestPos = Infinity;
    for (const w of words) {
      const idx = text.indexOf(w);
      if (idx !== -1 && idx < bestPos) bestPos = idx;
    }
    if (bestPos < Infinity) found.push([bestPos, lbl]);
  }
  found.sort((a, b) => a[0] - b[0]);
  const ordered = found.map((x) => x[1]);
  const target = ordered[0] || null;

  if (/(ood|guard|qoruyucu)/.test(text) && /(turn|toggle|off|on|disable|enable|bağla|aç)/.test(text)) {
    const state = /(off|disable|bağla)/.test(text) ? "off" : (/(on|enable|aç)/.test(text) ? "on" : "toggle");
    return ["toggle_ood", state];
  }
  if (/(morph|blend|çevir|cevir)/.test(text)) {
    const a = ordered[0] || "circle";
    const b = ordered[1] || (a === "square" ? "triangle" : "square");
    return ["morph", a, b];
  }
  if (/(resample|another style|new style|başqa stil)/.test(text)) return ["resample", target];
  if (/(detect|multi|yolo|all shape|count|hamisi|hamısı|tap)/.test(text)) return ["detect", null];
  if (/(generate|create|studio|yarat)/.test(text)) return ["generate", target];
  if (/(experiment|ablation|result|metric|nəticə|netice)/.test(text)) return ["experiment", null];
  if (target && /(show|open|gallery|göstər|goster|view|see)/.test(text)) return ["gallery", target];
  if (/(analy|compar|check|predict|classify|yoxla|müqayisə|muqayise)/.test(text)) return ["analyze", null];
  if (target) return ["gallery", target];
  return null;
}

function setupBrowserVoice() {
  const Speech = window.SpeechRecognition || window.webkitSpeechRecognition;
  const startBtn = $("voice-start"), stopBtn = $("voice-stop"), liveEl = $("voice-live");

  async function executePrompt(text, fromVoice = false) {
    const cleaned = text.trim();
    if (!cleaned) {
      appendChatMessage("bot", "No clear speech was captured. Try speaking closer to the mic or typing below.", "warn");
      return;
    }
    appendChatMessage("user", fromVoice ? `🎙 ${cleaned}` : cleaned);
    const cmd = parseBrowserVoiceCommand(cleaned);
    if (!cmd) {
      const answer = answerBrowserQuestion(cleaned);
      if (answer) {
        appendChatMessage("bot", answer);
      } else {
        appendChatMessage("bot", "Try a command (“Analyze drawing”, “Morph circle to triangle”, “Detect shapes”, “Turn off OOD guard”) or ask a question (“Why was this rejected?”, “Which model is better?”).", "warn");
      }
      return;
    }
    const [action, target, targetB] = cmd;
    if (action === "analyze") {
      document.querySelector('[data-view="demo"]').click();
      const summary = await analyze();
      appendChatMessage("bot", `⚡ Analyzed current shape → ${summary || "done"}`);
    } else if (action === "detect") {
      document.querySelector('[data-view="detector"]').click();
      const count = await runYolo();
      appendChatMessage("bot", `⚡ Opened Multi-shape YOLO → detected ${count} shape(s).`);
    } else if (action === "gallery") {
      const cls = target || "circle";
      document.querySelector('[data-view="gallery"]').click();
      $("gallery-choice").value = cls; refreshGallery();
      appendChatMessage("bot", `⚡ Opened Curated gallery → ${labelName(cls)}.`);
    } else if (action === "generate" || action === "resample") {
      const cls = target || $("live-a").value || "circle";
      document.querySelector('[data-view="gallery"]').click();
      $("live-a").value = cls; $("morph-alpha").value = "0"; liveSeed++;
      $("pca-0").value = (Math.sin(liveSeed * 2.1) * 1.5).toFixed(1);
      $("pca-1").value = (Math.cos(liveSeed * 3.3) * 1.5).toFixed(1);
      await renderLiveCVAE();
      appendChatMessage("bot", `⚡ Generated a fresh ${labelName(cls)} in Live cVAE Studio.`);
    } else if (action === "morph") {
      document.querySelector('[data-view="gallery"]').click();
      $("live-a").value = target; $("live-b").value = targetB; $("morph-alpha").value = "0.5";
      await renderLiveCVAE();
      appendChatMessage("bot", `⚡ Opened Class Morphing: ${labelName(target)} → ${labelName(targetB)} (α = 0.50).`);
    } else if (action === "toggle_ood") {
      const box = $("ood-toggle");
      box.checked = target === "on" ? true : (target === "off" ? false : !box.checked);
      if (models && !$("result").hidden) await analyze();
      appendChatMessage("bot", `⚡ Unknown-Shape (OOD) Guard turned ${box.checked ? "ON" : "OFF"}.`);
    } else if (action === "experiment") {
      document.querySelector('[data-view="experiment"]').click();
      appendChatMessage("bot", "⚡ Opened Experiment & Ablation results.");
    }
  }

  $("voice-clear").addEventListener("click", () => {
    $("chat-log").replaceChildren();
    appendChatMessage("bot", "Chat cleared! Speak or type a command or question in English or Azerbaijani.");
  });
  $("chat-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const input = $("chat-text");
    const val = input.value.trim();
    if (!val) return;
    input.value = "";
    executePrompt(val, false);
  });
  for (const chip of document.querySelectorAll(".chip[data-prompt]")) {
    chip.addEventListener("click", () => executePrompt(chip.dataset.prompt, false));
  }

  if (!Speech) {
    startBtn.disabled = true;
    liveEl.textContent = "Voice input needs Chrome/Edge here — you can still type or click chips above, or run the local Streamlit app for native mic + Gemini Free AI.";
    return;
  }

  let rec = null, listening = false, latestTranscript = "", errored = false;
  startBtn.addEventListener("click", () => {
    if (listening) return;
    latestTranscript = ""; errored = false;
    rec = new Speech();
    rec.lang = $("voice-lang").value;
    rec.continuous = false;
    rec.interimResults = true;
    rec.maxAlternatives = 1;
    listening = true;
    startBtn.disabled = true;
    stopBtn.disabled = false;
    liveEl.textContent = "● Listening… speak clearly, then pause or click Stop";
    liveEl.classList.add("recording");

    rec.onresult = (ev) => {
      // Rebuild cleanly from index 0..length to avoid Chrome duplicate-word bugs
      const parts = [];
      for (let i = 0; i < ev.results.length; i++) {
        const chunk = (ev.results[i][0]?.transcript || "").trim();
        if (chunk) parts.push(chunk);
      }
      latestTranscript = parts.join(" ").trim();
      if (latestTranscript) liveEl.textContent = `● Hearing: “${latestTranscript}”`;
    };
    rec.onerror = (ev) => {
      errored = true;
      listening = false;
      startBtn.disabled = false; stopBtn.disabled = true;
      liveEl.classList.remove("recording");
      const reason = ev.error === "not-allowed"
        ? "Microphone permission was blocked. Allow mic access in your browser address bar."
        : (ev.error === "no-speech" ? "No speech detected — try speaking closer to the microphone." : `Microphone error (${ev.error || "unknown"}).`);
      liveEl.textContent = reason;
      appendChatMessage("bot", reason, "warn");
    };
    rec.onend = () => {
      listening = false;
      startBtn.disabled = false; stopBtn.disabled = true;
      liveEl.classList.remove("recording");
      liveEl.textContent = "Ready — click Speak or type a message.";
      if (!errored) executePrompt(latestTranscript, true);
    };
    try { rec.start(); } catch { rec.onerror({ error: "start-failed" }); }
  });

  stopBtn.addEventListener("click", () => {
    if (rec && listening) {
      liveEl.textContent = "Finishing…";
      try { rec.stop(); } catch {}
    }
  });
}

function refreshGallery() {
  if (!bundle) return;
  const label = $("gallery-choice").value;
  $("gallery-images").replaceChildren(...bundle.gallery[label].map((path, index) => {
    const image = document.createElement("img");
    image.src = "model_bundle/" + path;
    image.alt = "Generated " + label + " " + (index + 1);
    image.loading = "lazy";
    return image;
  }));
}

function renderMetrics(metrics, oodBench, yoloMetrics) {
  $("evaluation-scope").textContent =
    `Held-out physical-sheet test · ${metrics.test_size} real crops · 3 paired seeds (42, 43, 44). ` +
    `3-seed mean Macro F1: Real only ${metrics.mean.real_only.macro_f1.toFixed(3)} vs. Default cVAE ${metrics.mean.augmented.macro_f1.toFixed(3)}.`;
  const result = metrics.by_seed[metrics.demo_seed];
  $("metric-cards").replaceChildren();
  for (const [index, arm] of arms.entries()) {
    const item = document.createElement("div");
    item.className = "answer " + (index ? "aug" : "base");
    const title = document.createElement("span"), accuracy = document.createElement("strong"), f1 = document.createElement("span");
    title.textContent = names[arm];
    accuracy.textContent = percent(result[arm].accuracy) + ` (Seed ${metrics.demo_seed})`;
    f1.textContent = `3-Seed Mean Macro F1: ${metrics.mean[arm].macro_f1.toFixed(3)}`;
    item.append(title, accuracy, f1);
    $("metric-cards").append(item);
  }
  if (oodBench) {
    $("ood-summary").textContent =
      `Real held-out test retention: ${(oodBench.real_test_retention * 100).toFixed(1)}% (${oodBench.real_test_accepted}/${oodBench.real_test_total}) · ` +
      `22-class OOD rejection: ${(oodBench.ood_rejection_rate * 100).toFixed(1)}% (${oodBench.ood_rejected}/${oodBench.ood_total}) · ` +
      `Trapezoid rejection: ${(oodBench.trapezoid_rejection_rate * 100).toFixed(0)}%.`;
  }
  if (yoloMetrics) {
    $("yolo-summary").textContent =
      `Held-out real sheets (n=80 shapes): mAP@0.5 = ${yoloMetrics.real_test_sheets.map50.toFixed(3)}, mAP@0.5:0.95 = ${yoloMetrics.real_test_sheets.map50_95.toFixed(3)} · ` +
      `Free-form blank-paper pages (n=214 shapes): mAP@0.5 = ${yoloMetrics.freeform_test_pages.map50.toFixed(3)}, mAP@0.5:0.95 = ${yoloMetrics.freeform_test_pages.map50_95.toFixed(3)}.`;
  }
}

function askExample() {
  $("example-image").src = "examples/" + $("example-choice").value + ".png";
  if (models) analyze();
}

// Wire controls
for (const select of document.querySelectorAll(".class-choice")) {
  for (const label of labels) select.append(new Option(labelName(label), label));
}
$("live-b").value = "square";

for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => {
    if (button.dataset.view !== "demo") stopCamera();
    for (const item of document.querySelectorAll("[data-view]")) {
      const active = item === button;
      item.setAttribute("aria-pressed", String(active));
      $(item.dataset.view).hidden = !active;
    }
  });
}
for (const button of document.querySelectorAll("[data-mode]")) {
  button.addEventListener("click", () => {
    mode = button.dataset.mode;
    if (mode !== "webcam") stopCamera();
    for (const item of document.querySelectorAll("[data-mode]")) {
      const active = item === button;
      item.setAttribute("aria-pressed", String(active));
      $(item.dataset.mode + "-input").hidden = !active;
    }
    resetPrediction();
    if (mode === "example") askExample();
  });
}
for (const button of document.querySelectorAll("[data-ymode]")) {
  button.addEventListener("click", () => {
    ymode = button.dataset.ymode;
    lastYoloCache = null;
    for (const item of document.querySelectorAll("[data-ymode]")) {
      const active = item === button;
      item.setAttribute("aria-pressed", String(active));
      $("yolo-" + item.dataset.ymode + "-box").hidden = !active;
    }
  });
}
$("example-choice").addEventListener("change", askExample);
$("gallery-choice").addEventListener("change", refreshGallery);
$("analyze").addEventListener("click", analyze);
$("ood-toggle").addEventListener("change", () => { if (models && !$("result").hidden) analyze(); });
$("yolo-conf").addEventListener("input", () => {
  $("yolo-conf-val").textContent = parseFloat($("yolo-conf").value).toFixed(2);
  if (lastYoloCache) drawYoloFromCache();
});
$("yolo-run").addEventListener("click", runYolo);
for (const id of ["live-a", "live-b", "morph-alpha", "pca-0", "pca-1"]) $(id).addEventListener("input", renderLiveCVAE);
$("live-resample").addEventListener("click", () => {
  liveSeed++;
  $("pca-0").value = (Math.sin(liveSeed * 2.1) * 1.6).toFixed(1);
  $("pca-1").value = (Math.cos(liveSeed * 3.3) * 1.6).toFixed(1);
  renderLiveCVAE();
});
$("live-reset").addEventListener("click", () => {
  liveSeed = 0; $("pca-0").value = "0"; $("pca-1").value = "0"; $("morph-alpha").value = "0";
  renderLiveCVAE();
});

$("photo").addEventListener("change", () => {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  selectedPhoto = $("photo").files[0] || null;
  resetPrediction();
  if (selectedPhoto && selectedPhoto.size > 16 * 1024 * 1024) {
    selectedPhoto = null; status("Choose an image smaller than 16 MB.", "error");
  }
  objectUrl = selectedPhoto ? URL.createObjectURL(selectedPhoto) : null;
  $("photo-image").hidden = !objectUrl;
  if (objectUrl) $("photo-image").src = objectUrl;
});

$("yolo-file").addEventListener("change", () => {
  if (yoloUploadUrl) URL.revokeObjectURL(yoloUploadUrl);
  lastYoloCache = null;
  const f = $("yolo-file").files[0] || null;
  yoloUploadUrl = f ? URL.createObjectURL(f) : null;
  $("yolo-upload-img").hidden = !yoloUploadUrl;
  if (yoloUploadUrl) $("yolo-upload-img").src = yoloUploadUrl;
});

$("cam-start").addEventListener("click", async () => {
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    $("cam-video").srcObject = camStream;
    $("cam-video").hidden = false;
    $("cam-capture").disabled = false;
    $("cam-stop").disabled = false;
  } catch {
    status("Camera permission was denied or unavailable on this browser.", "error");
  }
});
$("cam-stop").addEventListener("click", stopCamera);
$("cam-capture").addEventListener("click", () => {
  const v = $("cam-video"), snap = $("cam-snap");
  const s = Math.min(v.videoWidth, v.videoHeight);
  const sx = (v.videoWidth - s) / 2, sy = (v.videoHeight - s) / 2;
  snap.getContext("2d").drawImage(v, sx, sy, s, s, 0, 0, snap.width, snap.height);
  snap.hidden = false; hasCamSnap = true;
  analyze();
});

wireDrawingPad(pad, pen, () => { hasDrawing = true; resetPrediction(); });
wireDrawingPad(yoloPad, yoloPen, () => { hasYoloDrawing = true; lastYoloCache = null; });
$("clear").addEventListener("click", () => { initPad(pad, pen, () => { hasDrawing = false; }); resetPrediction(); });
$("yolo-clear").addEventListener("click", () => { initPad(yoloPad, yoloPen, () => { hasYoloDrawing = false; }); lastYoloCache = null; });
initPad(pad, pen, () => { hasDrawing = false; });
initPad(yoloPad, yoloPen, () => { hasYoloDrawing = false; });
setupBrowserVoice();
askExample();

async function readJson(url, optional = false) {
  const result = await fetch(url);
  if (!result.ok) { if (optional) return null; throw new Error("Could not load " + url); }
  return result.json();
}

async function start() {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("./runtime/", import.meta.url).href;
  try {
    [bundle, models] = await Promise.all([
      readJson("model_bundle/bundle.json"),
      Promise.all(arms.map((arm) => ort.InferenceSession.create("model_bundle/" + arm + ".onnx", { executionProviders: ["wasm"] }))),
    ]);
    [oodCalibration, cvaePca, cvaeRecon, cvaeDecoder] = await Promise.all([
      readJson("model_bundle/ood_calibration.json", true),
      readJson("model_bundle/cvae_pca.json", true),
      bundle.extras?.cvae_recon ? ort.InferenceSession.create("model_bundle/" + bundle.extras.cvae_recon.file, { executionProviders: ["wasm"] }).catch(() => null) : null,
      bundle.extras?.cvae_decoder ? ort.InferenceSession.create("model_bundle/" + bundle.extras.cvae_decoder.file, { executionProviders: ["wasm"] }).catch(() => null) : null,
    ]);
    $("package-status").textContent =
      "All models run locally on-device in WebAssembly (CNN pair + cVAE decoder/reconstructor + on-demand YOLO11n). Photos never leave your browser.";
    $("analyze").disabled = false;
    refreshGallery();
    renderLiveCVAE();
    const [metrics, oodBench, yoloMetrics] = await Promise.all([
      readJson("model_bundle/metrics.json"),
      readJson("model_bundle/ood_benchmark.json", true),
      readJson("model_bundle/yolo_metrics.json", true),
    ]);
    renderMetrics(metrics, oodBench, yoloMetrics);
    if (mode === "example") await analyze();
  } catch (err) {
    console.error("Failed to initialize ONNX models:", err);
    status("The browser could not load the ONNX models. Try a recent browser or the local Streamlit app.", "error");
    $("package-status").textContent = "Model loading issue";
  }
}
start();
