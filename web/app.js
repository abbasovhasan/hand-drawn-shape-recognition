import * as ort from "./runtime/ort.wasm.min.mjs";

const $ = (id) => document.getElementById(id);
const labels = ["circle", "square", "triangle", "plus"];
const arms = ["real_only", "augmented"];
const names = { real_only: "Real only", augmented: "With cVAE samples" };
const labelName = (label) => label[0].toUpperCase() + label.slice(1);
const percent = (value) => (value * 100).toFixed(1) + "%";
const pad = $("pad");
const pen = pad.getContext("2d", { alpha: false });
let mode = "example";
let selectedPhoto = null;
let objectUrl = null;
let pointer = null;
let hasDrawing = false;
let models;
let bundle;
let revision = 0;

function blankPad() {
  pen.fillStyle = "#ffffff";
  pen.fillRect(0, 0, pad.width, pad.height);
  pen.strokeStyle = "#172542";
  pen.fillStyle = "#172542";
  pen.lineWidth = 6;
  pen.lineCap = "round";
  pen.lineJoin = "round";
  hasDrawing = false;
}

function status(message, kind = "") {
  const node = $("prediction-status");
  node.textContent = message;
  node.className = "result-status " + kind;
}

function resetPrediction() {
  revision++;
  $("result").hidden = true;
  status(models ? "Analyze a shape to see both predictions." : "Waiting for both models…");
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("The browser could not read this photo. Try a JPEG or PNG, or open HEIC in the local app."));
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
  for (const sample of signal) {
    counts[sample]++;
    total += sample;
  }
  let lowerCount = 0, lowerSum = 0, best = 0, split = 12;
  for (let value = 0; value < 255; value++) {
    lowerCount += counts[value];
    lowerSum += counts[value] * value;
    const upper = signal.length - lowerCount;
    if (!lowerCount || !upper) continue;
    const delta = lowerSum / lowerCount - (total - lowerSum) / upper;
    const score = lowerCount * upper * delta * delta;
    if (score > best) {
      best = score;
      split = value;
    }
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
    let length = 1;
    let x0 = width, y0 = height, x1 = -1, y1 = -1;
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
    else if (other.area >= largest.area * .25) throw new Error("Frame a single shape and try again.");
  }
  let x0 = width, y0 = height, x1 = -1, y1 = -1;
  const strengths = [];
  for (let index = 0; index < mask.length; index++) {
    if (!mask[index] || !chosen.has(assigned[index])) continue;
    const x = index % width, y = (index / width) | 0;
    x0 = Math.min(x, x0); x1 = Math.max(x, x1); y0 = Math.min(y, y0); y1 = Math.max(y, y1);
    strengths.push(signal[index]);
  }
  const inkWidth = x1 - x0 + 1, inkHeight = y1 - y0 + 1;
  if (Math.min(inkWidth, inkHeight) < 4 || Math.min(inkWidth, inkHeight) / Math.max(inkWidth, inkHeight) < .18) {
    throw new Error("Draw a complete circle, square, triangle, or plus.");
  }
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
  return Float32Array.from(grayPixels(cropCtx, 32, 32), (value) => 1 - value / 255);
}

async function sourceImage() {
  if (mode === "example") return loadImage("examples/" + $("example-choice").value + ".png");
  if (mode === "draw" && hasDrawing) return pad;
  if (mode === "upload" && selectedPhoto) return loadImage(objectUrl);
  throw new Error("Upload a photo or finish a shape on the canvas first.");
}

function softmax(logits) {
  const maximum = Math.max(...logits);
  const exponential = Array.from(logits, (value) => Math.exp(value - maximum));
  const sum = exponential.reduce((a, b) => a + b);
  return exponential.map((value) => value / sum);
}

async function analyze() {
  if (!models) return;
  const request = ++revision;
  $("analyze").disabled = true;
  $("result").hidden = true;
  status("Running both classifiers…");
  try {
    const image = await sourceImage();
    if (request !== revision) return;
    const tensor = new ort.Tensor("float32", preparedTensor(image), [1, 1, 32, 32]);
    const predictions = await Promise.all(models.map(async (model) => softmax((await model.run({ image: tensor })).logits.data)));
    if (request !== revision) return;
    const top = predictions.map((list) => list.indexOf(Math.max(...list)));
    for (const [i, prefix] of ["base", "aug"].entries()) {
      $(prefix + "-label").textContent = labelName(labels[top[i]]);
      $(prefix + "-confidence").textContent = percent(predictions[i][top[i]]) + " model confidence";
    }
    $("scores").replaceChildren(...labels.map((label, i) => {
      const tr = document.createElement("tr"), th = document.createElement("th");
      th.scope = "row";
      th.textContent = labelName(label);
      tr.append(th);
      for (const model of predictions) {
        const td = document.createElement("td");
        td.textContent = percent(model[i]);
        tr.append(td);
      }
      return tr;
    }));
    const same = top[0] === top[1];
    status(same ? "Both models predict the same shape." : "Predicted labels differ.", same ? "ok" : "mismatch");
    $("result").hidden = false;
  } catch (error) {
    if (request === revision) status(error.message, "error");
  } finally {
    $("analyze").disabled = !models;
  }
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

function renderMetrics(metrics) {
  $("evaluation-scope").textContent = metrics.evaluation_label + " · " + metrics.test_size + " images";
  const result = metrics.by_seed[metrics.demo_seed];
  for (const [index, arm] of arms.entries()) {
    const item = document.createElement("div");
    item.className = "answer " + (index ? "aug" : "base");
    const title = document.createElement("span"), accuracy = document.createElement("strong"), f1 = document.createElement("span");
    title.textContent = names[arm];
    accuracy.textContent = percent(result[arm].accuracy) + " accuracy";
    f1.textContent = "Macro F1 " + result[arm].macro_f1.toFixed(3);
    item.append(title, accuracy, f1);
    $("metric-cards").append(item);
  }
}

function askExample() {
  $("example-image").src = "examples/" + $("example-choice").value + ".png";
  if (models) analyze();
}

for (const select of document.querySelectorAll(".class-choice")) {
  for (const label of labels) {
    select.append(new Option(labelName(label), label));
  }
}
for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => {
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
    for (const item of document.querySelectorAll("[data-mode]")) {
      const active = item === button;
      item.setAttribute("aria-pressed", String(active));
      $(item.dataset.mode + "-input").hidden = !active;
    }
    resetPrediction();
    if (mode === "example") askExample();
  });
}
$("example-choice").addEventListener("change", askExample);
$("gallery-choice").addEventListener("change", refreshGallery);
$("analyze").addEventListener("click", analyze);
$("photo").addEventListener("change", () => {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  selectedPhoto = $("photo").files[0] || null;
  resetPrediction();
  if (selectedPhoto && selectedPhoto.size > 16 * 1024 * 1024) {
    selectedPhoto = null;
    status("Choose an image smaller than 16 MB.", "error");
  }
  objectUrl = selectedPhoto ? URL.createObjectURL(selectedPhoto) : null;
  $("photo-image").hidden = !objectUrl;
  if (objectUrl) $("photo-image").src = objectUrl;
});

function coordinates(event) {
  const bounds = pad.getBoundingClientRect();
  return [(event.clientX - bounds.left) * pad.width / bounds.width,
    (event.clientY - bounds.top) * pad.height / bounds.height];
}
pad.addEventListener("pointerdown", (event) => {
  if (pointer !== null || event.button !== 0) return;
  pointer = event.pointerId;
  pad.setPointerCapture(pointer);
  const [x, y] = coordinates(event);
  pen.beginPath();
  pen.arc(x, y, 3, 0, 2 * Math.PI);
  pen.fill();
  pen.beginPath();
  pen.moveTo(x, y);
  hasDrawing = true;
  resetPrediction();
});
pad.addEventListener("pointermove", (event) => {
  if (event.pointerId !== pointer) return;
  pen.lineTo(...coordinates(event));
  pen.stroke();
});
for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  pad.addEventListener(name, (event) => {
    if (event.pointerId === pointer) pointer = null;
  });
}
$("clear").addEventListener("click", () => {
  blankPad();
  resetPrediction();
});
blankPad();
askExample();

async function readJson(url) {
  const result = await fetch(url);
  if (!result.ok) throw new Error("The model bundle could not be loaded.");
  return result.json();
}

async function start() {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("./runtime/", import.meta.url).href;
  try {
    [bundle, models] = await Promise.all([
      readJson("model_bundle/bundle.json"),
      Promise.all(arms.map((arm) => ort.InferenceSession.create("model_bundle/" + arm + ".onnx", {
        executionProviders: ["wasm"],
      }))),
    ]);
    const descriptions = {
      course: "Course models trained on photographed drawings.",
      "grid-pilot": "Photo pilot. The models use crops from grid photographs in one camera session.",
      preview: "Development preview. The models use procedural practice sketches.",
    };
    $("package-status").textContent = descriptions[bundle.kind] + " Photos you select are processed in this browser.";
    $("analyze").disabled = false;
    refreshGallery();
    renderMetrics(await readJson("model_bundle/metrics.json"));
    if (mode === "example") await analyze();
  } catch {
    status("The browser could not load both models. Try a recent browser or the local Streamlit app.", "error");
    $("package-status").textContent = "Model loading issue";
  }
}
start();
