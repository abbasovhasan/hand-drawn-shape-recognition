#!/usr/bin/env node
/**
 * Senior QA Automated End-to-End Browser Test Suite (Real Headless Chromium via CDP).
 * Zero external dependencies: serves output/web/ over local HTTP and executes all 7 QA gates
 * while asserting 0 console errors, 0 uncaught JS exceptions, and 0 failed network requests.
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const WEB_DIR = path.join(ROOT, "output", "web");

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".npz": "application/octet-stream",
};

function findChrome() {
  const cacheDir = path.join(os.homedir(), ".cache", "ms-playwright");
  if (fs.existsSync(cacheDir)) {
    for (const entry of fs.readdirSync(cacheDir).sort().reverse()) {
      const p1 = path.join(cacheDir, entry, "chrome-linux64", "chrome");
      if (fs.existsSync(p1)) return p1;
      const p2 = path.join(cacheDir, entry, "chrome-headless-shell-linux64", "chrome-headless-shell");
      if (fs.existsSync(p2)) return p2;
    }
  }
  for (const bin of ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"]) {
    if (fs.existsSync(bin)) return bin;
  }
  throw new Error("No Chromium binary found.");
}

function startStaticServer(dir) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const cleanPath = decodeURIComponent((req.url || "/").split("?")[0]);
      const rel = cleanPath === "/" ? "index.html" : cleanPath.replace(/^\/+/, "");
      const filePath = path.join(dir, rel);
      if (!filePath.startsWith(dir) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(filePath).toLowerCase();
      res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      resolve({ server, url: `http://127.0.0.1:${port}/` });
    });
  });
}

class CDP {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.pending = new Map();
    this.handlers = new Map();
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(ev.data.toString());
      if (msg.id) {
        const p = this.pending.get(msg.id);
        if (p) {
          this.pending.delete(msg.id);
          if (msg.error) p.reject(new Error(msg.error.message));
          else p.resolve(msg.result);
        }
      } else if (msg.method) {
        for (const fn of this.handlers.get(msg.method) || []) fn(msg.params);
      }
    });
  }
  on(method, fn) {
    if (!this.handlers.has(method)) this.handlers.set(method, []);
    this.handlers.get(method).push(fn);
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async eval(expression) {
    const res = await this.send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(`Eval exception: ${res.exceptionDetails.exception?.description || res.exceptionDetails.text}`);
    }
    return res.result?.value;
  }
}

async function waitFor(cdp, expr, label, timeoutMs = 25000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const ok = await cdp.eval(`Boolean(${expr})`);
    if (ok) return;
    await new Promise((r) => setTimeout(r, 120));
  }
  throw new Error(`Timed out waiting for: ${label}`);
}

function assert(cond, msg) {
  if (!cond) throw new Error("QA ASSERTION FAILED: " + msg);
}

async function main() {
  assert(fs.existsSync(path.join(WEB_DIR, "index.html")), "Run node scripts/build_web.mjs output/web first.");
  const chromeBin = findChrome();
  const { server, url } = await startStaticServer(WEB_DIR);
  const debugPort = 9222 + Math.floor(Math.random() * 500);
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "qa-chrome-"));
  const chrome = spawn(chromeBin, [
    "--headless=new",
    "--no-sandbox",
    "--disable-gpu",
    "--disable-dev-shm-usage",
    `--remote-debugging-port=${debugPort}`,
    `--user-data-dir=${userDataDir}`,
    "--window-size=1440,900",
    "about:blank",
  ], { stdio: "ignore" });

  let ws;
  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];

  try {
    // Wait for Chrome DevTools JSON endpoint
    let target;
    for (let i = 0; i < 40; i++) {
      try {
        const list = await (await fetch(`http://127.0.0.1:${debugPort}/json`)).json();
        target = list.find((t) => t.type === "page");
        if (target?.webSocketDebuggerUrl) break;
      } catch {}
      await new Promise((r) => setTimeout(r, 150));
    }
    assert(target?.webSocketDebuggerUrl, "Could not connect to Headless Chromium CDP.");

    ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.addEventListener("open", resolve);
      ws.addEventListener("error", reject);
    });
    const cdp = new CDP(ws);
    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Network.enable");

    cdp.on("Runtime.consoleAPICalled", (p) => {
      if (p.type === "error") consoleErrors.push(p.args.map((a) => a.value || a.description).join(" "));
    });
    cdp.on("Runtime.exceptionThrown", (p) => {
      pageErrors.push(p.exceptionDetails.exception?.description || p.exceptionDetails.text);
    });
    cdp.on("Network.responseReceived", (p) => {
      if (p.response.status >= 400 && !p.response.url.endsWith("/favicon.ico")) {
        failedRequests.push(`${p.response.status} ${p.response.url}`);
      }
    });

    // Gate 1 & 2: Load website and verify clean model startup & Tab 5 separation
    await cdp.send("Page.navigate", { url });
    await waitFor(cdp, `document.getElementById("result")?.hidden === false`, "initial Circle auto-analysis");
    const init = await cdp.eval(`({
      status: document.getElementById("prediction-status").textContent,
      base: document.getElementById("base-label").textContent,
      aug: document.getElementById("aug-label").textContent,
      assistantHidden: document.getElementById("assistant").hidden,
      demoVisible: !document.getElementById("demo").hidden,
      pkg: document.getElementById("package-status").textContent,
    })`);
    console.log("GATE 1-2 (Startup & Separation):", init);
    assert(init.base === "Circle" && init.aug === "Circle", `Expected Circle/Circle, got ${JSON.stringify(init)}`);
    assert(init.status.includes("Passed OOD Guard"), `Expected Passed OOD Guard, got: ${init.status}`);
    assert(init.assistantHidden && init.demoVisible, "AI Assistant must be hidden in its separate 5th tab on startup!");

    // Gate 3A: All 4 Example shapes
    for (const [val, expected] of [["square", "Square"], ["triangle", "Triangle"], ["plus", "Plus"], ["circle", "Circle"]]) {
      await cdp.eval(`(() => {
        const sel = document.getElementById("example-choice");
        sel.value = ${JSON.stringify(val)};
        sel.dispatchEvent(new Event("change"));
      })()`);
      await waitFor(cdp, `!document.getElementById("result").hidden && document.getElementById("base-label").textContent === ${JSON.stringify(expected)}`, `example ${expected}`);
    }
    console.log("GATE 3A (All 4 Example Shapes): 4/4 PASSED");

    // Gate 3B & 4: Draw a shape (empty error, 90-deg right triangle accepted, trapezoid rejected, OOD toggle OFF)
    await cdp.eval(`document.querySelector('[data-mode="draw"]').click()`);
    await cdp.eval(`document.getElementById("analyze").click()`);
    await waitFor(cdp, `document.getElementById("prediction-status").className.includes("error")`, "empty canvas inline error");
    console.log("GATE 4A (Blank Canvas Negative Test): PASSED");

    const drawPolygon = async (pts) => {
      await cdp.eval(`(() => {
        document.getElementById("clear").click();
        const c = document.getElementById("pad");
        const r = c.getBoundingClientRect();
        const toClient = ([x, y]) => ({
          clientX: r.left + (x / c.width) * r.width,
          clientY: r.top + (y / c.height) * r.height,
          pointerId: 1, button: 0, pointerType: "mouse", bubbles: true
        });
        const pts = ${JSON.stringify(pts)};
        c.dispatchEvent(new PointerEvent("pointerdown", toClient(pts[0])));
        for (let i = 1; i < pts.length; i++) c.dispatchEvent(new PointerEvent("pointermove", toClient(pts[i])));
        c.dispatchEvent(new PointerEvent("pointermove", toClient(pts[0])));
        c.dispatchEvent(new PointerEvent("pointerup", toClient(pts[0])));
        document.getElementById("analyze").click();
      })()`);
    };

    // Standard 90-deg right triangle -> accepted as Triangle
    await drawPolygon([[90, 70], [90, 290], [290, 290]]);
    await waitFor(cdp, `!document.getElementById("result").hidden`, "drawn 90-deg right triangle");
    const triRes = await cdp.eval(`({
      base: document.getElementById("base-label").textContent,
      status: document.getElementById("prediction-status").textContent,
    })`);
    console.log("GATE 3B (Drawn 90-deg Right Triangle):", triRes);
    assert(triRes.base === "Triangle" && triRes.status.includes("Passed OOD Guard"), `Right triangle failed: ${JSON.stringify(triRes)}`);

    // Trapezoid (trapesiya) -> rejected by OOD Guard!
    await drawPolygon([[115, 95], [245, 95], [305, 275], [55, 275]]);
    await waitFor(cdp, `!document.getElementById("result").hidden`, "drawn trapezoid OOD check");
    const trapRes = await cdp.eval(`({
      status: document.getElementById("prediction-status").textContent,
      reasons: Array.from(document.querySelectorAll("#ood-reasons li")).map(li => li.textContent),
    })`);
    console.log("GATE 4B (Drawn Trapezoid OOD Rejection):", trapRes);
    assert(trapRes.status.includes("Unknown shape") && trapRes.reasons.length > 0, `Trapezoid should be rejected: ${JSON.stringify(trapRes)}`);

    // Toggle OOD Guard OFF -> must display raw CNN scores without blocking
    await cdp.eval(`(() => {
      const t = document.getElementById("ood-toggle");
      t.checked = false;
      t.dispatchEvent(new Event("change"));
    })()`);
    await waitFor(cdp, `document.getElementById("prediction-status").textContent.includes("OOD Guard off")`, "OOD toggle off");
    await cdp.eval(`(() => {
      const t = document.getElementById("ood-toggle");
      t.checked = true;
      t.dispatchEvent(new Event("change"));
    })()`);
    await waitFor(cdp, `document.getElementById("prediction-status").textContent.includes("Unknown shape")`, "OOD toggle restored");
    console.log("GATE 3C (OOD Guard Toggle ON/OFF): PASSED");

    // Gate 3D: Multi-shape YOLO tab + live confidence slider
    await cdp.eval(`document.querySelector('[data-view="detector"]').click()`);
    await cdp.eval(`document.getElementById("yolo-run").click()`);
    await waitFor(cdp, `!document.getElementById("yolo-out").hidden && document.getElementById("yolo-status").textContent.includes("Detected")`, "YOLO11n inference", 35000);
    const yolo1 = await cdp.eval(`document.getElementById("yolo-status").textContent`);
    await cdp.eval(`(() => {
      const s = document.getElementById("yolo-conf");
      s.value = "0.60";
      s.dispatchEvent(new Event("input"));
    })()`);
    const yolo2 = await cdp.eval(`({ status: document.getElementById("yolo-status").textContent, outVisible: !document.getElementById("yolo-out").hidden })`);
    console.log("GATE 3D (YOLO11n + Live Confidence Slider):", { yolo1, yolo2 });
    assert(yolo2.outVisible && yolo2.status.includes("0.60"), `YOLO slider failed: ${JSON.stringify(yolo2)}`);

    // Gate 3E: Generated & Live cVAE tab (sliders, morphing, resample, reset, gallery images)
    await cdp.eval(`document.querySelector('[data-view="gallery"]').click()`);
    await cdp.eval(`(() => {
      document.getElementById("morph-alpha").value = "0.5";
      document.getElementById("morph-alpha").dispatchEvent(new Event("input"));
      document.getElementById("live-resample").click();
      document.getElementById("live-reset").click();
    })()`);
    await waitFor(cdp, `Array.from(document.querySelectorAll("#gallery-images img")).every(i => i.complete && i.naturalWidth > 0)`, "gallery images loaded");
    const cvaeCheck = await cdp.eval(`({
      caption: document.getElementById("live-caption").textContent,
      galleryCount: document.querySelectorAll("#gallery-images img").length,
      nonWhitePixels: (() => {
        const d = document.getElementById("live-canvas").getContext("2d").getImageData(0, 0, 32, 32).data;
        let c = 0; for (let i = 0; i < d.length; i += 4) if (d[i] < 245) c++; return c;
      })()
    })`);
    console.log("GATE 3E (Live cVAE + Curated Gallery):", cvaeCheck);
    assert(cvaeCheck.nonWhitePixels > 20 && cvaeCheck.galleryCount > 0, `Live cVAE / gallery failed: ${JSON.stringify(cvaeCheck)}`);

    // Gate 3F: Experiment & Ablation tab (metrics & all chart images loaded)
    await cdp.eval(`document.querySelector('[data-view="experiment"]').click()`);
    await waitFor(cdp, `Array.from(document.querySelectorAll("#experiment img.chart")).every(i => i.complete && i.naturalWidth > 0)`, "experiment charts loaded");
    const expCheck = await cdp.eval(`({
      scope: document.getElementById("evaluation-scope").textContent,
      ood: document.getElementById("ood-summary").textContent,
      yolo: document.getElementById("yolo-summary").textContent,
      charts: document.querySelectorAll("#experiment img.chart").length,
    })`);
    console.log("GATE 3F (Experiment & Ablation):", expCheck);
    assert(expCheck.charts >= 4 && expCheck.ood.includes("100.0%") && expCheck.yolo.includes("1.000"), `Experiment check failed: ${JSON.stringify(expCheck)}`);

    // Gate 6: Separated 5th Tab — AI Assistant (Tool)
    await cdp.eval(`document.querySelector('[data-view="assistant"]').click()`);
    assert(await cdp.eval(`!document.getElementById("assistant").hidden`), "AI Assistant tab did not open!");
    // Regression test for P1 lastYoloCache.dets crash!
    await cdp.eval(`document.querySelector('[data-prompt="How many shapes did YOLO detect?"]').click()`);
    await waitFor(cdp, `document.querySelector("#chat-log .chat-msg:last-child").textContent.includes("YOLO11n detected")`, "AI Assistant YOLO count reply");
    // Ask why shape was rejected
    await cdp.eval(`document.querySelector('[data-prompt="Why was this shape rejected?"]').click()`);
    await waitFor(cdp, `document.querySelector("#chat-log .chat-msg:last-child").textContent.includes("rejected")`, "AI Assistant OOD rejection explanation");
    // Morph command switches to Live cVAE cleanly
    await cdp.eval(`document.querySelector('[data-prompt="Morph circle to triangle"]').click()`);
    await waitFor(cdp, `!document.getElementById("gallery").hidden && document.getElementById("live-b").value === "triangle"`, "AI Assistant morph command");
    console.log("GATE 6 (Separated 5th Tab AI Assistant + P1 YOLO Q&A Regression): PASSED");

    // Gate 7: Responsive viewport check (Desktop 1440x900 & Mobile 390x844)
    await cdp.eval(`document.querySelector('[data-view="demo"]').click()`);
    for (const [w, h, tag] of [[1440, 900, "desktop"], [390, 844, "mobile"]]) {
      await cdp.send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: w < 600 });
      await new Promise((r) => setTimeout(r, 150));
      const overflow = await cdp.eval(`document.documentElement.scrollWidth - document.documentElement.clientWidth`);
      console.log(`GATE 7 (${tag} ${w}x${h} overflow): ${overflow}px`);
      assert(overflow <= 2, `Horizontal overflow on ${tag}: ${overflow}px`);
    }

    assert(consoleErrors.length === 0, `Console errors found: ${JSON.stringify(consoleErrors)}`);
    assert(pageErrors.length === 0, `Uncaught page errors found: ${JSON.stringify(pageErrors)}`);
    assert(failedRequests.length === 0, `Failed HTTP requests found: ${JSON.stringify(failedRequests)}`);

    console.log("\n✅ ALL 7 SENIOR QA HEADLESS CHROMIUM E2E GATES PASSED (0 console errors, 0 page errors, 0 failed requests)!");
  } finally {
    try { ws?.close(); } catch {}
    chrome.kill("SIGTERM");
    server.close();
    fs.rmSync(userDataDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error("\n❌ E2E QA FAILED:", err);
  process.exit(1);
});
