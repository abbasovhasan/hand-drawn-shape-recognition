import { cp, mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const target = path.resolve(process.argv[2] ?? path.join(root, "output", "web"));
const installed = path.resolve(process.argv[3] ?? path.join(root, "web", "node_modules"));
await mkdir(path.join(target, "runtime"), { recursive: true });
for (const name of ["index.html", "styles.css", "app.js"]) {
  await cp(path.join(root, "web", name), path.join(target, name));
}
for (const name of ["examples", "model_bundle"]) {
  await cp(path.join(root, "demo_assets", name), path.join(target, name), { recursive: true });
}
for (const name of ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
  await cp(path.join(installed, "onnxruntime-web", "dist", name), path.join(target, "runtime", name));
}
await cp(path.join(root, "web", "onnxruntime-LICENSE.txt"), path.join(target, "runtime", "LICENSE"));
console.log(target);
