import fs from "node:fs/promises";
import { execFileSync } from "node:child_process";
import path from "node:path";
import { pathToFileURL } from "node:url";

const root = process.cwd();
const run = path.resolve(process.argv[2]);
const output = path.resolve(process.argv[3]);
const website = process.argv[4];
const courseDataPath = process.argv[5] ? path.resolve(process.argv[5]) : undefined;
const teamPath = process.argv[6] ? path.resolve(process.argv[6]) : undefined;
let skill = process.env.SHAPE_PRESENTATION_SKILL;
if (!skill) {
  const cache = path.join(process.env.HOME || root, ".codex", "plugins", "cache", "openai-primary-runtime", "presentations");
  try {
    const versions = (await fs.readdir(cache, { withFileTypes: true }))
      .filter((entry) => entry.isDirectory()).map((entry) => entry.name).sort().reverse();
    for (const version of versions) {
      const candidate = path.join(cache, version, "skills", "presentations");
      try {
        await fs.access(path.join(candidate, "container_tools", "artifact_tool_utils.mjs"));
        skill = candidate;
        break;
      } catch { /* Try the next installed skill version. */ }
    }
  } catch { /* A caller can provide SHAPE_PRESENTATION_SKILL. */ }
}
if (!skill) throw new Error("Set SHAPE_PRESENTATION_SKILL to the installed presentations skill folder.");
const projectPython = process.env.SHAPE_PROJECT_PYTHON || path.join(root, ".venv", "bin", "python");
const nodeModules = process.env.RUNTIME_NODE_MODULES || process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES ||
  path.join(process.env.HOME || root, ".cache", "codex-runtimes", "codex-primary-runtime", "dependencies", "node", "node_modules");
process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES ||= nodeModules;
const artifactTool = process.env.SHAPE_ARTIFACT_TOOL || path.join(nodeModules, "@oai", "artifact-tool", "dist", "artifact_tool.mjs");
const validatorPython = process.env.SHAPE_BUNDLED_PYTHON || path.join(
  process.env.HOME || root, ".cache", "codex-runtimes", "codex-primary-runtime", "dependencies", "python", "bin", "python3",
);
await fs.access(artifactTool);
const { Presentation, PresentationFile } = await import(pathToFileURL(artifactTool).href);
const privateBuild = path.join(root, ".deck-build");
await fs.mkdir(privateBuild, { recursive: true });
const staging = await fs.mkdtemp(path.join(privateBuild, "run-"));
const preview = path.join(root, "output", "preview");
const metrics = JSON.parse(await fs.readFile(path.join(run, "results", "metrics.json"), "utf8"));
const pilot = metrics.kind === "grid-pilot";
const course = metrics.kind === "course";
const results = metrics.by_seed[String(metrics.demo_seed)];
const paired = metrics.paired[String(metrics.demo_seed)];
let courseData;
if (course) {
  if (!courseDataPath || !teamPath) throw new Error("Course slides require the reviewed prepared data path and team JSON.");
  const validation = String.raw`
import json, sys
from pathlib import Path
repo, data_path, expected_id, team_path, asset_dir = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo.resolve()))
from shape_lab.dataset import file_digest, validate_prepared
from shape_lab.preprocess import prepare_shape
data_path, team_path, asset_dir = data_path.resolve(), team_path.resolve(), asset_dir.resolve()
info, rows = validate_prepared(data_path)
if info["kind"] != "course" or info["id"] != str(expected_id):
    raise ValueError("The course dataset does not match the evaluated run.")
team = json.loads(team_path.read_text(encoding="utf-8"))
members = team.get("members", [])
if not members:
    raise ValueError("The team JSON must include actual members.")
clean = []
for member in members:
    name = str(member.get("name", "")).strip()
    contributions = member.get("contributions", [])
    if isinstance(contributions, str):
        contributions = [contributions]
    contributions = [str(item).strip() for item in contributions if str(item).strip()]
    if not name or not contributions:
        raise ValueError("Every member needs a name and actual contributions.")
    clean.append({"name": name, "contributions": contributions})
test_row = next(row for row in rows if row["split"] == "test")
originals = data_path.parent.parent / "originals"
source = originals / test_row["source"]
if file_digest(source) != test_row["source_sha256"]:
    raise ValueError("The selected test photograph changed after preparation.")
sample = prepare_shape(source)
asset_dir.mkdir(parents=True, exist_ok=True)
sample.original.save(asset_dir / "course-original.png")
sample.display_crop().save(asset_dir / "course-model-crop.png")
groups = {}
for split in ("train", "val", "test"):
    selected = [row for row in rows if row["split"] == split]
    groups[split] = {"sheets": len({row["sheet"] for row in selected}),
                     "sessions": len({row["session"] for row in selected})}
print(json.dumps({"info": info, "groups": groups, "members": clean,
                  "original": str(asset_dir / "course-original.png"),
                  "crop": str(asset_dir / "course-model-crop.png")}))
`;
  courseData = JSON.parse(execFileSync(projectPython, ["-c", validation, root, courseDataPath,
    metrics.dataset_id, teamPath, staging], { encoding: "utf8" }));
  for (const split of ["train", "val", "test"]) {
    for (const label of ["circle", "square", "triangle", "plus"]) {
      if (metrics.split_counts?.[split]?.[label] !== courseData.info.counts?.[split]?.[label]) {
        throw new Error(`Course evaluation counts do not match the dataset manifest for ${split}/${label}.`);
      }
    }
  }
  const expectedTestSize = Object.values(courseData.info.counts.test).reduce((sum, value) => sum + value, 0);
  if (metrics.test_size !== expectedTestSize) {
    throw new Error("Course test size does not match the held-out manifest rows.");
  }
}
const { finalizePresentation, makeSpeakerNotesParagraphs, resolvePresentationFont } = await import(
  pathToFileURL(path.join(skill, "container_tools", "artifact_tool_utils.mjs")).href
);
const { defineLayoutSlot, fillLayoutSlot } = await import(
  pathToFileURL(path.join(skill, "container_tools", "native_layout_slots.mjs")).href
);
const font = resolvePresentationFont();
const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const ink = "#142542", muted = "#455B7E", blue = "#3158BD", green = "#137363";
const white = "#FFFFFF", paper = "#F5F8FD", light = "#E9F0FB", mint = "#E8F6F1";
const position = (left, top, width, height) => ({ left, top, width, height });
const invisible = { style: "solid", fill: "none", width: 0 };
const textStyle = (size, color, bold = false) => ({
  typeface: font, fontSize: size + "pt", color, bold, insets: 0,
  wrap: "square", verticalAlignment: "top",
});
const shortPercent = (score) => (score * 100).toFixed(1) + "%";

function rect(slide, name, bounds, fill) {
  return slide.shapes.add({ name, geometry: "rect", position: bounds, fill, line: invisible });
}
function text(slide, name, copy, bounds, size, color = ink, bold = false) {
  const shape = slide.shapes.add({ name, geometry: "textbox", position: bounds, fill: "none", line: invisible });
  shape.text = copy;
  shape.text.style = textStyle(size, color, bold);
  return shape;
}
async function picture(slide, name, localPath, bounds, fit = "contain") {
  const bytes = await fs.readFile(localPath);
  const suffix = path.extname(localPath).toLowerCase();
  return slide.images.add({
    name, blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    contentType: suffix === ".jpg" || suffix === ".jpeg" ? "image/jpeg" : "image/png",
    alt: name, fit, position: bounds,
  });
}
function speakerNotes(slide, cues, sources) {
  slide.speakerNotes.text = makeSpeakerNotesParagraphs({ cues, sources });
}
const courseSource = "Project Assignment 2026, Option 2 and common requirements, pages 4–7.";
const evaluationSource = course ? "Reviewed one-symbol course photo manifest and final evaluation outputs."
  : pilot ? "Grid-crop pilot evaluation files and source photo manifest, December 2026."
    : "Procedural preview run, December 2026.";
const vaeSource = "Sohn et al., Learning Structured Output Representation using Deep Conditional Generative Models, NeurIPS 2015.";

const master = deck.masters.add("Shape project body");
const layout = deck.layouts.add("Shape project content");
layout.setParentLayoutId(master.id);
const titleSlot = defineLayoutSlot(layout, {
  name: "Title", type: "title", index: 0, position: position(68, 61, 1144, 62), style: textStyle(36, ink, true),
});
const subtitleSlot = defineLayoutSlot(layout, {
  name: "Subtitle", type: "subtitle", index: 1, position: position(69, 136, 1136, 50),
  style: textStyle(18, muted),
});
function body(title, subtitle) {
  const slide = deck.slides.add({ layoutId: layout.id });
  slide.background.fill = paper;
  fillLayoutSlot(slide, titleSlot, title);
  fillLayoutSlot(slide, subtitleSlot, subtitle);
  return slide;
}

// Cover
{
  const slide = deck.slides.add();
  slide.background.fill = ink;
  await picture(slide, course ? "Reviewed one-symbol test photo" : "Photographed A4 drawing sheet",
    course ? courseData.original : path.join(preview, "grid-reference.jpg"),
    position(702, 0, 578, 720), "cover");
  text(slide, "Course", "INTRODUCTION TO DEEP LEARNING", position(68, 102, 610, 42), 14, "#9DE8D3", true);
  text(slide, "Title", "Hand-drawn shape\nrecognition", position(66, 176, 620, 205), 49, white, true);
  text(slide, "Subtitle", "Does training with cVAE samples improve recognition of photographed drawings?",
    position(68, 390, 550, 125), 25, "#DCE8FB");
  text(slide, "Status", course ? "Final course photo evaluation" : pilot ? "Project presentation draft" : "Engineering preview",
    position(68, 590, 560, 42), 17, "#9DE8D3");
  if (course) {
    text(slide, "Team", courseData.members.map((member) => member.name).join("  /  "),
      position(68, 634, 590, 34), 13, "#DCE8FB");
  }
  speakerNotes(slide, [
    "Open with one question. Does generated training data help on drawings the classifier has never seen?",
    course ? "The photo at right is one reviewed, held-out one-symbol camera capture."
      : "The photo at right is an original grid from the group’s Drive. The final assignment calls for one symbol per captured image.",
  ], [courseSource, course ? evaluationSource : "Group Google Drive, IMG_8921.HEIC."]);
}

// Research question
{
  const slide = body("Does synthetic data help?", "Compare two classifiers on the same held-out drawings");
  const sketches = ["circle", "square", "triangle", "plus"];
  for (const [index, label] of sketches.entries()) {
    const x = 73 + index * 292;
    await picture(slide, "Practice " + label, path.join(root, "demo_assets", "examples", label + ".png"),
      position(x, 224, 235, 235));
    text(slide, "Panel heading", label[0].toUpperCase() + label.slice(1), position(x, 474, 235, 43), 22, ink, true);
  }
  rect(slide, "Prompt background", position(72, 568, 1136, 60), light);
  text(slide, "Study principle", "Change the training data and use the same validation and test splits for both models",
    position(93, 586, 1094, 40), 18, blue, true);
  speakerNotes(slide, [
    "Name the four classes. Explain why a handwritten plus should stay recognizable after a small rotation.",
    "Both classifiers see exactly the same evaluation drawings.",
  ], [courseSource, "Practice sketch fixtures generated by scripts/make_preview_data.py."]);
}

// Data audit
{
  if (course) {
    const counts = metrics.split_counts;
    const total = (split) => Object.values(counts[split]).reduce((sum, value) => sum + value, 0);
    const groups = courseData.groups;
    const slide = body("One symbol per photograph", "Original course photos stay grouped by sheet and capture session");
    for (const [index, label] of ["circle", "square", "triangle", "plus"].entries()) {
      const x = 80 + index * 285;
      await picture(slide, "Example " + label, path.join(root, "demo_assets", "examples", label + ".png"),
        position(x, 206, 210, 210));
      text(slide, "Class name", label[0].toUpperCase() + label.slice(1), position(x, 420, 210, 34), 17, ink, true);
    }
    text(slide, "Course photo totals",
      `${total("train")} training  /  ${total("val")} validation  /  ${total("test")} test photos`,
      position(80, 492, 1110, 44), 21, blue, true);
    text(slide, "Groups by split",
      `Sheets ${groups.train.sheets}  /  ${groups.val.sheets}  /  ${groups.test.sheets}\nSessions ${groups.train.sessions}  /  ${groups.val.sessions}  /  ${groups.test.sessions}`,
      position(80, 546, 710, 70), 17, muted);
    text(slide, "Photo eligibility", "Each course image passed the one-symbol visual review before training.",
      position(80, 626, 1110, 45), 16, green, true);
    speakerNotes(slide, [
      "The dataset contains one photographed shape per image. All photos from the same sheet and camera session remain in one split.",
      "The held-out test photos were reserved for the frozen model comparison.",
    ], [courseSource, evaluationSource]);
  } else {
    const slide = body("One symbol per photograph", "The source folder contains 58 grid photos from one apparent camera session");
    await picture(slide, "Grid showing multiple distinct drawings", path.join(preview, "grid-reference.jpg"),
      position(72, 205, 330, 420));
    text(slide, "Panel heading", "Pilot split by entire sheet", position(446, 222, 740, 45), 24, ink, true);
    text(slide, "Split counts", "224 training crops\n48 validation crops\n48 test crops",
      position(448, 290, 708, 180), 29, blue, true);
    text(slide, "Class balance", "Each split represents every class equally.",
      position(448, 477, 670, 53), 19, muted);
    text(slide, "Assignment limitation", "The course submission needs individual photos or instructor approval for grid crops.",
      position(449, 548, 726, 76), 19, green, true);
    speakerNotes(slide, [
      "The pilot uses 320 visually selected cells from 24 physical sheets. Every sheet appears in only one split.",
      "The EXIF times span six minutes and nineteen seconds. A fresh camera session is needed to measure cross-session generalization.",
    ], [courseSource, "Group Google Drive photo inventory and pilot provenance manifest."]);
  }
}

// Preprocessing
{
  const slide = body("A shared 32 × 32 view", "Both classifiers and the generator receive centered grayscale crops");
  await picture(slide, course ? "Reviewed course test photograph" : "Individual crop from the group’s drawing sheet",
    course ? courseData.original : path.join(preview, "pilot-photo-crop.png"),
    position(75, 272, 202, 202));
  await picture(slide, course ? "Course model input" : "Normalized 32 by 32 pilot image",
    course ? courseData.crop : path.join(preview, "pilot-model-crop.png"),
    position(302, 272, 202, 202));
  text(slide, "Photo crop caption", course ? "One-symbol photo" : "Photo crop",
    position(75, 488, 210, 38), 17, muted, true);
  text(slide, "Model crop caption", "32 × 32 input", position(302, 488, 212, 38), 17, muted, true);
  const steps = [
    ["Locate ink", "Estimate local background and isolate the symbol."],
    ["Preserve proportions", "Pad the drawing to a square before resizing."],
    ["Reuse the same crop", "Feed the same standardized image to both classifiers."],
  ];
  for (const [index, [heading, description]] of steps.entries()) {
    const y = 234 + index * 126;
    text(slide, "Panel heading", heading, position(547, y, 630, 39), 23, blue, true);
    text(slide, "Preprocessing detail", description, position(547, y + 48, 625, 65), 19, ink);
  }
  speakerNotes(slide, [
    course ? "Point out the reviewed course photograph and normalized input. Explain how square padding keeps aspect ratio."
      : "Point out the photographed cell and normalized input. Explain how square padding keeps aspect ratio.",
    "A clipped drawing, an empty page, or multiple clear marks can trigger a retake message.",
  ], [course ? evaluationSource : "Private grid-crop pilot, a training cell and its normalized input.", courseSource]);
}

// Methods
{
  const slide = body("Same CNN, different training data", "The generator sees the training split and samples by class");
  rect(slide, "Baseline lane", position(73, 224, 1134, 105), light);
  text(slide, "Panel heading", "Baseline CNN", position(100, 249, 300, 55), 24, blue, true);
  text(slide, "Baseline description", "Original training drawings", position(455, 252, 707, 50), 23, ink);
  rect(slide, "Augmented lane", position(73, 352, 1134, 105), mint);
  text(slide, "Panel heading", "Augmented CNN", position(100, 377, 330, 57), 24, green, true);
  text(slide, "Augmented description", "Training drawings plus reviewed cVAE samples", position(455, 380, 707, 55), 22, ink);
  text(slide, "Controlled parameters", "Matched initialization, optimizer updates, image transforms, and checkpoint selection",
    position(76, 507, 1100, 72), 22, ink);
  text(slide, "Primary evaluation measure", "Primary comparison  /  macro F1 on the shared real test split",
    position(76, 607, 1110, 42), 17, muted);
  speakerNotes(slide, [
    "Describe the cVAE as a generator that receives the desired shape class as an extra input.",
    "The matched optimizer updates avoid giving the augmented model an automatic advantage from additional updates.",
  ], [courseSource, vaeSource, evaluationSource]);
}

// Results
{
  const seedCount = Object.keys(metrics.by_seed).length;
  const finalResults = course ? metrics.mean : results;
  const slide = body(course ? "Results on held-out course photos" : pilot ? "Results on held-out grid sheets" : "Results on practice sketches",
    course ? `Mean across ${seedCount} paired seeds · ${metrics.test_size} original test photos`
      : pilot ? "The demo pair uses seed 42 and evaluates 48 real crops from four held-out sheets"
        : "The engineering preview evaluates 48 procedural test sketches");
  const values = [["Baseline CNN", finalResults.real_only, blue], ["Augmented CNN", finalResults.augmented, green]];
  for (const [index, [name, data, color]] of values.entries()) {
    const x = 76 + index * 588;
    rect(slide, "Result background", position(x, 230, 535, 162), index ? mint : light);
    text(slide, "Panel heading", name, position(x + 20, 248, 493, 43), 23, color, true);
    text(slide, "Accuracy", shortPercent(data.accuracy), position(x + 20, 299, 230, 56), 33, color, true);
    text(slide, "Accuracy label", course ? "Mean accuracy" : "Accuracy",
      position(x + 21, 358, 215, 26), 14, muted);
    text(slide, "Macro F1", "Macro F1  " + data.macro_f1.toFixed(3), position(x + 260, 326, 240, 47), 18, ink);
  }
  text(slide, "Paired outcomes", paired.fixed + " corrected by augmentation   /   " + paired.regressed + " new errors",
    position(76, 435, 1120, 58), 25, ink, true);
  text(slide, "Interpretation", course
    ? `Across ${seedCount} seeds, mean macro F1 was ${metrics.mean.real_only.macro_f1.toFixed(3)} for the baseline and `
      + `${metrics.mean.augmented.macro_f1.toFixed(3)} with cVAE. These scores summarize the same held-out original photos.`
    : pilot
      ? "Mean macro F1 across three seeds was " + metrics.mean.real_only.macro_f1.toFixed(3) + " for the baseline and "
        + metrics.mean.augmented.macro_f1.toFixed(3) + " with cVAE. The held-out sheets share one camera session."
      : "The fixture test verifies the pipeline. The performance on group photographs remains to be measured.",
    position(77, 509, 1120, 80), 20, muted);
  const sourceNote = course ? "Final course evaluation on reviewed one-symbol camera photos."
    : pilot ? "Course evaluation pending eligible original photos or crop approval."
      : "Course evaluation pending eligible original photos.";
  text(slide, "Source note", sourceNote, position(77, 644, 1100, 30), 10, course ? green : "#C00000");
  speakerNotes(slide, [
    course ? "Macro F1 weighs all four classes equally. Report the mean over paired seeds and discuss the per-class results."
      : "Macro F1 weighs all four classes equally. Report the paired differences rather than claiming a benefit from a small sample.",
    "Show the confusion matrices and representative predictions in the report if the audience asks about errors.",
  ], [evaluationSource, courseSource]);
}

// Demo
{
  const slide = body("Try a shape in the demo", "Upload a photograph or draw a symbol, then compare both predictions");
  await picture(slide, "Verified local demonstration", path.join(preview, "draw-and-compare.jpg"),
    position(756, 192, 450, 485));
  text(slide, "Panel heading", "Live walkthrough", position(74, 230, 650, 44), 25, blue, true);
  text(slide, "Walkthrough steps", "Draw a plus and select Analyze shape.\nInspect the crop and the two confidence scores.\nUse “show triangles” in the local voice panel.",
    position(76, 293, 650, 155), 21);
  if (website) {
    const publicUrl = new URL(website);
    text(slide, "Panel heading", "Public browser preview", position(76, 484, 560, 45), 22, green, true);
    text(slide, "Website", publicUrl.hostname + "\n" + publicUrl.pathname,
      position(76, 535, 482, 70), 16, blue);
    await picture(slide, "QR code for the project website", path.join(preview, "website-qr.png"),
      position(570, 495, 135, 135));
  }
  speakerNotes(slide, [
    "Upload a new sample or use the canvas to draw a plus. Say 'show triangles' if the microphone is available.",
    "The public browser preview lets the audience try inference. The local Streamlit app also supports voice and HEIC.",
  ], ["Verified local Streamlit screenshot.", website ?? "Local Streamlit app, app.py."]);
}

// Conclusion
{
  const slide = body(course ? "Course evaluation complete" : "Complete the course photo test",
    course ? "The held-out original-photo comparison is ready to present"
      : "The dataset and evaluation tools are ready for the final capture set");
  const items = course ? [
    ["Compare the two arms", "Read mean accuracy and macro F1 across paired classifier seeds."],
    ["Inspect class-level errors", "Use confusion matrices and representative cases to explain differences."],
    ["Keep the photos private", "Share the app and results while the camera originals stay in the private handoff."],
  ] : [
    ["Capture one symbol at a time", "Reuse the physical drawings and add independent photos in fresh sessions."],
    ["Run the frozen comparison", "Report accuracy, macro F1, per-class scores, and representative errors."],
    ["Package the submission", "Include originals, training, results, the demo app, and the course report."],
  ];
  for (const [index, [heading, description]] of items.entries()) {
    const y = 221 + index * 133;
    text(slide, "Panel heading", heading, position(76, y, 1100, 47), 26, blue, true);
    text(slide, "Next action", description, position(77, y + 56, 1110, 58), 20);
  }
  if (course) {
    text(slide, "Team", courseData.members.map((member) => member.name).join("  /  "),
      position(77, 626, 1100, 34), 13, muted);
  }
  speakerNotes(slide, course ? [
    "Close by summarizing the measured comparison and the observed errors; avoid claiming synthetic data always helps.",
    "The original camera photos remain in the private submission package.",
  ] : [
    "Close with the one decision that remains. Ask the instructor whether crops are admissible, or collect the one-symbol photos.",
    "Record each student's actual contribution before turning in the course report.",
  ], [courseSource, "Private project package checklist."]);
}

await fs.mkdir(path.dirname(output), { recursive: true });
const candidate = path.join(staging, "candidate.pptx");
await (await PresentationFile.exportPptx(deck)).save(candidate);
  const result = await finalizePresentation({
  workspaceDir: root, candidatePath: candidate, finalPath: output,
  pythonExecutable: validatorPython, explicitTotalSlideCount: 8, fontPolicy: { basis: "default" },
  integrityValidatorPath: path.join(skill, "container_tools", "inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skill, "container_tools", "inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-bullet-geometry"],
  verifyArtifactToolImport: true,
  receiptPath: path.join(staging, "deck-validation.json"),
});
console.log(result.finalPath ?? output);
