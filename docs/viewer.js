"use strict";

const id = (name) => document.getElementById(name);
const { paired, real } = window.spectraResults;
const sample = id("sample");
const view = id("view");
const labels = {
  scratch: "Scratch", spot: "Spot", clean: "Clean", "lowest-iou": "Lowest stress IoU",
  rejected: "Rejected alignment"
};
const captions = {
  overlay: "Red pixels are detected changes in reference coordinates.",
  valid: "White marks the area evaluated after warping.",
  raw: "Direct subtraction with the same segmentation settings.",
  geometry: "Comparison after alignment, before correcting exposure.",
  truth: "Red pixels mark the injected synthetic defect."
};
const fixed = (value) => value == null ? "—" : value.toFixed(3);
let current;

for (const entry of paired.examples) {
  const option = document.createElement("option");
  option.value = entry.id;
  option.textContent = labels[entry.id];
  sample.append(option);
}

function showStatus(element, message, error = false) {
  element.textContent = message;
  element.dataset.error = String(error);
}

function renderPair() {
  const chosen = view.value;
  const comparing = chosen === "compare";
  const hasAfter = comparing;
  const primary = id("primary");
  const secondary = id("secondary");
  primary.src = comparing ? current.images.reference : current.images[chosen];
  primary.alt = comparing ? "Original reference surface" : view.selectedOptions[0].textContent;
  secondary.hidden = !hasAfter;
  id("divider").hidden = !hasAfter;
  id("slider-wrap").hidden = !hasAfter;
  if (hasAfter) secondary.src = current.images.aligned || current.images.photo;
  id("caption").textContent = comparing
    ? "Reference on the left · " + (current.images.aligned ? "Corrected inspection on the right" : "Input photo on the right")
    : captions[chosen];
  let summary;
  if (current.rejection) {
    summary = "Alignment rejected. " + current.rejection + ".";
  } else {
    summary = current.inliers + " inliers · " + (100 * current.overlap).toFixed(1) +
      "% valid · " + current.flagged + " flagged pixels";
    if (current.evaluation_iou !== undefined) summary += " · IoU " + fixed(current.evaluation_iou);
  }
  showStatus(id("pair-status"), summary, Boolean(current.rejection));
}

function selectPair(entry) {
  current = entry;
  for (const option of view.options) {
    option.disabled = option.value !== "compare" && !entry.images[option.value];
  }
  if (view.selectedOptions[0].disabled) view.value = "compare";
  renderPair();
}

function loadSample() {
  const entry = paired.examples.find((item) => item.id === sample.value);
  const keys = ["reference", "photo", "truth"];
  if (!entry.rejection) keys.push("aligned", "overlay", "valid", "raw", "geometry");
  const images = Object.fromEntries(keys.map((key) => [
    key, "assets/panels/" + entry.id + "/" + key + ".png"
  ]));
  selectPair({ ...entry, images });
}
sample.addEventListener("change", loadSample);
view.addEventListener("change", renderPair);
id("split").addEventListener("input", (event) => {
  id("stage").style.setProperty("--split", event.target.value + "%");
});
loadSample();

for (const name of ["paired", "real"]) {
  id(name + "-tab").addEventListener("click", () => {
    for (const mode of ["paired", "real"]) {
      id(mode).hidden = name !== mode;
      id(mode + "-tab").setAttribute("aria-pressed", String(name === mode));
    }
  });
}

function tableRow(body, values) {
  const row = document.createElement("tr");
  values.forEach((value, index) => {
    const cell = document.createElement(index === 0 ? "th" : "td");
    if (index === 0) cell.scope = "row";
    cell.textContent = value;
    row.append(cell);
  });
  body.append(row);
}
function plot(idName, title, conditions, axisLabels) {
  const context = id(idName).getContext("2d");
  const x = [46, 157, 268];
  const y = (value) => 144 - value * 110;
  context.font = "13px Segoe UI, sans-serif";
  context.fillStyle = "#edf2f4";
  context.fillText(title, 10, 20);
  context.fillStyle = "#aebdc6";
  for (const value of [0, .5, 1]) {
    context.fillText(value.toFixed(1), 8, y(value) + 4);
    context.fillStyle = "#37444c";
    context.fillRect(x[0], y(value), x[2] - x[0], 1);
    context.fillStyle = "#aebdc6";
  }
  axisLabels.forEach((label, i) => context.fillText(label, x[i] - 9, 167));
  for (const [method, color] of [["raw", "#ffc38b"], ["geometry", "#93c8ff"], ["full", "#c7ed8a"]]) {
    const values = conditions.map((name) => paired.evaluation.find((row) => row.condition === name).methods[method].f1);
    context.beginPath();
    context.strokeStyle = color;
    context.lineWidth = 1.8;
    values.forEach((value, i) => {
      if (i === 0) context.moveTo(x[i], y(value));
      else context.lineTo(x[i], y(value));
    });
    context.stroke();
    context.fillStyle = color;
    values.forEach((value, i) => context.fillRect(x[i] - 1.5, y(value) - 1.5, 3, 3));
  }
}

plot("rotation-curve", "Rotation (degrees)", ["identity", "rotation 5°", "rotation 10°"], ["0", "5", "10"]);
plot("gain-curve", "Exposure gain", ["identity", "gain 0.8", "gain 0.6"], ["1.0", "0.8", "0.6"]);
plot("noise-curve", "Noise SD (8-bit levels)", ["identity", "noise 5", "noise 15"], ["0", "5", "15"]);

for (const row of paired.evaluation) {
  tableRow(id("stress-table"), [row.condition, fixed(row.methods.raw.f1), fixed(row.methods.geometry.f1),
    fixed(row.methods.full.f1), (100 * row.mean_excluded).toFixed(1) + "%", row.rejected + "/" + row.n]);
}
for (const row of real) {
  tableRow(id("real-results"), [row.method === "classical" ? "Grayscale patches" : "Frozen ResNet-18",
    fixed(row.pixel_ap), fixed(row.image_auroc), row.clean_alerts + "/" + row.counts.test.negative]);
}

function encode(file) {
  if (!file || file.size > 8 * 1024 * 1024) {
    return Promise.reject(new Error("Choose an image under 8 MiB."));
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(new Error("Could not read the selected file."));
    reader.readAsDataURL(file);
  });
}

async function request(path, payload) {
  const response = await fetch(path, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Local inference failed.");
  return result;
}

id("pair-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  showStatus(id("pair-status"), "Inspecting local photos…");
  try {
    const reference = await encode(id("reference-file").files[0]);
    const photo = await encode(id("photo-file").files[0]);
    const result = await request("/api/paired", {reference, photo});
    sample.selectedIndex = -1;
    view.value = result.rejection ? "compare" : "overlay";
    selectPair(result);
    id("pair-status").textContent += " · live result";
  } catch (error) {
    showStatus(id("pair-status"), error.message, true);
  } finally {
    button.disabled = false;
  }
});

async function showRealResult(payload) {
  const result = await request("/api/score", payload);
  id("real-map").src = result.map;
  id("real-view").hidden = false;
  showStatus(id("real-status"), result.method + " · score " + fixed(result.score) +
    " · alarm threshold " + fixed(result.threshold) +
    (result.alert ? " · alert" : " · below threshold"), result.alert);
}

async function score(button, payload) {
  button.disabled = true;
  id("real-view").hidden = true;
  showStatus(id("real-status"), "Scoring local image…");
  try {
    await showRealResult(await payload());
  } catch (error) {
    showStatus(id("real-status"), error.message, true);
  } finally {
    button.disabled = false;
  }
}
id("real-form").addEventListener("submit", (event) => {
  event.preventDefault();
  score(event.submitter, async () => ({image: await encode(id("real-file").files[0])}));
});
id("bottle-demo").addEventListener("click", (event) => score(event.currentTarget, () => ({example: true})));

if (["127.0.0.1", "localhost"].includes(location.hostname)) {
  fetch("/api/status").then((response) => response.json()).then((backend) => {
    if (!backend.live) return;
    id("pair-form").hidden = false;
    id("paired-static").hidden = true;
    id("real-form").hidden = !backend.real;
    id("bottle-demo").hidden = !backend.example;
    id("real-static").hidden = Boolean(backend.real);
  }).catch(() => {});
}
