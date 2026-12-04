"use strict";

// Phase 4 test: real Grad-CAM on the MobileNetV2 GraphModel.
// Run:  node server\test_gradcam.js [path-to-image]

const fs = require("fs");
const path = require("path");
const tf = require("@tensorflow/tfjs");

const { extractMobileNetInput } = require("./features");
const gm = require("./graphmodel");

const IMAGE = process.argv[2] || path.join(__dirname, "..", "cattle.jpg");

// Phase 3 reference probabilities for cattle.jpg (order: FMD, Healthy, LSD)
const PHASE3_REF = [
  0.00001360197438771138,
  0.9999790191650391,
  0.000007427006949001225,
];

let failures = 0;
function check(name, ok, detail = "") {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  -> " + detail : ""}`);
  if (!ok) failures++;
}

(async () => {
  const features = await extractMobileNetInput(fs.readFileSync(IMAGE), 224);
  check("input length 150528", features.length === 150528, String(features.length));

  // --- prediction (unchanged Phase 3 path) ---
  const before = await gm.predict(features);
  console.log("probs:", before.probs.map((p) => p.toFixed(8)).join(", "),
    "| predicted:", before.predictedClass);

  // --- Grad-CAM for predicted class ---
  const t0 = Date.now();
  const g = await gm.computeGradCAM(features, before.predIdx, { debug: true });
  console.log(`Grad-CAM time: ${Date.now() - t0} ms, feature node: ${g.featureNode}`);

  check("gradcam not degenerate", !g.degenerate, `rawMax=${g.rawMax}`);
  check("gradcam is a Float32Array", g.cam instanceof Float32Array);
  check("size is 7 and length is 49", g.size === 7 && g.cam.length === 49,
    `size=${g.size}, length=${g.cam.length}`);
  const min = Math.min(...g.cam), max = Math.max(...g.cam);
  check("all values finite", Array.from(g.cam).every(Number.isFinite));
  check("min >= 0", min >= 0, String(min));
  check("max <= 1", max <= 1 + 1e-6, String(max));
  check("max > 0", max > 0, String(max));
  check("not constant (non-flat map)", max - min > 1e-3, `range=${(max - min).toFixed(4)}`);
  console.log("CAM (7x7):");
  for (let r = 0; r < 7; r++) {
    console.log("  " + Array.from(g.cam.slice(r * 7, r * 7 + 7)).map((v) => v.toFixed(2)).join(" "));
  }

  // --- analytic ground truth ---
  // Head after the feature node is GAP -> Dense -> (Softmax), so
  // d logit_c / d A[h,w,k] = W[k,c] / (7*7)  =>  alpha_k = W[k,c] / 49
  const model = await gm.loadGraphModel();
  const wKey = "StatefulPartitionedCall/functional_1/dense_1/Cast/ReadVariableOp";
  const W = model.weights[wKey][0]; // [1280, 3]
  const Wd = await W.data();
  const C = W.shape[1];
  const c = before.predIdx;

  let maxAlphaErr = 0, maxAlpha = 0;
  for (let k = 0; k < g.alpha.length; k++) {
    const expected = Wd[k * C + c] / 49;
    maxAlphaErr = Math.max(maxAlphaErr, Math.abs(g.alpha[k] - expected));
    maxAlpha = Math.max(maxAlpha, Math.abs(expected));
  }
  check("alpha (GAP of tf.grad gradients) == W[:,c]/49",
    maxAlphaErr < 1e-4 * Math.max(1, maxAlpha) + 1e-7,
    `max abs err=${maxAlphaErr.toExponential(2)} (max |alpha|=${maxAlpha.toExponential(2)})`);

  const input = tf.tensor4d(features, [1, 224, 224, 3]);
  const A = model.execute(input, gm.GRADCAM_FEATURE_NODE);
  check("feature map shape [1,7,7,1280]", JSON.stringify(A.shape) === "[1,7,7,1280]", JSON.stringify(A.shape));
  const Ad = await A.data();
  let maxCamErr = 0, maxCam = 0;
  for (let p = 0; p < 49; p++) {
    let s = 0;
    for (let k = 0; k < 1280; k++) s += (Wd[k * C + c] / 49) * Ad[p * 1280 + k];
    s = Math.max(0, s);
    maxCam = Math.max(maxCam, s);
    maxCamErr = Math.max(maxCamErr, Math.abs(s - g.rawCam[p]));
  }
  check("CAM == hand-computed ReLU(sum_k W[k,c]/49 * A_k)",
    maxCamErr < 1e-3 * Math.max(1, maxCam),
    `max abs err=${maxCamErr.toExponential(2)} (raw max=${maxCam.toFixed(4)})`);
  input.dispose(); A.dispose();

  // --- heatmap corresponds to the requested class ---
  const other = (c + 1) % 3;
  const g2 = await gm.computeGradCAM(features, other, { debug: true });
  let alphaDiff = 0;
  for (let k = 0; k < 1280; k++) alphaDiff += Math.abs(g.alpha[k] - g2.alpha[k]);
  check("different class gives different weights", alphaDiff > 1e-3, `sum|d alpha|=${alphaDiff.toExponential(2)}`);

  // --- prediction unchanged by Grad-CAM ---
  const after = await gm.predict(features);
  const same = before.probs.every((p, i) => p === after.probs[i]);
  check("predict() identical before/after Grad-CAM", same);

  const refDiff = Math.max(...after.probs.map((p, i) => Math.abs(p - PHASE3_REF[i])));
  check("probabilities match Phase 3 reference (max abs diff < 1e-4)", refDiff < 1e-4, refDiff.toExponential(2));
  check("probability sum ~ 1", Math.abs(after.probabilitySum - 1) < 1e-3, String(after.probabilitySum));

  console.log(failures === 0 ? "\nALL GRAD-CAM CHECKS PASSED" : `\n${failures} CHECK(S) FAILED`);
  process.exit(failures === 0 ? 0 : 1);
})().catch((e) => { console.error("TEST ERROR:", e); process.exit(2); });
