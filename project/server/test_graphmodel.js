"use strict";

const fs = require("fs");
const path = require("path");
const sharp = require("sharp");
const { predict, CLASSES } = require("./graphmodel");

async function main() {
  const imagePath = path.join(__dirname, "..", "cattle.jpg");

  if (!fs.existsSync(imagePath)) {
    throw new Error(`Test image not found: ${imagePath}`);
  }

  const { data } = await sharp(imagePath)
    .resize(224, 224, { fit: "fill" })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const pixelCount = 224 * 224;

  const features = new Float32Array(pixelCount * 3);

  let min = Infinity;
  let max = -Infinity;

  for (let i = 0; i < pixelCount; i++) {
    const r = data[i * 3] / 127.5 - 1;
    const g = data[i * 3 + 1] / 127.5 - 1;
    const b = data[i * 3 + 2] / 127.5 - 1;

    features[i * 3] = r;
    features[i * 3 + 1] = g;
    features[i * 3 + 2] = b;

    min = Math.min(min, r, g, b);
    max = Math.max(max, r, g, b);
  }

  console.log("Preprocessing successful");
  console.log("Input values:", features.length);
  console.log("Expected:", 224 * 224 * 3);
  console.log("Min:", min.toFixed(6));
  console.log("Max:", max.toFixed(6));

  const result = await predict(features);

  console.log("");
  console.log("GraphModel inference successful");
  console.log("Classes:", CLASSES);
  console.log("FMD:", result.probs[0].toFixed(8));
  console.log("Healthy:", result.probs[1].toFixed(8));
  console.log("LSD:", result.probs[2].toFixed(8));
  console.log("Sum:", result.probabilitySum.toFixed(8));
  console.log("Predicted:", result.predictedClass);

  if (Math.abs(result.probabilitySum - 1) > 1e-3) {
    throw new Error("Probability sum is not approximately 1");
  }

  console.log("");
  console.log("TEST PASSED");
}

main().catch((err) => {
  console.error("");
  console.error("TEST FAILED");
  console.error(err.stack || err);
  process.exitCode = 1;
});