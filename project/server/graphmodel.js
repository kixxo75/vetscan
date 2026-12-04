"use strict";

const fs = require("fs");
const path = require("path");
const tf = require("@tensorflow/tfjs");

const MODEL_DIR = path.join(
  __dirname,
  "..",
  "models",
  "vetscan_mobilenetv2_tfjs"
);

const MODEL_JSON_PATH = path.join(MODEL_DIR, "model.json");

const CLASSES = ["FMD", "Healthy", "LSD"];

// ---- Grad-CAM graph nodes (verified by inspecting model.json) ----
// Final convolution activation = Keras Conv_1 + out_relu (1x1 conv, 1280
// channels, ReLU6), output shape [1, 7, 7, 1280].
const GRAPH_PREFIX = "StatefulPartitionedCall/functional_1/";
const GRADCAM_FEATURE_NODE =
  GRAPH_PREFIX + "mobilenetv2_1.00_224_1/out_relu_1/Relu6";
// Pre-softmax class scores (dense_1 output before Softmax), shape [1, 3].
const GRADCAM_LOGITS_NODE = GRAPH_PREFIX + "dense_1/BiasAdd";

const METRICS = {
  accuracy: 0.8982,
  macro_precision: 0.8991,
  macro_recall: 0.9046,
  macro_f1: 0.8998,
  balanced_accuracy: 0.9046,
};

let graphModel = null;
let loadPromise = null;

function readGraphModelFiles() {
  if (!fs.existsSync(MODEL_JSON_PATH)) {
    throw new Error(`MobileNetV2 model.json not found: ${MODEL_JSON_PATH}`);
  }

  const modelJson = JSON.parse(
    fs.readFileSync(MODEL_JSON_PATH, "utf8")
  );

  if (modelJson.format !== "graph-model") {
    throw new Error(
      `Unexpected TensorFlow.js model format: ${modelJson.format}`
    );
  }

  if (!modelJson.modelTopology) {
    throw new Error("modelTopology is missing from model.json");
  }

  if (!Array.isArray(modelJson.weightsManifest)) {
    throw new Error("weightsManifest is missing from model.json");
  }

  const shardPaths = [];

  for (const manifest of modelJson.weightsManifest) {
    for (const relativePath of manifest.paths || []) {
      shardPaths.push(path.join(MODEL_DIR, relativePath));
    }
  }

  if (shardPaths.length === 0) {
    throw new Error("No weight shard paths found in model.json");
  }

  const shardBuffers = shardPaths.map((filePath) => {
    if (!fs.existsSync(filePath)) {
      throw new Error(`Missing model shard: ${filePath}`);
    }

    return fs.readFileSync(filePath);
  });

  const totalBytes = shardBuffers.reduce(
    (sum, buffer) => sum + buffer.length,
    0
  );

  const mergedBuffer = Buffer.concat(shardBuffers, totalBytes);

  const weightData = mergedBuffer.buffer.slice(
    mergedBuffer.byteOffset,
    mergedBuffer.byteOffset + mergedBuffer.byteLength
  );

  const weightSpecs = [];

  for (const manifest of modelJson.weightsManifest) {
    for (const weight of manifest.weights || []) {
      weightSpecs.push(weight);
    }
  }

  if (weightSpecs.length === 0) {
    throw new Error("No weight specifications found in model.json");
  }

  return {
    modelJson,
    weightSpecs,
    weightData,
    shardPaths,
  };
}

async function loadGraphModel() {
  if (graphModel) {
    return graphModel;
  }

  if (loadPromise) {
    return loadPromise;
  }

  loadPromise = (async () => {
    const {
      modelJson,
      weightSpecs,
      weightData,
    } = readGraphModelFiles();

    const handler = tf.io.fromMemory({
      modelTopology: modelJson.modelTopology,
      weightSpecs,
      weightData,
    });

    const model = await tf.loadGraphModel(handler);

    graphModel = model;

    console.log("MobileNetV2 GraphModel loaded successfully.");

    return graphModel;
  })();

  try {
    return await loadPromise;
  } catch (error) {
    loadPromise = null;
    graphModel = null;
    throw error;
  }
}

async function predict(features) {
  const model = await loadGraphModel();

  if (!(features instanceof Float32Array)) {
    throw new TypeError("Expected MobileNetV2 features as Float32Array");
  }

  if (features.length !== 224 * 224 * 3) {
    throw new Error(
      `Expected 150528 input values, received ${features.length}`
    );
  }

  const input = tf.tensor4d(
    features,
    [1, 224, 224, 3],
    "float32"
  );

  let output;

  try {
    output = model.execute(input);

    let outputTensor;

    if (output instanceof tf.Tensor) {
      outputTensor = output;
    } else if (Array.isArray(output)) {
      outputTensor = output[0];
    } else if (output && typeof output === "object") {
      const keys = Object.keys(output);

      if (keys.length === 0) {
        throw new Error("GraphModel returned an empty output object");
      }

      outputTensor = output[keys[0]];
    } else {
      throw new Error("Unsupported GraphModel output type");
    }

    const probabilities = Array.from(await outputTensor.data());

    if (probabilities.length !== 3) {
      throw new Error(
        `Expected 3 output probabilities, received ${probabilities.length}`
      );
    }

    const finite = probabilities.every(Number.isFinite);

    if (!finite) {
      throw new Error("Model produced non-finite probabilities");
    }

    const sum = probabilities.reduce((a, b) => a + b, 0);

    if (Math.abs(sum - 1) > 1e-3) {
      throw new Error(
        `Model probabilities do not sum to approximately 1. Sum=${sum}`
      );
    }

    let predIdx = 0;

    for (let i = 1; i < probabilities.length; i++) {
      if (probabilities[i] > probabilities[predIdx]) {
        predIdx = i;
      }
    }

    return {
      classes: CLASSES,
      probs: probabilities,
      predIdx,
      predictedClass: CLASSES[predIdx],
      probabilitySum: sum,
    };
  } finally {
    input.dispose();

    if (output instanceof tf.Tensor) {
      output.dispose();
    } else if (Array.isArray(output)) {
      for (const tensor of output) {
        if (tensor instanceof tf.Tensor) tensor.dispose();
      }
    } else if (output && typeof output === "object") {
      for (const tensor of Object.values(output)) {
        if (tensor instanceof tf.Tensor) tensor.dispose();
      }
    }
  }
}

// Real Grad-CAM for the MobileNetV2 GraphModel.
//
//   A      = activations of the final conv layer          [1,7,7,1280]
//   score  = pre-softmax logit of class `classIdx`
//   grads  = d score / d A   (tf.grad through the remaining GraphModel:
//            GlobalAveragePooling -> Dense; A is fed in as an intermediate
//            node, so the gradient is taken through the real graph)
//   alpha_k = global average of grads over the 7x7 positions
//   CAM    = ReLU( sum_k alpha_k * A_k ), normalised to [0,1]
//
// Returns null `cam` if the map is degenerate (all zeros after ReLU) so that
// callers never present an empty heatmap as a real result.
async function computeGradCAM(features, classIdx, options = {}) {
  const model = await loadGraphModel();

  if (!(features instanceof Float32Array)) {
    throw new TypeError("Expected MobileNetV2 features as Float32Array");
  }

  if (features.length !== 224 * 224 * 3) {
    throw new Error(
      `Expected 150528 input values, received ${features.length}`
    );
  }

  if (!Number.isInteger(classIdx) || classIdx < 0 || classIdx >= CLASSES.length) {
    throw new Error(`Invalid class index for Grad-CAM: ${classIdx}`);
  }

  const input = tf.tensor4d(features, [1, 224, 224, 3], "float32");

  let camTensor;
  let alphaTensor;
  let rawMaxTensor;

  try {
    tf.tidy(() => {
      const A = model.execute(input, GRADCAM_FEATURE_NODE);

      if (!(A instanceof tf.Tensor) || A.rank !== 4) {
        throw new Error("Grad-CAM feature node did not return a 4-D tensor");
      }

      const classScore = (a) =>
        model
          .execute({ [GRADCAM_FEATURE_NODE]: a }, GRADCAM_LOGITS_NODE)
          .gather([classIdx], 1)
          .sum();

      const grads = tf.grad(classScore)(A);          // [1,H,W,C]
      const alpha = grads.mean([1, 2], true);        // [1,1,1,C]
      const cam = A.mul(alpha).sum(3).relu().squeeze([0]); // [H,W]

      camTensor = tf.keep(cam);
      rawMaxTensor = tf.keep(cam.max());
      if (options.debug) alphaTensor = tf.keep(alpha.reshape([-1]));
    });

    const [h, w] = camTensor.shape;
    const raw = await camTensor.data();
    const rawMax = (await rawMaxTensor.data())[0];

    if (!Array.from(raw).every(Number.isFinite) || !Number.isFinite(rawMax)) {
      throw new Error("Grad-CAM produced non-finite values");
    }

    const out = {
      size: h,
      width: w,
      height: h,
      classIdx,
      className: CLASSES[classIdx],
      featureNode: GRADCAM_FEATURE_NODE,
      rawMax,
      degenerate: rawMax <= 0,
      cam: null,
    };

    if (!out.degenerate) {
      const norm = new Float32Array(raw.length);
      for (let i = 0; i < raw.length; i++) norm[i] = raw[i] / rawMax;
      out.cam = norm; // row-major [h*w], values in [0,1]
    }

    if (options.debug) {
      out.alpha = Array.from(await alphaTensor.data());
      out.rawCam = Array.from(raw);
    }

    return out;
  } finally {
    input.dispose();
    if (camTensor) camTensor.dispose();
    if (rawMaxTensor) rawMaxTensor.dispose();
    if (alphaTensor) alphaTensor.dispose();
  }
}

module.exports = {
  loadGraphModel,
  predict,
  computeGradCAM,
  GRADCAM_FEATURE_NODE,
  GRADCAM_LOGITS_NODE,
  CLASSES,
  METRICS,
};