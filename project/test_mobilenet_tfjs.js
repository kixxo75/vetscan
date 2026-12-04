'use strict';

const fs = require('fs');
const path = require('path');
const tf = require('@tensorflow/tfjs');
const sharp = require('sharp');

const MODEL_DIR = path.join(__dirname, 'models', 'vetscan_mobilenetv2_tfjs');
const MODEL_JSON = path.join(MODEL_DIR, 'model.json');

const CLASS_NAMES = ['FMD', 'Healthy', 'LSD'];

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

async function loadModel() {
  assert(fs.existsSync(MODEL_JSON), 'model.json not found');

  const json = JSON.parse(fs.readFileSync(MODEL_JSON, 'utf8'));

  assert(json.format === 'graph-model', `Unexpected format: ${json.format}`);
  assert(json.modelTopology, 'modelTopology missing');
  assert(Array.isArray(json.weightsManifest), 'weightsManifest missing');

  const shardPaths = [];

  for (const manifest of json.weightsManifest) {
    for (const relPath of manifest.paths || []) {
      shardPaths.push(path.join(MODEL_DIR, relPath));
    }
  }

  assert(shardPaths.length > 0, 'No weight shards found');

  const buffers = shardPaths.map((filePath) => {
    assert(fs.existsSync(filePath), `Missing shard: ${filePath}`);
    return fs.readFileSync(filePath);
  });

  const totalBytes = buffers.reduce((sum, b) => sum + b.length, 0);
  const merged = Buffer.concat(buffers, totalBytes);

  const weightData = merged.buffer.slice(
    merged.byteOffset,
    merged.byteOffset + merged.byteLength
  );

  const weightSpecs = [];

  for (const manifest of json.weightsManifest) {
    for (const weight of manifest.weights || []) {
      weightSpecs.push(weight);
    }
  }

  assert(weightSpecs.length > 0, 'No weight specifications found');

  const handler = tf.io.fromMemory({
    modelTopology: json.modelTopology,
    weightSpecs,
    weightData
  });

  const model = await tf.loadGraphModel(handler);

  return { model, json, shardPaths, weightSpecs };
}

async function testImage(model, imagePath) {
  assert(fs.existsSync(imagePath), `Image not found: ${imagePath}`);

  const raw = await sharp(imagePath)
    .resize(224, 224, { fit: 'fill' })
    .removeAlpha()
    .raw()
    .toBuffer();

  assert(raw.length === 224 * 224 * 3, 'Unexpected image size');

  const values = new Float32Array(raw.length);

  let min = Infinity;
  let max = -Infinity;

  for (let i = 0; i < raw.length; i++) {
    const v = raw[i] / 127.5 - 1.0;
    values[i] = v;

    min = Math.min(min, v);
    max = Math.max(max, v);
  }

  console.log('');
  console.log('Image preprocessing successful');
  console.log('Values:', values.length);
  console.log('Shape: [1,224,224,3]');
  console.log('Min:', min.toFixed(6));
  console.log('Max:', max.toFixed(6));

  const input = tf.tensor4d(values, [1, 224, 224, 3], 'float32');

  let output;

  try {
    output = model.execute(input);

    const tensor = Array.isArray(output)
      ? output[0]
      : (output && typeof output === 'object' && !(output instanceof tf.Tensor))
        ? output[Object.keys(output)[0]]
        : output;

    const result = Array.from(await tensor.data());

    console.log('');
    console.log('INFERENCE SUCCESS');
    console.log('Output shape:', JSON.stringify(tensor.shape));
    console.log(`FMD:     ${result[0].toFixed(8)}`);
    console.log(`Healthy: ${result[1].toFixed(8)}`);
    console.log(`LSD:     ${result[2].toFixed(8)}`);

    const sum = result.reduce((a, b) => a + b, 0);
    const predictedIndex = result.indexOf(Math.max(...result));

    console.log('Sum:', sum.toFixed(8));
    console.log('Predicted:', CLASS_NAMES[predictedIndex]);

    tensor.dispose();
  } finally {
    input.dispose();
  }
}

async function main() {
  console.log('TensorFlow.js:', tf.version.tfjs);
  console.log('Backend:', tf.getBackend());

  console.log('');
  console.log('Loading MobileNetV2 GraphModel...');

  const { model, json, shardPaths, weightSpecs } = await loadModel();

  console.log('GraphModel loaded successfully!');
  console.log('Format:', json.format);
  console.log('Converter:', json.convertedBy || '(unknown)');
  console.log('Weight specs:', weightSpecs.length);
  console.log('Weight shards:', shardPaths.length);

  console.log('');
  console.log('Inputs:', JSON.stringify(model.inputs));
  console.log('Outputs:', JSON.stringify(model.outputs));

  const imagePath = process.argv[2];

  if (!imagePath) {
    console.log('');
    console.log('MODEL LOAD TEST PASSED');
    console.log('');
    console.log('No image supplied yet.');
    console.log('To test a real cattle image later, run:');
    console.log('node test_mobilenet_tfjs.js "C:\\path\\to\\cattle.jpg"');
    return;
  }

  await testImage(model, path.resolve(imagePath));

  console.log('');
  console.log('ALL TESTS PASSED');
}

main().catch((err) => {
  console.error('');
  console.error('TEST FAILED');
  console.error(err.stack || err);
  process.exitCode = 1;
});