const sharp = require("sharp");

const SIZE = 64;

async function extractImageFeatures(buffer) {
  const { data } = await sharp(buffer)
    .resize(SIZE, SIZE, { fit: "fill" })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  // data: Uint8Array, RGB interleaved, length SIZE*SIZE*3

  const n = SIZE * SIZE;
  const histR = new Array(8).fill(0);
  const histG = new Array(8).fill(0);
  const histB = new Array(8).fill(0);
  let sumR = 0, sumG = 0, sumB = 0;
  const gray = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const r = data[i * 3] / 255;
    const g = data[i * 3 + 1] / 255;
    const b = data[i * 3 + 2] / 255;
    histR[Math.min(7, Math.floor(r * 8))]++;
    histG[Math.min(7, Math.floor(g * 8))]++;
    histB[Math.min(7, Math.floor(b * 8))]++;
    sumR += r; sumG += g; sumB += b;
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }
  const meanR = sumR / n, meanG = sumG / n, meanB = sumB / n;

  let varR = 0, varG = 0, varB = 0;
  for (let i = 0; i < n; i++) {
    const r = data[i * 3] / 255, g = data[i * 3 + 1] / 255, b = data[i * 3 + 2] / 255;
    varR += (r - meanR) ** 2; varG += (g - meanG) ** 2; varB += (b - meanB) ** 2;
  }
  const stdR = Math.sqrt(varR / n), stdG = Math.sqrt(varG / n), stdB = Math.sqrt(varB / n);

  // Sobel-like gradient magnitude as edge/texture proxy
  let edgeSum = 0, edgeSumSq = 0;
  const edgeMap = new Float32Array(n);
  for (let y = 1; y < SIZE - 1; y++) {
    for (let x = 1; x < SIZE - 1; x++) {
      const idx = y * SIZE + x;
      const gx = gray[idx + 1] - gray[idx - 1];
      const gy = gray[idx + SIZE] - gray[idx - SIZE];
      const mag = Math.sqrt(gx * gx + gy * gy);
      edgeMap[idx] = mag;
      edgeSum += mag;
      edgeSumSq += mag * mag;
    }
  }
  const edgeMean = edgeSum / n;
  const edgeStd = Math.sqrt(Math.max(0, edgeSumSq / n - edgeMean * edgeMean));

  // 4x4 grid brightness
  const grid = [];
  const gh = Math.floor(SIZE / 4), gw = Math.floor(SIZE / 4);
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      let s = 0, c = 0;
      for (let y = i * gh; y < (i + 1) * gh; y++) {
        for (let x = j * gw; x < (j + 1) * gw; x++) {
          s += gray[y * SIZE + x];
          c++;
        }
      }
      grid.push(s / c);
    }
  }

  const features = {};
  histR.forEach((v, i) => (features[`hist_r_${i}`] = v / n));
  histG.forEach((v, i) => (features[`hist_g_${i}`] = v / n));
  histB.forEach((v, i) => (features[`hist_b_${i}`] = v / n));
  features.mean_r = meanR; features.mean_g = meanG; features.mean_b = meanB;
  features.std_r = stdR; features.std_g = stdG; features.std_b = stdB;
  features.edge_mean = edgeMean; features.edge_std = edgeStd;
  grid.forEach((v, i) => (features[`grid_${i}`] = v));

  return features;
}

module.exports = { extractImageFeatures };

// CHW-normalized [0,1] float array for the CNN (32x32x3), matching the Python
// training pipeline's PIL resize + /255 normalization exactly.
async function extractCNNInput(buffer, size = 32) {
  const { data } = await sharp(buffer)
    .resize(size, size, { fit: "fill" })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  const out = new Float32Array(3 * size * size);
  const n = size * size;
  for (let i = 0; i < n; i++) {
    out[i] = data[i * 3] / 255;           // R channel plane
    out[n + i] = data[i * 3 + 1] / 255;   // G channel plane
    out[2 * n + i] = data[i * 3 + 2] / 255; // B channel plane
  }
  return out;
}

module.exports.extractCNNInput = extractCNNInput;
// NHWC float32 input for MobileNetV2 (224x224x3).
// Matches the Keras MobileNetV2 preprocessing:
// pixel / 127.5 - 1.0, producing values in [-1, 1].
async function extractMobileNetInput(buffer, size = 224) {
  const { data } = await sharp(buffer)
    .resize(size, size, { fit: "fill" })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const n = size * size;
  const out = new Float32Array(n * 3);

  for (let i = 0; i < n; i++) {
    out[i * 3] = data[i * 3] / 127.5 - 1.0;
    out[i * 3 + 1] = data[i * 3 + 1] / 127.5 - 1.0;
    out[i * 3 + 2] = data[i * 3 + 2] / 127.5 - 1.0;
  }

  return out;
}

module.exports.extractMobileNetInput = extractMobileNetInput;
