// Pure-JS forward pass + Grad-CAM for the from-scratch CNN trained in ml/train_cnn.py.
// Inference-only: loads fixed trained weights, no training/backprop-to-weights needed.
// Small enough (32x32 images, 2 conv layers) that plain loops are fast enough per-request.

function conv2dForward(x, W, b, inC, outC, H, Wd, k, pad) {
  // x: Float32Array[inC*H*W], W: [outC][inC][k][k], b: [outC]
  const out = new Float32Array(outC * H * Wd);
  for (let oc = 0; oc < outC; oc++) {
    for (let i = 0; i < H; i++) {
      for (let j = 0; j < Wd; j++) {
        let sum = b[oc];
        for (let ic = 0; ic < inC; ic++) {
          for (let ki = 0; ki < k; ki++) {
            const yi = i + ki - pad;
            if (yi < 0 || yi >= H) continue;
            for (let kj = 0; kj < k; kj++) {
              const xj = j + kj - pad;
              if (xj < 0 || xj >= Wd) continue;
              sum += x[ic * H * Wd + yi * Wd + xj] * W[oc][ic][ki][kj];
            }
          }
        }
        out[oc * H * Wd + i * Wd + j] = sum;
      }
    }
  }
  return out;
}

function reluForward(x) {
  const out = new Float32Array(x.length);
  const mask = new Uint8Array(x.length);
  for (let i = 0; i < x.length; i++) {
    if (x[i] > 0) { out[i] = x[i]; mask[i] = 1; }
  }
  return { out, mask };
}

function maxPoolForward(x, C, H, Wd) {
  const oh = H / 2, ow = Wd / 2;
  const out = new Float32Array(C * oh * ow);
  const argmax = new Int8Array(C * oh * ow); // 0..3 within the 2x2 window
  for (let c = 0; c < C; c++) {
    for (let i = 0; i < oh; i++) {
      for (let j = 0; j < ow; j++) {
        const base = c * H * Wd;
        const vals = [
          x[base + (2 * i) * Wd + 2 * j],
          x[base + (2 * i) * Wd + 2 * j + 1],
          x[base + (2 * i + 1) * Wd + 2 * j],
          x[base + (2 * i + 1) * Wd + 2 * j + 1],
        ];
        let bi = 0;
        for (let m = 1; m < 4; m++) if (vals[m] > vals[bi]) bi = m;
        out[c * oh * ow + i * ow + j] = vals[bi];
        argmax[c * oh * ow + i * ow + j] = bi;
      }
    }
  }
  return { out, argmax, oh, ow };
}

function maxPoolBackward(dout, argmax, C, H, Wd) {
  const oh = H / 2, ow = Wd / 2;
  const dx = new Float32Array(C * H * Wd);
  for (let c = 0; c < C; c++) {
    for (let i = 0; i < oh; i++) {
      for (let j = 0; j < ow; j++) {
        const bi = argmax[c * oh * ow + i * ow + j];
        const g = dout[c * oh * ow + i * ow + j];
        const di = bi >> 1, dj = bi & 1;
        dx[c * H * Wd + (2 * i + di) * Wd + (2 * j + dj)] = g;
      }
    }
  }
  return dx;
}

function denseForward(x, W, b) {
  // x: Float32Array[inF], W: [inF][outF], b: [outF]
  const outF = b.length;
  const out = new Float32Array(outF);
  for (let o = 0; o < outF; o++) {
    let sum = b[o];
    for (let i = 0; i < x.length; i++) sum += x[i] * W[i][o];
    out[o] = sum;
  }
  return out;
}

function denseBackwardDx(dout, W) {
  // dx[i] = sum_o dout[o] * W[i][o]
  const inF = W.length, outF = W[0].length;
  const dx = new Float32Array(inF);
  for (let i = 0; i < inF; i++) {
    let sum = 0;
    for (let o = 0; o < outF; o++) sum += dout[o] * W[i][o];
    dx[i] = sum;
  }
  return dx;
}

function softmax(x) {
  const max = Math.max(...x);
  const exps = x.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

// features: Float32Array[3*32*32], CHW order, values in [0,1]
function forwardWithCache(model, features) {
  const SIZE = model.input_size; // 32
  const w = model.weights;

  const c1 = conv2dForward(features, w.conv1.W, w.conv1.b, 3, 8, SIZE, SIZE, 3, 1);
  const r1 = reluForward(c1);
  const p1 = maxPoolForward(r1.out, 8, SIZE, SIZE); // 16x16x8

  const c2 = conv2dForward(p1.out, w.conv2.W, w.conv2.b, 8, 16, SIZE / 2, SIZE / 2, 3, 1);
  const r2 = reluForward(c2); // this is last_conv_out (16 x 16x16)
  const p2 = maxPoolForward(r2.out, 16, SIZE / 2, SIZE / 2); // 8x8x16

  const flat = p2.out; // already flat, length 16*8*8=1024
  const d1 = denseForward(flat, w.dense1.W, w.dense1.b);
  const rd1 = reluForward(d1);
  const logits = denseForward(rd1.out, w.dense2.W, w.dense2.b);
  const probs = softmax(Array.from(logits));

  return { probs, cache: { c1, r1, p1, c2, r2, p2, flat, d1, rd1, logits } };
}

// Returns { probs, predIdx, gradcam: Float32Array[16*16] normalized 0..1 }
function predictWithGradCAM(model, features) {
  const { probs, cache } = forwardWithCache(model, features);
  const predIdx = probs.indexOf(Math.max(...probs));
  const w = model.weights;
  const SIZE = model.input_size;
  const halfSize = SIZE / 2; // 16 (last conv spatial size)

  // one-hot at predicted class -> dlogits = probs - onehot
  const dlogits = probs.map((p, i) => p - (i === predIdx ? 1 : 0));

  // backward through dense2 -> dx at rd1.out
  const dRd1 = denseBackwardDx(dlogits, w.dense2.W);
  // relu3 backward
  const dD1 = dRd1.map((g, i) => g * cache.rd1.mask[i]);
  // dense1 backward -> dx at flat (p2.out), length 1024
  const dFlat = denseBackwardDx(dD1, w.dense1.W);
  // pool2 backward -> dx at r2.out (16 x 16x16) = last_conv_grad
  const lastConvGrad = maxPoolBackward(dFlat, cache.p2.argmax, 16, halfSize, halfSize);
  const lastConvOut = cache.r2.out; // 16 x 16x16

  // Grad-CAM: channel weights = global-avg-pool of gradient, weighted sum of feature maps, ReLU
  const C = 16, HH = halfSize, WW = halfSize;
  const chanWeights = new Float32Array(C);
  for (let c = 0; c < C; c++) {
    let sum = 0;
    for (let p = 0; p < HH * WW; p++) sum += lastConvGrad[c * HH * WW + p];
    chanWeights[c] = sum / (HH * WW);
  }
  const cam = new Float32Array(HH * WW);
  for (let p = 0; p < HH * WW; p++) {
    let sum = 0;
    for (let c = 0; c < C; c++) sum += chanWeights[c] * lastConvOut[c * HH * WW + p];
    cam[p] = Math.max(sum, 0);
  }
  const camMax = Math.max(...cam, 1e-9);
  for (let p = 0; p < cam.length; p++) cam[p] /= camMax;

  return { probs, predIdx, classes: model.classes, gradcam: cam, gradcamSize: HH };
}

module.exports = { forwardWithCache, predictWithGradCAM };
