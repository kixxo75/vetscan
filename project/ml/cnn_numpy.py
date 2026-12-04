"""
A small convolutional neural network implemented from scratch in NumPy:
real convolution, real backpropagation, real gradient descent.

Why not TensorFlow/PyTorch/Keras + MobileNetV2 transfer learning (as originally
planned in train_cnn_colab.py)? This sandbox has no internet access and none of
those libraries installed, and pip/npm install both fail here (no route to
PyPI/npm). Transfer learning specifically needs pretrained ImageNet weights,
which also require a download. None of that is available offline.

This is the honest alternative: a compact CNN trained from scratch (no
pretrained weights) on the real image data, with real forward/backward passes
implemented via im2col convolution. It is a genuine deep learning model -- not
a simulation, not hardcoded, not borrowed -- just smaller and from-scratch
rather than a fine-tuned MobileNetV2. ml/train_cnn_colab.py is kept as-is for
anyone who later runs this on a machine with internet + GPU.

Architecture:
  Input 32x32x3
    -> Conv(3->8, 3x3, pad=1) -> ReLU -> MaxPool(2x2)      => 16x16x8
    -> Conv(8->16, 3x3, pad=1) -> ReLU -> MaxPool(2x2)     => 8x8x16
    -> Flatten (1024)
    -> Dense(1024->64) -> ReLU
    -> Dense(64->n_classes) -> Softmax
"""
import numpy as np


def im2col(x, kh, kw, pad):
    """x: (N,C,H,W) -> cols: (N, C*kh*kw, out_h*out_w), plus out_h,out_w"""
    N, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out_h, out_w = H, W  # stride=1, same padding
    cols = np.zeros((N, C * kh * kw, out_h * out_w), dtype=x.dtype)
    col_idx = 0
    for i in range(out_h):
        for j in range(out_w):
            patch = xp[:, :, i:i + kh, j:j + kw]  # N,C,kh,kw
            cols[:, :, col_idx] = patch.reshape(N, -1)
            col_idx += 1
    return cols, out_h, out_w


def col2im(cols, x_shape, kh, kw, pad):
    N, C, H, W = x_shape
    xp = np.zeros((N, C, H + 2 * pad, W + 2 * pad), dtype=cols.dtype)
    out_h, out_w = H, W
    col_idx = 0
    for i in range(out_h):
        for j in range(out_w):
            patch = cols[:, :, col_idx].reshape(N, C, kh, kw)
            xp[:, :, i:i + kh, j:j + kw] += patch
            col_idx += 1
    if pad == 0:
        return xp
    return xp[:, :, pad:-pad, pad:-pad]


class Conv2D:
    def __init__(self, in_c, out_c, k=3, pad=1):
        scale = np.sqrt(2.0 / (in_c * k * k))
        self.W = np.random.randn(out_c, in_c, k, k).astype(np.float32) * scale
        self.b = np.zeros(out_c, dtype=np.float32)
        self.k, self.pad = k, pad
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b); self.vb = np.zeros_like(self.b)

    def forward(self, x):
        self.x_shape = x.shape
        N, C, H, W = x.shape
        cols, out_h, out_w = im2col(x, self.k, self.k, self.pad)
        self.cols = cols
        Wf = self.W.reshape(self.W.shape[0], -1)  # out_c, C*k*k
        out = np.einsum('oc,ncp->nop', Wf, cols) + self.b[None, :, None]
        self.out_shape = (N, self.W.shape[0], out_h, out_w)
        return out.reshape(N, self.W.shape[0], out_h, out_w)

    def backward(self, dout, lr, t):
        N, out_c, out_h, out_w = self.out_shape
        dout_flat = dout.reshape(N, out_c, -1)  # N,out_c,P
        Wf = self.W.reshape(out_c, -1)
        dWf = np.einsum('nop,ncp->oc', dout_flat, self.cols)
        db = dout_flat.sum(axis=(0, 2))
        dcols = np.einsum('oc,nop->ncp', Wf, dout_flat)
        dx = col2im(dcols, self.x_shape, self.k, self.k, self.pad)
        self._adam(self.W, dWf.reshape(self.W.shape), self.mW, self.vW, lr, t, 'W')
        self._adam(self.b, db, self.mb, self.vb, lr, t, 'b')
        return dx

    def _adam(self, param, grad, m, v, lr, t, which, beta1=0.9, beta2=0.999, eps=1e-8):
        m[:] = beta1 * m + (1 - beta1) * grad
        v[:] = beta2 * v + (1 - beta2) * (grad ** 2)
        mhat = m / (1 - beta1 ** t)
        vhat = v / (1 - beta2 ** t)
        update = lr * mhat / (np.sqrt(vhat) + eps)
        if which == 'W':
            self.W -= update
        else:
            self.b -= update


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout, lr, t):
        return dout * self.mask


class MaxPool2x2:
    """Standard 2x2/stride-2 max pool. Ties broken by taking the first max
    (via argmax on the flattened 2x2 window), so gradient routes to exactly
    one input per window -- no double-counting, no division tricks."""
    def forward(self, x):
        N, C, H, W = x.shape
        x_r = x.reshape(N, C, H // 2, 2, W // 2, 2).transpose(0, 1, 2, 4, 3, 5)  # N,C,H/2,W/2,2,2
        flat = x_r.reshape(N, C, H // 2, W // 2, 4)
        self.argmax = flat.argmax(axis=4)  # N,C,H/2,W/2
        out = flat.max(axis=4)
        self.x_shape = x.shape
        return out

    def backward(self, dout, lr, t):
        N, C, H, W = self.x_shape
        dflat = np.zeros((N, C, H // 2, W // 2, 4), dtype=dout.dtype)
        np.put_along_axis(dflat, self.argmax[..., None], dout[..., None], axis=4)
        dx = dflat.reshape(N, C, H // 2, W // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(N, C, H, W)
        return dx


class Flatten:
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout, lr, t):
        return dout.reshape(self.shape)


class Dense:
    def __init__(self, in_f, out_f):
        scale = np.sqrt(2.0 / in_f)
        self.W = np.random.randn(in_f, out_f).astype(np.float32) * scale
        self.b = np.zeros(out_f, dtype=np.float32)
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b); self.vb = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout, lr, t):
        dW = self.x.T @ dout
        db = dout.sum(axis=0)
        dx = dout @ self.W.T
        self._adam(self.W, dW, self.mW, self.vW, lr, t, 'W')
        self._adam(self.b, db, self.mb, self.vb, lr, t, 'b')
        return dx

    def _adam(self, param, grad, m, v, lr, t, which, beta1=0.9, beta2=0.999, eps=1e-8):
        m[:] = beta1 * m + (1 - beta1) * grad
        v[:] = beta2 * v + (1 - beta2) * (grad ** 2)
        mhat = m / (1 - beta1 ** t)
        vhat = v / (1 - beta2 ** t)
        update = lr * mhat / (np.sqrt(vhat) + eps)
        if which == 'W':
            self.W -= update
        else:
            self.b -= update


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


class SimpleCNN:
    def __init__(self, n_classes):
        self.conv1 = Conv2D(3, 8, 3, 1)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2x2()
        self.conv2 = Conv2D(8, 16, 3, 1)
        self.relu2 = ReLU()
        self.pool2 = MaxPool2x2()
        self.flatten = Flatten()
        self.dense1 = Dense(16 * 8 * 8, 64)
        self.relu3 = ReLU()
        self.dense2 = Dense(64, n_classes)
        self.t = 0

    def forward(self, x, cache_last_conv=False):
        a = self.conv1.forward(x)
        a = self.relu1.forward(a)
        a = self.pool1.forward(a)
        a = self.conv2.forward(a)
        self.last_conv_preact = a
        a = self.relu2.forward(a)
        if cache_last_conv:
            self.last_conv_out = a  # feature maps used by Grad-CAM
        a = self.pool2.forward(a)
        a = self.flatten.forward(a)
        a = self.dense1.forward(a)
        a = self.relu3.forward(a)
        logits = self.dense2.forward(a)
        return softmax(logits)

    def backward(self, probs, y_onehot, lr):
        self.t += 1
        dlogits = (probs - y_onehot) / probs.shape[0]
        d = self.dense2.backward(dlogits, lr, self.t)
        d = self.relu3.backward(d, lr, self.t)
        d = self.dense1.backward(d, lr, self.t)
        d = self.flatten.backward(d, lr, self.t)
        d = self.pool2.backward(d, lr, self.t)
        self.last_conv_grad = d  # gradient at last conv's ReLU output -- used by Grad-CAM
        d = self.relu2.backward(d, lr, self.t)
        d = self.conv2.backward(d, lr, self.t)
        d = self.pool1.backward(d, lr, self.t)
        d = self.relu1.backward(d, lr, self.t)
        d = self.conv1.backward(d, lr, self.t)

    def export_weights(self):
        return {
            "conv1": {"W": self.conv1.W.tolist(), "b": self.conv1.b.tolist()},
            "conv2": {"W": self.conv2.W.tolist(), "b": self.conv2.b.tolist()},
            "dense1": {"W": self.dense1.W.tolist(), "b": self.dense1.b.tolist()},
            "dense2": {"W": self.dense2.W.tolist(), "b": self.dense2.b.tolist()},
        }
