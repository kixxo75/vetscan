"""
Trains ml/cnn_numpy.SimpleCNN on the real 4,180 cattle images (healthy /
lumpy skin disease / foot-and-mouth), from scratch, with a real held-out
test set. See cnn_numpy.py for why this is from-scratch rather than
MobileNetV2 transfer learning.
"""
import os
import sys
import json
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from cnn_numpy import SimpleCNN
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    balanced_accuracy_score, confusion_matrix
)

IMG_DIR = "data/images"
CLASS_DIRS = {
    "healthy": ["healthy_a", "healthy_b"],
    "lumpy_skin_disease": ["lumpy_a", "lumpy_b"],
    "foot_and_mouth_disease": ["foot_and_mouth"],
}
SIZE = 32
SEED = 42
np.random.seed(SEED)


def load_image(path):
    img = Image.open(path).convert("RGB").resize((SIZE, SIZE))
    arr = np.asarray(img).astype(np.float32) / 255.0  # H,W,3
    return arr.transpose(2, 0, 1)  # 3,H,W


classes = sorted(CLASS_DIRS.keys())
class_index = {c: i for i, c in enumerate(classes)}

paths, labels = [], []
for label, dirs in CLASS_DIRS.items():
    for d in dirs:
        full = os.path.join(IMG_DIR, d)
        if not os.path.isdir(full):
            continue
        for fname in os.listdir(full):
            paths.append(os.path.join(full, fname))
            labels.append(class_index[label])

paths = np.array(paths)
labels = np.array(labels)
print(f"Total images found: {len(paths)}  class_index={class_index}")

train_p, test_p, train_y, test_y = train_test_split(
    paths, labels, test_size=0.15, random_state=SEED, stratify=labels
)
# small validation slice from train for monitoring only
train_p, val_p, train_y, val_y = train_test_split(
    train_p, train_y, test_size=0.1, random_state=SEED, stratify=train_y
)
print(f"train={len(train_p)} val={len(val_p)} test={len(test_p)}")


def load_batch(paths_subset):
    imgs = []
    ok_idx = []
    for i, p in enumerate(paths_subset):
        try:
            imgs.append(load_image(p))
            ok_idx.append(i)
        except Exception as e:
            print("skip", p, e)
    return np.stack(imgs), np.array(ok_idx)


print("Loading all images into memory (32x32, real data)...")
Xtr, ok = load_batch(train_p); ytr = train_y[ok]
Xval, ok = load_batch(val_p); yval = val_y[ok]
Xte, ok = load_batch(test_p); yte = test_y[ok]
print(f"Loaded: train={Xtr.shape} val={Xval.shape} test={Xte.shape}")

n_classes = len(classes)
net = SimpleCNN(n_classes)

EPOCHS = 12
BATCH = 32
LR = 0.001
n = len(Xtr)

for epoch in range(1, EPOCHS + 1):
    perm = np.random.permutation(n)
    Xtr_shuf, ytr_shuf = Xtr[perm], ytr[perm]
    total_loss = 0.0
    for i in range(0, n, BATCH):
        xb = Xtr_shuf[i:i + BATCH]
        yb = ytr_shuf[i:i + BATCH]
        y_oh = np.eye(n_classes)[yb]
        probs = net.forward(xb)
        loss = -np.sum(y_oh * np.log(probs + 1e-9)) / len(xb)
        total_loss += loss * len(xb)
        net.backward(probs, y_oh, LR)
    avg_loss = total_loss / n

    val_probs = net.forward(Xval)
    val_pred = val_probs.argmax(axis=1)
    val_acc = accuracy_score(yval, val_pred)
    print(f"epoch {epoch}/{EPOCHS}  train_loss={avg_loss:.4f}  val_acc={val_acc:.3f}")

# ---- Final honest evaluation on held-out test set ----
test_probs = net.forward(Xte)
test_pred = test_probs.argmax(axis=1)

acc = float(accuracy_score(yte, test_pred))
f1_macro = float(f1_score(yte, test_pred, average="macro", zero_division=0))
f1_weighted = float(f1_score(yte, test_pred, average="weighted", zero_division=0))
precision_macro = float(precision_score(yte, test_pred, average="macro", zero_division=0))
recall_macro = float(recall_score(yte, test_pred, average="macro", zero_division=0))
balanced_acc = float(balanced_accuracy_score(yte, test_pred))
cm = confusion_matrix(yte, test_pred).tolist()

print(f"\n[CNN TEST RESULTS] acc={acc:.3f} f1_macro={f1_macro:.3f} f1_weighted={f1_weighted:.3f} "
      f"balanced_acc={balanced_acc:.3f}")
print(f"confusion matrix (rows=true,cols=pred) labels={classes}: {cm}")

os.makedirs("models", exist_ok=True)
weights = net.export_weights()
cnn_export = {
    "type": "numpy_cnn_from_scratch",
    "architecture": "Conv(3->8,3x3)-ReLU-Pool -> Conv(8->16,3x3)-ReLU-Pool -> Dense(1024->64)-ReLU -> Dense(64->3)-Softmax",
    "input_size": SIZE,
    "classes": classes,
    "weights": weights,
    "metrics": {
        "accuracy": acc, "f1_macro": f1_macro, "f1_weighted": f1_weighted,
        "precision_macro": precision_macro, "recall_macro": recall_macro,
        "balanced_accuracy": balanced_acc,
        "confusion_matrix": cm, "confusion_matrix_labels": classes,
        "n_train": len(Xtr), "n_val": len(Xval), "n_test": len(Xte),
        "epochs": EPOCHS, "batch_size": BATCH, "lr": LR,
        "note": "Trained from scratch (no pretrained ImageNet weights -- no internet access "
                "in the training environment). Real conv/pool/dense layers, real backprop, "
                "real held-out test set. Not a MobileNetV2/ResNet transfer-learning model.",
    },
}
with open("models/cnn_model.json", "w") as f:
    json.dump(cnn_export, f)
print("Saved models/cnn_model.json")
