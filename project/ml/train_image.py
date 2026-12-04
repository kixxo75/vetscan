"""
Trains the image-branch classifier on the real cattle image datasets.

Constraint: this sandbox has no TensorFlow/PyTorch and no internet to install them,
so a true CNN can't be trained here. Instead this extracts classical, well-established
computer-vision features (color histograms + edge/texture stats) per image and trains
a Random Forest on top -- a legitimate lightweight substitute, exported the same way
as the structured models so Node.js can run inference with zero Python dependencies.

A proper CNN training script (Keras, for Google Colab) is provided separately in
ml/train_cnn_colab.py -- run that when you want the real CNN + Grad-CAM version the
methodology describes, then swap its exported model in.
"""
import json
import os
import numpy as np
from PIL import Image, ImageFilter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

IMG_DIR = "data/images"
CLASS_DIRS = {
    "healthy": ["healthy_a", "healthy_b"],
    "lumpy_skin_disease": ["lumpy_a", "lumpy_b"],
    "foot_and_mouth_disease": ["foot_and_mouth"],
}
SIZE = (64, 64)


def extract_features(path):
    img = Image.open(path).convert("RGB").resize(SIZE)
    arr = np.asarray(img).astype(np.float32) / 255.0

    # Color histogram features (per channel, coarse bins)
    hist_feats = []
    for ch in range(3):
        hist, _ = np.histogram(arr[:, :, ch], bins=8, range=(0, 1))
        hist_feats.extend((hist / hist.sum()).tolist())

    # Basic color stats
    mean_rgb = arr.reshape(-1, 3).mean(axis=0).tolist()
    std_rgb = arr.reshape(-1, 3).std(axis=0).tolist()

    # Edge / texture energy via simple gradient filter (proxy for lesion/roughness)
    gray = np.asarray(img.convert("L")).astype(np.float32) / 255.0
    edges = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).filter(ImageFilter.FIND_EDGES)).astype(np.float32) / 255.0
    edge_mean = float(edges.mean())
    edge_std = float(edges.std())

    # Coarse 4x4 grid brightness (spatial layout signal)
    grid_feats = []
    gh, gw = gray.shape[0] // 4, gray.shape[1] // 4
    for i in range(4):
        for j in range(4):
            block = gray[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw]
            grid_feats.append(float(block.mean()))

    return hist_feats + mean_rgb + std_rgb + [edge_mean, edge_std] + grid_feats


feature_names = (
    [f"hist_r_{i}" for i in range(8)] + [f"hist_g_{i}" for i in range(8)] + [f"hist_b_{i}" for i in range(8)]
    + ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b", "edge_mean", "edge_std"]
    + [f"grid_{i}" for i in range(16)]
)

X, y, paths = [], [], []
for label, dirs in CLASS_DIRS.items():
    for d in dirs:
        full = os.path.join(IMG_DIR, d)
        if not os.path.isdir(full):
            continue
        for fname in os.listdir(full):
            fpath = os.path.join(full, fname)
            try:
                feats = extract_features(fpath)
            except Exception:
                continue
            X.append(feats)
            y.append(label)
            paths.append(fpath)

X = np.array(X)
print(f"Extracted features for {len(X)} images across classes: {set(y)}")

classes = sorted(set(y))
class_index = {c: i for i, c in enumerate(classes)}
y_idx = np.array([class_index[c] for c in y])

Xtr, Xte, ytr, yte = train_test_split(X, y_idx, test_size=0.2, random_state=42, stratify=y_idx)
clf = RandomForestClassifier(n_estimators=200, max_depth=14, random_state=42, class_weight="balanced")
clf.fit(Xtr, ytr)
pred = clf.predict(Xte)
acc = accuracy_score(yte, pred)
f1 = f1_score(yte, pred, average="weighted")
print(f"[image] accuracy={acc:.3f} f1={f1:.3f} n_train={len(Xtr)} n_test={len(Xte)}")

feat_importance = {n: float(v) for n, v in zip(feature_names, clf.feature_importances_)}


def tree_to_dict(tree, names):
    t = tree.tree_
    def node(i):
        if t.feature[i] == -2:
            vals = t.value[i][0]
            return {"leaf": True, "class": int(vals.argmax())}
        return {
            "leaf": False,
            "feature": names[t.feature[i]],
            "threshold": float(t.threshold[i]),
            "left": node(t.children_left[i]),
            "right": node(t.children_right[i]),
        }
    return node(0)


trees_json = [tree_to_dict(est, feature_names) for est in clf.estimators_[:50]]

image_model = {
    "type": "random_forest_json_image_cv",
    "size": SIZE,
    "feature_order": feature_names,
    "classes": classes,
    "trees": trees_json,
    "feature_importance": feat_importance,
    "metrics": {"accuracy": acc, "f1_weighted": f1, "n_train": len(Xtr), "n_test": len(Xte), "n_total": len(X)},
    "note": "Classical CV feature RF standing in for the CNN branch (offline-trainable). Swap in ml/train_cnn_colab.py output for the true CNN + Grad-CAM version.",
}
with open("models/image_model.json", "w") as f:
    json.dump(image_model, f)
