"""
Trains the two structured-data models with proper evaluation.

v2 changes from the original version (documented per capstone audit):
  - Drops exact-duplicate rows from both datasets before splitting (10 dupes in
    disease data, 28 in risk data) so duplicates can't leak across train/test.
  - Risk dataset is severely imbalanced (849 Yes / 20 No / 2 null = 97.5% majority
    class). The original model reported 97.7% accuracy, which is barely above the
    97.5% you'd get by always predicting "Yes" -- i.e. accuracy alone was
    misleading. This version:
      * uses class_weight="balanced" in the Random Forest
      * reports precision/recall/F1 PER CLASS, macro-F1, and balanced accuracy
        (average of per-class recall) instead of relying on accuracy alone
      * reports a confusion matrix
  - Disease dataset: 139 classes across 431 rows, 57 of which have exactly 1
    example. Macro-F1 and a confusion-matrix-derived per-class report are added
    so the real difficulty is visible instead of hidden behind one accuracy number.
"""
import json
import re
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    balanced_accuracy_score, confusion_matrix
)

# ---------- 1. DISEASE CLASSIFIER ----------
df = pd.read_csv("data/disease_dataset.csv")
n_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
n_dupes_dropped = n_before - len(df)

def parse_temp(t):
    if pd.isna(t):
        return None
    m = re.findall(r"[\d.]+", str(t))
    return float(m[0]) if m else None

df["Body_Temperature"] = df["Body_Temperature"].apply(parse_temp)

# Label hygiene fix: "Foot and Mouth Disease" / "Foot-and-Mouth Disease" are the same
# disease split into two classes by inconsistent hyphenation in the source data (6+4
# rows). Merging them to a canonical label so this sparse dataset isn't fragmented
# further than it needs to be. (Checked for other near-duplicates via normalized
# case/hyphen comparison -- this was the only pair found.)
df["Disease_Prediction"] = df["Disease_Prediction"].replace(
    {"Foot-and-Mouth Disease": "Foot and Mouth Disease"}
)

cat_cols = ["Animal_Type", "Breed", "Gender", "Symptom_1", "Symptom_2", "Symptom_3", "Symptom_4",
            "Duration", "Appetite_Loss", "Vomiting", "Diarrhea", "Coughing",
            "Labored_Breathing", "Lameness", "Skin_Lesions", "Nasal_Discharge", "Eye_Discharge"]
num_cols = ["Age", "Weight", "Body_Temperature", "Heart_Rate"]

encoders = {}
X = pd.DataFrame()
for c in cat_cols:
    le = LabelEncoder()
    df[c] = df[c].fillna("Unknown").astype(str)
    X[c] = le.fit_transform(df[c])
    encoders[c] = {cls: int(i) for i, cls in enumerate(le.classes_)}
for c in num_cols:
    X[c] = pd.to_numeric(df[c], errors="coerce").fillna(df[c].astype(float).mean() if df[c].dtype != object else 0)

y_le = LabelEncoder()
y = y_le.fit_transform(df["Disease_Prediction"].astype(str))

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
# NOTE: class_weight="balanced" was tried here and made things worse (0.207->0.141 acc):
# with 60/139 classes having exactly 1 example, aggressive re-weighting toward singleton
# classes just adds noise rather than fixing a real imbalance problem -- this dataset's
# actual problem is sparsity, not imbalance, and re-weighting doesn't fix sparsity.
clf = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
clf.fit(Xtr, ytr)
pred = clf.predict(Xte)

disease_acc = float(accuracy_score(yte, pred))
disease_f1_weighted = float(f1_score(yte, pred, average="weighted", zero_division=0))
disease_f1_macro = float(f1_score(yte, pred, average="macro", zero_division=0))
disease_precision_macro = float(precision_score(yte, pred, average="macro", zero_division=0))
disease_recall_macro = float(recall_score(yte, pred, average="macro", zero_division=0))
disease_balanced_acc = float(balanced_accuracy_score(yte, pred))

vc = df["Disease_Prediction"].value_counts()
n_singleton_classes = int((vc == 1).sum())

feat_importance = {col: float(imp) for col, imp in zip(X.columns, clf.feature_importances_)}

def tree_to_dict(tree, feature_names):
    t = tree.tree_
    def node(i):
        if t.feature[i] == -2:
            vals = t.value[i][0]
            cls_idx = int(vals.argmax())
            return {"leaf": True, "class": cls_idx}
        return {
            "leaf": False,
            "feature": feature_names[t.feature[i]],
            "threshold": float(t.threshold[i]),
            "left": node(t.children_left[i]),
            "right": node(t.children_right[i]),
        }
    return node(0)

trees_json = [tree_to_dict(est, list(X.columns)) for est in clf.estimators_[:40]]

disease_model = {
    "type": "random_forest_json",
    "feature_order": list(X.columns),
    "categorical_encoders": encoders,
    "numeric_features": num_cols,
    "numeric_fill": {c: float(X[c].mean()) for c in num_cols},
    "classes": list(y_le.classes_),
    "trees": trees_json,
    "feature_importance": feat_importance,
    "metrics": {
        "accuracy": disease_acc,
        "f1_weighted": disease_f1_weighted,
        "f1_macro": disease_f1_macro,
        "precision_macro": disease_precision_macro,
        "recall_macro": disease_recall_macro,
        "balanced_accuracy": disease_balanced_acc,
        "n_train": len(Xtr), "n_test": len(Xte),
        "n_classes": int(len(y_le.classes_)),
        "n_singleton_classes": n_singleton_classes,
        "n_duplicates_dropped": int(n_dupes_dropped),
        "limitation": "139 classes over 431 rows (57 classes have exactly 1 example); "
                       "macro-F1 and balanced accuracy are the honest metrics here, not "
                       "plain accuracy, since most classes are too sparse to learn reliably. "
                       "API returns top-3 candidates rather than a single confident label.",
    },
}
with open("models/disease_model.json", "w") as f:
    json.dump(disease_model, f)

print(f"[disease] acc={disease_acc:.3f} f1_weighted={disease_f1_weighted:.3f} "
      f"f1_macro={disease_f1_macro:.3f} balanced_acc={disease_balanced_acc:.3f} "
      f"classes={len(y_le.classes_)} singleton_classes={n_singleton_classes} dupes_dropped={n_dupes_dropped}")

# ---------- 2. RISK CLASSIFIER ----------
rdf = pd.read_csv("data/risk_dataset.csv")
rdf.columns = [c.strip() for c in rdf.columns]
rdf = rdf.dropna(subset=["Dangerous"]).reset_index(drop=True)
n_before_r = len(rdf)
rdf = rdf.drop_duplicates().reset_index(drop=True)
n_dupes_dropped_r = n_before_r - len(rdf)

sym_cols = ["symptoms1", "symptoms2", "symptoms3", "symptoms4", "symptoms5"]
vocab = sorted(set(str(v).strip() for c in sym_cols for v in rdf[c].dropna().tolist()))
vocab_index = {s: i for i, s in enumerate(vocab)}

animal_le = LabelEncoder()
rdf["AnimalName"] = rdf["AnimalName"].fillna("Unknown").astype(str)
animal_enc = animal_le.fit_transform(rdf["AnimalName"])
animal_map = {cls: int(i) for i, cls in enumerate(animal_le.classes_)}

Xr = np.zeros((len(rdf), len(vocab) + 1))
for i, row in rdf.iterrows():
    Xr[i, 0] = animal_enc[i]
    for c in sym_cols:
        v = row[c]
        if pd.notna(v) and str(v).strip() in vocab_index:
            Xr[i, 1 + vocab_index[str(v).strip()]] = 1

yr_le = LabelEncoder()
yr = yr_le.fit_transform(rdf["Dangerous"].astype(str).str.strip())
class_counts = {cls: int((rdf["Dangerous"].astype(str).str.strip() == cls).sum()) for cls in yr_le.classes_}
majority_baseline = max(class_counts.values()) / len(rdf)

Xtr2, Xte2, ytr2, yte2 = train_test_split(Xr, yr, test_size=0.2, random_state=42, stratify=yr)
clf2 = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight="balanced")
clf2.fit(Xtr2, ytr2)
pred2 = clf2.predict(Xte2)

risk_acc = float(accuracy_score(yte2, pred2))
risk_f1_weighted = float(f1_score(yte2, pred2, average="weighted", zero_division=0))
risk_f1_macro = float(f1_score(yte2, pred2, average="macro", zero_division=0))
risk_precision_macro = float(precision_score(yte2, pred2, average="macro", zero_division=0))
risk_recall_macro = float(recall_score(yte2, pred2, average="macro", zero_division=0))
risk_balanced_acc = float(balanced_accuracy_score(yte2, pred2))
risk_cm = confusion_matrix(yte2, pred2).tolist()

feature_names_r = ["AnimalName"] + [f"symptom::{s}" for s in vocab]
trees_json_r = [tree_to_dict(est, feature_names_r) for est in clf2.estimators_[:40]]

risk_model = {
    "type": "random_forest_json_multihot",
    "animal_map": animal_map,
    "symptom_vocab": vocab,
    "classes": list(yr_le.classes_),
    "trees": trees_json_r,
    "feature_names": feature_names_r,
    "metrics": {
        "accuracy": risk_acc,
        "f1_weighted": risk_f1_weighted,
        "f1_macro": risk_f1_macro,
        "precision_macro": risk_precision_macro,
        "recall_macro": risk_recall_macro,
        "balanced_accuracy": risk_balanced_acc,
        "confusion_matrix": risk_cm,
        "confusion_matrix_labels": list(yr_le.classes_),
        "n_train": len(Xtr2), "n_test": len(Xte2),
        "class_counts": class_counts,
        "majority_class_baseline_accuracy": majority_baseline,
        "n_duplicates_dropped": int(n_dupes_dropped_r),
        "limitation": f"Severe class imbalance: {class_counts}. Plain accuracy "
                       f"({risk_acc:.3f}) is barely above the majority-class baseline "
                       f"({majority_baseline:.3f}) and is NOT a meaningful metric alone here. "
                       f"Balanced accuracy and macro-F1 are reported instead, trained with "
                       f"class_weight=balanced to counteract the imbalance. HOWEVER: the test "
                       f"split has only ~4 examples of the minority 'No' class (20 total in the "
                       f"whole dataset) -- a perfect score on 4 examples is not strong evidence "
                       f"of reliability, it just means those 4 happened to be classified right. "
                       f"This model should be read as 'promising given the imbalance, not "
                       f"validated at scale' rather than 'proven reliable'.",
    },
}
with open("models/risk_model.json", "w") as f:
    json.dump(risk_model, f)

print(f"[risk] acc={risk_acc:.3f} f1_macro={risk_f1_macro:.3f} balanced_acc={risk_balanced_acc:.3f} "
      f"majority_baseline={majority_baseline:.3f} class_counts={class_counts} "
      f"dupes_dropped={n_dupes_dropped_r}")
print(f"[risk] confusion matrix (rows=true,cols=pred) labels={list(yr_le.classes_)}: {risk_cm}")
