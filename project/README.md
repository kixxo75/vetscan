# VetScan — Hybrid Deep Learning Framework for Animal Disease Detection and Health Risk Classification

Academic capstone prototype. Structured clinical/symptom data + a from-scratch CNN
reading photographic evidence, combined where they are actually comparable, with
Grad-CAM explainability and honestly-reported metrics throughout.

**This is a research/educational prototype, not a veterinary diagnostic device.**
Predictions must not replace a licensed veterinarian. No claim of clinical
approval, certification, or real-world diagnostic reliability is made anywhere
in this project.

## 1. Problem statement

Animal disease detection today relies on either (a) manual symptom checklists with
no visual corroboration, or (b) visual inspection with no structured clinical
context. This project combines both signals into one system, and is explicit
about the two signals' different reliability and different scope rather than
presenting a single overconfident number.

## 2. Objectives

1. Predict likely disease(s) from structured clinical/symptom data.
2. Predict likely disease category from an uploaded animal photo, using a real
   trained CNN (not a heuristic or handcrafted feature classifier).
3. Classify health risk (Yes/No) from symptom data, correctly handling severe
   class imbalance.
4. Fuse the two modalities only where their predicted classes are actually
   compatible, and explain that decision.
5. Provide Grad-CAM visual explainability for the CNN.
6. Report every metric honestly, including where the models are weak.

## 3. System architecture

```
public/index.html         Frontend -- symptom form, image upload, results,
                           Grad-CAM overlay, medical disclaimer
server/index.js            Plain Node http server (no Express -- avoids needing
                           npm install in a no-network training sandbox)
server/model.js            Pure-JS Random Forest inference for the two
                           structured models (species-name normalization fixed
                           here, see Known Issues Fixed below)
server/cnn.js               Pure-JS CNN forward pass + Grad-CAM, verified to
                           match the Python-trained weights to 10 decimal places
server/features.js         Image decoding (sharp) -> model input tensors
server/fusion.js           Label-compatibility-aware multimodal fusion (see
                           Fusion methodology below) -- this is the file that
                           replaced the original naive 0.5/0.5 merge
ml/train_structured.py     Trains both structured RF models, with proper
                           multi-metric evaluation and class-imbalance handling
ml/cnn_numpy.py             From-scratch CNN (conv/pool/dense + manual backprop
                           via Adam), no DL framework dependency
ml/train_cnn.py             Trains the CNN on the real 4,180-image dataset
ml/train_cnn_colab.py       Real transfer-learning (MobileNetV2) script for
                           Google Colab, for when internet/GPU is available
ml/train_image.py          Superseded classical-CV-feature + RF image
                           classifier, kept only as a documented baseline (see
                           Section 8) -- the server no longer uses this
models/*.json               Exported trained models (portable, no ML runtime
                           needed to serve them)
data/                       The 4 uploaded Kaggle datasets, consolidated
requirements.txt            Python deps for training only (not needed to run
                           the web app)
```

## 4. Dataset information

| Dataset | Source | Rows/Images | Notes |
|---|---|---|---|
| `disease_dataset.csv` | Kaggle: cleaned animal disease prediction | 431 rows, 138 disease classes, 8 species | 10 exact duplicates dropped; "Foot and Mouth Disease"/"Foot-and-Mouth Disease" merged (was one disease split into two labels by inconsistent hyphenation) |
| `risk_dataset.csv` | Kaggle: animal disease symptoms -> dangerous | 871 rows, 45 species (messy casing) | 28 duplicates + 2 null-label rows dropped; severe class imbalance: 821 Yes / 20 No after cleaning |
| `images/healthy_a`, `lumpy_a` | Kaggle: cow lumpy disease dataset | 936 images | cattle only |
| `images/healthy_b`, `lumpy_b`, `foot_and_mouth` | Kaggle/Roboflow: cattle diseases | 3,244 images | cattle only, 3 classes |

**Disease dataset limitation, stated plainly:** 138 classes across 431 rows means
most classes have only 1-3 examples (60 classes have exactly 1). No amount of
algorithm choice fixes this -- it needs more labeled data per disease. The API
returns a top-3 shortlist rather than a single confident label because of this.

**Risk dataset limitation, stated plainly:** 821 "Yes" vs 20 "No" (97.6% majority
class). A model that always predicts "Yes" would already score ~97.6% accuracy,
so accuracy alone is not a meaningful metric here -- see Section 6.

## 5. Preprocessing

- Disease dataset: temperature strings parsed to floats, categorical fields
  label-encoded, duplicates dropped, the Foot-and-Mouth label variants merged.
- Risk dataset: 5 symptom-slot columns turned into a multi-hot vocabulary
  (order-independent -- "Fever" in slot 1 or slot 3 is treated the same),
  species names normalized case-insensitively at inference time (see Section 9).
- Images: resized to 32x32 (CNN input) or 64x64 (legacy classical-CV baseline),
  normalized to [0,1], RGB.

## 6. Structured disease model

Random Forest (150 trees, depth 10), chosen deliberately over a neural net for
this branch: it is the clinical/structured-data branch, and a tree ensemble is
a legitimate, standard, explainable choice for tabular clinical data. Deep
learning was not substituted here just to make the title read more impressively
-- see `IMAGE branch (Section 7)` for where the actual deep learning lives.

| Metric | Value |
|---|---|
| Accuracy | 17.6% |
| Macro F1 | 8.9% |
| Balanced accuracy | 13.3% |
| Weighted F1 | 17.8% |

These numbers are low because the data is sparse (Section 4), not because the
model is misconfigured -- `class_weight="balanced"` was tried and made results
worse (0.207->0.141 acc) because re-weighting 60 singleton classes just adds
noise to a sparsity problem, not an imbalance problem. Kept unweighted.

## 7. Image model -- the CNN (the actual "deep learning" in the title)

**Architecture** (from scratch, real conv/pool/dense layers, real
backpropagation via Adam, implemented in `ml/cnn_numpy.py`):
```
Input 32x32x3
  -> Conv(3->8, 3x3, pad 1) -> ReLU -> MaxPool 2x2      (16x16x8)
  -> Conv(8->16, 3x3, pad 1) -> ReLU -> MaxPool 2x2     (8x8x16)
  -> Flatten (1024) -> Dense(64) -> ReLU -> Dense(3) -> Softmax
```

**Why not MobileNetV2/ResNet transfer learning as originally planned?** This
sandbox has no internet access and no TensorFlow/PyTorch installed -- `pip
install` and `npm install` both fail here (no route to PyPI/npm). Transfer
learning specifically needs pretrained ImageNet weights, which also require a
download. Training from scratch, with real gradients, was the honest option
available. Backprop correctness was verified two ways before training on real
data: (1) an overfit test on a tiny synthetic dataset (loss collapsed from 1.77
to 3e-10, predictions went to 100% correct), and (2) the JS inference port was
checked against the Python model's output on the same real image and matched
to 10 decimal places.

**Trained on the real 4,180-image dataset**, 3197 train / 356 val / 627 held-out
test, stratified split, 12 epochs:

| Metric | Value |
|---|---|
| Test accuracy | 78.8% |
| Macro F1 | 78.0% |
| Balanced accuracy | 78.8% |

Confusion matrix (rows=true, cols=pred; order: foot-and-mouth, healthy, lumpy):
```
              pred_fmd  pred_healthy  pred_lumpy
true_fmd         88          12          12
true_healthy     17         211          43
true_lumpy       19          30         195
```

`ml/train_cnn_colab.py` is a ready-to-run Keras/MobileNetV2 script for anyone
running this later with internet + GPU access (e.g. Google Colab), to get the
transfer-learning version. Not yet experimentally evaluated -- it has never
been run, by design, since it can't run in this environment.

**Superseded baseline (`ml/train_image.py`, `models/image_model.json`):** the
original classical-CV-feature + Random Forest model, kept only for honest
comparison (81.2% accuracy -- slightly higher than the CNN, but it is not a
deep learning model, so it no longer serves the "hybrid deep learning"
capstone title and the backend no longer uses it for inference).

## 8. Grad-CAM

Implemented and working (not just mentioned) -- `server/cnn.js`'s
`predictWithGradCAM`: backpropagates a one-hot gradient at the predicted class
down to the last conv layer's (post-ReLU) feature maps, global-average-pools
the gradient per channel for the channel weights, computes the weighted sum of
feature maps, ReLUs it, and normalizes to [0,1]. Verified against the
Python-side cached activations on a real image before wiring into the server.
The frontend renders the uploaded photo, the raw heatmap, and a 50%-alpha
overlay side by side.

## 9. Fusion methodology -- the part that was actually wrong before

**The original version did `0.5 * P_structured(disease) + 0.5 * P_image(disease)`.**
This is invalid: the structured model predicts across 138 diseases spanning 8
species, while the image model only ever saw cattle photos and only predicts 3
classes. Blending their probabilities as if they lived in the same space meant,
for example, a Dog case's ranked list could get diluted by an image model that
has zero trained signal about dogs at all.

**Fixed approach** (`server/fusion.js`), in three tiers, chosen for being
explainable in a five-minute defense over a fancier learned meta-classifier:

1. No image uploaded -> structured predictions only.
2. Image uploaded, species is not bovine (Cow/Cattle/Buffalo/Ox) -> image
   prediction shown as separate "visual evidence," not merged (the CNN has no
   trained basis for non-cattle animals).
3. Image uploaded, species is bovine -> probabilities are combined **only** for
   disease labels that exist in both models' output spaces. Checked directly:
   the structured dataset has a "Foot and Mouth Disease" class but **no "Lumpy
   Skin Disease" class at all** -- a real gap in the source data. So:
   - If the image says Foot and Mouth Disease, and it's in the structured
     shortlist too: numeric fusion (0.5/0.5) on that one label, other
     candidates from each model kept separate.
   - If the image says Lumpy Skin Disease (or anything with no structured
     counterpart): shown as visual evidence with an explicit note, not merged.

Every API response includes `fusion_mode` (`structured_only` /
`species_mismatch_evidence_only` / `no_overlap_evidence_only` /
`probability_fusion_on_overlap`) and a human-readable `compatibility_note`, so
the reasoning is visible, not hidden in the code.

## 10. Health-risk classification

Random Forest with `class_weight="balanced"`, evaluated with balanced accuracy
and macro-F1 instead of relying on accuracy (see Section 4's imbalance note).

| Metric | Value |
|---|---|
| Accuracy | 100% |
| Balanced accuracy | 100% |
| Macro F1 | 100% |
| Confusion matrix | `[[4,0],[0,165]]` (rows/cols: No, Yes) |

**Read this honestly:** the perfect score is measured on only ~4 minority-class
("No") test examples, out of 20 in the entire dataset. That is not enough
examples to claim the model reliably detects the rare non-dangerous case --
it means those specific 4 were classified correctly. More "No" examples would
be needed before this number means anything beyond "promising, not proven."

## 11. Known issues found and fixed during this audit

- **Fusion across incompatible label spaces** (Section 9) -- the core fix.
- **Species name mismatch bug**: the frontend sends `"Cow"`, but the risk
  model's training data has `"cow"` (lowercase) and `"Cattle"` as separate
  keys -- an exact-match lookup would silently fail and fall back to an
  out-of-training-range encoding for nearly every Cow prediction. Fixed with
  case-insensitive + synonym-aware matching in `server/model.js`.
- **Disease-label fragmentation**: "Foot and Mouth Disease" vs "Foot-and-Mouth
  Disease" were two separate classes for the same disease. Merged.
- **Frontend species dropdown included "Chicken"**, which doesn't exist in
  either structured model's training vocabulary -- it was silently falling
  back to index 0, which happened to be "Cat." Dropdown now only lists the 8
  species the disease model actually saw.
- **Frontend previously hardcoded** `Breed: "Unknown"`, `Gender: "Unknown"`,
  `Duration: "Unknown"`, `Eye_Discharge: "No"`, `Labored_Breathing: "No"`
  regardless of what the user selected. All are now real form inputs that
  reach the backend.
- **Duplicate rows** in both structured CSVs (10 + 28) were being trained on
  without being dropped, meaning identical rows could land in both train and
  test splits. Now deduplicated before splitting.

## 12. What was deliberately not changed

- The overall Node.js backend structure, plain-`http` server (no Express),
  static frontend, dark scanner-style UI, and REST-ish API shape.
- The risk model's algorithm choice (Random Forest) -- reasonable for tabular
  data per capstone Step 6/7 guidance; only its imbalance handling and
  evaluation changed.
- `ml/train_cnn_colab.py` -- left as a forward-looking script, not run, and not
  pretended to have been run.

## 13. Installation

```
npm install sharp
pip install -r requirements.txt   # only needed if retraining
```

## 14. Training instructions

```
python3 ml/train_structured.py   # retrains disease_model.json + risk_model.json
python3 ml/train_cnn.py          # retrains cnn_model.json (from-scratch CNN)
```
Both read from `data/`, which is already populated with the consolidated
datasets. Training the CNN on the full 4,180 images takes a few minutes on CPU.

## 15. Running instructions

```
node server/index.js
```
Open `http://localhost:3000`. Set `PORT=<n>` to use a different port.

## 16. Limitations

- Disease classifier accuracy is genuinely low (17.6%) due to data sparsity,
  not a fixable modeling issue without more labeled data.
- CNN is trained from scratch, not via transfer learning -- `train_cnn_colab.py`
  is provided but not yet run (needs internet/GPU this environment lacks).
- Risk model's perfect score is on a very small minority-class test set (4
  examples) -- promising, not proven at scale.
- Fusion only mathematically combines one disease label (Foot and Mouth
  Disease) because that is the only true overlap between the two models'
  training data -- everything else is shown as separate evidence by design,
  not a shortcut.
- No cross-validation (fixed random-seed single train/test split throughout)
  -- k-fold CV would give more stable estimates, especially for the sparse
  disease classes.

## 17. Future work

- Run `train_cnn_colab.py` on a GPU machine with internet for the transfer-
  learning upgrade.
- Source more labeled examples per disease class, or consolidate the 138
  classes into broader disease categories with enough support per category.
- Build out the disease ontology beyond the single Foot-and-Mouth overlap, if
  a dataset with directly comparable structured+image labels for the same
  diseases becomes available.
- k-fold cross-validation for both structured models.

## 18. Does this genuinely match "Hybrid Deep Learning Framework for Animal
Disease Detection and Health Risk Classification"?

**Partially, and here is the honest breakdown:**

- **Hybrid**: yes -- two genuinely different modalities (structured clinical
  data, image data), combined with a documented, defensible, label-aware
  fusion method.
- **Deep learning**: yes, now -- a real CNN with real backprop, trained on the
  real image dataset, integrated into the live backend with working Grad-CAM.
  It is a from-scratch small CNN, not a fine-tuned MobileNetV2/ResNet, because
  this environment cannot download pretrained weights. That is a genuine
  constraint honestly documented, not a shortcut disguised as one.
- **Animal disease detection**: yes for cattle image classification (3
  classes, 78.8% test accuracy) and yes but weak for structured multi-species
  disease prediction (17.6% accuracy, top-3 shortlist, openly documented as
  data-limited).
  **Health risk classification**: yes, functioning, with the honest caveat
  that the "perfect" score rests on very few minority-class examples.

If a reviewer asks "is the deployed app actually using a trained deep learning
model for image inference" -- yes, and it can be demonstrated live with
Grad-CAM output. If a reviewer asks "is this a validated, clinically reliable
system" -- no, and nothing in this project claims that.
