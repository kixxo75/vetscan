// VetScan Phase 5 -- label-compatible, explainable evidence combination.
//
// DEFENSE SUMMARY (five-minute version)
//   1. Each model produces its own evidence: the structured Random Forest gives
//      a shortlist of disease candidates (vote fractions), MobileNetV2 gives
//      class probabilities for cattle images, and a separate risk model gives
//      a Yes/No risk classification.
//   2. We check compatibility: is the animal bovine (the only species the image
//      model was trained on), and does an image class mean the same disease
//      concept as a structured class?
//   3. ONLY overlapping disease concepts are mathematically fused. Today that is
//      exactly one concept: Foot and Mouth Disease (FMD).
//   4. Everything else stays separate, labelled "visual evidence": Lumpy Skin
//      Disease (no structured counterpart), "healthy appearance" (an image
//      appearance class, not a disease), and any image shown for a non-bovine
//      animal (out of the image model's training domain).
//   5. Risk classification is a different task and is never added to, or
//      averaged with, disease confidence.
//
// WHY THE ORIGINAL 0.5/0.5 OVER ALL CLASSES WAS WRONG: the two models do not
// share a label space, so averaging "P(structured class)" with "P(image class)"
// across different classes has no meaning. The fix is to fuse only where a label
// means the same thing in both models.
//
// WHAT THE NUMBERS ARE (and are not):
//   * structured confidence = fraction of the 40 forest trees voting for the
//     class. It is a vote share, NOT a calibrated probability.
//   * image confidence = MobileNetV2 softmax output. Softmax tends to be
//     over-confident; it is also not calibrated.
//   * fused confidence (FMD only) = W_STRUCTURED * S + W_IMAGE * I, with both
//     inputs in [0,1] and weights summing to 1, so the result is in [0,1].
//     It is an evidence score for ranking/explanation, not a calibrated
//     probability. Unrelated candidates are never renormalised to sum to 1.
//
// WEIGHTING: Equal weighting was selected as a simple interpretable
// evidence-fusion strategy because no independently trained calibration dataset
// was available. No meta-classifier is trained for the same reason. Consequence
// worth knowing: when the image model assigns FMD a very low probability, the
// fused FMD value is roughly half of the structured vote share -- the image
// evidence pulls the score down, which is the intended behaviour of averaging.

const BOVINE_ALIASES = new Set([
  "cow", "cattle", "buffalo", "ox", "bull", "calf",
  // plural / alternate spellings (additive; originals unchanged)
  "cows", "bulls", "calves", "oxen", "buffaloes",
]);

const IMAGE_TO_DISEASE_LABEL = {
  lumpy_skin_disease: "Lumpy Skin Disease",
  foot_and_mouth_disease: "Foot and Mouth Disease",
  healthy: "No disease detected (healthy appearance)",
};

// Fusion weights. Equal weighting: see WEIGHTING note above.
const FUSION_WEIGHTS = Object.freeze({ structured: 0.5, image: 0.5 });

// Number of structured candidates the API reports; only reported candidates
// are eligible for fusion (a 1-vote-of-40 tail class is noise, not evidence).
const STRUCTURED_TOP_K = 3;

// The ONLY disease concepts present in both label spaces.
// structured_label is compared after normalisation (case/punctuation-insensitive).
const OVERLAPPING_CONCEPTS = [
  {
    concept: "foot_and_mouth_disease",
    structured_label: "Foot and Mouth Disease",
    image_label: "foot_and_mouth_disease",
    display: "Foot and Mouth Disease",
  },
];

const RISK_NOTE =
  "Risk classification is a separate predictive task (animal + symptoms -> risk Yes/No). " +
  "It is shown alongside the disease evidence and is not combined with disease confidence.";

const HEALTHY_NOTE =
  "Healthy appearance according to the image model. This is not a clinical statement that no " +
  "disease exists, and it does not set any structured disease probability to zero.";

const LSD_NOTE =
  "Lumpy Skin Disease has no counterpart in the structured disease model, so it is shown as " +
  "visual evidence only and is not numerically fused.";

const IMAGE_SCOPE_NOTE =
  "The image model is trained on cattle images only (FMD / Healthy / LSD).";

function normLabel(s) {
  return String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, "");
}

function isBovine(animalType) {
  return BOVINE_ALIASES.has(String(animalType || "").trim().toLowerCase());
}

// Clamp to a finite number in [0,1]; anything non-finite becomes null.
function safeProb(x) {
  const n = Number(x);
  if (!Number.isFinite(n)) return null;
  return Math.min(1, Math.max(0, n));
}

function round4(x) {
  return Number(x.toFixed(4));
}

function cleanStructured(diseasePreds) {
  return (diseasePreds || [])
    .map((d) => ({ disease: d.disease, confidence: safeProb(d.confidence) }))
    .filter((d) => d.confidence !== null);
}

function cleanImage(imagePreds) {
  return (imagePreds || [])
    .map((p) => ({ label: p.label, confidence: safeProb(p.confidence) }))
    .filter((p) => p.confidence !== null);
}

function sortDesc(rows) {
  // stable: ties keep original (structured-model) order
  return rows
    .map((r, i) => ({ r, i }))
    .sort((a, b) => b.r.confidence - a.r.confidence || a.i - b.i)
    .map((x) => x.r);
}

// distribution (optional): full structured vote distribution, used only to
// REPORT where an overlapping label ranked when it was not in the top-k.
function describeStructuredSupport(distribution, structuredLabel) {
  if (!Array.isArray(distribution)) return null;
  const target = normLabel(structuredLabel);
  const idx = distribution.findIndex((d) => normLabel(d.disease) === target);
  if (idx < 0) return { rank: null, vote_share: 0 };
  return { rank: idx + 1, vote_share: safeProb(distribution[idx].confidence) ?? 0 };
}

function fuse(animalType, diseasePreds, imagePreds, structuredDistribution = null) {
  const bovine = isBovine(animalType);
  const structured = cleanStructured(diseasePreds).slice(0, STRUCTURED_TOP_K);
  const image = cleanImage(imagePreds);

  const result = {
    fusion_mode: null,
    fused_diagnosis: [],
    visual_evidence: [],
    compatibility_note: null,
    fusion_method: null,
    fusion_weights: null,
    risk_note: RISK_NOTE,
    image_model_scope: IMAGE_SCOPE_NOTE,
  };

  const structuredRows = structured.map((d) => ({
    disease: d.disease,
    confidence: d.confidence,
    evidence_type: "structured_only",
  }));

  // ---- Case 1: no image supplied -------------------------------------------
  if (image.length === 0) {
    result.fusion_mode = "structured_only";
    result.fused_diagnosis = structuredRows;
    return result;
  }

  // ---- Case 2: non-bovine animal -> image is out of domain -----------------
  if (!bovine) {
    result.fusion_mode = "species_mismatch_evidence_only";
    result.compatibility_note =
      `The image model was trained only on cattle photos. "${animalType}" isn't a bovine species, ` +
      "so the image prediction is shown as separate reference evidence, not combined into the disease probabilities. " +
      "The image model is not applicable to this species.";
    result.fused_diagnosis = structuredRows;
    result.visual_evidence = image.map((p) => ({
      label: IMAGE_TO_DISEASE_LABEL[p.label] || p.label,
      confidence: p.confidence,
      applicable: false,
      role: "not_applicable_species",
      note: "Out-of-domain for this species (cattle-trained image model); not fused.",
    }));
    return result;
  }

  // ---- Case 3: bovine animal -> fuse overlapping concepts only -------------
  const fusedRows = [];
  const fusedStructuredLabels = new Set();
  const conceptStatus = {}; // image_label -> { fused, support }

  for (const c of OVERLAPPING_CONCEPTS) {
    const sRow = structured.find((d) => normLabel(d.disease) === normLabel(c.structured_label));
    const iRow = image.find((p) => p.label === c.image_label);
    const support = describeStructuredSupport(structuredDistribution, c.structured_label);

    if (sRow && iRow) {
      const S = sRow.confidence;
      const I = iRow.confidence;
      const fused = FUSION_WEIGHTS.structured * S + FUSION_WEIGHTS.image * I;
      const fusedVal = Number.isFinite(fused) ? Math.min(1, Math.max(0, fused)) : 0;
      let interpretation =
        "Both models can name this disease, so their scores are averaged.";
      if (I < 0.05 && S >= 0.05) {
        interpretation +=
          " The image model gave this disease a very low probability, which lowers the fused value.";
      } else if (I >= 0.5 && S >= 0.05) {
        interpretation += " Both sources support this disease.";
      }
      fusedRows.push({
        disease: c.display,
        confidence: round4(fusedVal),
        evidence_type: "fused",
        structured_confidence: S,
        image_confidence: I,
        fusion_rule: `${FUSION_WEIGHTS.structured}*structured + ${FUSION_WEIGHTS.image}*image`,
        interpretation,
      });
      fusedStructuredLabels.add(normLabel(sRow.disease));
      conceptStatus[c.image_label] = { fused: true, support };
    } else {
      conceptStatus[c.image_label] = { fused: false, support };
    }
  }

  const remainingStructured = structuredRows.filter(
    (r) => !fusedStructuredLabels.has(normLabel(r.disease))
  );

  const anyFused = fusedRows.length > 0;
  result.fusion_mode = anyFused ? "probability_fusion_on_overlap" : "no_overlap_evidence_only";

  if (anyFused) {
    result.fusion_method = "equal_weight_average_on_overlapping_labels";
    result.fusion_weights = { ...FUSION_WEIGHTS };
    result.compatibility_note =
      'Bovine case: scores were combined only for "Foot and Mouth Disease" (the one disease both models ' +
      "can predict) using an equal-weight average. Other structured candidates and the image model's other " +
      "classes are kept separate. Fused values average two sources while structured-only values come from one " +
      "source, so confidences across row types are indicative, not directly comparable.";
  } else {
    const fmd = conceptStatus["foot_and_mouth_disease"];
    let why =
      "Bovine case, but no disease label is shared between the structured model's top candidates and the image " +
      "model's classes for this case, so nothing was merged. ";
    if (fmd && fmd.support) {
      why += fmd.support.rank
        ? `(Foot and Mouth Disease received a ${fmd.support.vote_share} structured vote share, ranked #${fmd.support.rank}, ` +
          `outside the top ${STRUCTURED_TOP_K} reported candidates.) `
        : "(Foot and Mouth Disease received no structured votes in this case.) ";
    }
    why +=
      "The image prediction is shown as separate visual evidence; Lumpy Skin Disease has no counterpart in the " +
      "structured dataset at all.";
    result.compatibility_note = why;
  }

  result.fused_diagnosis = sortDesc([...fusedRows, ...remainingStructured]).slice(0, 5);

  result.visual_evidence = image.map((p) => {
    const label = IMAGE_TO_DISEASE_LABEL[p.label] || p.label;
    let role;
    let note;
    if (p.label === "healthy") {
      role = "appearance_class";
      note = HEALTHY_NOTE;
    } else if (p.label === "lumpy_skin_disease") {
      role = "visual_only_no_structured_counterpart";
      note = LSD_NOTE;
    } else if (conceptStatus[p.label] && conceptStatus[p.label].fused) {
      role = "fused_with_structured";
      note = "Numerically fused with the structured model's Foot and Mouth Disease score.";
    } else if (conceptStatus[p.label]) {
      role = "overlapping_label_not_fused";
      note = "Overlapping disease label, but the structured model did not report it among its top candidates, so it was not fused.";
    } else {
      role = "visual_only";
      note = "Shown as visual evidence only.";
    }
    return { label, confidence: p.confidence, applicable: true, role, note };
  });

  return result;
}

module.exports = {
  fuse,
  isBovine,
  IMAGE_TO_DISEASE_LABEL,
  FUSION_WEIGHTS,
  STRUCTURED_TOP_K,
  OVERLAPPING_CONCEPTS,
};
