"use strict";

// Phase 5 tests: label-compatible fusion.
// Run (server must be running for the API section):
//   node server\test_fusion.js [path-to-image] [base-url]
// Part A (unit) needs no server and no image. Part B (API) hits the real endpoints.

const fs = require("fs");
const path = require("path");
const http = require("http");

const { fuse } = require("./fusion");
const { predictDisease, predictDiseaseDistribution } = require("./model");
const diseaseModel = require("../models/disease_model.json");

const IMAGE = process.argv[2] || path.join(__dirname, "..", "cattle.jpg");
const BASE = process.argv[3] || "http://localhost:3000";

const PHASE3_REF = { foot_and_mouth_disease: 0.00001360197438771138, healthy: 0.9999790191650391, lumpy_skin_disease: 0.000007427006949001225 };

let failures = 0;
function check(name, ok, detail = "") {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  -> " + detail : ""}`);
  if (!ok) failures++;
}

// ---- structured inputs (same field names the frontend sends) ---------------
// A: plausible cow input; structured top-3 does NOT contain FMD (FMD ranks #12, 1 vote of 40).
const COW_PLAUSIBLE = {
  Animal_Type: "Cow", Breed: "Jersey", Gender: "Female", Age: 6, Weight: 602,
  Symptom_1: "Fever", Symptom_2: "Coughing", Symptom_3: "Lethargy", Symptom_4: "Unknown",
  Duration: "9 days", Appetite_Loss: "Yes", Vomiting: "No", Diarrhea: "Yes", Coughing: "Yes",
  Labored_Breathing: "No", Lameness: "Yes", Skin_Lesions: "Yes", Nasal_Discharge: "No", Eye_Discharge: "No",
  Body_Temperature: 39.4, Heart_Rate: 88,
  symptoms: ["Fever", "Coughing", "Lethargy", "Appetite Loss", "Diarrhea", "Lameness", "Skin Lesions"],
};
// B: input found by searching the structured forest for a Cow input where FMD is the TOP candidate.
// Values are model-behaviour probes (not a clinical case) -- used only to exercise a true FMD overlap.
const COW_FMD_TOP = {
  Animal_Type: "Cow", Breed: "Belted Galloway", Gender: "Male", Age: 4.668319456895641, Weight: 255.42991388224132,
  Symptom_1: "Swollen Joints", Symptom_2: "Coughing", Symptom_3: "Lethargy", Symptom_4: "Reduced Wool Growth",
  Duration: "7 days", Appetite_Loss: "Yes", Vomiting: "No", Diarrhea: "Yes", Coughing: "No",
  Labored_Breathing: "Yes", Lameness: "Yes", Skin_Lesions: "Yes", Nasal_Discharge: "No", Eye_Discharge: "Yes",
  Body_Temperature: 33.24353658680846, Heart_Rate: 118.29530221964926,
  symptoms: ["Lameness", "Skin Lesions", "Diarrhea"],
};

function finiteRows(rows) {
  return rows.every((r) => Number.isFinite(r.confidence) && r.confidence >= 0 && r.confidence <= 1);
}
function sortedDesc(rows) {
  for (let i = 1; i < rows.length; i++) if (rows[i].confidence > rows[i - 1].confidence) return false;
  return true;
}

function partA() {
  console.log("\n=== PART A: unit tests on fuse() (no server) ===");
  // image preds as runImageModel would produce them (cattle.jpg-like reference)
  const imgHealthy = [
    { label: "healthy", confidence: PHASE3_REF.healthy },
    { label: "lumpy_skin_disease", confidence: PHASE3_REF.lumpy_skin_disease },
    { label: "foot_and_mouth_disease", confidence: PHASE3_REF.foot_and_mouth_disease },
  ];

  // Real structured outputs
  const distPl = predictDiseaseDistribution(diseaseModel, COW_PLAUSIBLE);
  const topPl = predictDisease(diseaseModel, COW_PLAUSIBLE);
  const distFmd = predictDiseaseDistribution(diseaseModel, COW_FMD_TOP);
  const topFmd = predictDisease(diseaseModel, COW_FMD_TOP);
  console.log("plausible cow top3:", JSON.stringify(topPl));
  console.log("FMD-top cow top3  :", JSON.stringify(topFmd));

  // Test 2 (unit): Cow + image, FMD not in structured top-3 -> no invalid fusion
  let r = fuse("Cow", topPl, imgHealthy, distPl);
  check("T2 mode = no_overlap_evidence_only", r.fusion_mode === "no_overlap_evidence_only", r.fusion_mode);
  check("T2 no fused rows", r.fused_diagnosis.every((x) => x.evidence_type === "structured_only"));
  check("T2 note explains why (mentions rank/outside top)", /ranked #\d+|no structured votes/.test(r.compatibility_note), r.compatibility_note.slice(0, 160));
  check("T2 visual evidence applicable=true", r.visual_evidence.every((v) => v.applicable === true));

  // Test 3 (unit): FMD true overlap -> numeric fusion, real image probs
  r = fuse("Cow", topFmd, imgHealthy, distFmd);
  const fmdRow = r.fused_diagnosis.find((x) => x.disease === "Foot and Mouth Disease");
  const S = topFmd.find((d) => d.disease === "Foot and Mouth Disease").confidence;
  const I = PHASE3_REF.foot_and_mouth_disease;
  check("T3 mode = probability_fusion_on_overlap", r.fusion_mode === "probability_fusion_on_overlap", r.fusion_mode);
  check("T3 FMD row is fused", !!fmdRow && fmdRow.evidence_type === "fused");
  check("T3 fused = 0.5*S + 0.5*I (4dp)", !!fmdRow && Math.abs(fmdRow.confidence - Number((0.5 * S + 0.5 * I).toFixed(4))) < 1e-9, `S=${S} I=${I} fused=${fmdRow && fmdRow.confidence}`);
  check("T3 other structured rows untouched", r.fused_diagnosis.filter((x) => x.evidence_type === "structured_only").every((x) => topFmd.some((d) => d.disease === x.disease && d.confidence === x.confidence)));
  check("T3 LSD stays visual-only", r.visual_evidence.find((v) => v.label === "Lumpy Skin Disease").role === "visual_only_no_structured_counterpart");
  check("T3 healthy is appearance_class, not merged", r.visual_evidence.find((v) => /healthy/.test(v.label)).role === "appearance_class");
  check("T3 finite, within [0,1], sorted, <=5 rows", finiteRows(r.fused_diagnosis) && sortedDesc(r.fused_diagnosis) && r.fused_diagnosis.length <= 5);

  // Synthetic: FMD-positive image + structured FMD (clearly synthetic image probabilities)
  const imgFmd = [
    { label: "foot_and_mouth_disease", confidence: 0.9 },
    { label: "healthy", confidence: 0.06 },
    { label: "lumpy_skin_disease", confidence: 0.04 },
  ];
  r = fuse("Cattle", topFmd, imgFmd, distFmd);
  const f2 = r.fused_diagnosis.find((x) => x.disease === "Foot and Mouth Disease");
  check("SYN image FMD=0.9 -> fused = 0.5*S + 0.45", Math.abs(f2.confidence - Number((0.5 * S + 0.45).toFixed(4))) < 1e-9, String(f2.confidence));

  // Synthetic: image says LSD with structured FMD present -> LSD not fused into FMD
  const imgLsd = [
    { label: "lumpy_skin_disease", confidence: 0.95 },
    { label: "healthy", confidence: 0.03 },
    { label: "foot_and_mouth_disease", confidence: 0.02 },
  ];
  r = fuse("Cow", topFmd, imgLsd, distFmd);
  const f3 = r.fused_diagnosis.find((x) => x.disease === "Foot and Mouth Disease");
  check("SYN image LSD=0.95: FMD fused value uses FMD image prob only (0.02)", Math.abs(f3.confidence - Number((0.5 * S + 0.01).toFixed(4))) < 1e-9, String(f3.confidence));
  check("SYN no 'Lumpy Skin Disease' row in fused_diagnosis", !r.fused_diagnosis.some((x) => /lumpy/i.test(x.disease)));

  // Test 4 (unit): Dog + cattle image
  const dog = { ...COW_PLAUSIBLE, Animal_Type: "Dog" };
  const topDog = predictDisease(diseaseModel, dog);
  r = fuse("Dog", topDog, imgHealthy, predictDiseaseDistribution(diseaseModel, dog));
  check("T4 mode = species_mismatch_evidence_only", r.fusion_mode === "species_mismatch_evidence_only", r.fusion_mode);
  check("T4 fused_diagnosis == structured top-3 unchanged", JSON.stringify(r.fused_diagnosis.map((x) => [x.disease, x.confidence])) === JSON.stringify(topDog.map((x) => [x.disease, x.confidence])));
  check("T4 visual evidence applicable=false", r.visual_evidence.length === 3 && r.visual_evidence.every((v) => v.applicable === false));
  // Even a Sheep/Goat (species that DO have FMD in the structured data) must not be fused with the cattle model
  const sheep = { ...COW_FMD_TOP, Animal_Type: "Sheep" };
  r = fuse("Sheep", predictDisease(diseaseModel, sheep), imgFmd, null);
  check("T4b Sheep + FMD-like image still not fused", r.fusion_mode === "species_mismatch_evidence_only" && !r.fused_diagnosis.some((x) => x.evidence_type === "fused"));

  // Test 5 (unit): Cow without image
  r = fuse("Cow", topPl, [], distPl);
  check("T5 mode = structured_only", r.fusion_mode === "structured_only", r.fusion_mode);
  check("T5 no visual evidence", r.visual_evidence.length === 0);

  // Test 6 (unit): Cow + image, empty symptoms
  const empty = { Animal_Type: "Cow" };
  r = fuse("Cow", predictDisease(diseaseModel, empty), imgHealthy, predictDiseaseDistribution(diseaseModel, empty));
  check("T6 mode = no_overlap_evidence_only", r.fusion_mode === "no_overlap_evidence_only", r.fusion_mode);

  // Numeric hardening
  r = fuse("Cow", [{ disease: "Foot and Mouth Disease", confidence: NaN }, { disease: "X", confidence: Infinity }, { disease: "Y", confidence: -0.2 }, { disease: "Z", confidence: 1.7 }],
    [{ label: "foot_and_mouth_disease", confidence: Infinity }, { label: "healthy", confidence: 0.4 }], null);
  check("Hardening: NaN/Infinity/out-of-range inputs never leak", finiteRows(r.fused_diagnosis) && r.visual_evidence.every((v) => Number.isFinite(v.confidence)), JSON.stringify(r.fused_diagnosis));
  // Property sweep over the real structured model
  let bad = 0, n = 0;
  for (const animal of ["Cow", "Cattle", "Buffalo", "Dog", "Cat", "Horse", "Sheep", "Goat", "Pig", "Rabbit"]) {
    for (const sym of ["Unknown", "Fever", "Lameness", "Skin Lesions", "Swollen Joints"]) {
      const inp = { ...COW_FMD_TOP, Animal_Type: animal, Symptom_1: sym };
      const top = predictDisease(diseaseModel, inp);
      for (const img of [imgHealthy, imgFmd, imgLsd, []]) {
        const out = fuse(animal, top, img, predictDiseaseDistribution(diseaseModel, inp));
        n++;
        if (!finiteRows(out.fused_diagnosis) || !sortedDesc(out.fused_diagnosis) || out.fused_diagnosis.length > 5) bad++;
      }
    }
  }
  check(`Property sweep (${n} combos): finite, in [0,1], sorted, <=5`, bad === 0, `violations=${bad}`);
}

// ---- API helpers -----------------------------------------------------------
function post(urlPath, body) {
  return new Promise((resolve, reject) => {
    const data = Buffer.from(JSON.stringify(body));
    const u = new URL(BASE + urlPath);
    const req = http.request({ hostname: u.hostname, port: u.port, path: u.pathname, method: "POST", headers: { "Content-Type": "application/json", "Content-Length": data.length } }, (res) => {
      const chunks = [];
      res.on("data", (c) => chunks.push(c));
      res.on("end", () => { try { resolve({ status: res.statusCode, json: JSON.parse(Buffer.concat(chunks).toString()) }); } catch (e) { reject(e); } });
    });
    req.on("error", reject);
    req.write(data); req.end();
  });
}
function get(urlPath) {
  return new Promise((resolve, reject) => {
    http.get(BASE + urlPath, (res) => {
      const chunks = [];
      res.on("data", (c) => chunks.push(c));
      res.on("end", () => { try { resolve({ status: res.statusCode, json: JSON.parse(Buffer.concat(chunks).toString()) }); } catch (e) { reject(e); } });
    }).on("error", reject);
  });
}

async function partB() {
  console.log("\n=== PART B: live API tests ===");
  const h = await get("/api/health");
  check("/api/health", h.status === 200 && h.json.status === "ok");

  const b64 = "data:image/jpeg;base64," + fs.readFileSync(IMAGE).toString("base64");

  // Test 7: normal image prediction, probabilities + Grad-CAM unchanged
  const pi = await post("/api/predict-image", { image: b64 });
  check("/api/predict-image status 200", pi.status === 200, String(pi.status));
  const byLabel = Object.fromEntries((pi.json.image_predictions || []).map((p) => [p.label, p.confidence]));
  console.log("image probs:", JSON.stringify(byLabel), "predicted:", pi.json.predicted_class);
  check("T7 predicted_class = healthy", pi.json.predicted_class === "healthy");
  for (const k of Object.keys(PHASE3_REF)) {
    const d = Math.abs((byLabel[k] ?? NaN) - PHASE3_REF[k]);
    check(`T7 ${k} within 1e-6 of Phase 3 reference`, d < 1e-6, `got ${byLabel[k]} (|diff|=${d.toExponential(2)})`);
  }
  const g = pi.json.gradcam;
  check("T7 Grad-CAM present, 7x7=49 values in [0,1]", Array.isArray(g) && g.length === 49 && pi.json.gradcam_size === 7 && g.every((v) => Number.isFinite(v) && v >= 0 && v <= 1));

  const baseKeys = ["fused_diagnosis", "fusion_mode", "compatibility_note", "visual_evidence", "structured_disease_predictions", "image_predictions", "image_predicted_class", "risk_predictions", "gradcam", "gradcam_size"];
  async function fusionCall(label, payload) {
    const r = await post("/api/predict-fusion", payload);
    console.log(`\n[${label}] status=${r.status} mode=${r.json.fusion_mode}`);
    console.log("  fused_diagnosis:", JSON.stringify(r.json.fused_diagnosis));
    console.log("  visual_evidence:", JSON.stringify((r.json.visual_evidence || []).map((v) => [v.label, v.confidence, v.applicable, v.role])));
    console.log("  risk:", JSON.stringify(r.json.risk_predictions));
    console.log("  note:", r.json.compatibility_note);
    check(`${label}: HTTP 200 + required fields present`, r.status === 200 && baseKeys.every((k) => k in r.json));
    return r.json;
  }

  let j = await fusionCall("TEST1 Cow+image+symptoms", { ...COW_PLAUSIBLE, image: b64 });
  check("T1 image evidence applicable (bovine logic)", j.visual_evidence.length === 3 && j.visual_evidence.every((v) => v.applicable === true));
  check("T1 Grad-CAM present (49 values)", Array.isArray(j.gradcam) && j.gradcam.length === 49 && j.gradcam_size === 7);
  check("T1 fusion mode is a bovine mode", ["probability_fusion_on_overlap", "no_overlap_evidence_only"].includes(j.fusion_mode), j.fusion_mode);

  j = await fusionCall("TEST2 Cow+image, FMD not in structured top-3", { ...COW_PLAUSIBLE, image: b64 });
  check("T2 no_overlap_evidence_only, no fused rows", j.fusion_mode === "no_overlap_evidence_only" && j.fused_diagnosis.every((x) => x.evidence_type === "structured_only"));
  check("T2 compatibility_note explains why", typeof j.compatibility_note === "string" && j.compatibility_note.length > 40);
  check("T2 visual evidence kept separate (3 items)", j.visual_evidence.length === 3);

  j = await fusionCall("TEST3 Cow+image, structured FMD candidate", { ...COW_FMD_TOP, image: b64 });
  const fr = j.fused_diagnosis.find((x) => x.disease === "Foot and Mouth Disease");
  const Sx = j.structured_disease_predictions.find((x) => x.disease === "Foot and Mouth Disease");
  const Ix = j.image_predictions.find((x) => x.label === "foot_and_mouth_disease");
  check("T3 mode = probability_fusion_on_overlap", j.fusion_mode === "probability_fusion_on_overlap", j.fusion_mode);
  check("T3 fused FMD = 0.5*S+0.5*I", !!fr && !!Sx && !!Ix && Math.abs(fr.confidence - Number((0.5 * Sx.confidence + 0.5 * Ix.confidence).toFixed(4))) < 1e-9, fr ? `S=${Sx.confidence} I=${Ix.confidence} fused=${fr.confidence}` : "no FMD row");
  check("T3 Grad-CAM present", Array.isArray(j.gradcam) && j.gradcam.length === 49);
  check("T3 fusion_method/weights returned", j.fusion_method === "equal_weight_average_on_overlapping_labels" && j.fusion_weights && j.fusion_weights.structured === 0.5);

  j = await fusionCall("TEST4 Dog+cattle image", { ...COW_PLAUSIBLE, Animal_Type: "Dog", image: b64 });
  check("T4 species_mismatch_evidence_only", j.fusion_mode === "species_mismatch_evidence_only", j.fusion_mode);
  check("T4 visual evidence applicable=false, not merged", j.visual_evidence.length === 3 && j.visual_evidence.every((v) => v.applicable === false) && j.fused_diagnosis.every((x) => x.evidence_type === "structured_only"));
  check("T4 note says image model not applicable", /not applicable|cattle/i.test(j.compatibility_note));

  j = await fusionCall("TEST5 Cow without image", { ...COW_PLAUSIBLE });
  check("T5 structured_only", j.fusion_mode === "structured_only", j.fusion_mode);
  check("T5 no gradcam / no visual evidence", j.gradcam === null && j.visual_evidence.length === 0);

  j = await fusionCall("TEST6 Cow+image, empty symptoms (Phase 4 case)", { Animal_Type: "Cow", symptoms: [], image: b64 });
  check("T6 no_overlap_evidence_only", j.fusion_mode === "no_overlap_evidence_only", j.fusion_mode);
  check("T6 risk is separate (risk_predictions present, note present)", Array.isArray(j.risk_predictions) && j.risk_predictions.length > 0 && typeof j.risk_note === "string");
  check("T6 Grad-CAM present", Array.isArray(j.gradcam) && j.gradcam.length === 49);
  const fcByLabel = Object.fromEntries(j.image_predictions.map((p) => [p.label, p.confidence]));
  check("T6 fusion response image probs equal /api/predict-image probs", ["foot_and_mouth_disease", "healthy", "lumpy_skin_disease"].every((k) => fcByLabel[k] === byLabel[k]));
}

(async () => {
  partA();
  try {
    await partB();
  } catch (e) {
    console.log("\nPART B could not run:", e.message, "(is `node server\\index.js` running?)");
    failures++;
  }
  console.log(`\n${failures === 0 ? "ALL CHECKS PASSED" : failures + " CHECK(S) FAILED"}`);
  process.exit(failures === 0 ? 0 : 1);
})();
