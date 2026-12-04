// Pure-JS inference engine for Random-Forest models exported as JSON
// (see ml/train_structured.py and ml/train_image.py). No ML runtime needed.

function traverse(node, features) {
  if (node.leaf) return node.class;
  const val = features[node.feature] ?? 0;
  return val <= node.threshold ? traverse(node.left, features) : traverse(node.right, features);
}

// Runs every tree, returns { predictions: [classIdx,...], votes: {classIdx: count} }
function forestVote(trees, features) {
  const votes = {};
  for (const tree of trees) {
    const cls = traverse(tree, features);
    votes[cls] = (votes[cls] || 0) + 1;
  }
  const total = trees.length;
  const ranked = Object.entries(votes)
    .map(([cls, count]) => ({ classIdx: Number(cls), votes: count, prob: count / total }))
    .sort((a, b) => b.votes - a.votes);
  return ranked;
}

function buildDiseaseFeatures(model, rawInput) {
  const features = {};
  for (const col of model.feature_order) {
    if (model.categorical_encoders[col]) {
      const enc = model.categorical_encoders[col];
      const raw = String(rawInput[col] ?? "Unknown");
      features[col] = enc[raw] !== undefined ? enc[raw] : (enc["Unknown"] !== undefined ? enc["Unknown"] : 0);
    } else {
      const v = Number(rawInput[col]);
      features[col] = Number.isFinite(v) ? v : model.numeric_fill[col];
    }
  }
  return features;
}

function predictDisease(model, rawInput) {
  const features = buildDiseaseFeatures(model, rawInput);
  const ranked = forestVote(model.trees, features);
  return ranked.slice(0, 3).map((r) => ({ disease: model.classes[r.classIdx], confidence: r.prob }));
}

// Phase 5: the FULL vote distribution over every class that received at least
// one tree vote (predictDisease above only exposes the top 3). Same forest, same
// features, same votes -- nothing is re-trained or re-weighted. Used by fusion so
// an overlapping label (e.g. FMD) is not silently ignored just because it ranked
// 4th or lower. Confidences sum to 1 over the returned rows.
function predictDiseaseDistribution(model, rawInput) {
  const features = buildDiseaseFeatures(model, rawInput);
  const ranked = forestVote(model.trees, features);
  return ranked.map((r) => ({ disease: model.classes[r.classIdx], confidence: r.prob }));
}

// Species names in the risk dataset are messy (Cow/cow/Cattle/cattle, Dog/Dogs,
// Goat/Goats, Pig/Pigs all appear as separate keys due to inconsistent source
// labeling). Doing a case-insensitive + simple-plural-aware lookup instead of an
// exact string match, otherwise "Cow" from the frontend dropdown would silently
// fail to match the "cow"/"Cattle" keys the risk model actually has.
function resolveAnimalKey(animalMap, animalName) {
  const raw = String(animalName || "").trim();
  if (animalMap[raw] !== undefined) return animalMap[raw];
  const lower = raw.toLowerCase();
  const SYNONYMS = { cow: ["cow", "cattle"], dog: ["dog", "dogs"], goat: ["goat", "goats"], pig: ["pig", "pigs"] };
  const candidates = SYNONYMS[lower] || [lower];
  for (const key of Object.keys(animalMap)) {
    if (candidates.includes(key.toLowerCase().trim())) return animalMap[key];
  }
  return -1; // genuinely unseen species -- model falls back on symptoms alone
}

function predictRisk(model, animalName, symptoms) {
  const features = {};
  features["AnimalName"] = resolveAnimalKey(model.animal_map, animalName);
  for (const s of model.symptom_vocab) features[`symptom::${s}`] = 0;
  for (const s of symptoms) {
    const key = `symptom::${String(s).trim()}`;
    if (features[key] !== undefined) features[key] = 1;
  }
  const ranked = forestVote(model.trees, features);
  return ranked.map((r) => ({ label: model.classes[r.classIdx], confidence: r.prob }));
}

function predictImage(model, featureVector) {
  // featureVector: object keyed by model.feature_order
  const ranked = forestVote(model.trees, featureVector);
  return ranked.map((r) => ({ label: model.classes[r.classIdx], confidence: r.prob }));
}

module.exports = { forestVote, predictDisease, predictDiseaseDistribution, predictRisk, predictImage, traverse };
