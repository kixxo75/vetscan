const http = require("http");
const fs = require("fs");
const path = require("path");
const { predictDisease, predictRisk } = require("./model");
const { extractCNNInput } = require("./features");
const { predictWithGradCAM } = require("./cnn");
const { fuse } = require("./fusion");

const PORT = process.env.PORT || 3000;
const MODELS_DIR = path.join(__dirname, "..", "models");
const PUBLIC_DIR = path.join(__dirname, "..", "public");

const diseaseModel = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "disease_model.json")));
const riskModel = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "risk_model.json")));
const cnnModel = JSON.parse(fs.readFileSync(path.join(MODELS_DIR, "cnn_model.json")));

console.log("Loaded models:");
console.log("  disease (structured RF):", diseaseModel.metrics, `(${diseaseModel.classes.length} classes)`);
console.log("  risk (structured RF):", riskModel.metrics);
console.log("  image (from-scratch CNN):", cnnModel.metrics);

const MIME = { ".html": "text/html", ".css": "text/css", ".js": "application/javascript", ".json": "application/json" };

function serveStatic(req, res) {
  let filePath = req.url === "/" ? "/index.html" : req.url;
  filePath = path.join(PUBLIC_DIR, filePath);
  if (!filePath.startsWith(PUBLIC_DIR)) { res.writeHead(403); return res.end(); }
  fs.readFile(filePath, (err, data) => {
    if (err) { res.writeHead(404); return res.end("Not found"); }
    const ext = path.extname(filePath);
    res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
    res.end(data);
  });
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    let chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      try { resolve(JSON.parse(Buffer.concat(chunks).toString() || "{}")); }
      catch (e) { reject(e); }
    });
    req.on("error", reject);
  });
}

function sendJson(res, status, obj) {
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(obj));
}

async function runImageModel(base64Image) {
  const buffer = Buffer.from(base64Image.replace(/^data:image\/\w+;base64,/, ""), "base64");
  const features = await extractCNNInput(buffer, cnnModel.input_size);
  const { probs, predIdx, classes, gradcam, gradcamSize } = predictWithGradCAM(cnnModel, features);
  const imagePreds = classes
    .map((label, i) => ({ label, confidence: probs[i] }))
    .sort((a, b) => b.confidence - a.confidence);
  return { imagePreds, gradcam: Array.from(gradcam), gradcamSize, predIdx };
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === "POST" && req.url === "/api/predict-symptoms") {
      const body = await readJsonBody(req);
      if (!body.Animal_Type) return sendJson(res, 400, { error: "Animal_Type is required" });
      const diseasePreds = predictDisease(diseaseModel, body);
      const riskPreds = predictRisk(riskModel, body.Animal_Type, body.symptoms || []);
      return sendJson(res, 200, {
        disease_predictions: diseasePreds,
        risk_predictions: riskPreds,
        top_features: Object.entries(diseaseModel.feature_importance).sort((a, b) => b[1] - a[1]).slice(0, 8),
        model_metrics: diseaseModel.metrics,
      });
    }

    if (req.method === "POST" && req.url === "/api/predict-image") {
      const body = await readJsonBody(req);
      if (!body.image) return sendJson(res, 400, { error: "Missing base64 'image' field" });
      let out;
      try {
        out = await runImageModel(body.image);
      } catch (e) {
        return sendJson(res, 400, { error: "Could not decode image: " + e.message });
      }
      return sendJson(res, 200, {
        image_predictions: out.imagePreds,
        gradcam: out.gradcam,
        gradcam_size: out.gradcamSize,
        model_metrics: cnnModel.metrics,
      });
    }

    if (req.method === "POST" && req.url === "/api/predict-fusion") {
      const body = await readJsonBody(req);
      if (!body.Animal_Type) return sendJson(res, 400, { error: "Animal_Type is required" });
      const diseasePreds = predictDisease(diseaseModel, body);
      const riskPreds = predictRisk(riskModel, body.Animal_Type, body.symptoms || []);

      let imagePreds = [];
      let gradcam = null, gradcamSize = null;
      if (body.image) {
        try {
          const out = await runImageModel(body.image);
          imagePreds = out.imagePreds;
          gradcam = out.gradcam;
          gradcamSize = out.gradcamSize;
        } catch (e) {
          return sendJson(res, 400, { error: "Could not decode image: " + e.message });
        }
      }

      const fusion = fuse(body.Animal_Type, diseasePreds, imagePreds);

      return sendJson(res, 200, {
        fused_diagnosis: fusion.fused_diagnosis,
        fusion_mode: fusion.fusion_mode,
        compatibility_note: fusion.compatibility_note,
        visual_evidence: fusion.visual_evidence,
        structured_disease_predictions: diseasePreds,
        image_predictions: imagePreds,
        risk_predictions: riskPreds,
        gradcam,
        gradcam_size: gradcamSize,
      });
    }

    if (req.method === "GET" && req.url === "/api/health") {
      return sendJson(res, 200, {
        status: "ok",
        models: { disease: diseaseModel.metrics, risk: riskModel.metrics, image_cnn: cnnModel.metrics },
      });
    }

    return serveStatic(req, res);
  } catch (err) {
    console.error(err);
    sendJson(res, 500, { error: err.message });
  }
});

server.listen(PORT, () => console.log(`VetScan running at http://localhost:${PORT}`));
