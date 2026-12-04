"use strict";

const http = require("http");
const fs = require("fs");
const path = require("path");

const { predictDisease, predictDiseaseDistribution, predictRisk } = require("./model");
const { extractMobileNetInput } = require("./features");
const graphmodel = require("./graphmodel");
const { fuse } = require("./fusion");

const PORT = process.env.PORT || 3000;

const MODELS_DIR = path.join(__dirname, "..", "models");
const PUBLIC_DIR = path.join(__dirname, "..", "public");

const diseaseModel = JSON.parse(
  fs.readFileSync(path.join(MODELS_DIR, "disease_model.json"))
);

const riskModel = JSON.parse(
  fs.readFileSync(path.join(MODELS_DIR, "risk_model.json"))
);

// Keep the old CNN files in the project as a fallback/reference.
// The active image model is now MobileNetV2 through graphmodel.js.

console.log("Loaded models:");
console.log(
  "  disease (structured RF):",
  diseaseModel.metrics,
  `(${diseaseModel.classes.length} classes)`
);
console.log("  risk (structured RF):", riskModel.metrics);
console.log("  image (MobileNetV2):", graphmodel.METRICS);

const MIME = {
  ".html": "text/html",
  ".css": "text/css",
  ".js": "application/javascript",
  ".json": "application/json",
};

function serveStatic(req, res) {
  let filePath = req.url === "/" ? "/index.html" : req.url;
  filePath = path.join(PUBLIC_DIR, filePath);

  if (!filePath.startsWith(PUBLIC_DIR)) {
    res.writeHead(403);
    return res.end();
  }

  fs.readFile(filePath, (err, data) => {
    if (err) {
      res.writeHead(404);
      return res.end("Not found");
    }

    const ext = path.extname(filePath);

    res.writeHead(200, {
      "Content-Type": MIME[ext] || "application/octet-stream",
    });

    res.end(data);
  });
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];

    req.on("data", (c) => chunks.push(c));

    req.on("end", () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString() || "{}"));
      } catch (e) {
        reject(e);
      }
    });

    req.on("error", reject);
  });
}

function sendJson(res, status, obj) {
  res.writeHead(status, {
    "Content-Type": "application/json",
  });

  res.end(JSON.stringify(obj));
}

// Keep the old frontend/fusion label names compatible.
// The trained MobileNetV2 output order is:
// FMD, Healthy, LSD
const IMAGE_LABEL_MAP = {
  FMD: "foot_and_mouth_disease",
  Healthy: "healthy",
  LSD: "lumpy_skin_disease",
};

async function runImageModel(base64Image) {
  const buffer = Buffer.from(
    base64Image.replace(/^data:image\/\w+;base64,/, ""),
    "base64"
  );

  const features = await extractMobileNetInput(buffer, 224);

  const result = await graphmodel.predict(features);

  const imagePreds = result.classes
    .map((label, i) => ({
      label: IMAGE_LABEL_MAP[label] || label,
      confidence: result.probs[i],
    }))
    .sort((a, b) => b.confidence - a.confidence);

  // Phase 4: real Grad-CAM (final conv activations + class gradients) for the
  // predicted class. Prediction above is unchanged; if Grad-CAM fails or is
  // degenerate, we return null rather than a fake heatmap.
  let gradcam = null;
  let gradcamSize = null;

  try {
    const cam = await graphmodel.computeGradCAM(features, result.predIdx);

    if (cam.degenerate) {
      console.warn("Grad-CAM was degenerate (all zeros); returning null.");
    } else {
      gradcam = Array.from(cam.cam);
      gradcamSize = cam.size;
    }
  } catch (e) {
    console.error("Grad-CAM failed:", e.message);
  }

  return {
    imagePreds,
    predictedClass:
      IMAGE_LABEL_MAP[result.predictedClass] || result.predictedClass,
    gradcam,
    gradcamSize,
    predIdx: result.predIdx,
  };
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === "POST" && req.url === "/api/predict-symptoms") {
      const body = await readJsonBody(req);

      if (!body.Animal_Type) {
        return sendJson(res, 400, {
          error: "Animal_Type is required",
        });
      }

      const diseasePreds = predictDisease(diseaseModel, body);

      const riskPreds = predictRisk(
        riskModel,
        body.Animal_Type,
        body.symptoms || []
      );

      return sendJson(res, 200, {
        disease_predictions: diseasePreds,
        risk_predictions: riskPreds,
        top_features: Object.entries(
          diseaseModel.feature_importance
        )
          .sort((a, b) => b[1] - a[1])
          .slice(0, 8),
        model_metrics: diseaseModel.metrics,
      });
    }

    if (req.method === "POST" && req.url === "/api/predict-image") {
      const body = await readJsonBody(req);

      if (!body.image) {
        return sendJson(res, 400, {
          error: "Missing base64 'image' field",
        });
      }

      let out;

      try {
        out = await runImageModel(body.image);
      } catch (e) {
        return sendJson(res, 400, {
          error: "Could not process image: " + e.message,
        });
      }

      return sendJson(res, 200, {
        image_predictions: out.imagePreds,
        predicted_class: out.predictedClass,

        // Phase 4: real MobileNetV2 Grad-CAM (row-major size*size, [0,1]).
        gradcam: out.gradcam,
        gradcam_size: out.gradcamSize,

        model_metrics: graphmodel.METRICS,
      });
    }

    if (req.method === "POST" && req.url === "/api/predict-fusion") {
      const body = await readJsonBody(req);

      if (!body.Animal_Type) {
        return sendJson(res, 400, {
          error: "Animal_Type is required",
        });
      }

      const diseasePreds = predictDisease(diseaseModel, body);

      const riskPreds = predictRisk(
        riskModel,
        body.Animal_Type,
        body.symptoms || []
      );

      let imagePreds = [];
      let gradcam = null;
      let gradcamSize = null;
      let imagePredictedClass = null;

      if (body.image) {
        try {
          const out = await runImageModel(body.image);

          imagePreds = out.imagePreds;
          imagePredictedClass = out.predictedClass;
          gradcam = out.gradcam;
          gradcamSize = out.gradcamSize;
        } catch (e) {
          return sendJson(res, 400, {
            error: "Could not process image: " + e.message,
          });
        }
      }

      // Full vote distribution is passed only so fusion can REPORT where an
      // overlapping label ranked; fusion itself uses the same top-3 candidates.
      const diseaseDistribution = predictDiseaseDistribution(diseaseModel, body);

      const fusion = fuse(
        body.Animal_Type,
        diseasePreds,
        imagePreds,
        diseaseDistribution
      );

      return sendJson(res, 200, {
        fused_diagnosis: fusion.fused_diagnosis,
        fusion_mode: fusion.fusion_mode,
        compatibility_note: fusion.compatibility_note,
        visual_evidence: fusion.visual_evidence,
        fusion_method: fusion.fusion_method,
        fusion_weights: fusion.fusion_weights,
        risk_note: fusion.risk_note,
        image_model_scope: fusion.image_model_scope,

        structured_disease_predictions: diseasePreds,
        image_predictions: imagePreds,
        image_predicted_class: imagePredictedClass,
        risk_predictions: riskPreds,

        gradcam,
        gradcam_size: gradcamSize,
      });
    }

    if (req.method === "GET" && req.url === "/api/health") {
      return sendJson(res, 200, {
        status: "ok",
        models: {
          disease: diseaseModel.metrics,
          risk: riskModel.metrics,
          image_mobilenetv2: graphmodel.METRICS,
        },
      });
    }

    return serveStatic(req, res);
  } catch (err) {
    console.error(err);

    sendJson(res, 500, {
      error: err.message,
    });
  }
});

server.listen(PORT, () => {
  console.log(`VetScan running at http://localhost:${PORT}`);
});