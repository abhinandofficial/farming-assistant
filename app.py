# app.py
import os
import io
import json
import numpy as np
from flask import Flask, request, jsonify, render_template
from joblib import load
from PIL import Imagegit init
git init

import requests

# 1️⃣ Create Flask app
app = Flask(__name__)

# 2️⃣ Load yield model if present
YIELD_MODEL_PATH = "models/yield_model.joblib"
yield_model = None
if os.path.exists(YIELD_MODEL_PATH):
    yield_model = load(YIELD_MODEL_PATH)
    print("Loaded yield model.")

# 3️⃣ Load disease model if present
DISEASE_MODEL_PATH = "models/disease_model.h5"
disease_model = None
disease_labels = ["healthy", "disease_a", "disease_b"]  # replace with your actual labels
try:
    if os.path.exists(DISEASE_MODEL_PATH):
        from tensorflow.keras.models import load_model
        disease_model = load_model(DISEASE_MODEL_PATH)
        print("Loaded disease model.")
except Exception as e:
    print("Keras import/load error (is tensorflow installed?):", e)

# 4️⃣ Utility function for Keras images
def preprocess_image_for_keras(img: Image.Image, target_size=(224,224)):
    img = img.convert("RGB")
    img = img.resize(target_size)
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

# 5️⃣ Serve HTML page
@app.route("/")
def home():
    return render_template("index.html")

# 6️⃣ Disease prediction endpoint
@app.route("/predict_disease", methods=["POST"])
def predict_disease():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded (use form-data key 'image')"}), 400

    file = request.files["image"]
    img = Image.open(io.BytesIO(file.read()))

    if disease_model is not None:
        x = preprocess_image_for_keras(img)
        preds = disease_model.predict(x)[0]
        idx = int(np.argmax(preds))
        label = disease_labels[idx] if idx < len(disease_labels) else f"label_{idx}"
        confidence = float(preds[idx])
        return jsonify({"prediction": label, "confidence": round(confidence, 4)})
    else:
        arr = np.array(img.resize((100,100))).astype(int)
        green_score = np.mean(arr[:,:,1] - (arr[:,:,0]+arr[:,:,2])/2)
        if green_score > 10:
            label = "healthy"
            conf = min(0.95, 0.5 + green_score/50)
        else:
            import random
            label = random.choice(["disease_a", "disease_b"])
            conf = 0.6
        return jsonify({
            "prediction": label,
            "confidence": round(float(conf), 3),
            "note": "Fallback heuristic (no disease model found)"
        })

# 7️⃣ Yield prediction endpoint
@app.route("/predict_yield", methods=["POST"])
def predict_yield():
    data = request.get_json(force=True)
    if data is None:
        return jsonify({"error": "Send JSON body"}), 400

    try:
        avg_temp = float(data.get("avg_temp_c", 25))
        total_rain = float(data.get("total_rain_mm", 300))
        soil_moist = float(data.get("soil_moisture_pct", 30))
        fert = float(data.get("fertilizer_kg_per_hectare", 50))
    except Exception as e:
        return jsonify({"error": "Invalid inputs", "details": str(e)}), 400

    features = np.array([[avg_temp, total_rain, soil_moist, fert]])

    if yield_model is not None:
        pred = yield_model.predict(features)[0]
        return jsonify({
            "predicted_yield_tons_per_ha": float(round(pred, 3)),
            "input_features": {
                "avg_temp_c": avg_temp,
                "total_rain_mm": total_rain,
                "soil_moisture_pct": soil_moist,
                "fertilizer_kg_per_hectare": fert
            }
        })
    else:
        pred = 0.05 * total_rain + 0.8 * (30 - abs(avg_temp - 25)) + 0.03 * soil_moist + 0.02 * fert
        return jsonify({
            "predicted_yield_tons_per_ha": float(round(pred, 3)),
            "note": "Fallback heuristic (no yield_model.joblib found)"
        })

# 8️⃣ Run the app
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
