from flask import Flask, render_template, request, jsonify
from tensorflow import keras
import numpy as np
from PIL import Image
import io, base64
import os

app = Flask(__name__)

# Load model, fallback to Trained_Model.keras if the report one isn't there
model_path = "eye_disease_model.keras"
if not os.path.exists(model_path):
    model_path = "Trained_Model.keras"

try:
    model = keras.models.load_model(model_path)
except Exception as e:
    print(f"Warning: Model could not be loaded from {model_path}. Please ensure the model file is present.")
    model = None

IMG_SIZE = 224
CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]
CLASS_INFO = {
    "CNV": {"full_name": "Choroidal Neovascularization",
            "description": "Abnormal blood vessel growth under the retina."},
    "DME": {"full_name": "Diabetic Macular Edema",
            "description": "Swelling in the macula caused by fluid leakage."},
    "DRUSEN": {"full_name": "Drusen",
               "description": "Yellow deposits under the retina."},
    "NORMAL": {"full_name": "Normal Eye",
               "description": "No major disease pattern detected."}
}

def preprocess_image(image):
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)

def temperature_scaled_softmax(probs, temperature=2.5):
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0)
    logits = np.log(probs) / temperature
    exp_v = np.exp(logits - np.max(logits))
    return exp_v / np.sum(exp_v)

def confidence_label(c):
    return "High" if c >= 85 else ("Moderate" if c >= 65 else "Low")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files or request.files["image"].filename == "":
        return jsonify({"error": "No image uploaded"}), 400
        
    if model is None:
        return jsonify({"error": "Model file not found. Ensure eye_disease_model.keras is present in the server directory."}), 500
        
    try:
        file = request.files["image"]
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        processed = preprocess_image(image)
        raw = model.predict(processed, verbose=0)[0]
        calibrated = temperature_scaled_softmax(raw, temperature=2.5)
        idx = int(np.argmax(calibrated))
        label = CLASS_NAMES[idx]
        info = CLASS_INFO.get(label, {})
        confidence = round(float(calibrated[idx]) * 100, 2)
        all_preds = [{"label": CLASS_NAMES[i],
                      "full_name": CLASS_INFO[CLASS_NAMES[i]]["full_name"],
                      "confidence": round(float(calibrated[i]) * 100, 2)}
                     for i in range(len(CLASS_NAMES))]
        preview_url = f"data:{file.mimetype};base64,{base64.b64encode(image_bytes).decode()}"
        return jsonify({
            "prediction": label,
            "prediction_full_name": info.get("full_name", label),
            "prediction_description": info.get("description", ""),
            "confidence": confidence,
            "confidence_text": confidence_label(confidence),
            "all_preds": all_preds,
            "preview_url": preview_url,
            "disclaimer": "AI-assisted screening only. Consult an eye specialist."
        })
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True)