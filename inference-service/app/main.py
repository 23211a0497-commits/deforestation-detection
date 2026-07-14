import io
import json
import logging
import os

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

IMG_SIZE = 128
MODEL_PATH = os.environ.get("MODEL_PATH", "models/resnet50_deforestation.keras")
CLASS_NAMES_PATH = os.environ.get("CLASS_NAMES_PATH", "models/class_names.json")

app = FastAPI(
    title="Deforestation Detection Inference Service",
    description="Serves a fine-tuned ResNet50 model for satellite land-cover classification.",
    version="1.0.0",
)

model = None
class_names = []


@app.on_event("startup")
def load_model():
    global model, class_names
    try:
        logger.info(f"Loading model from {MODEL_PATH}")
        model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_NAMES_PATH) as f:
            class_names = json.load(f)
        logger.info(f"Model loaded. Classes: {class_names}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        model = None


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype(np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    image_bytes = await file.read()
    arr = preprocess_image(image_bytes)

    preds = model.predict(arr, verbose=0)[0]
    results = [
        {"class_name": cls, "probability": float(p)}
        for cls, p in zip(class_names, preds)
    ]
    results.sort(key=lambda x: -x["probability"])

    return {
        "predicted_class": results[0]["class_name"],
        "confidence": results[0]["probability"],
        "probabilities": results,
    }