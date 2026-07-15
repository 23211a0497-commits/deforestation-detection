"""
FastAPI inference service for the Deforestation Detection System.

Uses a TensorFlow Lite model (converted from the trained ResNet50) for
lightweight, low-memory inference - suitable for free-tier hosting.
"""

import io
import json
import logging
import os

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

IMG_SIZE = 128
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/models/resnet50_deforestation.tflite")
CLASS_NAMES_PATH = os.environ.get("CLASS_NAMES_PATH", "/app/models/class_names.json")

app = FastAPI(
    title="Deforestation Detection Inference Service",
    description="Serves a fine-tuned ResNet50 model (TFLite) for satellite land-cover classification.",
    version="1.0.0",
)

interpreter = None
input_details = None
output_details = None
class_names = []


@app.on_event("startup")
def load_model():
    global interpreter, input_details, output_details, class_names
    try:
        logger.info(f"Loading TFLite model from {MODEL_PATH}")
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        with open(CLASS_NAMES_PATH) as f:
            class_names = json.load(f)
        logger.info(f"Model loaded. Classes: {class_names}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        interpreter = None


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype(np.float32)

    # Replicates ResNet50's preprocess_input (BGR + ImageNet mean-centering)
    arr = arr[..., ::-1]  # RGB -> BGR
    mean = np.array([103.939, 116.779, 123.68], dtype=np.float32)
    arr = arr - mean

    arr = np.expand_dims(arr, axis=0)
    return arr


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": interpreter is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if interpreter is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    image_bytes = await file.read()
    arr = preprocess_image(image_bytes)

    interpreter.set_tensor(input_details[0]["index"], arr)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]["index"])[0]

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