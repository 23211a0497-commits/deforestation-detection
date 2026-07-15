"""
convert_to_tflite.py

Converts the trained Keras model to TensorFlow Lite format for lightweight
deployment (much smaller memory footprint, ideal for free-tier hosting).
"""
import os
import tensorflow as tf

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

keras_model_path = os.path.join(MODEL_DIR, "resnet50_deforestation.keras")
tflite_model_path = os.path.join(MODEL_DIR, "resnet50_deforestation.tflite")

print(f"Loading Keras model from {keras_model_path}")
model = tf.keras.models.load_model(keras_model_path)

print("Converting to TensorFlow Lite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # quantization: shrinks size further
tflite_model = converter.convert()

with open(tflite_model_path, "wb") as f:
    f.write(tflite_model)

original_size = os.path.getsize(keras_model_path) / (1024 * 1024)
new_size = os.path.getsize(tflite_model_path) / (1024 * 1024)
print(f"Original .keras size: {original_size:.1f} MB")
print(f"New .tflite size: {new_size:.1f} MB")
print(f"Saved to {tflite_model_path}")