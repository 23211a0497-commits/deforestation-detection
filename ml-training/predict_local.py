import json
import sys
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
IMG_SIZE = 128


def main():
    if len(sys.argv) != 2:
        print("Usage: python predict_local.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "resnet50_deforestation.keras"))
    with open(os.path.join(MODEL_DIR, "class_names.json")) as f:
        class_names = json.load(f)

    img = tf.keras.utils.load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = tf.keras.utils.img_to_array(img)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr)[0]
    ranked = sorted(zip(class_names, preds), key=lambda x: -x[1])

    print("Predictions:")
    for cls, prob in ranked:
        print(f"  {cls}: {prob:.4f}")


if __name__ == "__main__":
    main()