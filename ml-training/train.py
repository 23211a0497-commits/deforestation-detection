import argparse
import json
import os

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

IMG_SIZE = 128
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

def build_datasets(batch_size):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, "train"),
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATA_DIR, "val"),
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        label_mode="categorical",
    )
    class_names = train_ds.class_names

    def prep(x, y):
        return preprocess_input(x), y

    train_ds = train_ds.map(prep).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(prep).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, class_names

def build_model(num_classes):
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model

def fine_tune(model, base_model, train_ds, val_ds, epochs):
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model.fit(train_ds, validation_data=val_ds, epochs=epochs)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--fine-tune-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)

    train_ds, val_ds, class_names = build_datasets(args.batch_size)
    print(f"Classes: {class_names}")

    model, base_model = build_model(num_classes=len(class_names))

    print("== Stage 1: training classification head (base frozen) ==")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    print("== Stage 2: fine-tuning top ResNet50 layers ==")
    fine_tune(model, base_model, train_ds, val_ds, args.fine_tune_epochs)

    model_path = os.path.join(MODEL_DIR, "resnet50_deforestation.keras")
    model.save(model_path)
    print(f"Saved model to {model_path}")

    with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f)
    print("Saved class_names.json")


if __name__ == "__main__":
    main()