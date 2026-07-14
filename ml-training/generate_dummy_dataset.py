import os
from PIL import Image
import numpy as np

CLASSES = ["forest", "deforested", "agricultural"]

COLOR_MAP = {
    "forest": (30, 90, 40),        # dark green
    "deforested": (140, 110, 80),  # bare brown soil
    "agricultural": (190, 190, 90) # yellow-green crop fields
}

IMG_SIZE = 128

def make_image(base_color, noise_level=35):
    arr = np.array(base_color, dtype=np.int16)
    img = np.tile(arr, (IMG_SIZE, IMG_SIZE, 1))
    noise = np.random.randint(-noise_level, noise_level, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(img)

def build_split(root, split, n_per_class):
    for cls in CLASSES:
        out_dir = os.path.join(root, split, cls)
        os.makedirs(out_dir, exist_ok=True)
        for i in range(n_per_class):
            img = make_image(COLOR_MAP[cls])
            img.save(os.path.join(out_dir, f"{cls}_{i:04d}.jpg"))
        print(f"  {split}: {n_per_class} images/class")

if __name__ == "__main__":
    root = os.path.join(os.path.dirname(__file__), "data")
    print(f"Generating dummy dataset at {root} ...")
    build_split(root, "train", n_per_class=120)
    build_split(root, "val", n_per_class=30)
    print("Done. This is FAKE data for pipeline testing only, not for a real model.") 