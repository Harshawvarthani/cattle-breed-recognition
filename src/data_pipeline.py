import os
import shutil
import random
from pathlib import Path
from PIL import Image
import albumentations as A
import cv2
import numpy as np

BREEDS = ["gir", "murrah_buffalo", "sahiwal", "nili_ravi", "tharparkar", "surti_buffalo"]
SPLIT  = {"train": 0.7, "val": 0.2, "test": 0.1}

transform = A.Compose([
    A.Resize(640, 640),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.4),
    A.HueSaturationValue(p=0.3),
    A.Rotate(limit=15, p=0.4),
    A.GaussianBlur(p=0.2),
    A.CLAHE(p=0.3),
])

def prepare_dataset(raw_dir: str = "data/raw", out_dir: str = "data/processed"):
    for split in ["train", "val", "test"]:
        for breed in BREEDS:
            os.makedirs(f"{out_dir}/{split}/images/{breed}", exist_ok=True)
            os.makedirs(f"{out_dir}/{split}/labels/{breed}", exist_ok=True)

    for breed in BREEDS:
        breed_path = Path(raw_dir) / breed
        if not breed_path.exists():
            print(f"WARNING: No images found for {breed} in {breed_path}")
            continue

        images = list(breed_path.glob("*.jpg")) + \
                 list(breed_path.glob("*.jpeg")) + \
                 list(breed_path.glob("*.png"))

        random.shuffle(images)
        n = len(images)
        train_end = int(n * SPLIT["train"])
        val_end   = int(n * (SPLIT["train"] + SPLIT["val"]))

        splits = {
            "train": images[:train_end],
            "val":   images[train_end:val_end],
            "test":  images[val_end:]
        }

        for split, files in splits.items():
            for img_path in files:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                augmented = transform(image=img)["image"]
                out_path  = f"{out_dir}/{split}/images/{breed}/{img_path.name}"
                cv2.imwrite(out_path, augmented)
        
        print(f"{breed}: {n} images split → "
              f"train={train_end}, "
              f"val={val_end - train_end}, "
              f"test={n - val_end}")

if __name__ == "__main__":
    prepare_dataset()
    print("Dataset preparation complete!")