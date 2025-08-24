import os
import json
import random
from collections import defaultdict
from tqdm import tqdm
from shutil import copy2

# Paths
LOCO_JSON_PATH = "/home/phoenixdecim/Documents/LOCO/loco-all-v1.json"
IMG_BASE_PATH = "/home/phoenixdecim/Documents/LOCO"
OUTPUT_BASE = "/home/phoenixdecim/Documents/LOCO_YW_STRATIFIED"
TRAIN_IMG_DIR = os.path.join(OUTPUT_BASE, "train")
VAL_IMG_DIR = os.path.join(OUTPUT_BASE, "val")
ANNOT_DIR = os.path.join(OUTPUT_BASE, "annotations")

# Split ratio
VAL_SPLIT_RATIO = 0.2

os.makedirs(TRAIN_IMG_DIR, exist_ok=True)
os.makedirs(VAL_IMG_DIR, exist_ok=True)
os.makedirs(ANNOT_DIR, exist_ok=True)

# Load annotation
with open(LOCO_JSON_PATH, "r") as f:
    data = json.load(f)

images = {img["id"]: img for img in data["images"]}
categories = data["categories"]
licenses = data.get("licenses", [])
info = data.get("info", {})

# Group image_ids by category
cat_to_image_ids = defaultdict(set)
image_to_anns = defaultdict(list)

for ann in data["annotations"]:
    image_to_anns[ann["image_id"]].append(ann)
    cat_to_image_ids[ann["category_id"]].add(ann["image_id"])


val_image_ids = set()
train_image_ids = set()


assigned = {}

for cat_id, img_ids in cat_to_image_ids.items():
    img_ids = list(img_ids)
    random.shuffle(img_ids)
    val_count = max(1, int(len(img_ids) * VAL_SPLIT_RATIO))
    for i, img_id in enumerate(img_ids):
        if img_id in assigned:
            continue
        if i < val_count:
            val_image_ids.add(img_id)
            assigned[img_id] = "val"
        else:
            train_image_ids.add(img_id)
            assigned[img_id] = "train"

# Fill remaining unassigned images
for img_id in images:
    if img_id not in assigned:
        train_image_ids.add(img_id)

# Copy images and build new annotations
train_data = {
    "images": [],
    "annotations": [],
    "categories": categories,
    "licenses": licenses,
    "info": info,
}
val_data = {
    "images": [],
    "annotations": [],
    "categories": categories,
    "licenses": licenses,
    "info": info,
}

for img_id, img in tqdm(images.items(), desc="Processing images"):
    full_img_path = os.path.join(IMG_BASE_PATH, img["path"].lstrip("/"))
    filename = img["file_name"]
    if img_id in train_image_ids:
        new_img = img.copy()
        new_img["path"] = os.path.join("train", filename)
        train_data["images"].append(new_img)
        copy2(full_img_path, os.path.join(TRAIN_IMG_DIR, filename))
    elif img_id in val_image_ids:
        new_img = img.copy()
        new_img["path"] = os.path.join("val", filename)
        val_data["images"].append(new_img)
        copy2(full_img_path, os.path.join(VAL_IMG_DIR, filename))

# Add annotations
for img_id, anns in image_to_anns.items():
    if img_id in train_image_ids:
        train_data["annotations"].extend(anns)
    elif img_id in val_image_ids:
        val_data["annotations"].extend(anns)

# Save new annotations
with open(os.path.join(ANNOT_DIR, "train.json"), "w") as f:
    json.dump(train_data, f, indent=2)
with open(os.path.join(ANNOT_DIR, "val.json"), "w") as f:
    json.dump(val_data, f, indent=2)

print("Stratified dataset split and saved successfully!")
