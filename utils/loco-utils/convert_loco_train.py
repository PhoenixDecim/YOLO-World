import os
import json
from tqdm import tqdm
from shutil import copy2

# Paths
LOCO_JSON_PATH = "/home/phoenixdecim/Documents/LOCO/loco-all-v1.json"
IMG_BASE_PATH = "/home/phoenixdecim/Documents/LOCO"
OUTPUT_BASE = "LOCO_YW"
TRAIN_IMG_DIR = os.path.join(OUTPUT_BASE, "train")
VAL_IMG_DIR = os.path.join(OUTPUT_BASE, "val")
ANNOT_DIR = os.path.join(OUTPUT_BASE, "annotations")

# Define subsets
TRAIN_SUBSETS = {"subset-1", "subset-2", "subset-3", "subset-5"}
VAL_SUBSETS = {"subset-4"}

# Make folders
os.makedirs(TRAIN_IMG_DIR, exist_ok=True)
os.makedirs(VAL_IMG_DIR, exist_ok=True)
os.makedirs(ANNOT_DIR, exist_ok=True)

# Load annotations
with open(LOCO_JSON_PATH, "r") as f:
    data = json.load(f)

train_data = {
    "images": [],
    "annotations": [],
    "categories": data.get("categories", []),
    "licenses": data.get("licenses", []),
    "info": data.get("info", []),
}
val_data = {
    "images": [],
    "annotations": [],
    "categories": data.get("categories", []),
    "licenses": data.get("licenses", []),
    "info": data.get("info", []),
}

# Map image_id -> subset from 'path'
image_id_to_subset = {}
for img in data["images"]:
    subset = img["path"].split("/")[2]
    image_id_to_subset[img["id"]] = subset

for img in tqdm(data["images"], desc="Processing images"):
    subset = image_id_to_subset[img["id"]]
    full_img_path = os.path.join(
        IMG_BASE_PATH, img["path"].lstrip("/")
    )
    new_img = img.copy()
    new_img['file_name'] = img['file_name']
    if subset in TRAIN_SUBSETS:
        new_img['path'] = os.path.join('train', img['file_name'])
        train_data['images'].append(new_img)
        copy2(full_img_path, os.path.join(TRAIN_IMG_DIR, img["file_name"]))

    elif subset in VAL_SUBSETS:
        new_img['path'] = os.path.join('val', img['file_name'])
        val_data['images'].append(new_img)
        copy2(full_img_path, os.path.join(VAL_IMG_DIR, img["file_name"]))

for ann in tqdm(data["annotations"], desc="Processing annotations"):
    img_id = ann["image_id"]
    subset = image_id_to_subset[img_id]
    if subset in TRAIN_SUBSETS:
        train_data["annotations"].append(ann)
    elif subset in VAL_SUBSETS:
        val_data["annotations"].append(ann)

# Save updated annotations json
with open(os.path.join(ANNOT_DIR, "train.json"), "w") as f:
    json.dump(train_data, f, indent=2)

with open(os.path.join(ANNOT_DIR, "val.json"), "w") as f:
    json.dump(val_data, f, indent=2)

print("✅ Dataset organized successfully!")
