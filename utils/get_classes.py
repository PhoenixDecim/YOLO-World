import json

# Load existing annotation file
with open("/yolo/data/LOCO/annotations/train.json", "r") as f:
    coco_data = json.load(f)

# Load class names
with open("/yolo/data/texts/loco_obj365v1_class_texts.json", "r") as f:
    class_texts = json.load(f)

categories = [
    {"id": i + 1, "name": cls[0], "supercategory": ""}
    for i, cls in enumerate(class_texts)
]

# Replace the "categories" field in your COCO annotation
coco_data["categories"] = categories

# Save the updated annotation to a new file
with open("/yolo/data/LOCO/annotations/train_full.json", "w") as f:
    json.dump(coco_data, f)
