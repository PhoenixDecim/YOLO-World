import json

id_map = {3: 1, 5: 2, 7: 3, 10: 4, 11: 5}

def remap_annotations(json_path, output_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    for ann in data["annotations"]:
        old_id = ann["category_id"]
        if old_id in id_map:
            ann["category_id"] = id_map[old_id]
        else:
            print(f"Skipping unexpected category_id: {old_id}")

    for cat in data["categories"]:
        cat["id"] = id_map[cat["id"]]

    with open(output_path, "w") as f:
        json.dump(data, f)

# usage
remap_annotations("/home/administrator/Documents/loco-utils/LOCO_Sampled/annotations/train.json", "/home/administrator/Documents/loco-utils/LOCO_Sampled/annotations/train_fixed.json")
remap_annotations("/home/administrator/Documents/loco-utils/LOCO_Sampled/annotations/val.json", "/home/administrator/Documents/loco-utils/LOCO_Sampled/annotations/val_fixed.json")
