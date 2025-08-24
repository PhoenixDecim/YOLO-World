import json
from pathlib import Path

def check_box_stats(json_path):
    with open(json_path) as f:
        data = json.load(f)
    sizes = []
    for ann in data["annotations"]:
        x, y, w, h = ann["bbox"]
        sizes.append((w, h))
    widths, heights = zip(*sizes)
    print(f"Min w/h: {min(widths)}, {min(heights)}")
    print(f"Max w/h: {max(widths)}, {max(heights)}")
    print(f"Avg w/h: {sum(widths)/len(widths):.2f}, {sum(heights)/len(heights):.2f}")

check_box_stats("/home/phoenixdecim/Documents/LOCO_YW/annotations/train_fixed.json")
