import json
from collections import Counter
import matplotlib.pyplot as plt

with open("/home/phoenixdecim/Documents/LOCO_YW_STRATIFIED/annotations/val.json") as f:
    anns = json.load(f)
counts = Counter(ann["category_id"] for ann in anns["annotations"])
cat_id_to_name = {cat["id"]: cat["name"] for cat in anns["categories"]}
class_counts = {cat_id_to_name[k]: v for k, v in counts.items()}
print(class_counts)
plt.bar(counts.keys(), counts.values())
plt.xlabel("Class ID")
plt.ylabel("Instance count")
plt.title("Class distribution in training set")
plt.show()
