import os
import json
import random
import shutil
from tqdm import tqdm


def sample_coco_dataset(
    orig_images_dir,
    orig_annotation_file,
    new_images_dir,
    new_annotation_file,
    n_samples,
    seed=42,
):
    random.seed(seed)
    with open(orig_annotation_file, "r") as f:
        coco = json.load(f)

    images = coco["images"]
    sampled_images = random.sample(images, n_samples)
    sampled_image_ids = set(img["id"] for img in sampled_images)
    # Filter annotations
    sampled_annotations = [
        ann for ann in coco["annotations"] if ann["image_id"] in sampled_image_ids
    ]

    # Make new annotation json
    new_coco = coco.copy()
    new_coco["images"] = sampled_images
    new_coco["annotations"] = sampled_annotations
    # Write to new annotation file
    with open(new_annotation_file, "w") as f:
        json.dump(new_coco, f, indent=2)
    os.makedirs(new_images_dir, exist_ok=True)
    for img in tqdm(sampled_images, desc=f"Copying images to {new_images_dir}"):
        src_path = os.path.join(orig_images_dir, img["file_name"])
        dst_path = os.path.join(new_images_dir, img["file_name"])
        shutil.copy2(src_path, dst_path)
    print(f"Done for {n_samples} samples to {new_images_dir}")


if __name__ == "__main__":
    n_train = 1000
    n_val = 500
    SEED = 42
    train_dir = "/home/administrator/Documents/LOCO_YW_STRATIFIED/train"
    val_dir = "/home/administrator/Documents/LOCO_YW_STRATIFIED/val"
    ann_dir = "/home/administrator/Documents/LOCO_YW_STRATIFIED/annotations"
    train_ann = os.path.join(ann_dir, "train.json")
    val_ann = os.path.join(ann_dir, "val.json")
    new_dataset_root = "LOCO_Sampled"
    os.makedirs(new_dataset_root, exist_ok=True)
    new_train_dir = os.path.join(new_dataset_root, "train")
    new_val_dir = os.path.join(new_dataset_root, "val")
    new_ann_dir = os.path.join(new_dataset_root, "annotations")
    os.makedirs(new_ann_dir, exist_ok=True)
    sample_coco_dataset(
        train_dir,
        train_ann,
        new_train_dir,
        os.path.join(new_ann_dir, "train.json"),
        n_train,
        seed=SEED,
    )
    sample_coco_dataset(
        val_dir,
        val_ann,
        new_val_dir,
        os.path.join(new_ann_dir, "val.json"),
        n_val,
        seed=SEED,
    )
