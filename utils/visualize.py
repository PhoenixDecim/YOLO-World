import json
import pandas as pd
import matplotlib.pyplot as plt
import os
import re

root_dir = "../work_dirs"
date_folder_pattern = re.compile(r"\d{8}_\d{6}")

for exp_dir in os.listdir(root_dir):
    exp_path = os.path.join(root_dir, exp_dir)
    if not os.path.isdir(exp_path):
        continue
    for date_folder in os.listdir(exp_path):
        if not date_folder_pattern.match(date_folder):
            continue
        vis_data_dir = os.path.join(exp_path, date_folder, "vis_data")
        json_file = os.path.join(vis_data_dir, f"{date_folder}.json")
        if not os.path.exists(json_file):
            print(f"Skipping {json_file} (not found)")
            continue
        print(f"Processing {json_file} ...")
        train_logs = []
        eval_logs = []
        with open(json_file, "r") as f:
            for line in f:
                data = json.loads(line)
                if "loss" in data:
                    train_logs.append(data)
                elif "coco/bbox_mAP" in data:
                    eval_logs.append(data)
        train_df = pd.DataFrame(train_logs)
        eval_df = pd.DataFrame(eval_logs)
        # plot training losses vs. epoch
        plt.figure(figsize=(10, 6))
        plt.plot(train_df["epoch"], train_df["loss"], label="total loss")
        plt.plot(train_df["epoch"], train_df["loss_cls"], label="classification loss")
        plt.plot(train_df["epoch"], train_df["loss_bbox"], label="bbox loss")
        plt.plot(train_df["epoch"], train_df["loss_dfl"], label="DFL loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("YOLOWorld Training Loss")
        plt.legend()
        plt.grid()
        outpath = os.path.join(exp_path, "training_loss.png")
        plt.savefig(outpath)
        plt.close()
        print(f"Saved training loss plot to {outpath}")
        # plot evaluation metrics
        if not eval_df.empty:
            plt.figure(figsize=(10, 6))
            plt.plot(eval_df["step"], eval_df["coco/bbox_mAP"], label="mAP")
            plt.plot(eval_df["step"], eval_df["coco/bbox_mAP_50"], label="mAP@50")
            plt.plot(eval_df["step"], eval_df["coco/bbox_mAP_75"], label="mAP@75")
            plt.plot(eval_df["step"], eval_df["coco/bbox_mAP_s"], label="mAP@s")
            plt.plot(eval_df["step"], eval_df["coco/bbox_mAP_m"], label="mAP@m")
            plt.plot(eval_df["step"], eval_df["coco/bbox_mAP_l"], label="mAP@l")
            plt.xlabel("Evaluation Step")
            plt.ylabel("mAP")
            plt.title("YOLOWorld Evaluation")
            plt.legend()
            plt.grid()
            outpath = os.path.join(exp_path, "evaluation.png")
            plt.savefig(outpath)
            plt.close()
            print(f"Saved evaluation plot to {outpath}")
            plt.figure(figsize=(10, 6))
            plt.plot(
                eval_df["step"],
                eval_df["coco/small_load_carrier_precision"],
                label="small_load_carrier",
            )
            plt.plot(
                eval_df["step"], eval_df["coco/forklift_precision"], label="forklift"
            )
            plt.plot(eval_df["step"], eval_df["coco/pallet_precision"], label="pallet")
            plt.plot(
                eval_df["step"], eval_df["coco/stillage_precision"], label="stillage"
            )
            plt.plot(
                eval_df["step"],
                eval_df["coco/pallet_truck_precision"],
                label="pallet_truck",
            )
            plt.xlabel("Evaluation Step")
            plt.ylabel("mAP")
            plt.title("YOLOWorld Classwise Evaluation")
            plt.legend()
            plt.grid()
            outpath = os.path.join(exp_path, "evaluation_classwise.png")
            plt.savefig(outpath)
            plt.close()
            print(f"Saved evaluation classwise plot to {outpath}")
        else:
            print(f"No evaluation data found in {json_file}")
print("Saved visualizations")
