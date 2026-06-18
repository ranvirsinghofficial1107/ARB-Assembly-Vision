import os
import json
import shutil
import glob
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from pycocotools import mask as mask_utils

# 1. Paths
coco_dir = Path("gearshift-assembly.coco/train")
coco_json = coco_dir / "_annotations.coco.json"
temp_yolo_dir = Path("./yolo_temp_dataset")

# Recreate temp dataset to use ALL 54 images for training
if temp_yolo_dir.exists():
    shutil.rmtree(temp_yolo_dir)
(temp_yolo_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
(temp_yolo_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
(temp_yolo_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
(temp_yolo_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)

# Parse COCO
with open(coco_json, "r") as f:
    coco_data = json.load(f)

categories = [c for c in coco_data["categories"] if c["id"] != 0]
cat_id_to_idx = {c["id"]: idx for idx, c in enumerate(categories)}
cat_names = [c["name"] for c in categories]

images_info = {img["id"]: img for img in coco_data["images"]}
annotations_by_img = {}
for ann in coco_data["annotations"]:
    img_id = ann["image_id"]
    if img_id not in annotations_by_img:
        annotations_by_img[img_id] = []
    annotations_by_img[img_id].append(ann)

def coco_seg_to_yolo_polygons(ann, width, height):
    yolo_polygons = []
    cls_idx = cat_id_to_idx[ann["category_id"]]
    seg = ann.get("segmentation")
    if seg is not None:
        if isinstance(seg, dict):
            try:
                binary_mask = mask_utils.decode(seg)
                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    epsilon = 0.002 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    if len(approx) >= 3:
                        flat_coords = approx.reshape(-1).tolist()
                        normalized_points = [f"{x / width:.6f} {y / height:.6f}" for x, y in zip(flat_coords[0::2], flat_coords[1::2])]
                        yolo_polygons.append(f"{cls_idx} " + " ".join(normalized_points))
            except Exception as e:
                pass
        elif isinstance(seg, list) and len(seg) > 0:
            for s in seg:
                if len(s) >= 6:
                    normalized_points = [f"{float(x) / width:.6f} {float(y) / height:.6f}" for x, y in zip(s[0::2], s[1::2])]
                    yolo_polygons.append(f"{cls_idx} " + " ".join(normalized_points))
    if not yolo_polygons:
        x_min, y_min, w, h = ann["bbox"]
        rect_poly = [x_min, y_min, x_min+w, y_min, x_min+w, y_min+h, x_min, y_min+h]
        normalized_points = [f"{x / width:.6f} {y / height:.6f}" for x, y in zip(rect_poly[0::2], rect_poly[1::2])]
        yolo_polygons.append(f"{cls_idx} " + " ".join(normalized_points))
    return yolo_polygons

# Copy ALL images to train split (and a few copy to val so YOLO doesn't complain about empty val split)
all_ids = list(images_info.keys())
for idx, img_id in enumerate(all_ids):
    img_info = images_info[img_id]
    src_img_path = coco_dir / img_info["file_name"]
    
    # Save to train
    dest_img_path = temp_yolo_dir / "images" / "train" / img_info["file_name"]
    shutil.copy(src_img_path, dest_img_path)
    
    dest_label_path = temp_yolo_dir / "labels" / "train" / f"{Path(img_info['file_name']).stem}.txt"
    yolo_lines = []
    if img_id in annotations_by_img:
        for ann in annotations_by_img[img_id]:
            if ann["category_id"] not in cat_id_to_idx:
                continue
            yolo_lines.extend(coco_seg_to_yolo_polygons(ann, img_info["width"], img_info["height"]))
    with open(dest_label_path, "w") as lf:
        lf.write("\n".join(yolo_lines))
        
    # Copy first 3 to val to satisfy YOLO validation requirement
    if idx < 3:
        dest_val_img = temp_yolo_dir / "images" / "val" / img_info["file_name"]
        shutil.copy(src_img_path, dest_val_img)
        dest_val_lbl = temp_yolo_dir / "labels" / "val" / f"{Path(img_info['file_name']).stem}.txt"
        with open(dest_val_lbl, "w") as lf:
            lf.write("\n".join(yolo_lines))

# Write data.yaml
data_yaml_content = f"""path: {temp_yolo_dir.resolve()}
train: images/train
val: images/val
names:
"""
for idx, name in enumerate(cat_names):
    data_yaml_content += f"  {idx}: {name}\n"

temp_yaml_path = temp_yolo_dir / "data.yaml"
with open(temp_yaml_path, "w") as yf:
    yf.write(data_yaml_content)

print("Preparing heavy training run for 80 epochs at imgsz=320...")
model = YOLO("yolov8n-seg.pt")
model.train(
    data=str(temp_yaml_path),
    epochs=80,
    imgsz=320,
    batch=8,
    workers=0,
    mosaic=0.0,  # Disable mosaic to speed up and improve small object details
    val=False,   # Disable validation during training to save CPU time
    lr0=0.015,   # Slightly higher learning rate for fast convergence
    device="cpu"
)
print("Heavy training complete!")
