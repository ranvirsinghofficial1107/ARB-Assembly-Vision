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
unannotated_dir = Path("./images_1200")
temp_yolo_dir = Path("./yolo_temp_dataset")
final_yolo_dir = Path("./dataset_yolo_1200")

# Clean old directories to ensure a clean run
for p in [temp_yolo_dir, final_yolo_dir]:
    if p.exists():
        shutil.rmtree(p)
    (p / "images" / "train").mkdir(parents=True, exist_ok=True)
    (p / "images" / "val").mkdir(parents=True, exist_ok=True)
    (p / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (p / "labels" / "val").mkdir(parents=True, exist_ok=True)

# 2. Parse COCO JSON and convert to YOLO Segmentation format
print("Converting COCO segmentation annotations to YOLO format...")
with open(coco_json, "r") as f:
    coco_data = json.load(f)

# Extract categories (excluding metadata category 0)
categories = [c for c in coco_data["categories"] if c["id"] != 0]
cat_id_to_idx = {c["id"]: idx for idx, c in enumerate(categories)}
cat_names = [c["name"] for c in categories]

print("Category mapping:")
for c in categories:
    print(f" - {c['name']}: {cat_id_to_idx[c['id']]}")

# Build image lookup
images_info = {img["id"]: img for img in coco_data["images"]}

# Group annotations by image_id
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
            # RLE Mask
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
                print(f"Error decoding RLE for annotation {ann.get('id')}: {e}")
        elif isinstance(seg, list) and len(seg) > 0:
            # Polygon list
            for s in seg:
                if len(s) >= 6:
                    normalized_points = [f"{float(x) / width:.6f} {float(y) / height:.6f}" for x, y in zip(s[0::2], s[1::2])]
                    yolo_polygons.append(f"{cls_idx} " + " ".join(normalized_points))
                    
    # If no polygons were successfully parsed, fallback to bbox
    if not yolo_polygons:
        x_min, y_min, w, h = ann["bbox"]
        rect_poly = [x_min, y_min, x_min+w, y_min, x_min+w, y_min+h, x_min, y_min+h]
        normalized_points = [f"{x / width:.6f} {y / height:.6f}" for x, y in zip(rect_poly[0::2], rect_poly[1::2])]
        yolo_polygons.append(f"{cls_idx} " + " ".join(normalized_points))
        
    return yolo_polygons

# Process images and write YOLO segmentation label files
annotated_original_names = {} # Maps original filename -> ground-truth txt content

for img_id, img_info in images_info.items():
    filename = img_info["file_name"]
    width = img_info["width"]
    height = img_info["height"]
    
    # Reconstruct original filename (remove Roboflow's random hash suffix)
    if "_jpg.rf." in filename:
        original_filename = filename.split("_jpg.rf.")[0] + ".jpg"
    else:
        original_filename = filename
        
    yolo_lines = []
    if img_id in annotations_by_img:
        for ann in annotations_by_img[img_id]:
            if ann["category_id"] not in cat_id_to_idx:
                continue
            yolo_lines.extend(coco_seg_to_yolo_polygons(ann, width, height))
                
    annotated_original_names[original_filename] = "\n".join(yolo_lines)

# Split the 54 images: 48 for training, 6 for validation
img_keys = list(images_info.keys())
train_ids = img_keys[:48]
val_ids = img_keys[48:]

# Helper function to save baseline labels
def save_yolo_split(img_ids, split):
    for img_id in img_ids:
        img_info = images_info[img_id]
        src_img_path = coco_dir / img_info["file_name"]
        
        # Save image
        dest_img_path = temp_yolo_dir / "images" / split / img_info["file_name"]
        shutil.copy(src_img_path, dest_img_path)
        
        # Save label
        filename_base = Path(img_info["file_name"]).stem
        dest_label_path = temp_yolo_dir / "labels" / split / f"{filename_base}.txt"
        
        # Write segmentation lines
        yolo_lines = []
        if img_id in annotations_by_img:
            for ann in annotations_by_img[img_id]:
                if ann["category_id"] not in cat_id_to_idx:
                    continue
                yolo_lines.extend(coco_seg_to_yolo_polygons(ann, img_info["width"], img_info["height"]))
                    
        with open(dest_label_path, "w") as lf:
            lf.write("\n".join(yolo_lines))

save_yolo_split(train_ids, "train")
save_yolo_split(val_ids, "val")

# Write temporary data.yaml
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

print("Temporary YOLO Segmentation dataset prepared.")

# 3. Train YOLOv8n-seg model on the 54 images
print("Skipping training since weights are already trained...")
model = YOLO("yolov8n-seg.pt")
# model.train(
#     data=str(temp_yaml_path),
#     epochs=30,
#     imgsz=320,
#     batch=8,
#     workers=0,
#     device="cpu"
# )

# 4. Load trained best weights
import glob
possible_paths = [
    "/home/minion/runs/segment/train*/weights/best.pt",
    "runs/segment/train*/weights/best.pt"
]
best_pt_files = []
for pattern in possible_paths:
    best_pt_files.extend(glob.glob(pattern))

if best_pt_files:
    best_pt_files.sort(key=os.path.getmtime, reverse=True)
    best_model_path = Path(best_pt_files[0])
else:
    raise FileNotFoundError("Could not find any best.pt weights in runs/segment!")

print(f"Loading trained segmentation model weights from: {best_model_path}")
trained_model = YOLO(best_model_path)

# 5. Process all 1200 images to create final segmentation dataset
all_frames = sorted([f for f in os.listdir(unannotated_dir) if f.endswith(".jpg")])
total_frames = len(all_frames)
print(f"Generating final segmentation dataset for {total_frames} images...")

for i, img_name in enumerate(all_frames):
    # Split: 90% train, 10% val
    split = "train" if (i % 10 != 0) else "val"
    
    src_img_path = unannotated_dir / img_name
    dest_img_path = final_yolo_dir / "images" / split / img_name
    dest_label_path = final_yolo_dir / "labels" / split / f"{Path(img_name).stem}.txt"
    
    # Copy image
    shutil.copy(src_img_path, dest_img_path)
    
    # If we have human annotations, use them (don't overwrite ground truth)
    if img_name in annotated_original_names:
        with open(dest_label_path, "w") as lf:
            lf.write(annotated_original_names[img_name])
    else:
        # Predict polygons using segmentation model
        results = trained_model.predict(src_img_path, imgsz=320, conf=0.25, verbose=False)
        yolo_predictions = []
        for r in results:
            if r.masks is not None:
                # Iterate over detections
                for box, poly_norm in zip(r.boxes, r.masks.xyn):
                    cls_id = int(box.cls[0])
                    conf_val = float(box.conf[0])
                    
                    # Apply class-specific confidence thresholds
                    if cls_id == 3:  # gloves
                        if conf_val < 0.70:
                            continue
                    elif cls_id in [5, 6]:  # insert, rubber_brush
                        if conf_val < 0.20:
                            continue
                    else:            # all other parts
                        if conf_val < 0.35:
                            continue
                            
                    # Flatten the normalized polygon coordinates (x1 y1 x2 y2 ...)
                    flat_coords = poly_norm.reshape(-1).tolist()
                    if len(flat_coords) >= 6: # Valid polygon has at least 3 vertices
                        coord_str = " ".join([f"{val:.6f}" for val in flat_coords])
                        yolo_predictions.append(f"{cls_id} {coord_str}")
        
        with open(dest_label_path, "w") as lf:
            lf.write("\n".join(yolo_predictions))

# Create final data.yaml
final_yaml_content = f"""path: {final_yolo_dir.resolve()}
train: images/train
val: images/val

names:
"""
for idx, name in enumerate(cat_names):
    final_yaml_content += f"  {idx}: {name}\n"

with open(final_yolo_dir / "data.yaml", "w") as f:
    f.write(final_yaml_content.strip())

print(f"\nDone! Fully segmented dataset of 1200 images is ready at: {final_yolo_dir.resolve()}")
