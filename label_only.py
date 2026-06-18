import os
import json
import shutil
import glob
from pathlib import Path
from ultralytics import YOLO

# 1. Paths
original_frames_dir = Path("images_1200")
final_yolo_dir = Path("dataset_yolo_1200")
coco_json = Path("gearshift-assembly.coco/train/_annotations.coco.json")

# Clean and recreate final folder
if final_yolo_dir.exists():
    shutil.rmtree(final_yolo_dir)

for split in ["train", "val"]:
    (final_yolo_dir / "images" / split).mkdir(parents=True, exist_ok=True)
    (final_yolo_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

# 2. Find the latest best.pt
possible_paths = [
    "/home/minion/runs/detect/train*/weights/best.pt",
    "runs/detect/train*/weights/best.pt"
]
best_pt_files = []
for pattern in possible_paths:
    best_pt_files.extend(glob.glob(pattern))

if best_pt_files:
    best_pt_files.sort(key=os.path.getmtime, reverse=True)
    best_model_path = Path(best_pt_files[0])
else:
    raise FileNotFoundError("Could not find any best.pt weights!")

print(f"Loading trained model weights from: {best_model_path}")
trained_model = YOLO(best_model_path)

# 3. Load human annotations
print("Loading baseline human annotations...")
annotated_original_names = {}
if coco_json.exists():
    with open(coco_json, "r") as f:
        coco_data = json.load(f)
    
    # Map category_id to YOLO class index (category 0 "parts" is skipped, so cat_id - 1)
    categories = [c for c in coco_data["categories"] if c["id"] != 0]
    cat_id_to_idx = {c["id"]: idx for idx, c in enumerate(categories)}
    
    # Map image_id to filename
    image_id_to_name = {}
    for img_info in coco_data["images"]:
        filename = img_info["file_name"]
        if "_jpg.rf." in filename:
            original_filename = filename.split("_jpg.rf.")[0] + ".jpg"
        else:
            original_filename = filename
        image_id_to_name[img_info["id"]] = (original_filename, img_info["width"], img_info["height"])
        
    # Group annotations by image_id
    image_annotations = {}
    for ann in coco_data["annotations"]:
        img_id = ann["image_id"]
        if img_id not in image_annotations:
            image_annotations[img_id] = []
        image_annotations[img_id].append(ann)
        
    # Build YOLO label strings
    for img_id, anns in image_annotations.items():
        if img_id not in image_id_to_name:
            continue
        original_name, width, height = image_id_to_name[img_id]
        
        yolo_lines = []
        for ann in anns:
            cat_id = ann["category_id"]
            if cat_id not in cat_id_to_idx:
                continue
            cls_idx = cat_id_to_idx[cat_id]
            x_min, y_min, w, h = ann["bbox"]
            
            x_center = (x_min + w / 2.0) / width
            y_center = (y_min + h / 2.0) / height
            w_norm = w / width
            h_norm = h / height
            
            yolo_lines.append(f"{cls_idx} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
            
        annotated_original_names[original_name] = "\n".join(yolo_lines)

# 4. Generate final dataset with class-specific thresholds
all_frames = sorted([f for f in os.listdir(original_frames_dir) if f.endswith(".jpg")])
total_frames = len(all_frames)
print(f"Generating final dataset for {total_frames} images...")

for i, img_name in enumerate(all_frames):
    # Split: 90% train, 10% val
    split = "train" if (i % 10 != 0) else "val"
    
    src_img_path = original_frames_dir / img_name
    dest_img_path = final_yolo_dir / "images" / split / img_name
    dest_label_path = final_yolo_dir / "labels" / split / f"{Path(img_name).stem}.txt"
    
    # Copy image
    shutil.copy(src_img_path, dest_img_path)
    
    # If we have human annotations, use them (don't overwrite ground truth)
    if img_name in annotated_original_names:
        with open(dest_label_path, "w") as lf:
            lf.write(annotated_original_names[img_name])
    else:
        # Predict bounding boxes
        results = trained_model.predict(src_img_path, imgsz=320, conf=0.25, verbose=False)
        yolo_predictions = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0])
                
                # Apply class-specific confidence thresholds
                if cls_id == 3:  # gloves
                    if conf_val < 0.70:
                        continue
                else:            # all other parts
                    if conf_val < 0.35:
                        continue
                
                # Get xywh normalized coordinates
                xywh = box.xywhn[0].tolist()
                yolo_predictions.append(f"{cls_id} {xywh[0]:.6f} {xywh[1]:.6f} {xywh[2]:.6f} {xywh[3]:.6f}")
        
        with open(dest_label_path, "w") as lf:
            lf.write("\n".join(yolo_predictions))

# Create data.yaml
data_yaml_content = f"""path: {final_yolo_dir.resolve()}
train: images/train
val: images/val

names:
  0: brush_holder
  1: brush_setter
  2: fixer
  3: gloves
  4: gsl_bracket
  5: insert
  6: rubber_brush
  7: rubber_bush
"""

with open(final_yolo_dir / "data.yaml", "w") as f:
    f.write(data_yaml_content.strip())

print(f"\nDone! Updated dataset generated at: {final_yolo_dir.resolve()}")
