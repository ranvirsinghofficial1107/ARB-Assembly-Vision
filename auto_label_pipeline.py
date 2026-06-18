import os
import json
import shutil
from pathlib import Path
from ultralytics import YOLO

# Paths
coco_dir = Path("gearshift-assembly.coco/train")
coco_json = coco_dir / "_annotations.coco.json"
unannotated_dir = Path("./images_1200")
temp_yolo_dir = Path("./yolo_temp_dataset")
final_yolo_dir = Path("./dataset_yolo_1200")

# Create directories
for p in [temp_yolo_dir, final_yolo_dir]:
    (p / "images" / "train").mkdir(parents=True, exist_ok=True)
    (p / "images" / "val").mkdir(parents=True, exist_ok=True)
    (p / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (p / "labels" / "val").mkdir(parents=True, exist_ok=True)

# 1. Parse COCO JSON and convert to YOLO format
print("Converting COCO annotations to YOLO format...")
with open(coco_json, "r") as f:
    coco_data = json.load(f)

# Extract categories (excluding metadata category 0)
categories = [c for c in coco_data["categories"] if c["id"] != 0]
cat_id_to_idx = {c["id"]: idx for idx, c in enumerate(categories)}
cat_names = [c["name"] for c in categories]

# Print category mapping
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

# Process images and write YOLO annotation txt files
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
            cat_id = ann["category_id"]
            if cat_id not in cat_id_to_idx:
                continue
            class_idx = cat_id_to_idx[cat_id]
            
            # COCO bbox: [x_min, y_min, w, h]
            x_min, y_min, w, h = ann["bbox"]
            
            # Convert to YOLO normalized format: [x_center, y_center, w, h]
            x_center = (x_min + w / 2.0) / width
            y_center = (y_min + h / 2.0) / height
            w_norm = w / width
            h_norm = h / height
            
            yolo_lines.append(f"{class_idx} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
            
    annotated_original_names[original_filename] = "\n".join(yolo_lines)

# Split the 54 images: 48 for training, 6 for validation
img_keys = list(images_info.keys())
train_ids = img_keys[:48]
val_ids = img_keys[48:]

# Helper function to copy images and save labels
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
        
        # Reconstruct label lines
        yolo_lines = []
        if img_id in annotations_by_img:
            for ann in annotations_by_img[img_id]:
                cat_id = ann["category_id"]
                if cat_id not in cat_id_to_idx:
                    continue
                class_idx = cat_id_to_idx[cat_id]
                x_min, y_min, w, h = ann["bbox"]
                x_center = (x_min + w / 2.0) / img_info["width"]
                y_center = (y_min + h / 2.0) / img_info["height"]
                w_norm = w / img_info["width"]
                h_norm = h / img_info["height"]
                yolo_lines.append(f"{class_idx} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
                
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

print("Temporary YOLO dataset prepared.")

# 2. Train YOLOv8n model on the 54 images
print("Training auto-labeler YOLOv8n model on the annotated frames...")
model = YOLO("yolov8n.pt")
model.train(
    data=str(temp_yaml_path),
    epochs=30,
    imgsz=320,
    batch=8,
    workers=0,
    device="cpu"  # Force CPU since we don't have GPU torch packages installed
)

# 3. Load trained best weights
import glob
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

# 4. Process all 1200 images to create final dataset
print("Auto-labeling remaining images and generating final dataset...")
all_images = [f for f in os.listdir(unannotated_dir) if f.endswith(".jpg")]
all_images.sort()

# Define final dataset split (90% train, 10% val)
split_idx = int(len(all_images) * 0.9)
train_imgs = all_images[:split_idx]
val_imgs = all_images[split_idx:]

def build_final_split(img_list, split):
    print(f"Generating final {split} split ({len(img_list)} images)...")
    for img_name in img_list:
        src_img_path = unannotated_dir / img_name
        dest_img_path = final_yolo_dir / "images" / split / img_name
        dest_label_path = final_yolo_dir / "labels" / split / f"{Path(img_name).stem}.txt"
        
        # Copy image
        shutil.copy(src_img_path, dest_img_path)
        
        # If we have ground-truth human annotations for this file, use it
        if img_name in annotated_original_names:
            with open(dest_label_path, "w") as lf:
                lf.write(annotated_original_names[img_name])
        else:
            # Predict bounding boxes using our trained YOLOv8 model
            results = trained_model.predict(src_img_path, imgsz=320, conf=0.25, verbose=False)
            yolo_predictions = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    # Get xywh normalized coordinates
                    xywh = box.xywhn[0].tolist()
                    yolo_predictions.append(f"{cls_id} {xywh[0]:.6f} {xywh[1]:.6f} {xywh[2]:.6f} {xywh[3]:.6f}")
            
            with open(dest_label_path, "w") as lf:
                lf.write("\n".join(yolo_predictions))

build_final_split(train_imgs, "train")
build_final_split(val_imgs, "val")

# Write final data.yaml
final_yaml_content = f"""path: {final_yolo_dir.resolve()}
train: images/train
val: images/val
names:
"""
for idx, name in enumerate(cat_names):
    final_yaml_content += f"  {idx}: {name}\n"

final_yaml_path = final_yolo_dir / "data.yaml"
with open(final_yaml_path, "w") as yf:
    yf.write(final_yaml_content)

print(f"\nDone! Your fully auto-labeled dataset of 1200 images is ready at: {final_yolo_dir.resolve()}")
print(f"You can now directly train your final model using this dataset!")
