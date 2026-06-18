import os
import json
from pathlib import Path
from roboflow import Roboflow

# Credentials
API_KEY = "h4NaN2cmsgWZgk3ZxDLD"
PROJECT_NAME = "gearshift-assembly"

# Local dataset paths
dataset_path = Path("dataset_yolo_1200")
coco_json = Path("gearshift-assembly.coco/train/_annotations.coco.json")

# Initialize Roboflow
rf = Roboflow(api_key=API_KEY)
project = rf.workspace().project(PROJECT_NAME)

# Get the list of original filenames that were already annotated manually
already_annotated = set()
if coco_json.exists():
    with open(coco_json, "r") as f:
        coco_data = json.load(f)
    for img_info in coco_data["images"]:
        filename = img_info["file_name"]
        # Convert to original filename format
        if "_jpg.rf." in filename:
            original_filename = filename.split("_jpg.rf.")[0] + ".jpg"
        else:
            original_filename = filename
        already_annotated.add(original_filename)

print(f"Skipping the {len(already_annotated)} images you already manually annotated.")

# Collect all local images to upload
to_upload = [] # List of tuples: (image_path, label_path, split)

for split in ["train", "val"]:
    images_dir = dataset_path / "images" / split
    labels_dir = dataset_path / "labels" / split
    
    if images_dir.exists():
        for img_name in os.listdir(images_dir):
            if img_name.endswith(".jpg") and img_name not in already_annotated:
                img_path = images_dir / img_name
                label_path = labels_dir / f"{Path(img_name).stem}.txt"
                to_upload.append((img_path, label_path, split))

print(f"Found {len(to_upload)} new images to upload with annotations.")

# Define label map to map YOLO class indices to Roboflow names
label_map = {
    "0": "brush_holder",
    "1": "brush_setter",
    "2": "fixer",
    "3": "gloves",
    "4": "gsl_bracket",
    "5": "insert",
    "6": "rubber_brush",
    "7": "rubber_bush"
}

# Start upload
success_count = 0
for idx, (img_path, label_path, split) in enumerate(to_upload):
    print(f"[{idx+1}/{len(to_upload)}] Uploading {img_path.name} to split '{split}'...")
    try:
        if label_path.exists():
            project.single_upload(
                image_path=str(img_path),
                annotation_path=str(label_path),
                annotation_labelmap=label_map,
                split=split,
                num_retry=3
            )
        else:
            project.single_upload(
                image_path=str(img_path),
                split=split,
                num_retry=3
            )
        success_count += 1
    except Exception as e:
        print(f"Failed to upload {img_path.name}: {e}")

print(f"\nUpload complete! Successfully uploaded {success_count} / {len(to_upload)} images with annotations.")
