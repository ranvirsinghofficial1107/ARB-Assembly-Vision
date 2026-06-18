import os
import glob
from pathlib import Path
from ultralytics import YOLO

# Find latest best.pt
possible_paths = [
    "/home/minion/runs/segment/train*/weights/best.pt",
    "runs/segment/train*/weights/best.pt"
]
best_pt_files = []
for pattern in possible_paths:
    best_pt_files.extend(glob.glob(pattern))
best_pt_files.sort(key=os.path.getmtime, reverse=True)
best_model_path = Path(best_pt_files[0])

print(f"Loading: {best_model_path}")
model = YOLO(best_model_path)

train_images = glob.glob("yolo_temp_dataset/images/train/*.jpg")
print(f"Running predictions on {len(train_images)} training images...")

pred_counts = {i: 0 for i in range(8)}
for img_path in train_images:
    results = model.predict(img_path, imgsz=224, conf=0.15, verbose=False)
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            pred_counts[cls_id] += 1

class_names = [
    "brush_holder", "brush_setter", "fixer", "gloves",
    "gsl_bracket", "insert", "rubber_brush", "rubber_bush"
]

print("\nPredicted Instances on the Training Set (conf >= 0.15):")
for idx, name in enumerate(class_names):
    print(f" - {name} (class {idx}): {pred_counts[idx]}")
