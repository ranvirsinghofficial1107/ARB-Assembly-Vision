import os
import glob
from pathlib import Path
from ultralytics import YOLO

# Find the latest best.pt
possible_paths = [
    "/home/minion/runs/segment/train*/weights/best.pt",
    "runs/segment/train*/weights/best.pt"
]
best_pt_files = []
for pattern in possible_paths:
    best_pt_files.extend(glob.glob(pattern))

best_pt_files.sort(key=os.path.getmtime, reverse=True)
best_model_path = Path(best_pt_files[0])

print(f"Loading model: {best_model_path}")
model = YOLO(best_model_path)

unannotated_dir = Path("./images_1200")
# Filter to only the new video series frames
new_frames = sorted([f for f in os.listdir(unannotated_dir) if f.startswith("rec_20260606_124132")])

detections = []
print("Scanning new frames for class 6...")
for img_name in new_frames:
    img_path = unannotated_dir / img_name
    results = model.predict(img_path, imgsz=224, conf=0.01, verbose=False)
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf_val = float(box.conf[0])
            if cls_id == 6:
                detections.append((img_name, conf_val))

if detections:
    print(f"\nFound {len(detections)} raw predictions of class 6:")
    # Sort by confidence descending
    detections.sort(key=lambda x: x[1], reverse=True)
    for img_name, conf in detections[:20]:
        print(f" - {img_name}: conf={conf:.4f}")
else:
    print("\nNo predictions for class 6 found, even at conf=0.01!")
