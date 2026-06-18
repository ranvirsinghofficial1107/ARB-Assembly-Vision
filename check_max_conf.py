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

if best_pt_files:
    best_pt_files.sort(key=os.path.getmtime, reverse=True)
    best_model_path = Path(best_pt_files[0])
else:
    raise FileNotFoundError("Could not find best.pt!")

print(f"Loading: {best_model_path}")
model = YOLO(best_model_path)

unannotated_dir = Path("./images_1200")
all_frames = sorted([f for f in os.listdir(unannotated_dir) if f.endswith(".jpg")])

max_conf = {5: 0.0, 6: 0.0}
count_detected = {5: 0, 6: 0}

print("Scanning all 1200 images for max confidence of class 5 and 6...")
for i, img_name in enumerate(all_frames):
    img_path = unannotated_dir / img_name
    # Predict with conf=0.01 to capture everything
    results = model.predict(img_path, imgsz=320, conf=0.01, verbose=False)
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf_val = float(box.conf[0])
            if cls_id in [5, 6]:
                if conf_val > max_conf[cls_id]:
                    max_conf[cls_id] = conf_val
                if conf_val >= 0.10:
                    count_detected[cls_id] += 1

print("\nResults:")
print(f"Class 5 (insert) - Max Confidence: {max_conf[5]:.4f}, Count with conf >= 0.10: {count_detected[5]}")
print(f"Class 6 (rubber_brush) - Max Confidence: {max_conf[6]:.4f}, Count with conf >= 0.10: {count_detected[6]}")
