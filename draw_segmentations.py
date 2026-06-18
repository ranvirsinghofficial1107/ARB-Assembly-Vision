import os
import cv2
import numpy as np
from pathlib import Path

# Paths
dataset_dir = Path("dataset_yolo_1200")
output_dir = Path("visualized_samples_seg")

if output_dir.exists():
    import shutil
    shutil.rmtree(output_dir)
output_dir.mkdir(exist_ok=True)

# Color palette for the 8 classes (BGR format)
colors = [
    (255, 0, 0),     # 0: brush_holder (Blue)
    (0, 255, 0),     # 1: brush_setter (Green)
    (0, 0, 255),     # 2: fixer (Red)
    (255, 255, 0),   # 3: gloves (Cyan)
    (255, 0, 255),   # 4: gsl_bracket (Magenta)
    (0, 255, 255),   # 5: insert (Yellow)
    (128, 0, 128),   # 6: rubber_brush (Purple)
    (0, 128, 128)    # 7: rubber_bush (Teal)
]

class_names = [
    "brush_holder", "brush_setter", "fixer", "gloves",
    "gsl_bracket", "insert", "rubber_brush", "rubber_bush"
]

# Get the first 15 images in the train split
images_dir = dataset_dir / "images" / "train"
labels_dir = dataset_dir / "labels" / "train"

if not images_dir.exists():
    print(f"Directory {images_dir} does not exist yet!")
    exit(1)

all_images = sorted([f for f in os.listdir(images_dir) if f.endswith(".jpg")])

# Draw on some images with annotations (specifically from the active workspace)
visualized_count = 0
for img_name in all_images:
    label_name = f"{Path(img_name).stem}.txt"
    label_path = labels_dir / label_name
    
    if not label_path.exists() or os.path.getsize(label_path) == 0:
        continue
        
    img_path = images_dir / img_name
    img = cv2.imread(str(img_path))
    H, W, _ = img.shape
    
    overlay = img.copy()
    
    with open(label_path, "r") as lf:
        lines = lf.readlines()
        
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7: # Need at least a class and 3 points (6 coordinates)
            continue
            
        cls_id = int(parts[0])
        coords = list(map(float, parts[1:]))
        
        # Convert normalized coordinates back to pixels
        pts = []
        for x, y in zip(coords[0::2], coords[1::2]):
            pts.append([int(x * W), int(y * H)])
            
        pts = np.array(pts, np.int32)
        pts = pts.reshape((-1, 1, 2))
        
        color = colors[cls_id % len(colors)]
        name = class_names[cls_id]
        
        # Fill polygon on overlay
        cv2.fillPoly(overlay, [pts], color)
        # Draw outline on image
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)
        
        # Label text position (use the first vertex)
        text_pos = (pts[0][0][0], pts[0][0][1] - 5)
        cv2.putText(img, name, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        
    # Apply semi-transparent overlay
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
    
    # Save visualized image
    dest_path = output_dir / f"visualized_{img_name}"
    cv2.imwrite(str(dest_path), img)
    print(f" - Saved: {dest_path.name}")
    
    visualized_count += 1
    if visualized_count >= 15:
        break

print(f"\nDone! Visualized segmentations saved to: {output_dir.resolve()}")
