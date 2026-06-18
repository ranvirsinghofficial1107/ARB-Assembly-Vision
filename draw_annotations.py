import os
import cv2
from pathlib import Path

# Paths
dataset_path = Path("dataset_yolo_1200")
images_dir = dataset_path / "images" / "train"
labels_dir = dataset_path / "labels" / "train"
output_dir = Path("visualized_samples")
output_dir.mkdir(exist_ok=True)

# Class names
class_names = [
    "brush_holder",
    "brush_setter",
    "fixer",
    "gloves",
    "gsl_bracket",
    "insert",
    "rubber_brush",
    "rubber_bush"
]

# Curated distinct colors for categories (BGR format)
colors = [
    (0, 255, 0),    # Green
    (255, 0, 0),    # Blue
    (0, 0, 255),    # Red
    (255, 255, 0),  # Cyan
    (0, 255, 255),  # Yellow
    (255, 0, 255),  # Magenta
    (0, 165, 255),  # Orange
    (203, 192, 255) # Pink
]

# Get list of images
images = [f for f in os.listdir(images_dir) if f.endswith(".jpg")]
images.sort()

# Visualize the first 15 images
visualize_count = 15
print(f"Drawing bounding boxes on the first {visualize_count} images...")

for i in range(min(visualize_count, len(images))):
    img_name = images[i]
    img_path = images_dir / img_name
    label_path = labels_dir / f"{Path(img_name).stem}.txt"
    
    # Read image
    img = cv2.imread(str(img_path))
    h, w, _ = img.shape
    
    if label_path.exists():
        with open(label_path, "r") as lf:
            lines = lf.readlines()
            
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
                
            class_idx = int(parts[0])
            x_center = float(parts[1]) * w
            y_center = float(parts[2]) * h
            box_width = float(parts[3]) * w
            box_height = float(parts[4]) * h
            
            # Convert to top-left and bottom-right corners
            x1 = int(x_center - box_width / 2.0)
            y1 = int(y_center - box_height / 2.0)
            x2 = int(x_center + box_width / 2.0)
            y2 = int(y_center + box_height / 2.0)
            
            # Get class name and color
            name = class_names[class_idx] if class_idx < len(class_names) else f"class_{class_idx}"
            color = colors[class_idx % len(colors)]
            
            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            label_text = f"{name}"
            (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - 20), (x1 + text_w, y1), color, -1)
            
            # Write text
            cv2.putText(img, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
    # Save the output image
    output_path = output_dir / f"visualized_{img_name}"
    cv2.imwrite(str(output_path), img)
    print(f" - Saved: {output_path.name}")

print(f"\nDone! Open the folder '{output_dir.resolve()}' to view your annotated images.")
