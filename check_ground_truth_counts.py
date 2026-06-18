import os
import glob
from pathlib import Path

train_labels = glob.glob("yolo_temp_dataset/labels/train/*.txt")
val_labels = glob.glob("yolo_temp_dataset/labels/val/*.txt")

class_counts_train = {i: 0 for i in range(8)}
class_counts_val = {i: 0 for i in range(8)}

for f in train_labels:
    with open(f, "r") as lf:
        for line in lf:
            parts = line.strip().split()
            if parts:
                cls_id = int(parts[0])
                class_counts_train[cls_id] += 1

for f in val_labels:
    with open(f, "r") as lf:
        for line in lf:
            parts = line.strip().split()
            if parts:
                cls_id = int(parts[0])
                class_counts_val[cls_id] += 1

class_names = [
    "brush_holder", "brush_setter", "fixer", "gloves",
    "gsl_bracket", "insert", "rubber_brush", "rubber_bush"
]

print("Ground Truth Instances in Train Split (48 images):")
for idx, name in enumerate(class_names):
    print(f" - {name} (class {idx}): {class_counts_train[idx]}")

print("\nGround Truth Instances in Val Split (6 images):")
for idx, name in enumerate(class_names):
    print(f" - {name} (class {idx}): {class_counts_val[idx]}")
