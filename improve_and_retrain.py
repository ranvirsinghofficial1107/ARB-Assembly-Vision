"""
Improve & Retrain GSL Assembly Model
=====================================
Improvements over previous training:
1. Remove duplicate label lines (55 files affected)
2. Remove useless 'no_gloves' class (only 8 samples) and remap indices
3. Increase resolution: 320 → 480 (better small-object detection)
4. Increase epochs: 15 → 50 with patience-based early stopping
5. Enable validation during training to monitor overfitting
6. Better augmentation for assembly-line scenario
7. Use cosine LR scheduler for smoother convergence
"""

import os
import shutil
import torch
from pathlib import Path
from collections import Counter

# ─── CONFIG ────────────────────────────────────────────────────────────────────
DATASET_SRC   = Path("/home/minion/Desktop/Re-imagning/dataset_yolo_1200")
DATASET_CLEAN = Path("/home/minion/Desktop/Re-imagning/dataset_clean")
BASE_MODEL    = "yolov8n-seg.pt"

# Old class mapping (9 classes from Roboflow):
#   0: brush_holder, 1: brush_setter, 2: fixer, 3: gloves,
#   4: gsl_bracket,  5: insert,       6: no_gloves, 7: rubber_brush, 8: rubber_bush

# New class mapping (8 classes — drop 'no_gloves'):
#   0: brush_holder, 1: brush_setter, 2: fixer, 3: gloves,
#   4: gsl_bracket,  5: insert,       6: rubber_brush, 7: rubber_bush

# Remap: old_id → new_id (class 6 removed, 7→6, 8→7)
REMAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 7: 6, 8: 7}
DROP_CLASS = 6  # no_gloves

NEW_CLASS_NAMES = [
    "brush_holder", "brush_setter", "fixer", "gloves",
    "gsl_bracket", "insert", "rubber_brush", "rubber_bush"
]


def clean_dataset():
    """Clean, deduplicate, and remap the dataset."""
    print("=" * 60)
    print("STEP 1: CLEANING DATASET")
    print("=" * 60)

    # Recreate clean dataset directory
    if DATASET_CLEAN.exists():
        shutil.rmtree(DATASET_CLEAN)

    stats = {
        "files_processed": 0,
        "duplicates_removed": 0,
        "no_gloves_removed": 0,
        "labels_remapped": 0,
        "empty_labels": 0,
    }

    for split_src, split_dst in [("train", "train"), ("valid", "val")]:
        src_img_dir = DATASET_SRC / split_src / "images"
        src_lbl_dir = DATASET_SRC / split_src / "labels"
        dst_img_dir = DATASET_CLEAN / "images" / split_dst
        dst_lbl_dir = DATASET_CLEAN / "labels" / split_dst
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_file in sorted(src_img_dir.glob("*.*")):
            if img_file.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue

            lbl_file = src_lbl_dir / f"{img_file.stem}.txt"

            # Copy image
            shutil.copy2(img_file, dst_img_dir / img_file.name)

            # Process label
            if lbl_file.exists():
                raw_lines = lbl_file.read_text().strip().split("\n")
                raw_lines = [l.strip() for l in raw_lines if l.strip()]

                # Deduplicate
                before_count = len(raw_lines)
                seen = set()
                unique_lines = []
                for line in raw_lines:
                    if line not in seen:
                        seen.add(line)
                        unique_lines.append(line)
                stats["duplicates_removed"] += (before_count - len(unique_lines))

                # Remap classes and drop no_gloves
                clean_lines = []
                for line in unique_lines:
                    parts = line.split()
                    old_cls = int(parts[0])

                    if old_cls == DROP_CLASS:
                        stats["no_gloves_removed"] += 1
                        continue

                    if old_cls in REMAP:
                        new_cls = REMAP[old_cls]
                        if new_cls != old_cls:
                            stats["labels_remapped"] += 1
                        clean_lines.append(f"{new_cls} " + " ".join(parts[1:]))
                    else:
                        print(f"  WARNING: Unknown class {old_cls} in {lbl_file.name}")

                if not clean_lines:
                    stats["empty_labels"] += 1

                (dst_lbl_dir / f"{img_file.stem}.txt").write_text("\n".join(clean_lines))
            else:
                # No label file — create empty one
                (dst_lbl_dir / f"{img_file.stem}.txt").write_text("")
                stats["empty_labels"] += 1

            stats["files_processed"] += 1

    # Write data.yaml
    yaml_content = f"""path: {DATASET_CLEAN.resolve()}
train: images/train
val: images/val

nc: {len(NEW_CLASS_NAMES)}
names: {NEW_CLASS_NAMES}
"""
    (DATASET_CLEAN / "data.yaml").write_text(yaml_content)

    print(f"  Files processed:     {stats['files_processed']}")
    print(f"  Duplicate lines removed: {stats['duplicates_removed']}")
    print(f"  no_gloves dropped:   {stats['no_gloves_removed']}")
    print(f"  Labels remapped:     {stats['labels_remapped']}")
    print(f"  Empty label files:   {stats['empty_labels']}")
    print(f"  Clean dataset at:    {DATASET_CLEAN.resolve()}")
    print()

    # Verify class distribution
    print("  New class distribution (train):")
    class_counts = Counter()
    for lbl in (DATASET_CLEAN / "labels" / "train").glob("*.txt"):
        for line in lbl.read_text().strip().split("\n"):
            if line.strip():
                cls = int(line.split()[0])
                class_counts[cls] += 1
    for i, name in enumerate(NEW_CLASS_NAMES):
        print(f"    {i}: {name:<20} {class_counts.get(i, 0):>5} annotations")
    print()
    return stats


def train_improved():
    """Train with improved hyperparameters."""
    from ultralytics import YOLO

    print("=" * 60)
    print("STEP 2: TRAINING IMPROVED MODEL")
    print("=" * 60)

    torch.set_num_threads(4)
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")
    print(f"  Base model: {BASE_MODEL}")
    print(f"  Dataset: {DATASET_CLEAN / 'data.yaml'}")
    print()

    model = YOLO(BASE_MODEL)

    results = model.train(
        data=str(DATASET_CLEAN / "data.yaml"),

        # Resolution & epochs — key improvements
        imgsz=480,              # Up from 320 → much better for small parts
        epochs=50,              # Up from 15 → more learning time
        patience=10,            # Early stopping if no improvement for 10 epochs

        # Batch & workers
        batch=4,                # Smaller batch for CPU memory (480px uses more RAM)
        workers=0,              # CPU-safe

        # Learning rate
        lr0=0.01,               # Default learning rate
        lrf=0.01,               # Cosine decay to 1% of lr0
        cos_lr=True,            # Cosine LR scheduler

        # Augmentation — tuned for assembly line
        hsv_h=0.01,             # Minimal hue shift (parts have consistent color)
        hsv_s=0.3,              # Moderate saturation variation
        hsv_v=0.3,              # Moderate brightness variation
        degrees=5.0,            # Small rotation (camera is mostly fixed)
        translate=0.1,          # Small translation
        scale=0.3,              # Moderate scale variation
        flipud=0.0,             # No vertical flip (assembly has fixed orientation)
        fliplr=0.3,             # Occasional horizontal flip
        mosaic=0.5,             # Reduced mosaic (default 1.0 can hurt small objects)
        mixup=0.0,              # No mixup (parts need clear boundaries)
        copy_paste=0.1,         # Light copy-paste augmentation

        # Validation
        val=True,               # Enable validation during training!

        # Output
        project="gsl_training",
        name="improved_v2",
        exist_ok=True,
        device=device,

        # Logging
        verbose=True,
    )

    print()
    print("=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    best_path = Path("gsl_training/improved_v2/weights/best.pt")
    print(f"  Best weights: {best_path.resolve()}")
    print()

    # Run final validation
    print("Running final validation...")
    metrics = model.val(
        data=str(DATASET_CLEAN / "data.yaml"),
        imgsz=480,
        batch=4,
        device=device,
        workers=0,
    )

    print()
    print("=" * 60)
    print("FINAL METRICS (BOUNDING BOX)")
    print("=" * 60)
    print(f"  mAP50:      {metrics.box.map50:.4f}  ({metrics.box.map50*100:.1f}%)")
    print(f"  mAP50-95:   {metrics.box.map:.4f}  ({metrics.box.map*100:.1f}%)")
    print(f"  Precision:  {metrics.box.mp:.4f}  ({metrics.box.mp*100:.1f}%)")
    print(f"  Recall:     {metrics.box.mr:.4f}  ({metrics.box.mr*100:.1f}%)")
    print()

    print("PER-CLASS (BOUNDING BOX):")
    print("-" * 70)
    print(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'mAP50':>10} {'mAP50-95':>10}")
    print("-" * 70)
    for i, (p, r, ap50, ap) in enumerate(zip(
        metrics.box.p, metrics.box.r, metrics.box.ap50, metrics.box.ap)):
        name = NEW_CLASS_NAMES[i] if i < len(NEW_CLASS_NAMES) else f"class_{i}"
        print(f"{name:<20} {p:>10.3f} {r:>10.3f} {ap50:>10.3f} {ap:>10.3f}")
    print("-" * 70)

    if hasattr(metrics, 'seg') and metrics.seg is not None:
        print()
        print("SEGMENTATION (MASK) METRICS:")
        print(f"  Mask mAP50:      {metrics.seg.map50:.4f}  ({metrics.seg.map50*100:.1f}%)")
        print(f"  Mask mAP50-95:   {metrics.seg.map:.4f}  ({metrics.seg.map*100:.1f}%)")

    return metrics


if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║      GSL ASSEMBLY MODEL — IMPROVEMENT PIPELINE         ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print("║  Improvements:                                         ║")
    print("║  • Remove duplicate labels (55 files)                  ║")
    print("║  • Drop useless 'no_gloves' class (8 samples)          ║")
    print("║  • Resolution: 320px → 480px                           ║")
    print("║  • Epochs: 15 → 50 (with early stopping)               ║")
    print("║  • Enable validation monitoring                        ║")
    print("║  • Tuned augmentation for assembly line                 ║")
    print("║  • Cosine LR scheduler                                 ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    clean_dataset()
    train_improved()
