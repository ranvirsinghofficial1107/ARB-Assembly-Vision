import json
from pathlib import Path

coco_json = Path("gearshift-assembly.coco/train/_annotations.coco.json")

with open(coco_json, "r") as f:
    data = json.load(f)

for idx, ann in enumerate(data["annotations"]):
    seg = ann.get("segmentation")
    if seg is None:
        continue
    
    # Check if dict (RLE)
    if isinstance(seg, dict):
        print(f"Annotation {idx} is a DICT: keys={seg.keys()}")
        continue
        
    # Check if list
    if isinstance(seg, list):
        for sub_idx, sub in enumerate(seg):
            if not isinstance(sub, list):
                print(f"Annotation {idx}, sub {sub_idx} is NOT a list: type={type(sub)}, value={sub}")
                continue
            for val_idx, val in enumerate(sub):
                if not isinstance(val, (int, float)):
                    print(f"Annotation {idx}, sub {sub_idx}, val {val_idx} is NOT a number: type={type(val)}, value={val}")

