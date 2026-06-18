import json
from pathlib import Path

coco_json = Path("gearshift-assembly.coco/train/_annotations.coco.json")

with open(coco_json, "r") as f:
    data = json.load(f)

# Find category ID for gloves
gloves_id = None
for cat in data["categories"]:
    if cat["name"] == "gloves":
        gloves_id = cat["id"]
        break

print(f"Gloves Category ID: {gloves_id}")

# Group annotations by image
image_to_cats = {}
for img in data["images"]:
    image_to_cats[img["id"]] = []

for ann in data["annotations"]:
    img_id = ann["image_id"]
    cat_id = ann["category_id"]
    if img_id in image_to_cats:
        image_to_cats[img_id].append(cat_id)

has_gloves = 0
no_gloves = 0

for img_id, cat_list in image_to_cats.items():
    if gloves_id in cat_list:
        has_gloves += 1
    else:
        no_gloves += 1

print(f"Total baseline images: {len(data['images'])}")
print(f"Images WITH gloves annotated: {has_gloves}")
print(f"Images WITHOUT gloves annotated: {no_gloves}")
