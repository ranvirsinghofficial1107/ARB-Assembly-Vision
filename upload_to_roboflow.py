import os
from roboflow import Roboflow

# 1. Roboflow Credentials configured from user input:
API_KEY = "h4NaN2cmsgWZgk3ZxDLD"
PROJECT_NAME = "gearshift-assembly"

# 2. Path to the folder containing your 1200 extracted images
image_folder = "./images_1200"

# Initialize Roboflow
rf = Roboflow(api_key=API_KEY)
project = rf.workspace().project(PROJECT_NAME)

# List all extracted images
images = [f for f in os.listdir(image_folder) if f.endswith(".jpg")]
images.sort()

print(f"Starting automatic upload of {len(images)} images to Roboflow...")

success_count = 0
for idx, img_name in enumerate(images):
    img_path = os.path.join(image_folder, img_name)
    try:
        # Upload to Roboflow (it automatically handles duplicate checking)
        project.single_upload(
            image_path=img_path,
            num_retry=3
        )
        success_count += 1
        print(f"[{idx+1}/{len(images)}] Successfully uploaded: {img_name}")
    except Exception as e:
        print(f"[{idx+1}/{len(images)}] Failed to upload {img_name}: {e}")

print(f"\nUpload complete! Successfully uploaded {success_count} / {len(images)} images.")
