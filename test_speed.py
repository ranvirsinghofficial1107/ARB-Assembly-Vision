import time
from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")

print("Benchmarking 1 epoch with workers=0 and imgsz=320...")
start = time.time()
model.train(
    data="yolo_temp_dataset/data.yaml",
    epochs=1,
    imgsz=320,
    batch=8,
    workers=0,
    device="cpu",
    verbose=False
)
end = time.time()
print(f"Time taken for 1 epoch: {end - start:.2f} seconds")
