import os
import torch
from ultralytics import YOLO

def main():
    print("Checking system resources...")
    # Optimize CPU threading for PyTorch
    torch.set_num_threads(4)
    print(f"PyTorch CPU threads restricted to: {torch.get_num_threads()}")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load pre-trained segment model
    print("Loading pre-trained YOLOv8n-seg model...")
    model = YOLO("yolov8n-seg.pt")

    # Start training on the 1200-image split dataset
    print("Starting optimized training for 15 epochs...")
    results = model.train(
        data="dataset_yolo_1200/data.yaml",
        epochs=15,
        imgsz=320,
        batch=8,
        device=device,
        workers=0,
        val=False,
        project="gsl_training",
        name="run_1200",
        exist_ok=True
    )
    print("Training finished successfully!")
    
    # Run a final validation epoch manually to print evaluation metrics
    print("Running final validation metrics evaluation...")
    metrics = model.val(data="dataset_yolo_1200/data.yaml", imgsz=320, batch=8, device=device, workers=0)
    print("Validation finished!")
    print(f"Best weights saved to: gsl_training/run_1200/weights/best.pt")

if __name__ == "__main__":
    main()
