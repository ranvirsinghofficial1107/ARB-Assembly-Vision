import os
import torch
from ultralytics import YOLO

def main():
    print("Checking system resources...")
    # Optimize CPU threading for PyTorch
    torch.set_num_threads(4)
    print(f"PyTorch CPU threads restricted to: {torch.get_num_threads()}")

    # Determine device: Use GPU if available, MPS for Apple Silicon, else CPU
    if torch.cuda.is_available():
        device = 0
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    # Load pre-trained object detection model (since the user downloaded yolov8 format)
    print("Loading pre-trained YOLOv8n model...")
    model = YOLO("yolov8n.pt")

    # Start training on the ARB dataset
    # Change 'dataset_arb/data.yaml' to the path of your exported YOLOv8 dataset
    data_path = "dataset_arb/data.yaml"
    
    if not os.path.exists(data_path):
        print(f"\n[Warning] Dataset config '{data_path}' not found.")
        print("Please export your dataset from Roboflow in YOLOv8 format and place it here.")
        return

    print("Starting training...")
    results = model.train(
        data=data_path,
        epochs=30,             # Adjust epochs based on dataset size (30-50 is a good start)
        imgsz=320,             # Keep resolution small (320-480) for real-time performance
        batch=8,
        device=device,
        project="arb_training",
        name="run_detect",
        exist_ok=True
    )
    print("Training finished successfully!")
    
    # Save the output path to easily run it in the GUI
    best_weights = "arb_training/run_detect/weights/best.pt"
    if os.path.exists(best_weights):
        print(f"Best weights saved to: {best_weights}")
        print("Copy these weights to the repository root directory as 'best.pt' to load them automatically in the GUI.")

if __name__ == "__main__":
    main()
