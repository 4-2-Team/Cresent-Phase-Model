# update: june 9, 2026
from ultralytics import YOLO
import os

def train_model():
    # Load a pretrained YOLOv8n model
    model = YOLO('yolov8n.pt')

    # Train the model
    # We use mps for Mac GPU acceleration
    # 25 epoch didn't do well, trained with 100 epoch
    results = model.train(
        data='crescent_dataset/data.yaml',
        epochs=100,
        imgsz=640,
        device='mps',
        project='crescent_moon_training',
        name='v1_quick_test'
    )
    
    print("Training complete!")
    print(f"Results saved to: {results.save_dir}")

if __name__ == "__main__":
    train_model()

# update: done
