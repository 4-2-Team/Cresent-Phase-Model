# update: june 9, 2026
from ultralytics import YOLO
import os
import glob

# 1. Load your newly trained model
# Note: we use the 'best.pt' weights that training just created
model_path = 'models/crescent_moon_v1.pt'
model = YOLO(model_path)

# 2. Run detection on all images in the test folder
test_images = glob.glob('crescent_dataset/images/test/*.jpg')
if not test_images:
    print("No test images found!")
else:
    print(f"Running detection on {len(test_images)} images...")

    # 3. Run Inference on the entire folder with tuned NMS (conf=0.5, iou=0.45)
    results = model.predict(source='crescent_dataset/images/test/', save=True, project='crescent_moon_detections', name='final_test_batch', conf=0.5, iou=0.45)

    print(f"Detection complete! Check all results in: runs/detect/crescent_moon_detections/final_test_batch")

