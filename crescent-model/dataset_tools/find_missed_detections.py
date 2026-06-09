# update: june 9, 2026
import os
import glob
import shutil
from ultralytics import YOLO

def find_missed():
    model_path = 'models/crescent_moon_v1.pt'
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return

    model = YOLO(model_path)
    
    # Target directory for missed detections
    output_dir = 'results/missed_analysis'
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print("Scanning test split for missed detections...")
    
    test_images = glob.glob('crescent_dataset/images/test/*.jpg')
    missed_count = 0
    total_labeled = 0

    for img_path in test_images:
        basename = os.path.basename(img_path)
        name_no_ext, _ = os.path.splitext(basename)
        
        # Check corresponding label file
        lbl_path = f"crescent_dataset/labels/test/{name_no_ext}.txt"
        
        # If label file doesn't exist or is empty, it's a background image (no crescent)
        is_labeled_positive = False
        if os.path.exists(lbl_path) and os.path.getsize(lbl_path) > 0:
            is_labeled_positive = True
            total_labeled += 1
            
        if not is_labeled_positive:
            continue

        # Run prediction on the image
        results = model.predict(source=img_path, conf=0.5, iou=0.45, verbose=False)
        boxes = results[0].boxes
        
        # If no boxes detected, it's a missed detection (False Negative)
        if len(boxes) == 0:
            missed_count += 1
            dest_path = os.path.join(output_dir, basename)
            shutil.copy(img_path, dest_path)
            print(f"Missed: {basename} (copied to {output_dir})")

    print("\n================ MISSED DETECTIONS REPORT ================")
    print(f"Total labeled crescent images in test set: {total_labeled}")
    print(f"Total missed by model (False Negatives): {missed_count}")
    print(f"Missed images saved to: {output_dir}")
    print("==========================================================")

if __name__ == '__main__':
    find_missed()
