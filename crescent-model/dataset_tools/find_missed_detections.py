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

    splits = ['train', 'val', 'test']

    print("Scanning dataset splits for missed detections...")
    
    for split in splits:
        split_output_dir = os.path.join(output_dir, split)
        os.makedirs(split_output_dir, exist_ok=True)
        
        img_dir = f'crescent_dataset/images/{split}'
        images = glob.glob(os.path.join(img_dir, '*.jpg'))
        
        missed_count = 0
        total_labeled = 0
        
        print(f"\n--- Scanning {split.upper()} Split ---")
        for img_path in images:
            basename = os.path.basename(img_path)
            name_no_ext, _ = os.path.splitext(basename)
            
            # Check corresponding label file
            lbl_path = f"crescent_dataset/labels/{split}/{name_no_ext}.txt"
            
            # If label file doesn't exist or is empty, skip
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
                dest_path = os.path.join(split_output_dir, basename)
                shutil.copy(img_path, dest_path)
                print(f"  Missed in {split}: {basename}")

        print(f"Summary for {split.upper()}: Labeled={total_labeled}, Missed={missed_count} ({missed_count/total_labeled*100:.2f}%)")

    print(f"\nAll missed images saved in subdirectories at: {output_dir}")

if __name__ == '__main__':
    find_missed()
