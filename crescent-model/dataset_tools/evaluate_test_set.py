# update: june 9, 2026
from ultralytics import YOLO
import glob
import os

def evaluate_split(model, split_name):
    img_dir = f'crescent_dataset/images/{split_name}/'
    images = glob.glob(os.path.join(img_dir, '*.jpg'))
    total = len(images)
    if total == 0:
        return None

    results = model.predict(source=img_dir, conf=0.5, iou=0.45, verbose=False)

    detected_count = 0
    bg_count = 0
    double_detected_count = 0

    for r in results:
        boxes = r.boxes
        num_boxes = len(boxes)
        if num_boxes > 0:
            detected_count += 1
            if num_boxes > 1:
                double_detected_count += 1
        else:
            bg_count += 1

    return {
        'total': total,
        'detected': detected_count,
        'bg': bg_count,
        'double': double_detected_count
    }

def evaluate():
    model_path = 'models/crescent_moon_v1.pt'
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return

    model = YOLO(model_path)
    splits = ['train', 'val', 'test']
    
    grand_total = 0
    grand_detected = 0
    grand_bg = 0
    grand_double = 0

    print("\n================ EVALUATION BY SPLIT ================")
    for split in splits:
        stats = evaluate_split(model, split)
        if stats:
            print(f"\nSplit: {split.upper()}")
            print(f"  Total Images: {stats['total']}")
            print(f"  Crescent Detected: {stats['detected']} ({stats['detected'] / stats['total'] * 100:.2f}%)")
            print(f"  No Detection (Background): {stats['bg']} ({stats['bg'] / stats['total'] * 100:.2f}%)")
            print(f"  Double/Multiple Detections: {stats['double']} ({stats['double'] / stats['total'] * 100:.2f}%)")
            
            grand_total += stats['total']
            grand_detected += stats['detected']
            grand_bg += stats['bg']
            grand_double += stats['double']
            
    print("\n================ GRAND TOTAL SUMMARY ================")
    print(f"Total Dataset Images: {grand_total}")
    print(f"Total Crescents Detected: {grand_detected} ({grand_detected / grand_total * 100:.2f}%)")
    print(f"Total No Detection (Background): {grand_bg} ({grand_bg / grand_total * 100:.2f}%)")
    print(f"Total Double/Multiple Detections: {grand_double} ({grand_double / grand_total * 100:.2f}%)")
    print("====================================================\n")

if __name__ == '__main__':
    evaluate()
