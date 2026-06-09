# update: june 9, 2026
from ultralytics import YOLO
import glob
import os

def evaluate():
    model_path = 'models/crescent_moon_v1.pt'
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return

    model = YOLO(model_path)
    test_images = glob.glob('crescent_dataset/images/test/*.jpg')
    total = len(test_images)
    if total == 0:
        print("No test images found!")
        return

    print(f"Evaluating model on {total} test images...")
    results = model.predict(source='crescent_dataset/images/test/', conf=0.5, iou=0.45, verbose=False)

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

    print("\n================ EVALUATION SUMMARY ================")
    print(f"Total Test Images: {total}")
    print(f"Images with Crescent Detected: {detected_count} ({detected_count / total * 100:.2f}%)")
    print(f"Images with No Detection (Background): {bg_count} ({bg_count / total * 100:.2f}%)")
    print(f"Images with Double/Multiple Detections: {double_detected_count} ({double_detected_count / total * 100:.2f}%)")
    print("====================================================")

if __name__ == '__main__':
    evaluate()
