# update: june 9, 2026
import os
import glob
from ultralytics import YOLO
from PIL import Image, ImageDraw

# 1. Configuration
MODEL_PATH = "models/crescent_moon_v1.pt"
RAW_IMAGES_DIR = "raw_images/new_downloads"
OUTPUT_LABELS_DIR = "raw_images/new_labels"
REVIEW_DISPLAY_DIR = "raw_images/review_display"
HTML_FILE_PATH = "dataset_review.html"

os.makedirs(OUTPUT_LABELS_DIR, exist_ok=True)
os.makedirs(REVIEW_DISPLAY_DIR, exist_ok=True)

# 2. Load the trained model
print("Loading model...")
model = YOLO(MODEL_PATH)

# 3. Find raw images
images = glob.glob(os.path.join(RAW_IMAGES_DIR, "*.jpg"))
print(f"Found {len(images)} images to process.")

html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>Dataset Auto-Label Review</title>
    <style>
        body { font-family: sans-serif; background-color: #121212; color: #fff; padding: 20px; }
        h1 { text-align: center; }
        .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 20px; }
        .card { background-color: #1e1e1e; border-radius: 8px; padding: 10px; text-align: center; border: 1px solid #333; }
        .card img { max-width: 100%; border-radius: 4px; height: 200px; object-fit: contain; }
        .conf { font-weight: bold; margin-top: 10px; }
        .clean { color: #4caf50; }
        .warning { color: #ff9800; }
        .background { color: #9e9e9e; }
    </style>
</head>
<body>
    <h1>Dataset Auto-Label Review Gallery</h1>
    <p style="text-align: center;">Review auto-labeled crescent moons. Delete any incorrect files from <code>raw_images/new_downloads/</code>.</p>
    <div class="grid">
"""

count = 0
for img_path in images:
    count += 1
    basename = os.path.basename(img_path)
    filename_no_ext, _ = os.path.splitext(basename)
    
    # Run prediction
    results = model.predict(img_path, conf=0.5, iou=0.45, verbose=False)
    result = results[0]
    
    boxes = result.boxes
    has_detections = len(boxes) > 0
    
    label_path = os.path.join(OUTPUT_LABELS_DIR, f"{filename_no_ext}.txt")
    review_img_path = os.path.join(REVIEW_DISPLAY_DIR, basename)
    
    # Open original image to draw on for review
    img = Image.open(img_path).convert("RGB")
    width, height = img.size
    draw = ImageDraw.Draw(img)
    
    max_conf = 0.0
    yolo_lines = []
    
    if has_detections:
        for box in boxes:
            # Get coordinates for drawing
            xyxy = box.xyxy[0].tolist()
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            
            if conf > max_conf:
                max_conf = conf
                
            # Draw box on preview image
            draw.rectangle(xyxy, outline="blue", width=3)
            draw.text((xyxy[0], xyxy[1] - 10), f"Moon {conf:.2f}", fill="blue")
            
            # Get normalized coordinates for YOLO format
            xywhn = box.xywhn[0].tolist()
            yolo_lines.append(f"{cls} {xywhn[0]} {xywhn[1]} {xywhn[2]} {xywhn[3]}")
            
        # Write YOLO label file
        with open(label_path, "w") as lf:
            lf.write("\n".join(yolo_lines) + "\n")
            
        status_class = "clean" if max_conf >= 0.7 else "warning"
        status_text = f"Detected (Conf: {max_conf:.2f})"
    else:
        # Create empty label file (background image)
        with open(label_path, "w") as lf:
            lf.write("")
        status_class = "background"
        status_text = "Background (No Moon)"
        
    # Save image with drawn box for the review gallery
    img.save(review_img_path)
    
    # Add to HTML
    html_content += f"""
        <div class="card">
            <img src="{review_img_path}" alt="{basename}">
            <div class="conf {status_class}">{status_text}</div>
            <div style="font-size: 11px; margin-top: 5px; color: #aaa;">{basename}</div>
        </div>
    """
    
    if count % 100 == 0:
        print(f"Processed {count}/{len(images)} images...")

html_content += """
    </div>
</body>
</html>
"""

with open(HTML_FILE_PATH, "w") as hf:
    hf.write(html_content)

print(f"\nAuto-labeling complete!")
print(f"- Labels saved to: {OUTPUT_LABELS_DIR}")
print(f"- Visual gallery generated at: {HTML_FILE_PATH}")
