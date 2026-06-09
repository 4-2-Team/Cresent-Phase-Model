# update: june 9, 2026
import os
import glob
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# Load pre-trained ResNet50
weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)
model.eval()

# Image transforms
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load ImageNet category names
categories = weights.meta["categories"]

# Find all images
img_files = glob.glob('raw_images/new_downloads/*.jpg')
print(f"Analyzing {len(img_files)} images...")

results = []

for fpath in img_files:
    try:
        img = Image.open(fpath).convert('RGB')
        input_tensor = transform(img).unsqueeze(0)
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            top_prob, top_catid = torch.topk(probabilities, 5)
            
            top_predictions = []
            for i in range(top_prob.size(0)):
                top_predictions.append((categories[top_catid[i]], top_prob[i].item()))
            
            results.append((fpath, top_predictions))
    except Exception as e:
        print(f"Error processing {fpath}: {e}")

# Let's print out interesting classifications
for fpath, preds in results:
    top_class, top_score = preds[0]
    # Check if the top class or high confidence classes are space-related or non-moon
    # ImageNet has classes like: 'space shuttle', 'planetarium', 'solar dish', 'analog clock' (moon often looks like clock or bubble), etc.
    # Let's print all predictions for manual review or search for keywords
    print(f"{fpath} -> Top: {top_class} ({top_score:.2f}) | Runner-up: {preds[1][0]} ({preds[1][1]:.2f})")
