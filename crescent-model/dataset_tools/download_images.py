import requests
import os

SAVE_FOLDER = "lunar_dataset"
QUERY = "crescent"
MAX_IMAGES = 200

os.makedirs(SAVE_FOLDER, exist_ok=True)

url = f"https://images-api.nasa.gov/search?q={QUERY}&media_type=image"
-
response = requests.get(url)
data = response.json()

items = data["collection"]["items"]

count = 0

for item in items:
    
    if "links" not in item:
        continue

    img_url = item["links"][0]["href"]

    try:
        img_data = requests.get(img_url).content
        
        file_path = f"{SAVE_FOLDER}/moon_{count}.jpg"
        
        with open(file_path, "wb") as f:
            f.write(img_data)

        print("Downloaded:", file_path)

        count += 1

        if count >= MAX_IMAGES:
            break

    except:
        continue

print("Finished downloading.")