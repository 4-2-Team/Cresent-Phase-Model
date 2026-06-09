# update: june 9, 2026
import os
import requests
import urllib.parse

# 1. Configuration
SAVE_FOLDER = "raw_images/new_downloads"
TARGET_IMAGE_COUNT = 400  # Target number of new images to download
os.makedirs(SAVE_FOLDER, exist_ok=True)

# 2. Targeted NASA API queries to avoid Saturn/spaceships and get new images
QUERIES = [
    "moon phase",
    "lunar phase",
    "astrophotography moon",
    "telescope moon",
    "young moon",
    "old moon",
    "slender crescent",
    "waxing moon",
    "waning moon",
    "crescent moon telescope",
    "moon night sky"
]

downloaded_urls = set()
# Scan existing downloads in the temporary folder and the main dataset splits to prevent naming conflicts
existing_files = [f for f in os.listdir(SAVE_FOLDER) if f.endswith(".jpg")]

# Scan crescent_dataset splits
crescent_dataset_dir = "crescent_dataset/images"
dataset_files = []
for split in ["train", "val", "test"]:
    split_dir = os.path.join(crescent_dataset_dir, split)
    if os.path.exists(split_dir):
        dataset_files.extend(os.listdir(split_dir))

all_known_files = existing_files + dataset_files

max_index = -1
for f in all_known_files:
    if f.startswith("new_moon_"):
        try:
            num_part = f.split("_")[-1].split(".")[0]
            idx = int(num_part)
            if idx > max_index:
                max_index = idx
        except Exception:
            pass

next_index = max_index + 1
downloaded_count = len(existing_files)
print(f"Detected {downloaded_count} temp files and max index {max_index:04d} in dataset. Next index will be {next_index:04d}.")

print("Starting download process for new crescent moon images...")

for query in QUERIES:
    if downloaded_count >= TARGET_IMAGE_COUNT:
        break
        
    print(f"\nSearching NASA API for query: '{query}'...")
    encoded_query = urllib.parse.quote(query)
    
    # Loop through pages to get more results (page_size=100)
    for page in range(1, 40):
        if downloaded_count >= TARGET_IMAGE_COUNT:
            break
            
        url = f"https://images-api.nasa.gov/search?q={encoded_query}&media_type=image&page={page}&page_size=100"
        
        try:
            response = requests.get(url, timeout=15)
            data = response.json()
            items = data.get("collection", {}).get("items", [])
            
            if not items:
                break  # No more items on this page
                
            print(f"  Page {page}: Found {len(items)} items")
            
            for item in items:
                if downloaded_count >= TARGET_IMAGE_COUNT:
                    break
                    
                if "links" not in item or not item["links"]:
                    continue
                    
                img_url = item["links"][0]["href"]
                
                # Avoid downloading duplicates
                if img_url in downloaded_urls:
                    continue
                    
                # Get NASA metadata to double check title/description for bad keywords
                metadata = item.get("data", [{}])[0]
                title = metadata.get("title", "").lower()
                description = metadata.get("description", "").lower()
                keywords = [k.lower() for k in metadata.get("keywords", [])]
                
                # If we are doing broad queries, we must make sure the word 'crescent' is present
                if query in ["lunar", "moon", "moon phase", "lunar phase", "astrophotography moon", "telescope moon", "young moon", "old moon", "waxing moon", "waning moon", "moon night sky"]:
                    text_to_search = title + " " + description + " " + " ".join(keywords)
                    if not any(k in text_to_search for k in ["crescent", "waxing", "waning"]):
                        continue
                
                bad_words = ["saturn", "jupiter", "nebula", "galaxy", "mars", "venus"]
                if any(word in title or word in description for word in bad_words):
                    # Skip planetary images
                    continue
                    
                try:
                    img_data = requests.get(img_url, timeout=10).content
                    file_path = os.path.join(SAVE_FOLDER, f"new_moon_{next_index:04d}.jpg")
                    
                    with open(file_path, "wb") as f:
                        f.write(img_data)
                    
                    downloaded_urls.add(img_url)
                    next_index += 1
                    downloaded_count += 1
                    
                    if downloaded_count % 50 == 0:
                        print(f"Downloaded {downloaded_count}/{TARGET_IMAGE_COUNT} images...")
                        
                except Exception as e:
                    # Silently skip download failures
                    continue
                    
        except Exception as e:
            print(f"Error querying NASA API for '{query}' Page {page}: {e}")
            break

print(f"\nFinished! Total images in '{SAVE_FOLDER}': {downloaded_count}")
