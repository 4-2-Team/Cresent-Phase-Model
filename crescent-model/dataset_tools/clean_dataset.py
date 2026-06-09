# update: june 9, 2026
import os
import glob

# List of prefixes to clean (representing Saturn, Jupiter, ISS, Earth, and spacecraft/parachutes)
wrong_prefixes = [
    "nasa_2a5859fe15e5", # Saturn rings
    "nasa_21bb2c7e005f", # Enceladus (Saturn moon)
    "nasa_158d5b35fcee", # Orion capsule showing crescent Earth
    "nasa_7b128eb03334", # ISS
    "nasa_f4f1278e750b", # Crescent Earth from moon surface
    "nasa_4509abd4b173", # Crescent Earth from moon surface
    "nasa_23f458d1807e", # Space shuttle / ISS
    "nasa_c6c900028637", # Space shuttle / Orion
    "nasa_29f6bf8724d2", # Space shuttle
    "nasa_23487298bf4e", # Spaceship wing
    "nasa_d6947b86e3b5", # Spacecraft / aircraft
    "nasa_47674354449e", # Parachute capsule landing
    "nasa_d09642474bdb", # Parachute capsule landing
    "nasa_bb356ae770ce", # Parachute capsule landing
    "nasa_ad038fbb1a50", # Space shuttle / solar dish
    "nasa_55d4d52a3e8a", # Analog clock (Jupiter / Saturn)
    "nasa_44f35f3473ce", # Jupiter / Saturn
    "nasa_7a8cba3635bb", # Parachute landing
    "nasa_0bf00c9dd111", # Non-crescent / bad data
    "wiki_0acf411e59fc", # Non-crescent / bad data
    "moon_32_jpg",       # Non-crescent / bad data
    "moon_91_jpg",       # Non-crescent / bad data
    "moon_96_jpg",       # Non-crescent / bad data
    "nasa_25b908d7267e", # Non-crescent / bad data
    "nasa_3a563fbfbd9b", # Non-crescent / bad data
    "moon_19_jpg",       # Non-crescent / bad data
]

deleted_count = 0

splits = ['train', 'val', 'test']
for split in splits:
    # Find all images
    img_dir = f"crescent_dataset/images/{split}"
    lbl_dir = f"crescent_dataset/labels/{split}"
    
    for prefix in wrong_prefixes:
        # Match image files with this prefix
        img_pattern = os.path.join(img_dir, f"{prefix}*")
        matching_images = glob.glob(img_pattern)
        
        for img_path in matching_images:
            # Get the corresponding label file path
            basename = os.path.basename(img_path)
            name_no_ext, _ = os.path.splitext(basename)
            lbl_path = os.path.join(lbl_dir, f"{name_no_ext}.txt")
            
            # Delete image
            if os.path.exists(img_path):
                os.remove(img_path)
                print(f"Deleted image: {img_path}")
                deleted_count += 1
            
            # Delete label
            if os.path.exists(lbl_path):
                os.remove(lbl_path)
                print(f"Deleted label: {lbl_path}")

print(f"\nCompleted cleaning. Deleted {deleted_count} contaminated images and their label files.")
