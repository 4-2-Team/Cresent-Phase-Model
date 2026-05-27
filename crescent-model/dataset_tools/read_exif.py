from PIL import Image
from PIL.ExifTags import TAGS

img_path = "raw_images/nasa_library/nasa_158d5b35fcee.jpg"
try:
    img = Image.open(img_path)
    
    # Check EXIF
    exif_data = img.getexif()
    if exif_data:
        print("EXIF:")
        for tag_id in exif_data:
            tag = TAGS.get(tag_id, tag_id)
            data = exif_data.get(tag_id)
            if isinstance(data, bytes):
                data = data.decode(errors='ignore')
            print(f"  {tag}: {data}")
    else:
        print("No EXIF data")
        
    # Check info dictionary
    print("\nInfo dictionary:")
    for k, v in img.info.items():
        print(f"  {k}: {v}")
except Exception as e:
    print("Error:", e)
