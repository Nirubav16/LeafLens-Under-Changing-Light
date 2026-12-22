from pathlib import Path

# Dataset folder
DATA_DIR = Path("data/raw")

# Leaf categories
CLASSES = [
    "healthy_appearance",
    "yellowing_pattern",
    "spot_pattern",
    "curling_pattern"
]

# Supported image formats
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

print("\n===== LeafLens Dataset Validation =====\n")

total_images = 0

for class_name in CLASSES:

    folder = DATA_DIR / class_name

    if not folder.exists():
        print(f"{class_name}: Folder Not Found!")
        continue

    images = [
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    count = len(images)
    total_images += count

    print(f"Category: {class_name}")
    print(f"Images Found: {count}")

    if count == 0:
        print("Status: No images found")
    else:
        print("Status: Available")

    print("----------------------------")

print("\nTotal Images:", total_images)

if total_images > 0:
    print("Dataset validation completed!")
else:
    print("Please add leaf images to the folders.")