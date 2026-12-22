from pathlib import Path
import cv2
import pandas as pd

# Project folders
DATA_DIR = Path("data/raw")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(exist_ok=True)

# Image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

records = []

# Read all category folders
for category_folder in DATA_DIR.iterdir():

    if not category_folder.is_dir():
        continue

    label = category_folder.name

    for image_path in category_folder.iterdir():

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print("Cannot read:", image_path.name)
            continue

        height, width = image.shape[:2]

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        blur_score = cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()

        records.append({
            "filename": image_path.name,
            "path": str(image_path),
            "label": label,
            "width": width,
            "height": height,
            "blur_score": round(blur_score, 2)
        })

# Create dataset report
df = pd.DataFrame(records)

output_file = REPORT_DIR / "dataset_manifest.csv"

df.to_csv(output_file, index=False)

print("Dataset manifest created successfully!")
print("Total images:", len(df))
print("Saved at:", output_file)