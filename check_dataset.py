import os

dataset_path = "data/raw"

categories = [
    "healthy_appearance",
    "yellowing_pattern",
    "spot_pattern",
    "curling_pattern"
]

total = 0

for category in categories:
    folder = os.path.join(dataset_path, category)

    if not os.path.exists(folder):
        print(category, "Folder not found")
        continue

    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print(category, ":", len(images), "images")
    total += len(images)

print("Total images:", total)