import csv
from pathlib import Path
from urllib.parse import quote

processed_dir = Path("data/processed")
splits = ["train", "val", "test"]
classes = ["american", "delta", "jetblue", "southwest", "united"]

rows = []

for split in splits:
    for airline in classes:

        folder = processed_dir / split / airline

        for image in sorted(folder.iterdir()):
            if not image.is_file() or image.name.startswith("."):
                continue
            
            # recreates original wikimedia url
            source_url = "https://commons.wikimedia.org/wiki/File:" + quote(image.name)
            
            rows.append({
                "filename": image.name,
                "airline": airline,
                "split": split,
                "source_url": source_url
            })

# saves image info to CSV file
with open("dataset_manifest.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["filename", "airline", "split", "source_url"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Total images recorded: {len(rows)}")