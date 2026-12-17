import xattr
import plistlib
from pathlib import Path
from PIL import Image
import hashlib
from sklearn.model_selection import train_test_split
import shutil


# Finds the images that I tagged red in Finder; not suitable
def is_rejected(file_path):
    try:
        raw_tag = xattr.getxattr(
            str(file_path),
            "com.apple.metadata:_kMDItemUserTags"   
        )
        tags = plistlib.loads(raw_tag)
        for tag in tags:
            if tag.endswith("\n6"):
                return True
        return False
    except OSError as e:
        # images does not have a finder tag; valid for dataset
        if e.errno == 93:
            return False
        raise

# checks if image can be opened
def is_valid_image(file_path):
    try:
        with Image.open(file_path) as img:
            img.load()
        return True
    except OSError:
        return False

# gets image hash to use for detecting duplicates
def get_image_hash(file_path):
    return hashlib.sha256(file_path.read_bytes()).hexdigest()

def copy_images(images, split, airline):
    destination = processed_dir / split / airline
    destination.mkdir(parents=True, exist_ok=True)
    for file_path in images:
        shutil.copy2(file_path, destination / file_path.name)


raw_dir = Path("data/raw")
airlines = ["american", "delta", "united", "southwest", "jetblue"]

seen_hashes = set()

processed_dir = Path("data/processed")

for airline in airlines:
    airline_dir = raw_dir / airline
    approved = []

    for file_path in airline_dir.iterdir():
        if not file_path.is_file() or file_path.name.startswith("."):
            continue
        if not is_rejected(file_path):
            if is_valid_image(file_path):
                image_hash = get_image_hash(file_path)
                # detects any exact duplicates
                if image_hash in seen_hashes:
                    print(f"is duplicate! : {file_path.name}")
                    continue
                else:
                    seen_hashes.add(image_hash)
                    approved.append(file_path)
            else:
                print(f"Invalid image: {file_path.name}")
    
    print(f"{airline}: {len(approved)}")

    # dataset splitting into 80/10/10
    train, remaining = train_test_split(
        sorted(approved),
        test_size=0.2,
        random_state=42
    )

    val, test = train_test_split(
        remaining,
        test_size=0.5,
        random_state=42
    )

    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    
    copy_images(train, "train", airline)
    copy_images(val, "val", airline)
    copy_images(test, "test", airline)





