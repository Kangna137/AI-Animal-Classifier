#======================================
#  Read Images
#       ↓
# Shuffle Images
#       ↓
# Split Images
#       ↓
# Copy Images
# we only arrange them 
# =====================================
import os
import random
import shutil
from pathlib import Path

# Try to locate the Animals-10 directory anywhere in the workspace if default missing
DEFAULT_SOURCE = Path("archive/Animals-10")
if DEFAULT_SOURCE.exists():
    SOURCE_DIR = DEFAULT_SOURCE
else:
    # search up from current working directory
    cwd = Path.cwd()
    found = None
    for p in cwd.rglob("Animals-10"):
        if p.is_dir():
            found = p
            break
    if found is not None:
        SOURCE_DIR = found
    else:
        # also check Downloads location (common in this workspace)
        downloads = Path.home() / "Downloads" / "archive" / "Animals-10"
        if downloads.exists():
            SOURCE_DIR = downloads
        else:
            SOURCE_DIR = DEFAULT_SOURCE
DEST_DIR = Path("dataset")
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Ensure source exists
if not SOURCE_DIR.exists():
    raise FileNotFoundError(f"Source directory not found: {SOURCE_DIR}")

# Create split folders
for split in ["train", "validation", "test"]:
    (DEST_DIR / split).mkdir(parents=True, exist_ok=True)

# Find class folders in the source
classes = [p.name for p in SOURCE_DIR.iterdir() if p.is_dir()]
print(f"Found classes: {classes}")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

for class_name in classes:
    print(f"\nProcessing {class_name}...")
    class_dir = SOURCE_DIR / class_name

    # Collect image files with common extensions
    images = [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    total = len(images)

    if total == 0:
        print(f"  No images found for class {class_name}, skipping.")
        continue

    train_size = int(total * TRAIN_RATIO)
    val_size = int(total * VAL_RATIO)
    # Ensure remaining images go to test to avoid rounding issues
    test_size = total - train_size - val_size

    train_images = images[:train_size]
    val_images = images[train_size:train_size + val_size]
    test_images = images[train_size + val_size:]

    # Create class subfolders in each split
    for split in ["train", "validation", "test"]:
        (DEST_DIR / split / class_name).mkdir(parents=True, exist_ok=True)

    # Copy files
    for image in train_images:
        shutil.copy(image, DEST_DIR / "train" / class_name / image.name)

    for image in val_images:
        shutil.copy(image, DEST_DIR / "validation" / class_name / image.name)

    for image in test_images:
        shutil.copy(image, DEST_DIR / "test" / class_name / image.name)

    print(
        f"  {class_name}: {len(train_images)} train | "
        f"{len(val_images)} validation | {len(test_images)} test"
    )


if __name__ == "__main__":
    print("Dataset split complete.")