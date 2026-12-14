import random
import shutil
from pathlib import Path

DEFAULT_SOURCE = Path("archive/Animals-10")
DEST_DIR = Path("dataset")
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def find_source_dir():
    if DEFAULT_SOURCE.is_dir():
        return DEFAULT_SOURCE

    downloads = Path.home() / "Downloads" / "archive" / "Animals-10"
    if downloads.is_dir():
        return downloads

    for path in Path.cwd().rglob("Animals-10"):
        if path.is_dir():
            return path

    raise FileNotFoundError(
        "Animals-10 source directory was not found. "
        "Place it at archive/Animals-10 or in Downloads/archive/Animals-10."
    )


def split_dataset(source_dir=DEFAULT_SOURCE, destination_dir=DEST_DIR):
    ratios = (TRAIN_RATIO, VAL_RATIO, TEST_RATIO)
    if any(ratio < 0 for ratio in ratios) or not abs(sum(ratios) - 1.0) < 1e-9:
        raise ValueError("Train, validation, and test ratios must add up to 1.")

    source_dir = Path(source_dir)
    destination_dir = Path(destination_dir)

    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    class_dirs = sorted(path for path in source_dir.iterdir() if path.is_dir())
    if not class_dirs:
        raise ValueError(f"No class folders found in {source_dir}")

    rng = random.Random(RANDOM_SEED)
    print(f"Found {len(class_dirs)} classes in {source_dir}")

    for class_dir in class_dirs:
        images = sorted(
            path for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            print(f"Skipping {class_dir.name}: no supported images found.")
            continue

        rng.shuffle(images)
        total = len(images)
        train_end = int(total * TRAIN_RATIO)
        validation_end = train_end + int(total * VAL_RATIO)

        splits = {
            "train": images[:train_end],
            "validation": images[train_end:validation_end],
            "test": images[validation_end:],
        }

        for split_name, split_images in splits.items():
            target_dir = destination_dir / split_name / class_dir.name
            if target_dir.exists():
                shutil.rmtree(target_dir)
            target_dir.mkdir(parents=True, exist_ok=True)

            for image_path in split_images:
                shutil.copy2(image_path, target_dir / image_path.name)

        print(
            f"{class_dir.name}: "
            f"{len(splits['train'])} train | "
            f"{len(splits['validation'])} validation | "
            f"{len(splits['test'])} test"
        )

    print("Dataset split complete.")


if __name__ == "__main__":
    split_dataset(find_source_dir())
