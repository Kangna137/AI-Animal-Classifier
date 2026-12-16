import csv
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.resnet_model import AnimalResNet

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "dataset" / "train"
TEST_DIR = BASE_DIR / "dataset" / "test"
MODEL_PATH = BASE_DIR / "saved_models" / "best_resnet_model.pth"
RESULTS_DIR = BASE_DIR / "results"
BATCH_SIZE = 8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def main():
    if not TRAIN_DIR.is_dir():
        raise FileNotFoundError(f"Training dataset not found: {TRAIN_DIR}")
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(f"Test dataset not found: {TEST_DIR}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}. Run train_resnet.py first."
        )

    train_dataset = datasets.ImageFolder(TRAIN_DIR)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)

    if not train_dataset.classes:
        raise ValueError("No class folders found in the training dataset.")
    if len(test_dataset) == 0:
        raise ValueError("The test dataset contains no readable images.")
    if train_dataset.classes != test_dataset.classes:
        raise ValueError(
            "Training and test class mappings differ. "
            f"Train: {train_dataset.classes}; test: {test_dataset.classes}"
        )

    classes = test_dataset.classes
    loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = AnimalResNet(num_classes=len(classes), pretrained=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    predictions_all, labels_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            predictions = torch.argmax(outputs, dim=1)
            predictions_all.extend(predictions.cpu().tolist())
            labels_all.extend(labels.tolist())

    accuracy = accuracy_score(labels_all, predictions_all)
    matrix = confusion_matrix(
        labels_all, predictions_all, labels=list(range(len(classes)))
    )

    print(f"Device: {device}")
    print(f"Test images: {len(test_dataset)}")
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(classification_report(
        labels_all,
        predictions_all,
        labels=list(range(len(classes))),
        target_names=classes,
        digits=4,
        zero_division=0,
    ))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    matrix_path = RESULTS_DIR / "confusion_matrix.csv"
    with matrix_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true/predicted", *classes])
        for class_name, row in zip(classes, matrix):
            writer.writerow([class_name, *row.tolist()])

    print(f"Confusion matrix saved to: {matrix_path}")


if __name__ == "__main__":
    main()
