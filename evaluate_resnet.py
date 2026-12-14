from pathlib import Path

import csv
from pathlib import Path

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, accuracy_score

from models.resnet_model import AnimalResNet


# ==============================
# DEVICE
# ==============================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("RESNET18 MODEL EVALUATION")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ==============================
# TRANSFORM
# ==============================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==============================
# TEST DATASET
# ==============================

train_dataset = datasets.ImageFolder("dataset/train")
test_dataset = datasets.ImageFolder("dataset/test", transform=transform)

if len(test_dataset) == 0:
    raise ValueError("The test dataset contains no readable images.")

if train_dataset.classes != test_dataset.classes:
    raise ValueError(
        "Training and test class mappings differ. "
        f"Train: {train_dataset.classes}; test: {test_dataset.classes}"
    )

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

classes = test_dataset.classes

print("Test images:", len(test_dataset))
print("Classes:", classes)


# ==============================
# LOAD RESNET MODEL
# ==============================

model_path = Path("saved_models/best_resnet_model.pth")
if not model_path.is_file():
    raise FileNotFoundError(
        f"Model checkpoint not found: {model_path}. Run train_resnet.py first."
    )

model = AnimalResNet(num_classes=len(classes))
model.load_state_dict(torch.load(model_path, map_location=device))

model = model.to(device)

model.eval()

print("ResNet model loaded successfully!")


# ==============================
# PREDICTIONS
# ==============================

all_predictions = []
all_labels = []

print()
print("Running evaluation...")


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


# ==============================
# ACCURACY
# ==============================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print()
print("=" * 60)

print(
    f"RESNET TEST ACCURACY: "
    f"{accuracy * 100:.2f}%"
)

print("=" * 60)


# ==============================
# CLASSIFICATION REPORT
# ==============================

print()
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        digits=4,
        zero_division=0
    )
)


print("=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)