import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from models.cnn_model import AnimalCNN


# ==========================================
# DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# TRANSFORM
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ==========================================
# TEST DATASET
# ==========================================

test_dataset = datasets.ImageFolder(
    "dataset/test",
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

print("Test images:", len(test_dataset))
print("Classes:", test_dataset.classes)


# ==========================================
# LOAD MODEL
# ==========================================

model = AnimalCNN()

model.load_state_dict(
    torch.load(
        "saved_models/best_model.pth",
        map_location=device
    )
)

model = model.to(device)

model.eval()

print("Model loaded successfully!")


# ==========================================
# PREDICTIONS
# ==========================================

all_predictions = []
all_labels = []


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predictions = torch.max(
            outputs,
            1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )


# ==========================================
# ACCURACY
# ==========================================

correct = sum(
    prediction == label
    for prediction, label
    in zip(all_predictions, all_labels)
)

total = len(all_labels)

accuracy = 100 * correct / total

print()
print("=" * 60)

print(
    f"Test Accuracy: {accuracy:.2f}%"
)

print("=" * 60)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print()
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=test_dataset.classes
    )
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

print("CONFUSION MATRIX")
print("=" * 60)

matrix = confusion_matrix(
    all_labels,
    all_predictions
)

print(matrix)