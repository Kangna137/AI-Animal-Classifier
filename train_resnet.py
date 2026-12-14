import csv
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from models.resnet_model import AnimalResNet


# ============================================================
# SETTINGS
# ============================================================

BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 0.001

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/validation"

MODEL_DIR = "saved_models"
MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_resnet_model.pth"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("RESNET18 ANIMAL CLASSIFIER")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# DATASET
# ============================================================

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)

if not train_dataset.classes:
    raise ValueError("No class folders found in the training dataset.")

if len(train_dataset) == 0:
    raise ValueError("The training dataset contains no readable images.")

if len(val_dataset) == 0:
    raise ValueError("The validation dataset contains no readable images.")

classes = train_dataset.classes
if val_dataset.classes != classes:
    raise ValueError(
        "Training and validation class mappings differ. "
        f"Train: {classes}; validation: {val_dataset.classes}"
    )

num_classes = len(classes)

print()
print("Classes:", classes)
print("Number of classes:", num_classes)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("Batch size:", BATCH_SIZE)


# ============================================================
# MODEL
# ============================================================

model = AnimalResNet(
    num_classes=num_classes
)

model = model.to(device)

print()
print("Model created successfully!")


# ============================================================
# LOSS + OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.model.fc.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# SAVE DIRECTORY
# ============================================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# TRAINING
# ============================================================

best_val_accuracy = -1.0
history = []


for epoch in range(EPOCHS):

    start_time = time.time()

    # ---------------- TRAIN ----------------

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        train_loss += (
            loss.item() *
            images.size(0)
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        train_total += labels.size(0)

        train_correct += (
            predictions == labels
        ).sum().item()

    train_loss /= train_total

    train_accuracy = (
        100 *
        train_correct /
        train_total
    )


    # ---------------- VALIDATION ----------------

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            val_loss += (
                loss.item() *
                images.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            val_total += labels.size(0)

            val_correct += (
                predictions == labels
            ).sum().item()

    val_loss /= val_total

    val_accuracy = (
        100 *
        val_correct /
        val_total
    )


    # ---------------- RESULTS ----------------

    epoch_time = (
        time.time() -
        start_time
    )

    print()
    print(
        f"Epoch [{epoch + 1}/{EPOCHS}]"
    )

    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Train Accuracy: "
        f"{train_accuracy:.2f}%"
    )

    print(
        f"Validation Loss: "
        f"{val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy:.2f}%"
    )

    print(
        f"Time: "
        f"{epoch_time:.2f} seconds"
    )


    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy,
    })

    os.makedirs("results", exist_ok=True)
    with open("results/training_history.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    # ---------------- SAVE BEST ----------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print(
            "⭐ Best ResNet model saved!"
        )

        print(
            f"Accuracy: "
            f"{best_val_accuracy:.2f}%"
        )


print()
print("=" * 60)
print("RESNET TRAINING COMPLETE")
print("=" * 60)

print(
    f"Best Validation Accuracy: "
    f"{best_val_accuracy:.2f}%"
)

print(
    f"Model: {MODEL_PATH}"
)