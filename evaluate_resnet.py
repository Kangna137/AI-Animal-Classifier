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

classes = test_dataset.classes

print("Test images:", len(test_dataset))
print("Classes:", classes)


# ==============================
# LOAD RESNET MODEL
# ==============================

model = AnimalResNet(
    num_classes=len(classes)
)

model.load_state_dict(
    torch.load(
        "saved_models/best_resnet_model.pth",
        map_location=device
    )
)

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
        target_names=classes,
        digits=4
    )
)


print("=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)