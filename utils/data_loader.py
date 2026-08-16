import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# Training dataset
train_dataset = datasets.ImageFolder(
    root="dataset/train",
    transform=transform
)


# Validation dataset
val_dataset = datasets.ImageFolder(
    root="dataset/validation",
    transform=transform
)


# Batch size
BATCH_SIZE = 16


# Training DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)


# Validation DataLoader
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# Information
print("Classes:", train_dataset.classes)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Batch size:", BATCH_SIZE)