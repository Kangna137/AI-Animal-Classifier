import time
import torch
import torch.nn as nn
import torch.optim as optim

from models.cnn_model import AnimalCNN
from utils.data_loader import train_loader, val_loader


# ============================================
# 1. DEVICE
# ============================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("ANIMAL CLASSIFIER TRAINING")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3),
            2
        ),
        "GB"
    )

print("=" * 60)


# ============================================
# 2. CREATE MODEL
# ============================================

model = AnimalCNN()

model = model.to(device)

print("Model created successfully!")


# ============================================
# 3. LOSS FUNCTION
# ============================================

criterion = nn.CrossEntropyLoss()


# ============================================
# 4. OPTIMIZER
# ============================================

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# ============================================
# 5. TRAINING SETTINGS
# ============================================

epochs = 10

best_accuracy = 0.0


# ============================================
# 6. TRAINING
# ============================================

for epoch in range(epochs):

    start_time = time.time()

    # -------------------------
    # TRAIN MODE
    # -------------------------

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0


    for images, labels in train_loader:

        # Move data to GPU
        images = images.to(device)
        labels = labels.to(device)


        # Clear old gradients
        optimizer.zero_grad()


        # Forward pass
        outputs = model(images)


        # Calculate loss
        loss = criterion(outputs, labels)


        # Backpropagation
        loss.backward()


        # Update weights
        optimizer.step()


        # Track loss
        running_loss += loss.item()


        # Calculate training accuracy
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()


    # Training results

    train_loss = running_loss / len(train_loader)

    train_accuracy = 100 * correct / total


    # ========================================
    # VALIDATION
    # ========================================

    model.eval()

    val_correct = 0
    val_total = 0

    val_loss = 0.0


    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)


            # Prediction
            outputs = model(images)


            # Validation loss
            loss = criterion(outputs, labels)

            val_loss += loss.item()


            # Prediction class
            _, predicted = torch.max(outputs, 1)


            val_total += labels.size(0)

            val_correct += (
                (predicted == labels).sum().item()
            )


    val_loss = val_loss / len(val_loader)

    val_accuracy = 100 * val_correct / val_total


    # ========================================
    # TIME
    # ========================================

    epoch_time = time.time() - start_time


    # ========================================
    # PRINT RESULTS
    # ========================================

    print()

    print(
        f"Epoch [{epoch + 1}/{epochs}]"
    )

    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Train Accuracy: {train_accuracy:.2f}%"
    )

    print(
        f"Validation Loss: {val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

    print(
        f"Time: {epoch_time:.2f} seconds"
    )


    # ========================================
    # SAVE BEST MODEL
    # ========================================

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            "saved_models/best_model.pth"
        )

        print(
            f"⭐ Best model saved! "
            f"Accuracy: {best_accuracy:.2f}%"
        )


print()
print("=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print(
    f"Best Validation Accuracy: "
    f"{best_accuracy:.2f}%"
)

print(
    "Model saved at: "
    "saved_models/best_model.pth"
)

print("=" * 60)