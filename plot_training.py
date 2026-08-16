import matplotlib.pyplot as plt
import os


# ============================================================
# TRAINING HISTORY
# ============================================================

# Results from ResNet18 training

epochs = [1, 2, 3]

train_accuracy = [84.22, 87.84, 88.36]
val_accuracy = [94.62, 93.65, 94.29]

train_loss = [0.5074, 0.3803, 0.3645]
val_loss = [0.1842, 0.2021, 0.1939]


# ============================================================
# CREATE RESULTS DIRECTORY
# ============================================================

os.makedirs("results", exist_ok=True)


# ============================================================
# ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    epochs,
    train_accuracy,
    marker="o",
    linewidth=2,
    label="Training Accuracy"
)

plt.plot(
    epochs,
    val_accuracy,
    marker="o",
    linewidth=2,
    label="Validation Accuracy"
)

plt.title("ResNet18 Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.xticks(epochs)
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig(
    "results/accuracy_curve.png",
    dpi=300
)

plt.show()


# ============================================================
# LOSS GRAPH
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    epochs,
    train_loss,
    marker="o",
    linewidth=2,
    label="Training Loss"
)

plt.plot(
    epochs,
    val_loss,
    marker="o",
    linewidth=2,
    label="Validation Loss"
)

plt.title("ResNet18 Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.xticks(epochs)
plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig(
    "results/loss_curve.png",
    dpi=300
)

plt.show()


# ============================================================
# COMPLETE
# ============================================================

print("=" * 60)
print("TRAINING GRAPHS CREATED SUCCESSFULLY")
print("=" * 60)

print("Accuracy graph:")
print("results/accuracy_curve.png")

print("\nLoss graph:")
print("results/loss_curve.png")