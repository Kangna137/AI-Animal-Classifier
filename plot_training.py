import csv
from pathlib import Path

import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
HISTORY_PATH = BASE_DIR / "results" / "training_history.csv"
RESULTS_DIR = BASE_DIR / "results"


def load_history():
    if not HISTORY_PATH.is_file():
        raise FileNotFoundError(
            "Training history not found. Run train_resnet.py first."
        )

    with HISTORY_PATH.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("Training history is empty.")

    return rows


def main():
    history = load_history()
    epochs = [int(row["epoch"]) for row in history]

    metrics = [
        ("train_accuracy", "validation_accuracy", "Accuracy (%)",
         "ResNet18 Training and Validation Accuracy", "accuracy_curve.png"),
        ("train_loss", "validation_loss", "Loss",
         "ResNet18 Training and Validation Loss", "loss_curve.png"),
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for train_key, val_key, ylabel, title, filename in metrics:
        train_values = [float(row[train_key]) for row in history]
        val_values = [float(row[val_key]) for row in history]

        plt.figure(figsize=(9, 6))
        plt.plot(epochs, train_values, marker="o", label="Training")
        plt.plot(epochs, val_values, marker="o", label="Validation")
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.xticks(epochs)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        output_path = RESULTS_DIR / filename
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
