import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MATRIX_PATH = BASE_DIR / "results" / "confusion_matrix.csv"
RESULTS_DIR = BASE_DIR / "results"


def load_confusion_matrix():
    if not MATRIX_PATH.is_file():
        raise FileNotFoundError(
            "Test confusion matrix not found. Run evaluate_resnet.py first."
        )

    with MATRIX_PATH.open(newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))

    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError("Confusion matrix file is empty or malformed.")

    classes = rows[0][1:]
    matrix = np.asarray(
        [[int(value) for value in row[1:]] for row in rows[1:]],
        dtype=int,
    )

    if matrix.shape != (len(classes), len(classes)):
        raise ValueError("Confusion matrix dimensions do not match class labels.")
    if not classes or np.any(matrix < 0):
        raise ValueError("Class labels or confusion matrix values are invalid.")
    if matrix.sum() == 0:
        raise ValueError("Confusion matrix contains no evaluated samples.")

    return classes, matrix


def main():
    classes, matrix = load_confusion_matrix()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    accuracy = np.trace(matrix) / matrix.sum() * 100
    print(f"Test accuracy from evaluated predictions: {accuracy:.2f}%")

    plt.figure(figsize=(10, 8))
    plt.imshow(matrix, interpolation="nearest")
    plt.title("ResNet18 Test Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.xticks(range(len(classes)), classes, rotation=45, ha="right")
    plt.yticks(range(len(classes)), classes)

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            plt.text(column, row, matrix[row, column], ha="center", va="center")

    plt.colorbar()
    plt.tight_layout()
    output_path = RESULTS_DIR / "resnet_confusion_matrix.png"
    plt.savefig(output_path, dpi=150)
    plt.close()

    errors = []
    for index, class_name in enumerate(classes):
        total = int(matrix[index].sum())
        correct = int(matrix[index, index])
        class_accuracy = correct / total * 100 if total else 0.0
        errors.append((class_name, total - correct, class_accuracy))

    print("\nMost misclassified classes:")
    for class_name, incorrect, class_accuracy in sorted(
        errors, key=lambda item: item[1], reverse=True
    ):
        print(
            f"{class_name:12} Errors: {incorrect:4} "
            f"Class accuracy: {class_accuracy:.2f}%"
        )

    confusions = [
        (int(matrix[row, column]), classes[row], classes[column])
        for row in range(len(classes))
        for column in range(len(classes))
        if row != column
    ]

    print("\nStrongest class confusions:")
    for count, true_class, predicted_class in sorted(confusions, reverse=True)[:10]:
        print(f"{true_class:12} -> {predicted_class:12}: {count} images")

    print(f"Confusion matrix plot saved to: {output_path}")


if __name__ == "__main__":
    main()
