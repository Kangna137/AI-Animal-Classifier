import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# ANIMAL CLASSES
# ============================================================

classes = [
    "butterfly",
    "cat",
    "chicken",
    "cow",
    "dog",
    "elephant",
    "horse",
    "sheep",
    "spider",
    "squirrel"
]


# ============================================================
# RESNET18 CONFUSION MATRIX
# ============================================================

cm = np.array([
    [211,  3, 12,  2,  7,  0,  4,  4, 68,  7],
    [  1, 83, 13,  0, 75,  9,  4,  8, 37, 21],
    [  6,  3,312,  5, 51,  6, 10, 12, 27, 34],
    [  2,  0, 17, 97, 40, 14, 43, 58,  5,  5],
    [ 12, 52, 48, 12,380, 17, 47, 61, 44, 57],
    [  0,  7, 10, 14, 38, 79, 16, 32,  8, 14],
    [  4,  3, 14, 28, 51, 18,235, 26, 12,  3],
    [  2,  2, 14, 18, 46, 12, 10,145,  9, 15],
    [ 18, 16, 24,  1, 19,  5,  7, 10,581, 43],
    [  1, 19, 24,  3, 30,  3,  3, 14, 27,156]
])


# ============================================================
# RESULTS DIRECTORY
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

plt.figure(
    figsize=(10, 8)
)

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "ResNet18 Confusion Matrix"
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "True Class"
)

plt.xticks(
    range(len(classes)),
    classes,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(classes)),
    classes
)


# Add values inside cells

for i in range(cm.shape[0]):

    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.colorbar()

plt.tight_layout()

matrix_path = (
    RESULTS_DIR
    / "resnet_confusion_matrix.png"
)

plt.savefig(
    matrix_path,
    dpi=150
)

plt.close()


# ============================================================
# ERROR ANALYSIS
# ============================================================

print("=" * 60)
print("ERROR ANALYSIS")
print("=" * 60)

errors = []

for i, animal in enumerate(classes):

    total = cm[i].sum()

    correct = cm[i, i]

    incorrect = total - correct

    accuracy = (
        correct / total * 100
    )

    errors.append(
        (
            animal,
            incorrect,
            accuracy
        )
    )


errors.sort(
    key=lambda x: x[1],
    reverse=True
)


print("\nMost misclassified classes:\n")

for animal, incorrect, accuracy in errors:

    print(
        f"{animal:12} "
        f"Errors: {incorrect:4} "
        f"Class Accuracy: {accuracy:.2f}%"
    )


# ============================================================
# STRONGEST CONFUSIONS
# ============================================================

print("\n" + "=" * 60)
print("STRONGEST CLASS CONFUSIONS")
print("=" * 60)

confusions = []

for i in range(len(classes)):

    for j in range(len(classes)):

        if i != j:

            confusions.append(
                (
                    cm[i, j],
                    classes[i],
                    classes[j]
                )
            )


confusions.sort(
    reverse=True
)


for count, true_class, predicted_class in confusions[:10]:

    print(
        f"{true_class:12} -> "
        f"{predicted_class:12}: "
        f"{count} images"
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)

print(
    f"Confusion matrix saved to:\n{matrix_path}"
)

print("=" * 60)