# 🐾 AI Animal Classifier

An end-to-end computer vision application that classifies images into **10 animal categories** using **ResNet18 and PyTorch**. The trained model is integrated into a desktop application built with **Flet**.

> The repository reports **94.10% test accuracy**. See the evaluation code and training artifacts in this repository for implementation details.

## ✨ Features

- Image classification across 10 supported animal classes.
- ResNet18 transfer-learning architecture.
- PyTorch training and evaluation workflow.
- CUDA support when a compatible GPU is available.
- Predicted class and confidence score.
- Top-3 class predictions.
- Desktop user interface built with Flet.
- Unknown-image handling shown in the application screenshots.

## 🔄 Workflow

```text
Input image
    ↓
Image preprocessing
    ↓
Trained ResNet18 model
    ↓
Class probability scores
    ↓
Predicted label + confidence
    ↓
Top-3 predictions in the desktop app
```

## 🖥️ Application Screenshots

### Initial interface
![Initial Interface](screenshots/initial_interface.png)

### Animal prediction
![Animal Prediction](screenshots/animal_prediction.png)

### Unknown image handling
![Unknown Image Detection](screenshots/unknown_image.png)

## 🛠️ Technology

- Python
- PyTorch
- Torchvision / ResNet18
- CUDA (optional, compatible NVIDIA GPU)
- Flet

## 📁 Repository

The repository includes model training and evaluation scripts, application code, and screenshots. Review the source files for the exact model configuration and expected local paths.

## ▶️ Running locally

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the dependencies required by the project.
4. Ensure the trained model/checkpoint and any required class-label configuration are available at the paths expected by the application.
5. Run the application entry-point script in the repository.

Because dependency versions and checkpoint paths are project-specific, use the files in this repository as the source of truth before running.

## 📌 Notes and limitations

- The model predicts among the 10 classes it was trained on; confidence alone does not guarantee that an image belongs to one of those classes.
- Performance can vary on images that differ from the training data.
- The reported test accuracy should be interpreted in the context of the dataset split and evaluation procedure.

---

If you find this project interesting, feel free to explore the code and share feedback.
