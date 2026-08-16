# 🐾 AI Animal Classifier

A complete deep learning computer vision application that classifies animal images into 10 categories using **ResNet18, PyTorch, CUDA, and Flet**.

The final model achieved **94.10% test accuracy** and is integrated into a desktop application that provides image prediction, confidence scores, and Top-3 predictions.

---

## 🎯 Project Objective

The objective of this project is to build an end-to-end animal image classification system.

The application takes an animal image as input and predicts which of the 10 supported animal classes it belongs to.

```text
Animal Image
     ↓
Image Preprocessing
     ↓
ResNet18
     ↓
Class Probabilities
     ↓
Prediction + Confidence
     ↓
Top-3 Predictions

## Application Screenshots

### Initial Interface
![Initial Interface](screenshots/initial_interface.png)

### Animal Prediction
![Animal Prediction](screenshots/animal_prediction.png)

### Unknown Image Detection
![Unknown Image Detection](screenshots/unknown_image.png)
