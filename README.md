# 🐾 AI Animal Classifier

![Python checks](https://github.com/Kangna137/AI-Animal-Classifier/actions/workflows/python-checks.yml/badge.svg)

An end-to-end computer vision application that classifies images into **10 animal categories** using **ResNet18 and PyTorch**. The trained model is integrated into a desktop application built with **Flet**.

## 🤖 Development approach

This is an **AI-assisted project** explored and improved using AI tools alongside Python and machine learning knowledge. AI assistance was used to support code generation, technical problem-solving, and understanding the implementation. The project is presented transparently as an AI-assisted learning and development exercise, not as a claim of entirely independent implementation.

**Focus areas:**
- Using clear prompts to guide AI-assisted coding and investigate implementation questions.
- Applying Python and machine learning concepts when reviewing the project workflow.
- Exploring image preprocessing, ResNet18 transfer learning, training, evaluation, and prediction.
- Improving repository reliability through validation checks and dataset-splitting tests.

**Skills explored:** Python, PyTorch, Machine Learning, Deep Learning, Computer Vision, Prompting, and AI-Assisted Development.

> Test performance is calculated by `evaluate_resnet.py` on the held-out test split. No fixed accuracy figure is advertised until it has been reproduced from the current checkpoint and dataset.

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
3. Install dependencies with `python -m pip install -r requirements.txt`.
4. Place the Animals-10 source images in `archive/Animals-10`, with one folder per class.
5. Create reproducible train, validation, and test splits with `python -m utils.split_dataset`.
6. Train the model with `python train_resnet.py`.
7. Evaluate the held-out test split with `python evaluate_resnet.py`.
8. Generate plots from the recorded training history with `python plot_training.py`.
9. Analyze and plot the confusion matrix with `python analyze_model.py`.
10. Launch the desktop application with `python app.py` or run a single-image prediction with `python predict_resnet.py`.

The training script saves the best validation checkpoint to `saved_models/best_resnet_model.pth` and epoch metrics to `results/training_history.csv`. Evaluation saves `results/confusion_matrix.csv`; the plotting scripts regenerate their PNG outputs from these current CSV files. Model checkpoints and dataset files are intentionally excluded from Git; generate them locally using the steps above.

The older `train.py`, `evaluate.py`, `predict.py`, and `models/cnn_model.py` files are retained as an experimental CNN implementation. The documented and maintained workflow uses ResNet18 scripts.

## 📌 Notes and limitations

- The model predicts among the 10 classes it was trained on; confidence alone does not guarantee that an image belongs to one of those classes.
- Performance can vary on images that differ from the training data.
- Do not treat validation accuracy as test accuracy. Use `evaluate_resnet.py` to calculate performance on the held-out test split.
- The unknown-image threshold is a heuristic and does not guarantee reliable out-of-distribution detection.

## Tests

Run the dataset-splitting unit tests with:

```bash
python -m unittest discover -s tests -v
```

The tests use temporary sample files and do not require downloading the Animals-10 dataset.

---

If you find this project interesting, feel free to explore the code and share feedback.
