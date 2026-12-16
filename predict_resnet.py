from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets, transforms

from models.resnet_model import AnimalResNet

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "dataset" / "train"
MODEL_PATH = BASE_DIR / "saved_models" / "best_resnet_model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def main():
    if not TRAIN_DIR.is_dir():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_DIR}. Create the dataset splits first."
        )
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {MODEL_PATH}. Run train_resnet.py first."
        )

    classes = datasets.ImageFolder(TRAIN_DIR).classes
    if len(classes) < 3:
        raise ValueError("At least three training classes are required for top-3 predictions.")

    model = AnimalResNet(num_classes=len(classes), pretrained=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    image_path = Path(input("Enter image path: ").strip().strip('"')).expanduser()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(image_path) as image:
        image_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        probabilities = F.softmax(model(image_tensor), dim=1)
        top_probabilities, top_indices = torch.topk(probabilities, k=3, dim=1)

    print(f"Device: {device}")
    print("Top 3 predictions:")
    for rank, (index, probability) in enumerate(
        zip(top_indices[0].tolist(), top_probabilities[0].tolist()), start=1
    ):
        print(f"{rank}. {classes[index]}: {probability * 100:.2f}%")


if __name__ == "__main__":
    main()
