import torch
from torchvision import transforms
from PIL import Image

from models.cnn_model import AnimalCNN


# -----------------------------
# Device
# -----------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# -----------------------------
# Classes
# -----------------------------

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


# -----------------------------
# Image transformation
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# -----------------------------
# Load model
# -----------------------------

model = AnimalCNN()

model.load_state_dict(
    torch.load(
        "saved_models/best_model.pth",
        map_location=device
    )
)

model = model.to(device)

model.eval()

print("Model loaded successfully!")


# -----------------------------
# Ask for image
# -----------------------------

image_path = input(
    "\nEnter image path: "
)


# -----------------------------
# Open image
# -----------------------------

image = Image.open(image_path).convert("RGB")


# -----------------------------
# Transform image
# -----------------------------

image = transform(image)


# Add batch dimension

image = image.unsqueeze(0)


# Move to GPU

image = image.to(device)


# -----------------------------
# Prediction
# -----------------------------

with torch.no_grad():

    outputs = model(image)

    probabilities = torch.softmax(
        outputs,
        dim=1
    )

    confidence, predicted = torch.max(
        probabilities,
        1
    )


# -----------------------------
# Result
# -----------------------------

predicted_class = classes[
    predicted.item()
]

confidence = confidence.item() * 100


print()
print("=" * 50)
print("PREDICTION")
print("=" * 50)

print(
    "Animal:",
    predicted_class
)

print(
    f"Confidence: {confidence:.2f}%"
)

print("=" * 50)