import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from models.resnet_model import AnimalResNet


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("AI ANIMAL CLASSIFIER - RESNET18")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# CLASSES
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
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# LOAD MODEL
# ============================================================

model = AnimalResNet(
    num_classes=len(classes)
)

model.load_state_dict(
    torch.load(
        "saved_models/best_resnet_model.pth",
        map_location=device
    )
)

model = model.to(device)

model.eval()

print("Model loaded successfully!")


# ============================================================
# IMAGE INPUT
# ============================================================

image_path = input(
    "\nEnter image path: "
).strip().strip('"')


# ============================================================
# OPEN IMAGE
# ============================================================

try:

    image = Image.open(
        image_path
    ).convert("RGB")

except FileNotFoundError:

    print()
    print("❌ Image file not found.")

    print(
        "Check the path and try again."
    )

    exit()

except Exception as e:

    print()
    print(
        "❌ Could not open image:"
    )

    print(e)

    exit()


# ============================================================
# PREPROCESS
# ============================================================

image_tensor = transform(
    image
)

image_tensor = image_tensor.unsqueeze(0)

image_tensor = image_tensor.to(
    device
)


# ============================================================
# PREDICTION
# ============================================================

with torch.no_grad():

    outputs = model(
        image_tensor
    )

    probabilities = F.softmax(
        outputs,
        dim=1
    )

    confidence, predicted_class = torch.max(
        probabilities,
        dim=1
    )


# ============================================================
# TOP 3
# ============================================================

top_probabilities, top_indices = torch.topk(
    probabilities,
    k=3,
    dim=1
)


# ============================================================
# RESULTS
# ============================================================

predicted_animal = classes[
    predicted_class.item()
]

confidence_percent = (
    confidence.item() * 100
)


print()
print("=" * 60)
print("PREDICTION")
print("=" * 60)

print(
    f"Animal: {predicted_animal}"
)

print(
    f"Confidence: {confidence_percent:.2f}%"
)

print("=" * 60)


print()
print("TOP 3 PREDICTIONS")
print("=" * 60)

for i in range(3):

    animal = classes[
        top_indices[0][i].item()
    ]

    probability = (
        top_probabilities[0][i].item()
        * 100
    )

    print(
        f"{i + 1}. "
        f"{animal:<12} "
        f"{probability:.2f}%"
    )

print("=" * 60)