import flet as ft
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from PIL import Image
from pathlib import Path

from models.resnet_model import AnimalResNet


# ============================================================
# AI ANIMAL CLASSIFIER
# Professional Flet Application
# ============================================================


# ============================================================
# UNKNOWN IMAGE DETECTION SETTINGS
# ============================================================

CONFIDENCE_THRESHOLD = 0.70
MARGIN_THRESHOLD = 0.10


# ============================================================
# CLASSES
# ============================================================

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "dataset" / "train"

MODEL_PATH = (
    BASE_DIR
    / "saved_models"
    / "best_resnet_model.pth"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# UNKNOWN DETECTION
# ============================================================

def determine_prediction(probabilities, classes):

    """
    Determine whether the image should be classified
    as one of the supported animal classes or UNKNOWN.
    """

    # Get top 3 predictions
    top_probs, top_indices = torch.topk(
        probabilities,
        k=min(3, len(classes))
    )

    top1_probability = top_probs[0].item()

    top2_probability = (
        top_probs[1].item()
        if len(top_probs) > 1
        else 0.0
    )

    top1_index = top_indices[0].item()

    top1_class = classes[top1_index]

    # Difference between top prediction
    # and second prediction
    prediction_margin = (
        top1_probability
        - top2_probability
    )

    # --------------------------------------------------------
    # UNKNOWN DECISION
    # --------------------------------------------------------

    is_unknown = (
        top1_probability < CONFIDENCE_THRESHOLD
        or prediction_margin < MARGIN_THRESHOLD
    )

    if is_unknown:

        return {
            "is_unknown": True,
            "class_name": "Unknown",
            "confidence": top1_probability,
            "margin": prediction_margin,
            "top1_class": top1_class,
            "top_probs": top_probs,
            "top_indices": top_indices
        }

    return {
        "is_unknown": False,
        "class_name": top1_class,
        "confidence": top1_probability,
        "margin": prediction_margin,
        "top1_class": top1_class,
        "top_probs": top_probs,
        "top_indices": top_indices
    }


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("AI ANIMAL CLASSIFIER")
print("=" * 60)

print("Loading model...")

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model checkpoint not found: {MODEL_PATH}. Run train_resnet.py first."
    )

if not TRAIN_DIR.is_dir():
    raise FileNotFoundError(
        f"Training dataset not found: {TRAIN_DIR}. Create the dataset splits first."
    )

CLASSES = datasets.ImageFolder(TRAIN_DIR).classes
if len(CLASSES) < 3:
    raise ValueError("At least three training classes are required.")

model = AnimalResNet(
    num_classes=len(CLASSES),
    pretrained=False,
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )
)

model = model.to(device)

model.eval()

print("Model loaded successfully!")
print("Device:", device)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print("=" * 60)


# ============================================================
# PREDICTION
# ============================================================

def predict_image(image_path):

    # --------------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------------

    image = Image.open(
        image_path
    ).convert("RGB")

    # --------------------------------------------------------
    # TRANSFORM IMAGE
    # --------------------------------------------------------

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device)

    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(
            image_tensor
        )

        probabilities = F.softmax(
            outputs,
            dim=1
        )[0]

    # --------------------------------------------------------
    # UNKNOWN / KNOWN DECISION
    # --------------------------------------------------------

    decision = determine_prediction(
        probabilities,
        CLASSES
    )

    # --------------------------------------------------------
    # TOP 3 PREDICTIONS
    # --------------------------------------------------------

    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=3
    )

    results = []

    for i in range(3):

        animal = CLASSES[
            top_indices[i].item()
        ]

        probability = (
            top_probabilities[i].item()
            * 100
        )

        results.append(
            (
                animal,
                probability
            )
        )

    # --------------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------------

    return {
        "is_unknown": decision["is_unknown"],

        "class_name": decision["class_name"],

        "confidence": (
            decision["confidence"] * 100
        ),

        "margin": (
            decision["margin"] * 100
        ),

        "top1_class": decision["top1_class"],

        "results": results
    }


# ============================================================
# MAIN APP
# ============================================================

def main(page: ft.Page):

    # ========================================================
    # PAGE SETTINGS
    # ========================================================

    page.title = "AI Animal Classifier"

    page.padding = 0

    page.bgcolor = "#F5F7FB"

    page.window.width = 1100

    page.window.height = 800


    # ========================================================
    # FILE PICKER
    # ========================================================

    file_picker = ft.FilePicker()

    page.services.append(
        file_picker
    )


    # ========================================================
    # HEADER
    # ========================================================

    title = ft.Text(
        "AI Animal Classifier",
        size=30,
        weight=ft.FontWeight.BOLD
    )

    subtitle = ft.Text(
        "Identify supported animals using ResNet18 Deep Learning",
        size=15
    )


    header = ft.Container(

        content=ft.Column(
            [
                title,
                subtitle
            ],

            spacing=5
        ),

        padding=25,

        bgcolor="#FFFFFF"
    )


    # ========================================================
    # STATUS
    # ========================================================

    status = ft.Text(
        "Upload an image to start prediction.",
        size=15
    )


    # ========================================================
    # IMAGE PREVIEW
    # ========================================================

    image_preview = ft.Image(
        src="",
        width=500,
        height=400,
        fit="contain",
        visible=False
    )


    # ========================================================
    # PREDICTION
    # ========================================================

    prediction = ft.Text(
        "No prediction yet",
        size=30,
        weight=ft.FontWeight.BOLD
    )


    confidence = ft.Text(
        "",
        size=18
    )


    confidence_bar = ft.ProgressBar(
        width=350,
        value=0,
        visible=False
    )


    # ========================================================
    # UNKNOWN MESSAGE
    # ========================================================

    unknown_message = ft.Text(
        "",
        size=14,
        visible=False
    )


    # ========================================================
    # TOP 3
    # ========================================================

    top1 = ft.Text(
        "",
        size=17
    )

    top2 = ft.Text(
        "",
        size=17
    )

    top3 = ft.Text(
        "",
        size=17
    )


    # ========================================================
    # RESULT CARD
    # ========================================================

    result_card = ft.Container(

        content=ft.Column(

            [
                ft.Text(
                    "Prediction Result",
                    size=20,
                    weight=ft.FontWeight.BOLD
                ),

                prediction,

                confidence,

                confidence_bar,

                unknown_message,

                ft.Divider(),

                ft.Text(
                    "Top 3 Predictions",
                    size=18,
                    weight=ft.FontWeight.BOLD
                ),

                top1,

                top2,

                top3
            ],

            spacing=12
        ),

        padding=25,

        border_radius=15,

        bgcolor="#FFFFFF",

        visible=False
    )


    # ========================================================
    # IMAGE CARD
    # ========================================================

    image_card = ft.Container(

        content=ft.Column(

            [
                ft.Text(
                    "Animal Image",
                    size=20,
                    weight=ft.FontWeight.BOLD
                ),

                image_preview,

                status
            ],

            horizontal_alignment=(
                ft.CrossAxisAlignment.CENTER
            ),

            spacing=15
        ),

        padding=25,

        border_radius=15,

        bgcolor="#FFFFFF",

        expand=True
    )


    # ========================================================
    # UPLOAD FUNCTION
    # ========================================================

    async def upload_image(e):

        status.value = (
            "Opening image picker..."
        )

        page.update()

        files = await file_picker.pick_files(

            allow_multiple=False,

            file_type=(
                ft.FilePickerFileType.CUSTOM
            ),

            allowed_extensions=[
                "jpg",
                "jpeg",
                "png",
                "webp"
            ]
        )

        # ----------------------------------------------------
        # NO FILE
        # ----------------------------------------------------

        if not files:

            status.value = (
                "No image selected."
            )

            page.update()

            return


        # ----------------------------------------------------
        # IMAGE PATH
        # ----------------------------------------------------

        image_path = files[0].path

        if not image_path:

            status.value = (
                "Unable to access image."
            )

            page.update()

            return


        try:

            # ------------------------------------------------
            # SHOW IMAGE
            # ------------------------------------------------

            status.value = (
                "Analyzing image..."
            )

            image_preview.src = image_path

            image_preview.visible = True

            page.update()


            # ------------------------------------------------
            # RUN MODEL
            # ------------------------------------------------

            results = predict_image(
                image_path
            )


            # ------------------------------------------------
            # GET RESULTS
            # ------------------------------------------------

            animal = results[
                "class_name"
            ]

            probability = results[
                "confidence"
            ]

            is_unknown = results[
                "is_unknown"
            ]


            # ------------------------------------------------
            # UNKNOWN IMAGE
            # ------------------------------------------------

            if is_unknown:

                prediction.value = (
                    "⚠ UNKNOWN IMAGE"
                )

                confidence.value = (
                    "Model confidence: "
                    f"{probability:.2f}%"
                )

                unknown_message.value = (
                    "This image does not appear "
                    "to confidently belong to one "
                    "of the supported animal classes."
                )

                unknown_message.visible = True

                status.value = (
                    "⚠ Image rejected as unknown."
                )

            # ------------------------------------------------
            # KNOWN ANIMAL
            # ------------------------------------------------

            else:

                prediction.value = (
                    animal.upper()
                )

                confidence.value = (
                    f"Confidence: "
                    f"{probability:.2f}%"
                )

                unknown_message.value = ""

                unknown_message.visible = False

                status.value = (
                    "✓ Prediction completed successfully."
                )


            # ------------------------------------------------
            # CONFIDENCE BAR
            # ------------------------------------------------

            confidence_bar.value = (
                probability / 100
            )

            confidence_bar.visible = True


            # ------------------------------------------------
            # TOP 3
            # ------------------------------------------------

            results_list = results[
                "results"
            ]


            top1.value = (
                "🥇 "
                f"{results_list[0][0].capitalize()} "
                "— "
                f"{results_list[0][1]:.2f}%"
            )


            top2.value = (
                "🥈 "
                f"{results_list[1][0].capitalize()} "
                "— "
                f"{results_list[1][1]:.2f}%"
            )


            top3.value = (
                "🥉 "
                f"{results_list[2][0].capitalize()} "
                "— "
                f"{results_list[2][1]:.2f}%"
            )


            # ------------------------------------------------
            # SHOW RESULT CARD
            # ------------------------------------------------

            result_card.visible = True


        except Exception as error:

            status.value = (
                f"Prediction error: {error}"
            )

            result_card.visible = False


        page.update()


    # ========================================================
    # RESET
    # ========================================================

    def reset_prediction(e):

        image_preview.src = ""

        image_preview.visible = False

        result_card.visible = False

        prediction.value = (
            "No prediction yet"
        )

        confidence.value = ""

        confidence_bar.value = 0

        confidence_bar.visible = False

        unknown_message.value = ""

        unknown_message.visible = False

        top1.value = ""

        top2.value = ""

        top3.value = ""

        status.value = (
            "Upload an image to start prediction."
        )

        page.update()


    # ========================================================
    # BUTTONS
    # ========================================================

    upload_button = ft.Button(
        "📁 Upload Animal Image",
        on_click=upload_image
    )


    reset_button = ft.Button(
        "🔄 New Prediction",
        on_click=reset_prediction
    )


    # ========================================================
    # LEFT PANEL
    # ========================================================

    left_panel = ft.Column(

        [
            image_card,

            ft.Row(

                [
                    upload_button,
                    reset_button
                ],

                alignment=(
                    ft.MainAxisAlignment.CENTER
                ),

                spacing=15
            )
        ],

        expand=True,

        spacing=20
    )


    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    model_information = ft.Container(

        content=ft.Column(

            [
                ft.Text(
                    "Model Information",
                    size=20,
                    weight=ft.FontWeight.BOLD
                ),

                ft.Text(
                    "Architecture: ResNet18"
                ),

                ft.Text(
                    f"Classes: {len(CLASSES)}"
                ),

                ft.Text(
                    f"Device: {device}"
                ),

                ft.Text(
                    "Unknown Detection: Enabled"
                ),

                ft.Text(
                    "Supported Images: JPG, JPEG, PNG, WEBP"
                )
            ],

            spacing=8
        ),

        padding=25,

        bgcolor="#FFFFFF",

        border_radius=15
    )


    # ========================================================
    # RIGHT PANEL
    # ========================================================

    right_panel = ft.Column(

        [
            result_card,

            model_information
        ],

        expand=True,

        spacing=20
    )


    # ========================================================
    # MAIN CONTENT
    # ========================================================

    content = ft.Container(

        content=ft.Row(

            [
                left_panel,
                right_panel
            ],

            expand=True,

            spacing=20,

            vertical_alignment=(
                ft.CrossAxisAlignment.START
            )
        ),

        padding=25,

        expand=True
    )


    # ========================================================
    # ADD TO PAGE
    # ========================================================

    page.add(

        ft.Column(

            [
                header,
                content
            ],

            expand=True,

            spacing=0
        )
    )


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    ft.run(main)