import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class AnimalResNet(nn.Module):

    def __init__(self, num_classes=10, pretrained=True):

        super().__init__()

        self.model = resnet18(
            weights=ResNet18_Weights.DEFAULT if pretrained else None
        )

        # Freeze pretrained layers
        for param in self.model.parameters():
            param.requires_grad = False

        # Replace original classifier
        input_features = self.model.fc.in_features

        self.model.fc = nn.Linear(
            input_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)