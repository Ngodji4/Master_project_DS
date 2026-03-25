import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def get_backbone(name="resnet18", pretrained=True):
    if name != "resnet18":
        raise NotImplementedError(f"Backbone not implemented: {name}")

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    feature_dim = model.fc.in_features
    model.fc = nn.Identity()
    return model, feature_dim
