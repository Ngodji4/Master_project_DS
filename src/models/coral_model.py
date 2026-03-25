import torch
import torch.nn as nn

from src.models.backbone import get_backbone


class CoralLayer(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.coral_weights = nn.Linear(in_features, 1, bias=False)
        self.coral_bias = nn.Parameter(torch.linspace(1.0, -1.0, steps=num_classes - 1))

    def forward(self, x):
        base_logits = self.coral_weights(x)
        return base_logits + self.coral_bias.view(1, -1)


class CORALModel(nn.Module):
    def __init__(self, backbone_name, num_classes, pretrained=True):
        super().__init__()
        self.feature_extractor, feature_dim = get_backbone(backbone_name, pretrained=pretrained)
        self.ordinal_head = CoralLayer(feature_dim, num_classes)

    def extract_features(self, x):
        return self.feature_extractor(x)

    def forward(self, x):
        features = self.extract_features(x)
        return self.ordinal_head(features)
