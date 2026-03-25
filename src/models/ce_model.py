import torch.nn as nn

from src.models.backbone import get_backbone


class CEModel(nn.Module):
    def __init__(self, backbone_name, num_classes, pretrained=True):
        super().__init__()
        self.feature_extractor, feature_dim = get_backbone(backbone_name, pretrained=pretrained)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def extract_features(self, x):
        return self.feature_extractor(x)

    def forward(self, x):
        features = self.extract_features(x)
        return self.classifier(features)
