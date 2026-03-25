import torch.nn as nn

from src.models.backbone import get_backbone


class MSEModel(nn.Module):
    def __init__(self, backbone_name, pretrained=True):
        super().__init__()
        self.feature_extractor, feature_dim = get_backbone(backbone_name, pretrained=pretrained)
        self.regressor = nn.Linear(feature_dim, 1)

    def extract_features(self, x):
        return self.feature_extractor(x)

    def forward(self, x):
        features = self.extract_features(x)
        outputs = self.regressor(features)
        return outputs.squeeze(-1)
