import torch.nn as nn


def _block(i, o):
    """Two 3x3 convolutions + batch norm + ReLU, then 2x2 max pooling (halves the image size)."""
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
        nn.MaxPool2d(2))


class SinhalaCNN(nn.Module):
    """Input 1x64x64 -> three conv blocks (64 -> 32 -> 16 -> 8) -> 2x2 average pooling -> dense layers."""

    def __init__(self, num_classes=18, filters=(32, 64, 128), dropout=0.4):
        super().__init__()
        f1, f2, f3 = filters
        self.features = nn.Sequential(_block(1, f1), _block(f1, f2), _block(f2, f3), nn.AdaptiveAvgPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(f3 * 4, 128), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.features(x))
