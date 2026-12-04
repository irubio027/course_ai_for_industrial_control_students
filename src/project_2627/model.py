import torch.nn as nn


class HieroglyphClassifier(nn.Module):
    """Minimal linear baseline operating on flattened 64-by-64 grayscale images."""

    def __init__(self, num_classes: int, input_channels: int = 1):
        super().__init__()
        self.classifier = nn.Linear(input_channels * 64 * 64, num_classes)

    def forward(self, images):
        flattened_images = images.flatten(start_dim=1)
        return self.classifier(flattened_images)


def conv_block2(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class HieroglyphCNN2(nn.Module):
    """CNN con dos convoluciones por bloque; conserva algo de información espacial (4x4)."""

    def __init__(self, num_classes, input_channels=1, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            conv_block2(input_channels, 32),  # 32x32
            conv_block2(32, 64),              # 16x16
            conv_block2(64, 128),             # 8x8
            nn.AdaptiveAvgPool2d(4),          # 4x4
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))

def build_model(name: str, num_classes: int, input_channels: int = 1, dropout: float = 0.5):
    if name == "linear":
        return HieroglyphClassifier(num_classes, input_channels)
    if name == "cnn":
         return HieroglyphCNN2(num_classes, input_channels, dropout)
    raise ValueError(f"Unknown model {name!r}; use 'linear' or 'cnn'")
