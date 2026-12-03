import torch.nn as nn


class HieroglyphClassifier(nn.Module):
    """Minimal linear baseline operating on flattened 64-by-64 grayscale images."""

    def __init__(self, num_classes: int, input_channels: int = 1):
        super().__init__()
        self.classifier = nn.Linear(input_channels * 64 * 64, num_classes)

    def forward(self, images):
        flattened_images = images.flatten(start_dim=1)
        return self.classifier(flattened_images)

def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class HieroglyphCNN(nn.Module):
    """Small CNN: 3 conv blocks + global pooling + dropout + linear layer."""

    def __init__(self, num_classes: int, input_channels: int = 1, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(input_channels, 32),  # 64x64 -> 32x32
            conv_block(32, 64),              # 32x32 -> 16x16
            conv_block(64, 128),             # 16x16 -> 8x8
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, images):
        return self.head(self.features(images))