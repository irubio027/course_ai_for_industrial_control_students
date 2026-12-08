import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

class HieroglyphClassifier(nn.Module):
    """Minimal linear baseline operating on flattened grayscale images."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 1,
        image_size: tuple[int, int] = (64, 64),
    ):
        super().__init__()
        h, w = image_size
        self.classifier = nn.Linear(input_channels * h * w, num_classes)

    def forward(self, images):
        flattened_images = images.flatten(start_dim=1)
        return self.classifier(flattened_images)

def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )

class HieroglyphCNN(nn.Module):
    def __init__(self, num_classes, input_channels=1, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(input_channels, 16),  # 32x32
            conv_block(16, 32),              # 16x16
            conv_block(32, 64),              # 8x8
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))

class HieroglyphResNet18(nn.Module):
    """ResNet-18 adapted for grayscale hieroglyph classification and fine-tuning."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 1,
        dropout: float = 0.1,
        pretrained: bool = True,
        fine_tune_layer4: bool = True,
    ):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)

        if input_channels != 3:
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(
                in_channels=input_channels,
                out_channels=old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None,
            )
            if pretrained:
                with nn.Module.no_grad(backbone):
                    if input_channels == 1:
                        new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
                    else:
                        repeat_factor = (input_channels + 2) // 3
                        avg_weight = old_conv.weight.repeat(1, repeat_factor, 1, 1)[:, :input_channels]
                        new_conv.weight.copy_(avg_weight / repeat_factor)
            backbone.conv1 = new_conv

        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )

        # Congelar todo inicialmente y abrir capas según el modo de fine-tuning
        for param in backbone.parameters():
            param.requires_grad = False

        if fine_tune_layer4:
            for param in backbone.layer4.parameters():
                param.requires_grad = True

        for param in backbone.fc.parameters():
            param.requires_grad = True

        self.backbone = backbone

    def forward(self, x):
        return self.backbone(x)

def build_model(
    name: str,
    num_classes: int,
    input_channels: int = 1,
    dropout: float = 0.1,
    pretrained: bool = True,
    fine_tune_layer4: bool = True,
):
    if name == "linear":
        return HieroglyphClassifier(num_classes, input_channels)
    if name == "cnn":
        return HieroglyphCNN(num_classes, input_channels, dropout)
    if name == "resnet18":
        return HieroglyphResNet18(
            num_classes=num_classes,
            input_channels=input_channels,
            dropout=dropout,
            pretrained=pretrained,
            fine_tune_layer4=fine_tune_layer4,
        )
    raise ValueError(f"Unknown model {name!r}; use 'linear', 'cnn', or 'resnet18'")
