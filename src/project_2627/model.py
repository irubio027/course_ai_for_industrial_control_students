import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class HieroglyphResNet18(nn.Module):
    """ResNet-18 preentrenada en ImageNet, 1 canal, fine-tuning de layer4 + fc."""

    def __init__(self, num_classes: int, dropout: float = 0.5, pretrained: bool = True):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)

        # conv1: de 3 canales RGB a 1 canal gris (media de los pesos preentrenados)
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(
            1,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        if pretrained:
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.conv1 = new_conv

        # Cabeza nueva
        backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(backbone.fc.in_features, num_classes),
        )

        # Fine-tuning: congelar todo salvo layer4 y la cabeza
        if pretrained:
            for p in backbone.parameters():
                p.requires_grad = False
            for p in backbone.layer4.parameters():
                p.requires_grad = True
            for p in backbone.fc.parameters():
                p.requires_grad = True

        self.backbone = backbone

    def train(self, mode: bool = True):
        """Mantiene en eval() (sin actualizar BatchNorm) las capas congeladas."""
        super().train(mode)
        if mode:
            b = self.backbone
            for module in (b.bn1, b.layer1, b.layer2, b.layer3, b.layer4):
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()
        return self

    def forward(self, x):
        return self.backbone(x)