"""Models for the LeafScan comparison: small CNN from scratch (Sebastien),
plus MobileNetV3-Large and EfficientNet-B0. Chosen by config.MODEL_NAME."""

import torch
import torch.nn as nn
from torchvision import models

import config


class SmallCNN(nn.Module):
    """4 conv blocks trained from scratch (no ImageNet). Same as Mustafa's."""

    def __init__(self, num_classes):
        super().__init__()
        layers, in_ch = [], 3
        for out_ch in (32, 64, 128, 256):
            layers += [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                       nn.BatchNorm2d(out_ch), nn.ReLU(), nn.MaxPool2d(2)]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(torch.flatten(self.avgpool(self.features(x)), 1))


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    name = config.MODEL_NAME
    if name == "small_cnn":
        return SmallCNN(num_classes)              # never pretrained
    if name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=w)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.mobilenet_v3_large(weights=w)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    for p in model.features.parameters():
        p.requires_grad = False


def unfreeze_backbone(model: nn.Module) -> None:
    for p in model.features.parameters():
        p.requires_grad = True


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable