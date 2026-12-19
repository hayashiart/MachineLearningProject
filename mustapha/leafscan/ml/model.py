"""Model factory and checkpoint helpers."""
import torch
import torch.nn as nn
from torchvision import models

MODEL_NAMES = ["efficientnet_b0", "mobilenet_v3_large", "small_cnn"]


class SmallCNN(nn.Module):
    """A small CNN trained from scratch, used as a baseline in the report."""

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


def build_model(name, num_classes, pretrained=True):
    """Create a model whose last layer outputs `num_classes` scores."""
    weights = "DEFAULT" if pretrained else None
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif name == "small_cnn":
        model = SmallCNN(num_classes)
    else:
        raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
    return model


def is_pretrained_backbone(name):
    return name != "small_cnn"


def cam_layer(model):
    """Last convolutional block; Grad-CAM reads its output."""
    return model.features[-1]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path, model, name, classes, img_size, **extra):
    torch.save({"model_name": name, "classes": classes, "img_size": img_size,
                "state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path, device):
    """Return (model in eval mode, class names, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt["classes"], ckpt
