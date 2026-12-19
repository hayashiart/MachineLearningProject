"""Grad-CAM: which part of the image drove the prediction."""
import numpy as np
import torch
from PIL import Image

from .model import cam_layer


def predict_with_cam(model, x, class_idx=None):
    """Run the model on one preprocessed image `x` of shape [1, 3, H, W].

    Returns (probabilities tensor [num_classes], cam array [h, w] in 0..1).
    The CAM is computed for `class_idx`, or for the top prediction if None.
    """
    captured = {}
    hook = cam_layer(model).register_forward_hook(lambda module, inp, out: captured.update(feats=out))
    try:
        x = x.clone().requires_grad_(True)      # makes the graph exist even if weights are frozen
        with torch.enable_grad():
            logits = model(x)
            if class_idx is None:
                class_idx = int(logits[0].argmax())
            feats = captured["feats"]
            grads = torch.autograd.grad(logits[0, class_idx], feats)[0]
    finally:
        hook.remove()

    weights = grads.mean(dim=(2, 3), keepdim=True)            # importance of each channel
    cam = torch.relu((weights * feats).sum(dim=1))[0]         # [h, w]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    probs = torch.softmax(logits[0].detach(), dim=0)
    return probs.cpu(), cam.detach().cpu().numpy()


def overlay(image, cam, alpha=0.45):
    """Blend the heat map over a PIL image and return a new PIL image."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import colormaps

    image = image.convert("RGB")
    heat = Image.fromarray(np.uint8(cam * 255)).resize(image.size, Image.BILINEAR)
    heat = np.asarray(heat, dtype=np.float32) / 255.0
    colour = colormaps["jet"](heat)[..., :3]                  # [H, W, 3] in 0..1
    base = np.asarray(image, dtype=np.float32) / 255.0
    mix = (alpha * heat)[..., None]                           # stronger colour where the map is hot
    blended = base * (1 - mix) + colour * mix
    return Image.fromarray(np.uint8(np.clip(blended, 0, 1) * 255))
