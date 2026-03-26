import torch
import numpy as np
import torch.nn.functional as F
from src.config import GRID_SIZE


def grad_cam(model, image, target_class, device):
    """Grad-CAM: Gradient-weighted Class Activation Mapping.

    Uses gradients flowing into the last convolutional layer to produce
    a coarse localization map highlighting important regions.

    Args:
        model: CNNMultiTask model
        image: (1, 3, 224, 224) tensor
        target_class: int, target class index
        device: torch device

    Returns:
        cam: (GRID_SIZE, GRID_SIZE) numpy array
    """
    model.eval()
    image = image.to(device).requires_grad_(False)

    # register hooks to capture activations and gradients
    activations = {}
    gradients = {}

    def forward_hook(module, input, output):
        activations["value"] = output.detach()

    def backward_hook(module, grad_input, grad_output):
        gradients["value"] = grad_output[0].detach()

    # hook into the last conv layer (layer4)
    target_layer = model.get_gradcam_target_layer()
    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    # forward pass
    image_input = image.clone().requires_grad_(True)
    logits, _ = model(image_input)
    score = logits[0, target_class]

    # backward pass
    model.zero_grad()
    score.backward()

    # remove hooks
    fwd_handle.remove()
    bwd_handle.remove()

    # compute Grad-CAM
    acts = activations["value"][0]  # (C, H, W)
    grads = gradients["value"][0]   # (C, H, W)

    # global average pool the gradients to get channel weights
    weights = grads.mean(dim=(1, 2))  # (C,)

    # weighted combination of activation maps
    cam = torch.zeros(acts.shape[1:], device=device)  # (H, W)
    for i, w in enumerate(weights):
        cam += w * acts[i]

    # ReLU (only positive contributions)
    cam = torch.relu(cam)

    # normalize to [0, 1]
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()

    # resize to grid
    cam = cam.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    cam = F.interpolate(cam, size=(GRID_SIZE, GRID_SIZE),
                       mode="bilinear", align_corners=False)

    return cam.squeeze().cpu().numpy()
