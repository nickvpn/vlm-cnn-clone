import torch
import numpy as np
import cv2
from scipy.special import entr
from src.config import GRID_SIZE, IMG_SIZE


def compute_peek_map(feature_maps, h, w):
    """Compute PEEK (Probabilistic Explanations for Entropic Knowledge extraction).

    Takes CNN feature maps, shifts them to non-negative, then computes
    entropy across the channel dimension at each spatial location.
    High entropy = more information-theoretic activity = more important region.
    """
    # feature_maps: (C, H_feat, W_feat) numpy array
    # transpose to (H_feat, W_feat, C) for entropy computation
    fmaps = np.moveaxis(feature_maps, 0, -1)

    # shift to non-negative
    fmaps = fmaps + np.abs(np.min(fmaps))

    # compute entropy across channels at each spatial location
    # entr(x) = -x * log(x), sum gives Shannon entropy
    # we negate because higher entropy = more information
    entropy_map = -np.sum(entr(fmaps), axis=-1)

    # resize to target resolution
    peek_map = cv2.resize(entropy_map, (w, h))

    return peek_map


def peek_explain(model, image, device, layer_name="layer4"):
    """Generate PEEK explanation map from a specific CNN layer.

    Args:
        model: CNNMultiTask model
        image: (1, 3, 224, 224) tensor
        device: torch device
        layer_name: which ResNet layer to extract from

    Returns:
        peek_map: (GRID_SIZE, GRID_SIZE) numpy array
    """
    model.eval()
    image = image.to(device)

    with torch.no_grad():
        features = model.get_feature_maps(image)
        fmap = features[layer_name][0].cpu().numpy()  # (C, H, W)

    peek_map = compute_peek_map(fmap, GRID_SIZE, GRID_SIZE)
    return peek_map


def peek_explain_all_layers(model, image, device):
    """Generate PEEK maps for all ResNet layers.

    Returns:
        dict mapping layer_name -> (IMG_SIZE, IMG_SIZE) numpy array (full resolution)
    """
    model.eval()
    image = image.to(device)

    with torch.no_grad():
        features = model.get_feature_maps(image)

    peek_maps = {}
    for layer_name, fmap in features.items():
        fmap_np = fmap[0].cpu().numpy()  # (C, H, W)
        peek_maps[layer_name] = compute_peek_map(fmap_np, IMG_SIZE, IMG_SIZE)

    return peek_maps


def peek_explain_grid(model, image, device, layer_name="layer4"):
    """Generate PEEK map at grid resolution for metric comparison."""
    return peek_explain(model, image, device, layer_name=layer_name)
