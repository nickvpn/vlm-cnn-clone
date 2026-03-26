import numpy as np
import torch
import torch.nn.functional as F
import cv2
from src.config import GRID_SIZE, IMG_SIZE
from src.utils.metrics import compute_cc, compute_sim


def extract_hotspots(saliency_map, top_k_fraction=0.2):
    """Extract top-k hotspot regions from a saliency/attention map.

    Args:
        saliency_map: 2D numpy array (any resolution)
        top_k_fraction: fraction of pixels to consider as hotspots (default 20%)

    Returns:
        hotspot_mask: binary mask same size as input (1 = hotspot, 0 = not)
        hotspot_coords: list of (row, col) for hotspot pixels
    """
    flat = saliency_map.flatten()
    n_top = max(1, int(len(flat) * top_k_fraction))
    threshold_idx = np.argsort(flat)[-n_top]
    threshold = flat[threshold_idx]

    hotspot_mask = (saliency_map >= threshold).astype(np.float32)
    hotspot_coords = list(zip(*np.where(saliency_map >= threshold)))

    return hotspot_mask, hotspot_coords


def compute_hotspot_overlap(human_hotspots, model_hotspots):
    """Compute IoU (Intersection over Union) between human and model hotspot masks."""
    intersection = np.logical_and(human_hotspots > 0, model_hotspots > 0).sum()
    union = np.logical_or(human_hotspots > 0, model_hotspots > 0).sum()

    if union == 0:
        return 0.0
    return float(intersection / union)


def compute_hotspot_precision_recall(human_hotspots, model_hotspots):
    """Compute precision and recall of model hotspots vs human hotspots.

    Precision: fraction of model hotspots that overlap with human hotspots
    Recall: fraction of human hotspots captured by model hotspots
    """
    human_mask = human_hotspots > 0
    model_mask = model_hotspots > 0

    intersection = np.logical_and(human_mask, model_mask).sum()

    precision = float(intersection / (model_mask.sum() + 1e-8))
    recall = float(intersection / (human_mask.sum() + 1e-8))
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {"precision": precision, "recall": recall, "f1": f1}


def gaze_hotspot_analysis(model_attention, human_saliency, top_k_fractions=None):
    """Full gaze hotspot analysis comparing model attention to human gaze.

    Args:
        model_attention: 2D numpy array (model's explanation map)
        human_saliency: 2D numpy array (SALICON ground truth)
        top_k_fractions: list of fractions to evaluate (default [0.1, 0.2, 0.3])

    Returns:
        dict with IoU, precision, recall, F1 at each top-k fraction
    """
    if top_k_fractions is None:
        top_k_fractions = [0.1, 0.2, 0.3]

    # ensure same resolution
    if model_attention.shape != human_saliency.shape:
        model_attention = cv2.resize(model_attention,
                                      (human_saliency.shape[1], human_saliency.shape[0]))

    results = {}
    for frac in top_k_fractions:
        human_mask, _ = extract_hotspots(human_saliency, frac)
        model_mask, _ = extract_hotspots(model_attention, frac)

        iou = compute_hotspot_overlap(human_mask, model_mask)
        pr = compute_hotspot_precision_recall(human_mask, model_mask)

        results[f"top_{int(frac*100)}pct"] = {
            "iou": iou,
            "precision": pr["precision"],
            "recall": pr["recall"],
            "f1": pr["f1"],
        }

    return results


def find_high_agreement_samples(model_attentions, human_saliencies, top_k=5,
                                 top_k_fraction=0.2):
    """Find samples where model and human gaze agree most/least.

    Returns indices of top-k highest and lowest IoU samples.
    """
    ious = []
    for model_att, human_sal in zip(model_attentions, human_saliencies):
        if model_att.shape != human_sal.shape:
            model_att = cv2.resize(model_att,
                                    (human_sal.shape[1], human_sal.shape[0]))
        human_mask, _ = extract_hotspots(human_sal, top_k_fraction)
        model_mask, _ = extract_hotspots(model_att, top_k_fraction)
        ious.append(compute_hotspot_overlap(human_mask, model_mask))

    ious = np.array(ious)
    best_indices = np.argsort(ious)[-top_k:][::-1]
    worst_indices = np.argsort(ious)[:top_k]

    return {
        "best_indices": best_indices.tolist(),
        "best_ious": ious[best_indices].tolist(),
        "worst_indices": worst_indices.tolist(),
        "worst_ious": ious[worst_indices].tolist(),
        "mean_iou": float(np.mean(ious)),
        "std_iou": float(np.std(ious)),
    }
