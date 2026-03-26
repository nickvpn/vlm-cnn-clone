# CNN Multi-Task XAI with PEEK

CNN (ResNet-50) counterpart to the ViT multi-task XAI project. Uses the same SALICON + COCO dataset for multi-label classification and saliency prediction, with CNN-specific explainability methods.

## Model
- **Backbone**: ResNet-50 (pretrained on ImageNet)
- **Classification head**: Global average pooling → Linear(2048 → 20)
- **Saliency head**: Conv(2048→256) → BN → ReLU → Conv(256→1) → Upsample to 14×14 → Softmax

## Explainability Methods
| Method | Type | CNN-specific? |
|--------|------|---------------|
| Gradient Saliency | Gradient | No |
| Gradient × Input | Gradient | No |
| Integrated Gradients | Path-based | No |
| Grad-CAM | Gradient + Activation | Yes |
| PEEK | Entropy-based | Yes |
| LIME | Perturbation | No |

### PEEK (Probabilistic Explanations for Entropic Knowledge extraction)
Extracts feature maps from CNN layers, computes Shannon entropy across channels at each spatial location. High entropy regions indicate where the network has the most information-theoretic activity.

## Evaluation
- **Faithfulness**: Deletion AUC, Insertion AUC
- **Stability**: Cosine similarity under noise, flip, brightness perturbations
- **Human Alignment**: CC and SIM vs SALICON fixation maps
- **Gaze Hotspot Analysis**: IoU, Precision, Recall, F1 of top-k attention regions vs human gaze hotspots

## Usage

```bash
# train
python -m src.train.train_multitask --mode multitask

# evaluate
python -m src.train.evaluate --mode multitask

# baselines
python -m src.train.baselines

# xai analysis
python -m src.xai.run_xai --n_samples 100
```

## Dataset
Uses the same SALICON + COCO 2014 dataset as the ViT project (symlinked from `../vit-ml-xai-project/datasets/`).

## Citation
PEEK method: M. Meni et al. (2024). "Taking a PEEK into YOLOv5 for Satellite Component Recognition via Entropy-based Visual Explanations." AIAA SCITECH 2024 Forum.
