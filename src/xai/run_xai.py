import sys
import json
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import (
    SALICON_DIR, COCO_ANN_DIR, RUNS_DIR,
    DEVICE, NUM_LABELS, GRID_SIZE, IMG_SIZE
)
from src.seed import set_seed
from src.data.salicon_coco import SaliconCocoDataset
from src.data.transforms import build_image_transform, SaliencyTransform
from src.models.cnn_multitask import build_model
from src.utils.io import load_checkpoint
from src.utils.viz import (
    plot_explanation_comparison, denormalize_image,
    plot_peek_layers, plot_gaze_hotspot_comparison
)

from src.xai.gradient_saliency import compute_gradient_saliency, compute_grad_x_input
from src.xai.ig_explain import integrated_gradients
from src.xai.lime_explain import lime_explain
from src.xai.gradcam import grad_cam
from src.xai.peek_explain import peek_explain, peek_explain_all_layers
from src.xai.faithfulness import deletion_test, compute_deletion_auc, insertion_test
from src.xai.stability import stability_test
from src.xai.human_alignment import compute_human_alignment, resize_to_grid
from src.xai.gaze_hotspot import (
    gaze_hotspot_analysis, extract_hotspots, find_high_agreement_samples
)


def get_top_class(model, image, device):
    model.eval()
    with torch.no_grad():
        logits, _ = model(image.to(device))
        probs = torch.sigmoid(logits[0])
    return int(probs.argmax().item())


def run_explanations_single(model, image, target_class, device):
    """Run all explanation methods on a single image."""
    results = {}

    # gradient saliency
    grad_sal = compute_gradient_saliency(model, image, target_class, device)
    results["gradient_saliency"] = resize_to_grid(grad_sal, GRID_SIZE)

    # gradient x input
    grad_inp = compute_grad_x_input(model, image, target_class, device)
    results["grad_x_input"] = resize_to_grid(grad_inp, GRID_SIZE)

    # integrated gradients
    ig = integrated_gradients(model, image, target_class, device, steps=50)
    results["integrated_gradients"] = resize_to_grid(ig, GRID_SIZE)

    # grad-cam (CNN-native, replaces attention rollout)
    gcam = grad_cam(model, image, target_class, device)
    results["grad_cam"] = gcam

    # PEEK (CNN-native entropy-based explanation)
    peek = peek_explain(model, image, device, layer_name="layer4")
    results["peek"] = peek

    # LIME
    lime_map = lime_explain(model, image, target_class, device, num_samples=300)
    results["lime"] = lime_map

    return results


def main(n_samples=100):
    set_seed(42)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    figures_dir = RUNS_DIR / "figures"
    figures_dir.mkdir(exist_ok=True)

    print("loading trained model...")
    model, _ = build_model(mode="multitask", num_labels=NUM_LABELS, pretrained=False)
    ckpt_path = RUNS_DIR / "best_multitask.pt"
    load_checkpoint(model, ckpt_path)
    model = model.to(DEVICE)
    model.eval()

    img_tfm = build_image_transform(train=False)
    sal_tfm = SaliencyTransform()

    train_ds = SaliconCocoDataset(
        img_dir=SALICON_DIR / "images" / "train",
        saliency_dir=SALICON_DIR / "train",
        coco_ann_path=COCO_ANN_DIR / "instances_train2014.json",
        split_prefix="COCO_train2014",
        img_tfm=img_tfm, sal_tfm=sal_tfm, k_labels=NUM_LABELS,
    )
    val_ds = SaliconCocoDataset(
        img_dir=SALICON_DIR / "images" / "val",
        saliency_dir=SALICON_DIR / "val",
        coco_ann_path=COCO_ANN_DIR / "instances_val2014.json",
        split_prefix="COCO_val2014",
        img_tfm=img_tfm, sal_tfm=sal_tfm, k_labels=NUM_LABELS,
        cat_to_idx=train_ds.cat_to_idx,
        cat_names=train_ds.cat_names,
    )

    indices = list(range(min(n_samples, len(val_ds))))
    subset = Subset(val_ds, indices)

    print(f"running xai analysis on {len(indices)} samples...")

    method_names = ["gradient_saliency", "grad_x_input", "integrated_gradients",
                    "grad_cam", "peek", "lime"]

    # storage for batch results
    all_faithfulness = {m: [] for m in method_names}
    all_insertion = {m: [] for m in method_names}
    all_stability = {m: [] for m in method_names}
    all_alignment = {m: [] for m in method_names}
    all_hotspot = {m: [] for m in method_names}

    # for gaze hotspot summary
    all_model_attentions = {m: [] for m in method_names}
    all_human_saliencies = []

    for idx in range(len(indices)):
        sample = subset[idx]
        image = sample["image"].unsqueeze(0)
        sal_grid_gt = sample["sal_grid"]

        target_class = get_top_class(model, image, DEVICE)

        if idx % 10 == 0:
            print(f"  sample {idx+1}/{len(indices)}, target class: {train_ds.cat_names[target_class]}")

        # generate explanations
        explanations = run_explanations_single(model, image, target_class, DEVICE)

        # store human saliency for hotspot analysis
        sal_gt_np = sal_grid_gt.squeeze().numpy()
        all_human_saliencies.append(sal_gt_np)

        # faithfulness (deletion + insertion)
        for method_name, attr_map in explanations.items():
            fracs, scores = deletion_test(model, image, attr_map, target_class, DEVICE, steps=10)
            del_auc = compute_deletion_auc(fracs, scores)
            all_faithfulness[method_name].append(del_auc)

            ins_fracs, ins_scores = insertion_test(model, image, attr_map, target_class, DEVICE, steps=10)
            ins_auc = compute_deletion_auc(ins_fracs, ins_scores)
            all_insertion[method_name].append(ins_auc)

        # human alignment
        for method_name, attr_map in explanations.items():
            alignment = compute_human_alignment(attr_map, sal_grid_gt, GRID_SIZE)
            all_alignment[method_name].append(alignment)

        # gaze hotspot analysis
        for method_name, attr_map in explanations.items():
            hotspot_results = gaze_hotspot_analysis(attr_map, sal_gt_np)
            all_hotspot[method_name].append(hotspot_results)
            all_model_attentions[method_name].append(attr_map)

        # stability (gradient-based methods + grad-cam + peek)
        for method_name in ["gradient_saliency", "integrated_gradients", "grad_cam"]:
            if method_name == "gradient_saliency":
                def explain_fn(model, img, tc, dev):
                    return resize_to_grid(
                        compute_gradient_saliency(model, img, tc, dev), GRID_SIZE
                    )
            elif method_name == "integrated_gradients":
                def explain_fn(model, img, tc, dev):
                    return resize_to_grid(
                        integrated_gradients(model, img, tc, dev, steps=25), GRID_SIZE
                    )
            else:
                def explain_fn(model, img, tc, dev):
                    return grad_cam(model, img, tc, dev)

            stab_results, _ = stability_test(explain_fn, model, image, target_class, DEVICE)
            all_stability[method_name].append(stab_results)

        # save visual examples
        if idx < 5:
            # standard comparison
            plot_explanation_comparison(
                sample["image"],
                [explanations[m] for m in method_names],
                method_names,
                save_path=figures_dir / f"xai_comparison_{idx}.png",
            )

            # PEEK across all layers
            peek_all = peek_explain_all_layers(model, image, DEVICE)
            plot_peek_layers(
                sample["image"],
                list(peek_all.values()),
                list(peek_all.keys()),
                save_path=figures_dir / f"peek_layers_{idx}.png",
            )

            # gaze hotspot comparison (using grad-cam as the model attention)
            gcam_map = explanations["grad_cam"]
            human_mask, _ = extract_hotspots(sal_gt_np, 0.2)
            model_mask, _ = extract_hotspots(gcam_map, 0.2)
            plot_gaze_hotspot_comparison(
                sample["image"],
                sal_gt_np, gcam_map,
                human_mask, model_mask,
                save_path=figures_dir / f"gaze_hotspot_{idx}.png",
            )

    # aggregate results
    summary = {}
    for method_name in method_names:
        summary[method_name] = {
            "deletion_auc_mean": float(np.mean(all_faithfulness[method_name])),
            "deletion_auc_std": float(np.std(all_faithfulness[method_name])),
            "insertion_auc_mean": float(np.mean(all_insertion[method_name])),
            "insertion_auc_std": float(np.std(all_insertion[method_name])),
            "alignment_CC_mean": float(np.mean([a["CC"] for a in all_alignment[method_name]])),
            "alignment_CC_std": float(np.std([a["CC"] for a in all_alignment[method_name]])),
            "alignment_SIM_mean": float(np.mean([a["SIM"] for a in all_alignment[method_name]])),
            "alignment_SIM_std": float(np.std([a["SIM"] for a in all_alignment[method_name]])),
        }

    # stability results
    for method_name in ["gradient_saliency", "integrated_gradients", "grad_cam"]:
        if all_stability[method_name]:
            perturb_names = list(all_stability[method_name][0].keys())
            for pname in perturb_names:
                vals = [s[pname] for s in all_stability[method_name]]
                summary[method_name][f"stability_{pname}_mean"] = float(np.mean(vals))
                summary[method_name][f"stability_{pname}_std"] = float(np.std(vals))

    # gaze hotspot results
    hotspot_summary = {}
    for method_name in method_names:
        hotspot_summary[method_name] = {}
        if all_hotspot[method_name]:
            frac_keys = list(all_hotspot[method_name][0].keys())
            for fk in frac_keys:
                for metric in ["iou", "precision", "recall", "f1"]:
                    vals = [h[fk][metric] for h in all_hotspot[method_name]]
                    hotspot_summary[method_name][f"{fk}_{metric}_mean"] = float(np.mean(vals))
                    hotspot_summary[method_name][f"{fk}_{metric}_std"] = float(np.std(vals))

        # add hotspot results to main summary
        summary[method_name]["hotspot"] = hotspot_summary[method_name]

    # find best/worst agreement samples (using grad-cam)
    agreement = find_high_agreement_samples(
        all_model_attentions["grad_cam"],
        all_human_saliencies,
        top_k=5, top_k_fraction=0.2
    )
    summary["gaze_agreement_gradcam"] = agreement

    # same for PEEK
    agreement_peek = find_high_agreement_samples(
        all_model_attentions["peek"],
        all_human_saliencies,
        top_k=5, top_k_fraction=0.2
    )
    summary["gaze_agreement_peek"] = agreement_peek

    with open(RUNS_DIR / "xai_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n--- xai summary ---")
    for method_name in method_names:
        print(f"\n{method_name}:")
        for k, v in summary[method_name].items():
            if isinstance(v, dict):
                print(f"  {k}:")
                for kk, vv in v.items():
                    print(f"    {kk}: {vv:.4f}")
            else:
                print(f"  {k}: {v:.4f}")

    print(f"\n--- gaze agreement (grad-cam) ---")
    print(f"  mean IoU: {agreement['mean_iou']:.4f} +/- {agreement['std_iou']:.4f}")
    print(f"  best samples: {agreement['best_indices']} (IoUs: {[f'{x:.3f}' for x in agreement['best_ious']]})")
    print(f"  worst samples: {agreement['worst_indices']} (IoUs: {[f'{x:.3f}' for x in agreement['worst_ious']]})")

    print(f"\n--- gaze agreement (PEEK) ---")
    print(f"  mean IoU: {agreement_peek['mean_iou']:.4f} +/- {agreement_peek['std_iou']:.4f}")

    print(f"\nresults saved to runs/xai_results.json")
    print(f"figures saved to runs/figures/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=100)
    args = parser.parse_args()
    main(n_samples=args.n_samples)
