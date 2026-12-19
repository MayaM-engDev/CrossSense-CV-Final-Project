"""Experiment E4: Hyperparameter sweep (alpha x beta) for Tip-Adapter.

Dataset: Flowers102 (oxford_flowers), RN50, 16 shots, validation split.
Grid: alpha in (0, 1, 3, 10, 30), beta in (1, 3, 5.5, 10, 20) -> 25 rows.
Outputs:
  - results/sweep/sweep.csv
  - docs/figures/sweep_heatmap.png
"""

import paths  # noqa: F401  (adds third_party/Tip-Adapter to sys.path)

import argparse
import csv
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
import yaml

import clip
from datasets import build_dataset
from datasets.utils import build_data_loader

from eval.metrics import cls_acc
from features.extract import pre_load_features
from models.baseline import clip_classifier
from models.cache import build_cache_model


ALPHAS = (0, 1, 3, 10, 30)
BETAS = (1, 3, 5.5, 10, 20)


def parse_args():
    parser = argparse.ArgumentParser(description="E4: Tip-Adapter alpha x beta sweep on Flowers102 val split.")
    parser.add_argument("--config", type=str, default="configs/oxford_flowers.yaml")
    parser.add_argument("--root_path", type=str, default=None, help="Override dataset root_path from config.")
    parser.add_argument("--load_cache", action="store_true", help="Load prebuilt cache keys/values.")
    parser.add_argument("--load_pre_feat", action="store_true", help="Load pre-extracted val features.")
    parser.add_argument("--csv_out", type=str, default="results/sweep/sweep.csv")
    parser.add_argument("--fig_out", type=str, default="docs/figures/sweep_heatmap.png")
    return parser.parse_args()


def set_seed(seed=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_heatmap(grid, alphas, betas, zero_shot_acc, fig_out):
    os.makedirs(os.path.dirname(fig_out) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(grid, cmap="viridis", aspect="auto")

    ax.set_xticks(range(len(betas)))
    ax.set_xticklabels([str(b) for b in betas])
    ax.set_yticks(range(len(alphas)))
    ax.set_yticklabels([str(a) for a in alphas])
    ax.set_xlabel("beta")
    ax.set_ylabel("alpha")
    ax.set_title(f"Tip-Adapter E4 Sweep (Flowers102, RN50, 16-shot, Val)\nZero-shot CLIP: {zero_shot_acc:.2f}%")

    vmin, vmax = float(grid.min()), float(grid.max())
    threshold = (vmin + vmax) / 2.0
    for i in range(len(alphas)):
        for j in range(len(betas)):
            val = grid[i, j]
            color = "white" if val < threshold else "black"
            ax.text(j, i, f"{val:.2f}%", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Validation Accuracy (%)")

    fig.tight_layout()
    fig.savefig(fig_out, dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.root_path is not None:
        cfg["root_path"] = args.root_path
    cfg["dataset"] = "oxford_flowers"
    cfg["backbone"] = "RN50"
    cfg["shots"] = 16
    cfg["load_cache"] = args.load_cache
    cfg["load_pre_feat"] = args.load_pre_feat

    backbone_tag = cfg["backbone"].replace("/", "-")
    cfg["cache_dir"] = os.path.join("./caches", cfg["dataset"], backbone_tag)
    os.makedirs(cfg["cache_dir"], exist_ok=True)

    set_seed(1)

    print(f"Loading CLIP backbone: {cfg['backbone']}")
    clip_model, preprocess = clip.load(cfg["backbone"])
    clip_model.eval()

    print(f"Loading dataset: {cfg['dataset']} (root={cfg['root_path']}, shots={cfg['shots']})")
    dataset = build_dataset(cfg["dataset"], cfg["root_path"], cfg["shots"])

    val_loader = build_data_loader(
        data_source=dataset.val,
        batch_size=64,
        is_train=False,
        tfm=preprocess,
        shuffle=False,
    )

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size=224, scale=(0.5, 1), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
    ])
    train_loader_cache = build_data_loader(
        data_source=dataset.train_x,
        batch_size=256,
        is_train=True,
        tfm=train_transform,
        shuffle=False,
    )

    print("Building/loading Tip-Adapter cache...")
    cache_keys, cache_values = build_cache_model(cfg, clip_model, train_loader_cache)

    print("Extracting/loading validation features...")
    val_features, val_labels = pre_load_features(cfg, "val", clip_model, val_loader)

    print("Building zero-shot CLIP classifier...")
    clip_weights = clip_classifier(dataset.classnames, dataset.template, clip_model)

    clip_logits = 100.0 * val_features @ clip_weights
    zero_shot_acc = cls_acc(clip_logits, val_labels)
    print(f"Zero-shot CLIP validation accuracy: {zero_shot_acc:.2f}%")

    affinity = val_features @ cache_keys

    rows = []
    grid = np.zeros((len(ALPHAS), len(BETAS)), dtype=np.float64)

    for i, alpha in enumerate(ALPHAS):
        for j, beta in enumerate(BETAS):
            cache_logits = ((-1) * (beta - beta * affinity)).exp() @ cache_values
            tip_logits = clip_logits + cache_logits * alpha
            acc = cls_acc(tip_logits, val_labels)

            if alpha == 0:
                if abs(acc - zero_shot_acc) > 1e-6:
                    raise AssertionError(
                        f"Sanity check failed for alpha=0, beta={beta}: "
                        f"got {acc:.6f}%, expected zero-shot {zero_shot_acc:.6f}%"
                    )

            grid[i, j] = acc
            rows.append({
                "dataset": cfg["dataset"],
                "backbone": cfg["backbone"],
                "shots": cfg["shots"],
                "split": "val",
                "alpha": alpha,
                "beta": beta,
                "val_accuracy": round(acc, 4),
            })

    os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)
    fieldnames = ["dataset", "backbone", "shots", "split", "alpha", "beta", "val_accuracy"]
    with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    save_heatmap(grid, ALPHAS, BETAS, zero_shot_acc, args.fig_out)

    best_idx = np.unravel_index(np.argmax(grid), grid.shape)
    best_alpha = ALPHAS[best_idx[0]]
    best_beta = BETAS[best_idx[1]]
    best_acc = grid[best_idx]
    print(f"Sanity check PASSED: all alpha=0 rows equal zero-shot ({zero_shot_acc:.2f}%).")
    print(f"Best on val: alpha={best_alpha}, beta={best_beta}, acc={best_acc:.2f}%")
    print(f"Saved CSV: {args.csv_out}")
    print(f"Saved heatmap: {args.fig_out}")


if __name__ == "__main__":
    main()
