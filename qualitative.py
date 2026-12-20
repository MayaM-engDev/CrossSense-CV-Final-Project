
"""Qualitative analysis for CLIP zero-shot, Tip-Adapter, and CuPL.

Dataset: Flowers102
Backbone: RN50
Shots: 16

Author: Maram Elsayed Mohamed (Member 3)
"""

import csv
from pathlib import Path

import torch

OUTPUT_DIR = Path("results/qualitative")


def get_predictions(logits, labels, classnames):
    """Convert logits into per-image predictions."""

    probabilities = torch.softmax(logits.float(), dim=1)
    confidence, predicted = probabilities.max(dim=1)

    labels = labels.cpu().tolist()
    predicted = predicted.cpu().tolist()
    confidence = confidence.cpu().tolist()

    if len(labels) != len(predicted):
        raise ValueError("Labels and predictions have different lengths")

    results = []

    for index, (true_id, pred_id, conf) in enumerate(
        zip(labels, predicted, confidence)
    ):
        results.append({
            "index": index,
            "true_label": classnames[true_id],
            "predicted_label": classnames[pred_id],
            "confidence": conf,
            "correct": true_id == pred_id
        })

    return results


def save_predictions(results, method):
    """Save all test predictions to CSV."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    filename = method.lower().replace(" ", "_").replace("-", "_")
    output_path = OUTPUT_DIR / f"predictions_{filename}.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "index",
                "true_label",
                "predicted_label",
                "confidence",
                "correct"
            ]
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved: {output_path}")
    return output_path


def select_examples(results, correct=True, count=8):
    """Select highest-confidence correct or incorrect predictions."""

    selected = [
        row for row in results
        if row["correct"] == correct
    ]

    selected.sort(
        key=lambda row: row["confidence"],
        reverse=True
    )

    return selected[:count]


def plot_examples(results, dataset_items, method, correct=True):
    """Create a 4x2 grid of the eight most confident examples."""

    import matplotlib.pyplot as plt
    from PIL import Image

    examples = select_examples(
        results,
        correct=correct,
        count=8
    )

    if len(examples) < 8:
        raise ValueError(
            f"Expected 8 examples, found {len(examples)}"
        )

    fig, axes = plt.subplots(
        4, 2,
        figsize=(14, 20)
    )

    for ax, example in zip(axes.flat, examples):
        index = example["index"]
        item = dataset_items[index]

        with Image.open(item.impath) as image:
            ax.imshow(image.convert("RGB"))

        ax.axis("off")

        ax.set_title(
            f"True: {example['true_label']}\n"
            f"Pred: {example['predicted_label']}",
            fontsize=13,
            pad=12
        )

    fig.suptitle(
        f"{method} - {'Success' if correct else 'Failure'}",
        fontsize=16
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.96],
        h_pad=3.0,
        w_pad=2.0
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    method_name = (
        method.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    result_type = "success" if correct else "failure"

    output_path = (
        OUTPUT_DIR / f"{method_name}_{result_type}.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")
    return output_path



def run_e5(config_path):
    """Run Flowers102 qualitative analysis using RN50 and 16 shots."""

    import os
    import random
    import yaml
    import torch
    import torchvision.transforms as transforms

    import paths
    import clip

    from datasets import build_dataset
    from datasets.utils import build_data_loader

    from models.baseline import clip_classifier
    from models.cache import build_cache_model
    from models.tip_adapter import search_hp
    from features.extract import pre_load_features
    from eval.metrics import cls_acc

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for official Tip-Adapter.")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # E5 protocol
    assert cfg["dataset"] == "oxford_flowers"
    assert cfg["backbone"] == "RN50"
    assert cfg["shots"] == 16

    random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)

    cfg["cache_dir"] = "caches/oxford_flowers/RN50"
    os.makedirs(cfg["cache_dir"], exist_ok=True)

    # Load previously saved tensors when available
    cache_dir = Path(cfg["cache_dir"])

    cache_files = [
        cache_dir / "keys_16shots.pt",
        cache_dir / "values_16shots.pt"
    ]

    cfg["load_cache"] = all(p.is_file() for p in cache_files)

    feature_files = [
        cache_dir / "val_f.pt",
        cache_dir / "val_l.pt",
        cache_dir / "test_f.pt",
        cache_dir / "test_l.pt"
    ]

    cfg["load_pre_feat"] = all(p.is_file() for p in feature_files)

    print("Load existing cache:", cfg["load_cache"])
    print("Load existing features:", cfg["load_pre_feat"])

    # Load CLIP
    clip_model, preprocess = clip.load("RN50", device="cuda")
    clip_model.eval()

    # Dataset
    dataset = build_dataset(
        cfg["dataset"],
        cfg["root_path"],
        cfg["shots"]
    )

    print("Classes:", len(dataset.classnames))
    print("Test images:", len(dataset.test))

    val_loader = build_data_loader(
        data_source=dataset.val,
        batch_size=64,
        is_train=False,
        tfm=preprocess,
        shuffle=False
    )

    test_loader = build_data_loader(
        data_source=dataset.test,
        batch_size=64,
        is_train=False,
        tfm=preprocess,
        shuffle=False
    )

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            size=224,
            scale=(0.5, 1),
            interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711)
        )
    ])

    train_loader_cache = build_data_loader(
        data_source=dataset.train_x,
        batch_size=256,
        tfm=train_transform,
        is_train=True,
        shuffle=False
    )

    # Text classifier
    clip_weights = clip_classifier(
        dataset.classnames,
        dataset.template,
        clip_model
    )

    # Cache
    cache_keys, cache_values = build_cache_model(
        cfg,
        clip_model,
        train_loader_cache
    )

    # Validation and test features
    val_features, val_labels = pre_load_features(
        cfg, "val", clip_model, val_loader
    )

    test_features, test_labels = pre_load_features(
        cfg, "test", clip_model, test_loader
    )

    assert len(test_features) == len(dataset.test)
    assert len(test_labels) == len(dataset.test)

    # CLIP zero-shot
    with torch.no_grad():
        clip_logits = 100.0 * test_features @ clip_weights

    clip_accuracy = cls_acc(clip_logits, test_labels)

    print(f"CLIP zero-shot accuracy: {clip_accuracy:.2f}%")

    clip_results = get_predictions(
        clip_logits,
        test_labels,
        dataset.classnames
    )

    save_predictions(clip_results, "CLIP zero-shot")

    for correct in [True, False]:
        plot_examples(
            clip_results,
            dataset.test,
            "CLIP zero-shot",
            correct=correct
        )

    # Tip-Adapter hyperparameter search
    best_beta, best_alpha = search_hp(
        cfg,
        cache_keys,
        cache_values,
        val_features,
        val_labels,
        clip_weights
    )

    # Tip-Adapter predictions
    with torch.no_grad():
        affinity = test_features @ cache_keys

        cache_logits = (
            -best_beta * (1.0 - affinity)
        ).exp() @ cache_values

        tip_logits = clip_logits + best_alpha * cache_logits

    tip_accuracy = cls_acc(tip_logits, test_labels)

    print(f"Tip-Adapter accuracy: {tip_accuracy:.2f}%")
    print("Best beta:", best_beta)
    print("Best alpha:", best_alpha)

    tip_results = get_predictions(
        tip_logits,
        test_labels,
        dataset.classnames
    )

    save_predictions(tip_results, "Tip-Adapter")

    for correct in [True, False]:
        plot_examples(
            tip_results,
            dataset.test,
            "Tip-Adapter",
            correct=correct
        )


    # CuPL qualitative evaluation
    from models.cupl import zeroshot_classifier_gpt
    from models.cupl_prompts import load_prompts

    prompts = load_prompts(
        cfg["dataset"],
        dataset.classnames
    )

    cupl_weights = zeroshot_classifier_gpt(
        prompts,
        clip_model
    )

    assert cupl_weights.shape == clip_weights.shape

    with torch.no_grad():
        cupl_logits = 100.0 * test_features @ cupl_weights

    cupl_accuracy = cls_acc(cupl_logits, test_labels)

    print(f"CuPL accuracy: {cupl_accuracy:.2f}%")

    cupl_results = get_predictions(
        cupl_logits,
        test_labels,
        dataset.classnames
    )

    save_predictions(cupl_results, "CuPL")

    for correct in [True, False]:
        plot_examples(
            cupl_results,
            dataset.test,
            "CuPL",
            correct=correct
        )

    # Save experiment settings
    import json

    settings = {
        "dataset": "Flowers102",
        "backbone": "RN50",
        "shots": 16,
        "seed": 1,
        "augment_epoch": cfg["augment_epoch"],
        "best_beta": float(best_beta),
        "best_alpha": float(best_alpha),
        "clip_accuracy": float(clip_accuracy),
        "tip_accuracy": float(tip_accuracy)
    }

    settings_path = OUTPUT_DIR / "tip_adapter_settings.json"

    settings_path.write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8"
    )

    print("Saved:", settings_path)
    print("E5 CLIP, Tip-Adapter, and CuPL analysis completed!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/oxford_flowers.yaml"
    )

    args = parser.parse_args()

    run_e5(args.config)
