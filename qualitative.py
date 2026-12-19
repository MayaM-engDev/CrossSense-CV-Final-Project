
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
