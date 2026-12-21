"""Experiment E2: Reproduce CuPL zero-shot classification on official Flowers102 test split.

Adapted text-encoding procedure from third_party/CuPL/classify_imagenet.py
(zeroshot_classifier_gpt with use_both=False) using CLIP ViT-L/14.
"""

import paths  # noqa: F401 - puts third_party/Tip-Adapter on sys.path

import argparse
import csv
import json
import os

import clip
from clip import clip as clip_module
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import Flowers102
from tqdm import tqdm


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
CUPL_PROMPTS_PATH = os.path.join(
    REPO_ROOT,
    "third_party",
    "CuPL",
    "all_prompts",
    "full_prompts",
    "flower_prompts_full.json",
)
STANDARD_TEMPLATE = "a photo of a {}, a type of flower."
BACKBONE = "ViT-L/14"
PAPER_TARGET_STANDARD = 78.53
PAPER_TARGET_CUPL = 79.67

# Official OpenAI CLIP ViT-L/14 checkpoint URL (Tip-Adapter's bundled clip._MODELS
# predates ViT-L/14, while its build_model/VisionTransformer supports it directly).
VIT_L_14_URL = (
    "https://openaipublic.azureedge.net/clip/models/"
    "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt"
)

# Standard Oxford Flowers 102 class names in imagelabels.mat 0-based label order (0..101).
STANDARD_FLOWERS102_CLASSES = [
    "pink primrose",
    "hard-leaved pocket orchid",
    "canterbury bells",
    "sweet pea",
    "english marigold",
    "tiger lily",
    "moon orchid",
    "bird of paradise",
    "monkshood",
    "globe thistle",
    "snapdragon",
    "colt's foot",
    "king protea",
    "spear thistle",
    "yellow iris",
    "globe flower",
    "purple coneflower",
    "peruvian lily",
    "balloon flower",
    "giant white arum lily",
    "fire lily",
    "pincushion flower",
    "fritillary",
    "red ginger",
    "grape hyacinth",
    "corn poppy",
    "prince of wales feathers",
    "stemless gentian",
    "artichoke",
    "sweet william",
    "carnation",
    "garden phlox",
    "love in the mist",
    "mexican aster",
    "alpine sea holly",
    "ruby-lipped cattleya",
    "cape flower",
    "great masterwort",
    "siam tulip",
    "lenten rose",
    "barbeton daisy",
    "daffodil",
    "sword lily",
    "poinsettia",
    "bolero deep blue",
    "wallflower",
    "marigold",
    "buttercup",
    "oxeye daisy",
    "common dandelion",
    "petunia",
    "wild pansy",
    "primula",
    "sunflower",
    "pelargonium",
    "bishop of llandaff",
    "gaura",
    "geranium",
    "orange dahlia",
    "pink and yellow dahlia",
    "cautleya spicata",
    "japanese anemone",
    "black-eyed susan",
    "silverbush",
    "californian poppy",
    "osteospermum",
    "spring crocus",
    "bearded iris",
    "windflower",
    "tree poppy",
    "gazania",
    "azalea",
    "water lily",
    "rose",
    "thorn apple",
    "morning glory",
    "passion flower",
    "lotus",
    "toad lily",
    "anthurium",
    "frangipani",
    "clematis",
    "hibiscus",
    "columbine",
    "desert-rose",
    "tree mallow",
    "magnolia",
    "cyclamen",
    "watercress",
    "canna lily",
    "hippeastrum",
    "bee balm",
    "air plant",
    "foxglove",
    "bougainvillea",
    "camellia",
    "mallow",
    "mexican petunia",
    "bromelia",
    "blanket flower",
    "trumpet creeper",
    "blackberry lily",
]

# Known naming variants between torchvision/cat_to_name.json and flower_prompts_full.json.
CLASS_NAME_ALIASES = {
    "globe-flower": "globe flower",
    "pink-yellow dahlia": "pink and yellow dahlia",
    "pink-yellow dahlia?": "pink and yellow dahlia",
    "lotus lotus": "lotus",
    "barberton daisy": "barbeton daisy",
    "desert rose": "desert-rose",
    "black eyed susan": "black-eyed susan",
    "hard leaved pocket orchid": "hard-leaved pocket orchid",
    "ruby lipped cattleya": "ruby-lipped cattleya",
    "colts foot": "colt's foot",
    "ball moss": "air plant",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproduce CuPL zero-shot evaluation on Flowers102 (ViT-L/14)."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="DATA",
        help="Root directory for torchvision.datasets.Flowers102.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="results/cupl_official.csv",
        help="Destination CSV path for evaluation results.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for test image feature extraction.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help="Number of DataLoader worker processes.",
    )
    return parser.parse_args()


def load_clip_vit_l14(device):
    if BACKBONE not in clip_module._MODELS:
        clip_module._MODELS[BACKBONE] = VIT_L_14_URL
    model, preprocess = clip.load(BACKBONE, device=device)
    model.eval()
    return model, preprocess


def get_flowers102_classnames(dataset, data_dir):
    dataset_classes = getattr(dataset, "classes", None)
    if dataset_classes is not None and len(dataset_classes) == 102:
        return list(dataset_classes)

    cat_to_name_path = os.path.join(data_dir, "oxford_flowers", "cat_to_name.json")
    if os.path.isfile(cat_to_name_path):
        with open(cat_to_name_path, "r", encoding="utf-8") as f:
            cat_to_name = json.load(f)
        return [cat_to_name[str(i)] for i in range(1, 103)]

    return list(STANDARD_FLOWERS102_CLASSES)


def map_classes_to_cupl_keys(classnames, cupl_prompts):
    mapped_keys = []
    missing = []

    for raw_name in classnames:
        cleaned = raw_name.strip().lower()
        stripped = cleaned.rstrip("?")

        if raw_name in cupl_prompts:
            mapped_keys.append(raw_name)
        elif cleaned in cupl_prompts:
            mapped_keys.append(cleaned)
        elif CLASS_NAME_ALIASES.get(cleaned) in cupl_prompts:
            mapped_keys.append(CLASS_NAME_ALIASES[cleaned])
        elif stripped in cupl_prompts:
            mapped_keys.append(stripped)
        elif CLASS_NAME_ALIASES.get(stripped) in cupl_prompts:
            mapped_keys.append(CLASS_NAME_ALIASES[stripped])
        else:
            missing.append(raw_name)

    if missing:
        raise KeyError(
            f"Missing CuPL prompt keys for {len(missing)} Flowers102 class(es): {missing}"
        )
    if len(mapped_keys) != 102 or len(set(mapped_keys)) != 102:
        raise KeyError(
            f"Expected 102 unique Flowers102 CuPL keys, got {len(set(mapped_keys))} unique out of {len(mapped_keys)}."
        )

    return mapped_keys


def build_zeroshot_weights(prompts_per_class, model, device):
    """Encode prompt lists per class matching CuPL's zeroshot_classifier_gpt (use_both=False)."""
    with torch.no_grad():
        zeroshot_weights = []
        for texts in tqdm(prompts_per_class, desc="Encoding text prompts"):
            tokens = clip.tokenize(texts, truncate=True).to(device)
            class_embeddings = model.encode_text(tokens)
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).to(device)
    return zeroshot_weights


def extract_test_features(model, loader, device):
    all_features = []
    all_labels = []
    with torch.no_grad():
        for images, targets in tqdm(loader, desc="Extracting Flowers102 test features"):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            image_features = model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            all_features.append(image_features)
            all_labels.append(targets)
    return torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0)


def evaluate_logits(logits, labels, num_classes=102):
    preds = logits.argmax(dim=1)
    correct = preds.eq(labels)
    top1_acc = 100.0 * correct.float().mean().item()

    per_class_accs = []
    for cls_idx in range(num_classes):
        mask = labels.eq(cls_idx)
        if mask.any():
            per_class_accs.append(100.0 * correct[mask].float().mean().item())
    mean_per_class_acc = sum(per_class_accs) / len(per_class_accs)
    return top1_acc, mean_per_class_acc


def write_results_csv(output_csv, standard_acc, cupl_acc):
    output_dir = os.path.dirname(os.path.abspath(output_csv))
    os.makedirs(output_dir, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "backbone", "protocol", "method", "shots", "accuracy"])
        writer.writerow(["Flowers102", BACKBONE, "official_test", "CLIP zero-shot", 0, f"{standard_acc:.2f}"])
        writer.writerow(["Flowers102", BACKBONE, "official_test", "CuPL", 0, f"{cupl_acc:.2f}"])


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run reproduce_cupl.py (run on Google Colab GPU).")
    device = "cuda"

    print(f"Loading CLIP {BACKBONE} on {device}...")
    model, preprocess = load_clip_vit_l14(device)

    print(f"Loading Flowers102 official test split from '{args.data_dir}'...")
    test_dataset = Flowers102(
        root=args.data_dir,
        split="test",
        download=True,
        transform=preprocess,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    with open(CUPL_PROMPTS_PATH, "r", encoding="utf-8") as f:
        cupl_prompts = json.load(f)

    raw_classnames = get_flowers102_classnames(test_dataset, args.data_dir)
    mapped_classnames = map_classes_to_cupl_keys(raw_classnames, cupl_prompts)
    print(f"Mapped all {len(mapped_classnames)} Flowers102 classes to CuPL prompt keys.")

    image_features, labels = extract_test_features(model, test_loader, device)

    print("\nBuilding standard CLIP zero-shot classifier...")
    standard_prompts = [[STANDARD_TEMPLATE.format(name)] for name in mapped_classnames]
    standard_weights = build_zeroshot_weights(standard_prompts, model, device)

    print("\nBuilding CuPL zero-shot classifier...")
    cupl_prompt_lists = [cupl_prompts[name] for name in mapped_classnames]
    cupl_weights = build_zeroshot_weights(cupl_prompt_lists, model, device)

    with torch.no_grad():
        logit_scale = 100.0
        standard_logits = logit_scale * (image_features @ standard_weights)
        cupl_logits = logit_scale * (image_features @ cupl_weights)

    std_top1, std_mpc = evaluate_logits(standard_logits, labels, num_classes=len(mapped_classnames))
    cupl_top1, cupl_mpc = evaluate_logits(cupl_logits, labels, num_classes=len(mapped_classnames))

    print("\n=== Experiment E2: Flowers102 Official Test Split (ViT-L/14) ===")
    print(
        f"CLIP zero-shot | Top-1: {std_top1:.2f}% | Mean-per-class: {std_mpc:.2f}% "
        f"| Paper target: {PAPER_TARGET_STANDARD:.2f}% (Top-1 diff: {std_top1 - PAPER_TARGET_STANDARD:+.2f}%)"
    )
    print(
        f"CuPL           | Top-1: {cupl_top1:.2f}% | Mean-per-class: {cupl_mpc:.2f}% "
        f"| Paper target: {PAPER_TARGET_CUPL:.2f}% (Top-1 diff: {cupl_top1 - PAPER_TARGET_CUPL:+.2f}%)"
    )
    print(
        f"CuPL vs Standard gain | Top-1: {cupl_top1 - std_top1:+.2f}% | Mean-per-class: {cupl_mpc - std_mpc:+.2f}%"
    )

    write_results_csv(args.output_csv, std_top1, cupl_top1)
    print(f"\nSaved results to {args.output_csv}")


if __name__ == "__main__":
    main()
