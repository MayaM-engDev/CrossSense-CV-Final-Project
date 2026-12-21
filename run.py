# Adapted from https://github.com/gaopengcuhk/Tip-Adapter (commit d0e2d6f), main.py: main
# Changes: use our ported modules (models/, features/, eval/) instead of utils.py;
#          add --method / --shots / --root_path / --backbone; add CuPL as a method;
#          write one result row per run to results/<method>.csv (header from eval/metrics.py);
#          a re-run replaces its own row instead of adding a duplicate; ported Tip-Adapter-F rows go to
#          results/ported/ so the graded results/tip_adapter_f.csv (official-log numbers) is never touched.
#
# One command per result, for example:
#   python run.py --config configs/oxford_flowers.yaml --method cupl
#   python run.py --config configs/caltech101.yaml --method tip_adapter --shots 4
#   python run.py --config configs/caltech101.yaml --method all --shots 16

import paths  # noqa: F401  (puts third_party/Tip-Adapter on sys.path for clip and datasets)

import os
import csv
import random
import argparse
import yaml

import torch
import torchvision.transforms as transforms

from datasets import build_dataset
from datasets.utils import build_data_loader
import clip

from features.extract import pre_load_features
from models.baseline import clip_classifier
from models.cache import build_cache_model
from models.tip_adapter import run_tip_adapter
from eval.metrics import cls_acc, save_result_csv

METHODS = ("zeroshot", "tip_adapter", "tip_adapter_f", "cupl")
DATASET_NAMES = {"caltech101": "Caltech101", "oxford_flowers": "Flowers102"}
METHOD_NAMES = {"zeroshot": "CLIP zero-shot", "tip_adapter": "Tip-Adapter",
                "tip_adapter_f": "Tip-Adapter-F", "cupl": "CuPL"}
CSV_FILES = {"zeroshot": "results/zeroshot.csv", "tip_adapter": "results/tip_adapter.csv",
             "tip_adapter_f": "results/ported/tip_adapter_f.csv", "cupl": "results/cupl.csv"}


def get_arguments():

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', dest='config', help='settings of Tip-Adapter in yaml format')
    parser.add_argument('--method', default='all', choices=METHODS + ('all',),
                        help="which method to run; 'all' runs the four in order")
    parser.add_argument('--shots', type=int, default=None, help='override shots in the config (1, 2, 4, 8, 16)')
    parser.add_argument('--root_path', default=None, help='override root_path in the config (the DATA folder)')
    parser.add_argument('--backbone', default=None, help='override backbone in the config (RN50 for E1/E3)')
    parser.add_argument('--no_csv', action='store_true', help='print results without writing CSV rows')
    args = parser.parse_args()

    return args


def drop_same_setting(csv_path, row):
    """Remove an earlier row for the same dataset/backbone/protocol/method/shots, so a re-run replaces it."""
    if not os.path.isfile(csv_path):
        return
    key = ("dataset", "backbone", "protocol", "method", "shots")
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames, rows = reader.fieldnames, list(reader)
    kept = [r for r in rows if any(str(r.get(k, "")) != str(row[k]) for k in key)]
    if len(kept) != len(rows):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(kept)


def save_row(cfg, method, accuracy, enabled=True):
    """Write one standardized row to results/<method>.csv, replacing an earlier row for the same setting."""
    shots = 0 if method in ("zeroshot", "cupl") else cfg['shots']
    row = {"dataset": DATASET_NAMES.get(cfg['dataset'], cfg['dataset']), "backbone": cfg['backbone'],
           "protocol": "paper_split", "method": METHOD_NAMES[method], "shots": shots,
           "accuracy": round(float(accuracy), 2)}
    print(f"RESULT {row}")
    if enabled:
        drop_same_setting(CSV_FILES[method], row)
        save_result_csv(CSV_FILES[method], row)


def main():

    # Load config file
    args = get_arguments()
    assert (os.path.exists(args.config))

    cfg = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
    if args.shots is not None:
        cfg['shots'] = args.shots
    if args.root_path is not None:
        cfg['root_path'] = args.root_path
    if args.backbone is not None:
        cfg['backbone'] = args.backbone
    methods = METHODS if args.method == 'all' else (args.method,)

    # One cache folder per dataset and backbone (features/extract.py adds the backbone part for features)
    cache_dir = os.path.join('./caches', cfg['dataset'], cfg['backbone'].replace('/', '-'))
    os.makedirs(cache_dir, exist_ok=True)
    cfg['cache_dir'] = cache_dir

    print("\nRunning configs.")
    print(cfg, "\n")

    # CLIP
    clip_model, preprocess = clip.load(cfg['backbone'])
    clip_model.eval()

    # Prepare dataset
    random.seed(1)
    torch.manual_seed(1)

    print("Preparing dataset.")
    dataset = build_dataset(cfg['dataset'], cfg['root_path'], cfg['shots'])

    val_loader = build_data_loader(data_source=dataset.val, batch_size=64, is_train=False, tfm=preprocess, shuffle=False)
    test_loader = build_data_loader(data_source=dataset.test, batch_size=64, is_train=False, tfm=preprocess, shuffle=False)

    train_tranform = transforms.Compose([
        transforms.RandomResizedCrop(size=224, scale=(0.5, 1), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
    ])

    needs_cache = any(m in methods for m in ("tip_adapter", "tip_adapter_f"))
    if needs_cache:
        train_loader_cache = build_data_loader(data_source=dataset.train_x, batch_size=256, tfm=train_tranform, is_train=True, shuffle=False)
        train_loader_F = build_data_loader(data_source=dataset.train_x, batch_size=256, tfm=train_tranform, is_train=True, shuffle=True)

    # Textual features
    print("\nGetting textual features as CLIP's classifier.")
    clip_weights = clip_classifier(dataset.classnames, dataset.template, clip_model)

    # Pre-load val features
    print("\nLoading visual features and labels from val set.")
    val_features, val_labels = pre_load_features(cfg, "val", clip_model, val_loader)

    # Pre-load test features
    print("\nLoading visual features and labels from test set.")
    test_features, test_labels = pre_load_features(cfg, "test", clip_model, test_loader)

    # ------------------------------------------ Zero-shot CLIP ------------------------------------------
    if "zeroshot" in methods:
        acc = cls_acc(100. * test_features @ clip_weights, test_labels)
        print("\n**** Zero-shot CLIP's test accuracy: {:.2f}. ****\n".format(acc))
        save_row(cfg, "zeroshot", acc, not args.no_csv)

    # ------------------------------------------ CuPL ------------------------------------------
    if "cupl" in methods:
        from models.cupl_prompts import load_prompts
        from models.cupl import zeroshot_classifier_gpt
        print("\nGetting CuPL textual features (generated sentences, no template).")
        cupl_weights = zeroshot_classifier_gpt(load_prompts(cfg['dataset'], dataset.classnames), clip_model)
        acc = cls_acc(100. * test_features @ cupl_weights, test_labels)
        print("\n**** CuPL's test accuracy: {:.2f}. ****\n".format(acc))
        save_row(cfg, "cupl", acc, not args.no_csv)

    if needs_cache:
        # Construct the cache model by few-shot training set
        print("\nConstructing cache model by few-shot visual features and labels.")
        cache_keys, cache_values = build_cache_model(cfg, clip_model, train_loader_cache)

    # ------------------------------------------ Tip-Adapter ------------------------------------------
    if "tip_adapter" in methods:
        acc = run_tip_adapter(cfg, cache_keys, cache_values, val_features, val_labels, test_features, test_labels, clip_weights)
        save_row(cfg, "tip_adapter", acc, not args.no_csv)

    # ------------------------------------------ Tip-Adapter-F ------------------------------------------
    if "tip_adapter_f" in methods:
        from models.tip_adapter_f import run_tip_adapter_F
        acc = run_tip_adapter_F(cfg, cache_keys, cache_values, val_features, val_labels, test_features, test_labels, clip_weights, clip_model, train_loader_F)
        save_row(cfg, "tip_adapter_f", acc, not args.no_csv)


if __name__ == '__main__':
    main()
