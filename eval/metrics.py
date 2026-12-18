# Adapted from https://github.com/gaopengcuhk/Tip-Adapter (commit d0e2d6f), utils.py: cls_acc
# Changes: replaced .cpu().numpy() with .item() for NumPy 2.x compatibility

import csv
import os
import sys
import torch


def cls_acc(output, target, topk=1):
    pred = output.topk(topk, 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    acc = float(correct[: topk].reshape(-1).float().sum(0, keepdim=True).item())
    acc = 100 * acc / target.shape[0]
    return acc


def random_baseline_acc(num_classes, seed=42):
    """Expected accuracy (%) for uniform random guessing across num_classes."""
    return 100.0 / num_classes


def save_result_csv(csv_path, row_dict, fieldnames=None):
    """Append a single experiment row to a CSV file, creating headers if needed."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    if fieldnames is None:
        fieldnames = list(row_dict.keys())
    file_exists = os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


def build_final_table(csv_files, output_md="results/final_table.md"):
    """Combine result CSVs into a single Markdown comparison table."""
    rows = []
    for path in csv_files:
        if not os.path.isfile(path):
            continue
        with open(path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)

    if not rows:
        print("No rows found to build final table.")
        return

    headers = list(rows[0].keys())
    os.makedirs(os.path.dirname(output_md) or ".", exist_ok=True)
    with open(output_md, mode="w", encoding="utf-8") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for r in rows:
            f.write("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |\n")
    print(f"Saved final table to {output_md}")


def run_self_check():
    """Sanity checks for cls_acc and random baseline."""
    # Test 1: Perfect prediction -> 100%
    logits = torch.tensor([[10.0, 0.0], [0.0, 10.0]])
    targets = torch.tensor([0, 1])
    acc = cls_acc(logits, targets, topk=1)
    assert abs(acc - 100.0) < 1e-5, f"Expected 100.0, got {acc}"

    # Test 2: Half correct -> 50%
    logits = torch.tensor([[10.0, 0.0], [10.0, 0.0]])
    targets = torch.tensor([0, 1])
    acc = cls_acc(logits, targets, topk=1)
    assert abs(acc - 50.0) < 1e-5, f"Expected 50.0, got {acc}"

    # Test 3: Random baseline for 102 classes (Flowers102)
    rand_acc = random_baseline_acc(102)
    assert 0.9 < rand_acc < 1.0, f"Unexpected random baseline: {rand_acc}"

    print("All metrics checks passed!")


if __name__ == "__main__":
    if "--check" in sys.argv:
        run_self_check()