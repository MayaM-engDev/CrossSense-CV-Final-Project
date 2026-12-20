"""CuPL prompt loading for our two datasets (Member 5, own code).

The CuPL release ships one JSON of GPT-3 sentences per dataset, keyed by class
name. Those keys differ slightly from the class names in the Tip-Adapter paper
splits (split_zhou_*.json), so this module maps each of our class names to its
CuPL key and returns the sentences in the order of `classnames`.

The output feeds models/cupl.py: zeroshot_classifier_gpt(load_prompts(...), clip_model).

Self-check (no GPU needed, reads only the split JSON files):
    python -m models.cupl_prompts --root_path DATA
"""

import json
import os

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = os.path.join(_REPO, "third_party", "CuPL", "all_prompts", "full_prompts") + os.sep

# Caltech101: split class name -> CuPL key (from IMPLEMENTATION_SPEC.md, section 5)
CALTECH = {"face": "off-center face", "car_side": "side of a car",
           "cougar_body": "body of a cougar cat", "cougar_face": "face of a cougar cat",
           "crocodile_head": "head of a crocodile", "flamingo_head": "head of a flamingo",
           "snoopy": "snoopy (cartoon beagle)", "yin_yang": "yin and yang symbol"}

# Flowers102: split class name -> CuPL key (spec, section 5, plus the aliases
# Member 1 found in reproduce_cupl.py for the other spellings of the same classes)
FLOWERS = {"globe-flower": "globe flower", "pink-yellow dahlia?": "pink and yellow dahlia",
           "pink-yellow dahlia": "pink and yellow dahlia", "ball moss": "air plant",
           "lotus lotus": "lotus", "barberton daisy": "barbeton daisy",
           "desert rose": "desert-rose", "black eyed susan": "black-eyed susan",
           "hard leaved pocket orchid": "hard-leaved pocket orchid",
           "ruby lipped cattleya": "ruby-lipped cattleya", "colts foot": "colt's foot"}

_FILES = {"caltech101": ("cal_prompts_full.json", CALTECH),
          "oxford_flowers": ("flower_prompts_full.json", FLOWERS)}


def _key_for(classname, table, data):
    """CuPL key for one class: the table entry, else the name with '_' as spaces."""
    key = table.get(classname, classname.replace("_", " "))
    if key not in data and key.lower() in data:
        key = key.lower()
    return key


def load_prompts(dataset_name, classnames):
    """One list of sentences per class, in the order of classnames."""
    fname, table = _FILES[dataset_name]
    with open(PROMPTS + fname, encoding="utf-8") as f:
        data = json.load(f)
    keys = [_key_for(c, table, data) for c in classnames]
    missing = [(c, k) for c, k in zip(classnames, keys) if k not in data]
    if missing:
        raise KeyError(f"{len(missing)} classes have no CuPL prompts: {missing}")
    if len(set(keys)) != len(keys):
        raise ValueError("two classes map to the same CuPL key")
    return [data[k] for k in keys]


def _split_classnames(root_path, dataset_name):
    """Class names in label order, read from the paper split file (as the datasets do)."""
    split = {"caltech101": ("caltech-101", "split_zhou_Caltech101.json"),
             "oxford_flowers": ("oxford_flowers", "split_zhou_OxfordFlowers.json")}[dataset_name]
    with open(os.path.join(root_path, *split), encoding="utf-8") as f:
        items = json.load(f)
    names = {}
    for part in ("train", "val", "test"):
        for _, label, cname in items[part]:
            names[int(label)] = cname
    return [names[i] for i in range(len(names))]


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Check that every class has CuPL prompts.")
    p.add_argument("--root_path", default="DATA")
    args = p.parse_args()
    for ds, expected in (("caltech101", 100), ("oxford_flowers", 102)):
        names = _split_classnames(args.root_path, ds)
        prompts = load_prompts(ds, names)
        sizes = [len(x) for x in prompts]
        ok = len(names) == expected and all(s > 0 for s in sizes)
        print(f"{ds}: {len(names)} classes (expected {expected}), "
              f"{sum(sizes)} sentences, min {min(sizes)} per class -> {'OK' if ok else 'FAIL'}")
