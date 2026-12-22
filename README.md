# CrossSense: Tip-Adapter and CuPL, reproduced and compared

CSE 429: Computer Vision and Pattern Recognition, Fall 2026, Egypt-Japan University of Science and Technology.

We implement two training-free ways to adapt CLIP for image classification, as published and from the authors' code, reproduce their reported numbers, and compare them on the same data:

- **Tip-Adapter / Tip-Adapter-F** (Zhang et al., ECCV 2022, [arXiv:2207.09519](https://arxiv.org/abs/2207.09519)): a cache built from 1 to 16 labeled images per class, added to the CLIP logits.
- **CuPL** (Pratt et al., ICCV 2023, [arXiv:2209.03320](https://arxiv.org/abs/2209.03320)): GPT-3 generated class descriptions used as the text side of CLIP.

Datasets: Caltech101 (100 classes) and Flowers102 (102 classes), with the Tip-Adapter paper splits. Backbone RN50 for the comparison, ViT-L/14 for the CuPL reproduction. Seed 1, top-1 accuracy.

## Deliverables

| Item | File |
| --- | --- |
| Proposal | [docs/proposal.pdf](docs/proposal.pdf) |
| Report | [docs/report.pdf](docs/report.pdf) |
| Poster | [docs/poster.pdf](docs/poster.pdf) |
| Slides | [docs/slides.pdf](docs/slides.pdf), [docs/slides.pptx](docs/slides.pptx) |
| Video | [docs/final_video.mp4](docs/final_video.mp4) |
| Results table | [results/final_table.md](results/final_table.md) |
| Team and credits | [CONTRIBUTORS.md](CONTRIBUTORS.md) |

## Setup

A CUDA GPU is required (the official code calls `.cuda()`); Google Colab with a T4 works.

```bash
git clone --recursive https://github.com/MayaM-engDev/CrossSense-CV-Final-Project.git
cd CrossSense-CV-Final-Project
pip install ftfy regex tqdm pyyaml scipy gdown numpy matplotlib
```

Data goes in `DATA/` with the layout from `third_party/Tip-Adapter/DATASET.md` (Caltech101 and Flowers102 sections). The team copy is on Google Drive (CrossSense_DATA). Note: the Drive copy of Caltech101 is missing 272 images; take `101_ObjectCategories` from https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip instead.

```
DATA/
├── caltech-101/      101_ObjectCategories/, split_zhou_Caltech101.json
└── oxford_flowers/   jpg/, imagelabels.mat, cat_to_name.json, split_zhou_OxfordFlowers.json
```

## Reproducing every number

All commands run from the repo root. Each `run.py` run writes one row to its CSV in `results/`, replacing an earlier row for the same setting. Ported Tip-Adapter-F rows go to `results/ported/tip_adapter_f.csv`, so the graded `results/tip_adapter_f.csv` keeps the official-log numbers.

```bash
# Official Tip-Adapter code, unchanged (10 logs in results/official/)  - member 6
bash scripts/run_official.sh

# E1: Tip-Adapter and Tip-Adapter-F, RN50, both datasets, 1/2/4/8/16 shots
for d in caltech101 oxford_flowers; do for s in 1 2 4 8 16; do
  python run.py --config configs/$d.yaml --method tip_adapter --shots $s
  python run.py --config configs/$d.yaml --method tip_adapter_f --shots $s
done; done

# E2: CuPL reproduction, Flowers102 official test set, ViT-L/14  - member 1
python reproduce_cupl.py --data_dir DATA --output_csv results/cupl_official.csv

# E3: comparison rows, RN50 paper splits
# Random baseline = 100 / C, from eval/metrics.py random_baseline_acc (results/random.csv)  - member 2
python run.py --config configs/caltech101.yaml --method zeroshot     # CLIP zero-shot   - member 2
python run.py --config configs/oxford_flowers.yaml --method zeroshot
python -m models.cupl_prompts --root_path DATA                       # check: every class has CuPL prompts
python run.py --config configs/caltech101.yaml --method cupl         # CuPL  - member 5
python run.py --config configs/oxford_flowers.yaml --method cupl

# E4: alpha x beta sweep, Flowers102 16-shot validation  - member 4
python sweep.py --root_path DATA

# E5: qualitative figures, Flowers102 16-shot: see qualitative.py  - member 3

# Final table and check against the papers' numbers
python -m eval.metrics --check
```

`--check` compares every result with a paper target and passes within 1 point. Two results are just outside and are marked AUDITED in `eval/metrics.py` rather than tuned: Tip-Adapter Flowers102 2-shot (−1.05) and Tip-Adapter-F Caltech101 8-shot (+1.01). The report explains each one. The CuPL E2 reproduction is reported as mean per class, the metric the CuPL paper uses for Flowers102, and is within one point on that metric (79.34 standard and 80.23 CuPL against the paper's 78.53 and 79.67; see `results/logs/e2_cupl_vitl14.log`).

## Repository layout

```
third_party/         official Tip-Adapter and CuPL repos (submodules, never edited)
paths.py, configs/   setup (member 1)
features/extract.py  ported pre_load_features (member 1)
models/              baseline (2), cache (3), tip_adapter (4), cupl_prompts (5), tip_adapter_f and cupl (6)
eval/metrics.py      accuracy, random baseline, CSVs, final table, --check (member 2)
run.py               runner for all methods (member 5)
sweep.py             E4 sweep (member 4)
qualitative.py       E5 figures (member 3)
results/             CSVs, official logs, sweep, final table, qualitative figures
docs/                proposal, report, poster, slides, video, figures
```

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for who did what and the credits for the official code.
