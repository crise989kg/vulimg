#!/usr/bin/env bash
# End-to-end reproduction of all experiments and raw metrics in this repository.
# Run from the repository root. Requires Python 3.10+, pip packages in requirements.txt.
set -euo pipefail
cd "$(dirname "$0")"
resume=()
case "${1:-}" in
  "") ;;
  --resume) resume=(--skip-existing) ;;
  --figures-only)
    python run_experiments.py --summarize-only
    python make_all_figs.py figures
    exit 0 ;;
  *) echo "Usage: bash run_pipeline.sh [--resume|--figures-only]" >&2; exit 2 ;;
esac
mkdir -p data/raw results figures
python -c 'import numpy, sklearn, torch, PIL, multivolumefile, py7zr'

echo "[1/8] Downloading FormAI-v2 classification archive (~120 MB total)..."
curl -fsSL --retry 3 -o data/raw/FormAI-v2-classification.7z.001 \
  https://raw.githubusercontent.com/FormAI-Dataset/FormAI-dataset/main/FormAI-v2-classification.7z.001
curl -fsSL --retry 3 -o data/raw/FormAI-v2-classification.7z.002 \
  https://raw.githubusercontent.com/FormAI-Dataset/FormAI-dataset/main/FormAI-v2-classification.7z.002

echo "[2/8] Extracting FormAI-v2.json (~2.9 GB)..."
python -c '
import multivolumefile, py7zr
with multivolumefile.open("data/raw/FormAI-v2-classification.7z", mode="rb") as f:
    with py7zr.SevenZipFile(f, mode="r") as z:
        z.extractall(path="data/raw")
'

echo "[3/8] Streaming scan, whitelist filtering, whitespace-insensitive dedup, balanced sampling (5,000)..."
python download_subset.py --input data/raw/FormAI-v2.json --out data/subset.jsonl --n 5000 --seed 0 \
  --pos-categories VULNERABLE --neg-categories NON-VULNERABLE --progress 0

echo "[4/8] Rendering three-channel images, brace-perturbed images and preview samples..."
python render.py --subset data/subset.jsonl --out data/images.npz
python render.py --subset data/subset.jsonl --out data/images_perturb.npz --perturb
python render.py --subset data/subset.jsonl --preview --preview-idx 0,1,2 --preview-dir preview

echo "[5/8] Checking input arrays..."
python -c '
import numpy as np
with np.load("data/images.npz") as a, np.load("data/images_perturb.npz") as b:
    if len(a["ids"]) != 5000 or not all(np.array_equal(a[k], b[k]) for k in ("ids", "labels", "models")):
        raise ValueError("Unexpected subset size or misaligned samples")
'

echo "[6/8] Running TF-IDF and CNN main/ablation/generalization matrix (3 seeds, 20 epochs)..."
python run_experiments.py --seeds 0,1,2 --epochs 20 "${resume[@]}"

echo "[7/8] Extracting pooled features (FDR) and running extra CPU-side evaluations..."
python feature_analysis.py --compute --ckpt results/cnn_111_s0.pt --images data/images.npz --out results/feat_111.npz
python feature_analysis.py --compute --ckpt results/cnn_100_s0.pt --images data/images.npz --out results/feat_100.npz
python feature_analysis.py --export-projections results
python extra_eval.py

echo "[8/8] Aggregating CSV summaries..."
python run_experiments.py --summarize-only

echo "Done. Metrics are in results/*.json and results/summary.csv."
echo "To redraw paper figures (needs SimHei/Microsoft YaHei or Noto Sans CJK font): python make_all_figs.py figures"
