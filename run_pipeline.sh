#!/usr/bin/env bash
# End-to-end reproduction of all experiments and raw metrics in this repository.
# Run from the repository root. Requires Python 3.10+, pip packages in requirements.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw results figures

echo "[1/8] Downloading FormAI-v2 classification archive (~120 MB total)..."
curl -sSL --retry 3 -o data/raw/FormAI-v2-classification.7z.001 \
  https://raw.githubusercontent.com/FormAI-Dataset/FormAI-dataset/main/FormAI-v2-classification.7z.001
curl -sSL --retry 3 -o data/raw/FormAI-v2-classification.7z.002 \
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

echo "[5/8] Running TF-IDF + LinearSVC baseline..."
python baseline_tfidf.py --subset data/subset.jsonl --out results/tfidf_svm.json

echo "[6/8] Running CNN main/ablation/generalization matrix (3 seeds, 20 epochs)..."
python run_experiments.py --seeds 0,1,2 --epochs 20 --skip-existing

echo "[7/8] Extracting pooled features (FDR) and running extra CPU-side evaluations..."
python feature_analysis.py --compute --ckpt results/cnn_111_s0.pt --images data/images.npz --out results/feat_111.npz
python feature_analysis.py --compute --ckpt results/cnn_100_s0.pt --images data/images.npz --out results/feat_100.npz
python extra_eval.py

echo "[8/8] Aggregating CSV summaries..."
python run_experiments.py --summarize-only

echo "Done. Metrics are in results/*.json and results/summary.csv."
echo "To redraw paper figures (needs SimHei/Microsoft YaHei or Noto Sans CJK font): python make_all_figs.py figures"
