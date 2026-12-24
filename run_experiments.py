"""Run the whole minimal experiment matrix (resumable) and aggregate the numbers.

Groups
  tfidf_svm      : TF-IDF(char 1-3gram) + LinearSVC             (classic baseline)
  base_c1        : CNN, only C1 (lexical)                       (strong-information baseline)
  abl_c1c2       : CNN, C1 + C2
  abl_c1c3       : CNN, C1 + C3
  ours_c1c2c3    : CNN, all three channels                      (proposed)
  gen_holdout    : ours trained on 2 generator models, tested on the 3rd
"""
import argparse
import csv
import glob
import json
import os
import statistics as st
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("\n$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=HERE)


def agg_group(rows, g):
    rs = [r for r in rows if r["group"] == g]
    out = {}
    for k in ("acc", "precision", "recall", "f1", "auc"):
        vals = [r[k] for r in rs if r[k] == r[k]]
        if vals:
            out[k] = (st.mean(vals), st.stdev(vals) if len(vals) > 1 else 0.0)
    return rs, out


def summarize():
    files = sorted(glob.glob(os.path.join(HERE, "results", "*.json")))
    rows = []
    perturb_rows = []
    for fp in files:
        try:
            d = json.load(open(fp, encoding="utf-8"))
        except Exception:
            continue
        if "test" not in d:
            continue
        kind = d.get("kind", "")
        rid = d.get("run_id", os.path.basename(fp))
        if kind == "tfidf":
            g = "tfidf_svm"
        elif rid.startswith("gen"):
            g = "gen_holdout"
        else:
            g = {"111": "ours_c1c2c3", "100": "base_c1", "110": "abl_c1c2", "101": "abl_c1c3"}.get(
                d.get("channels", ""), "other_" + str(d.get("channels")))
        t = d["test"]
        rows.append({"group": g, "run_id": rid, "channels": d.get("channels", ""),
                     "seed": d.get("seed", ""), "n_test": t.get("n"),
                     "acc": t.get("acc"), "precision": t.get("precision"),
                     "recall": t.get("recall"), "f1": t.get("f1"), "auc": t.get("auc")})
        if d.get("perturb") and not g.startswith("gen"):
            pm = d["perturb"]
            perturb_rows.append({"group": g, "run_id": rid, "seed": d.get("seed", ""),
                                 "acc": pm["acc"], "precision": pm["precision"],
                                 "recall": pm["recall"], "f1": pm["f1"], "auc": pm["auc"]})

    out_csv = os.path.join(HERE, "results", "summary.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["group", "run_id", "channels", "seed", "n_test",
                                          "acc", "precision", "recall", "f1", "auc"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("\n=== summary (mean ± std over seeds/runs) ===")
    for g in ("tfidf_svm", "base_c1", "abl_c1c2", "abl_c1c3", "ours_c1c2c3", "gen_holdout"):
        rs, s = agg_group(rows, g)
        if not rs:
            continue
        cells = []
        for k in ("acc", "precision", "recall", "f1", "auc"):
            if k in s:
                cells.append("%s=%.4f±%.4f" % (k, s[k][0], s[k][1]))
        print("%-12s n=%2d  %s" % (g, len(rs), "  ".join(cells)))
    if perturb_rows:
        pcsv = os.path.join(HERE, "results", "perturb_summary.csv")
        with open(pcsv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["group", "run_id", "seed", "acc", "precision", "recall", "f1", "auc"])
            w.writeheader()
            for r in perturb_rows:
                w.writerow(r)
        print("=== perturbation summary (mean ± std) ===")
        for g in ("base_c1", "ours_c1c2c3"):
            rs = [r for r in perturb_rows if r["group"] == g]
            if not rs:
                continue
            cells = []
            for k in ("acc", "precision", "recall", "f1", "auc"):
                vals = [r[k] for r in rs]
                cells.append("%s=%.4f±%.4f" % (k, st.mean(vals), st.stdev(vals) if len(vals) > 1 else 0.0))
            print("perturb %-12s n=%2d  %s" % (g, len(rs), "  ".join(cells)))
    print("wrote", out_csv)


def pick_generalization_split(npz_path):
    d = np.load(npz_path, allow_pickle=False)
    models = [str(m) for m in d["models"]]
    from collections import Counter
    cnt = Counter(models).most_common()
    if len(cnt) < 3:
        return None
    top3 = [m for m, _ in cnt[:3]]
    return top3[0], top3[1], top3[2]


def reusable_run(folder, rid, epochs, *, perturb=False, sources=None):
    """Only resume a complete run from the same experiment configuration."""
    from pathlib import Path
    import pickle

    folder = Path(folder)
    try:
        result = json.loads((folder / (rid + ".json")).read_text(encoding="utf-8"))
        if result["run_id"] != rid or not all(k in result["test"] for k in ("f1", "auc", "n")):
            return False
        if rid == "tfidf_svm":
            return result["kind"] == "tfidf"
        cfg = result["config"]
        if cfg["epochs"] != epochs or (perturb and not result.get("perturb")):
            return False
        if sources and (cfg["train_models"], cfg["test_models"]) != sources:
            return False
        if sources:
            if result["channels"] != "111" or result["seed"] != 0:
                return False
        elif rid != "cnn_%s_s%d" % (result["channels"], result["seed"]):
            return False
        path = folder / (rid + ".pt")
        if not path.is_file() or path.stat().st_size == 0:
            return False
        import torch
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        args = checkpoint["args"]
        if (args.get("train_models", ""), args.get("test_models", "")) != (sources or ("", "")):
            return False
        return (bool(checkpoint["state_dict"]) and checkpoint["channels"] == result["channels"]
                and args["epochs"] == epochs and args["seed"] == result["seed"]
                and args["run_id"] == rid)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--images", default="data/images.npz")
    ap.add_argument("--perturb", default="data/images_perturb.npz")
    ap.add_argument("--subset", default="data/subset.jsonl")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]

    def todo(rid, **options):
        return not (args.skip_existing and reusable_run(
            os.path.join(HERE, "results"), rid, args.epochs, **options))

    if not args.summarize_only:
        if not os.path.exists(os.path.join(HERE, args.subset)):
            raise SystemExit("missing %s (run download_subset.py first)" % args.subset)
        if todo("tfidf_svm"):
            run([args.python, "baseline_tfidf.py", "--subset", args.subset,
                 "--out", os.path.join("results", "tfidf_svm.json")])

        plan = [("111", "ours_c1c2c3"), ("100", "base_c1"), ("110", "abl_c1c2"), ("101", "abl_c1c3")]
        for mask, _ in plan:
            for s in seeds:
                rid = "cnn_%s_s%d" % (mask, s)
                perturb = mask in ("111", "100") and os.path.isfile(os.path.join(HERE, args.perturb))
                if not todo(rid, perturb=perturb):
                    continue
                cmd = [args.python, "train.py", "--images", args.images, "--channels", mask,
                       "--seed", str(s), "--epochs", str(args.epochs),
                       "--run-id", rid,
                       "--out", os.path.join("results", rid + ".json"),
                       "--ckpt", os.path.join("results", rid + ".pt")]
                if perturb:
                    cmd += ["--eval-images", args.perturb]
                run(cmd)

        split = pick_generalization_split(os.path.join(HERE, args.images))
        if split:
            a, b, c = split
            rid = "gen_holdout_" + c
            if todo(rid, sources=(a + "," + b, c)):
                run([args.python, "train.py", "--images", args.images, "--channels", "111",
                     "--seed", "0", "--epochs", str(args.epochs), "--run-id", rid,
                     "--train-models", "%s,%s" % (a, b), "--test-models", c,
                     "--out", os.path.join("results", rid + ".json"),
                     "--ckpt", os.path.join("results", rid + ".pt")])

    summarize()


if __name__ == "__main__":
    main()
