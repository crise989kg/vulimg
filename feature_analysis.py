"""Feature-space analysis (pattern-recognition view): separability and low-D projection.

Usage on cloud (compute only, tiny output file):
  python feature_analysis.py --compute --ckpt results/cnn_111_s0.pt --images data/images.npz --out results/feat_111.npz

Usage locally (plots, needs Chinese fonts):
  python feature_analysis.py --plot results/feat_111.npz results/feat_100.npz \
      --tags "三通道编码" "单通道词法" --out-dir figures
"""
import argparse
import json
import os

import numpy as np


def fisher_ratio(F, y):
    """trace(S_b) / trace(S_w) on the input features, before projection."""
    F = F.astype(np.float64)
    mu = F.mean(axis=0, keepdims=True)
    sb, sw = 0.0, 0.0
    for c in (0, 1):
        sub = F[y == c] - mu
        if len(sub) == 0:
            continue
        m = sub.mean(axis=0)
        sb += float(len(sub) * (m * m).sum())
        sw += float(((sub - m) ** 2).sum())
    return {
        "fdr_trace_Sb_over_Sw": (sb / sw) if sw > 0 else float("nan"),
        "Sb_trace": sb, "Sw_trace": sw,
        "n": int(len(y)), "pos": int((y == 1).sum()), "neg": int((y == 0).sum()),
    }


def compute(ckpt_path, images_path, out_path, channels=None, batch_size=128):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from model import CodeImageNet
    from train import subset_indices, to_tensor

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    a = ck["args"]
    ch = channels or ck.get("channels") or a["channels"]
    model = CodeImageNet(in_ch=3,
                         widths=tuple(int(x) for x in a["widths"].split(",")),
                         blocks=tuple(int(x) for x in a["blocks"].split(",")),
                         drop=a["drop"])
    model.load_state_dict(ck["state_dict"])
    model.eval()

    d = np.load(images_path, allow_pickle=False)
    imgs, labels, ids, models = d["imgs"], d["labels"].astype(np.int64), d["ids"], d["models"]
    _, _, te = subset_indices(ids, models, a.get("train_models", ""), a.get("test_models", ""))
    x = to_tensor(imgs[te], ch)
    y = labels[te]
    ds = DataLoader(TensorDataset(x, torch.from_numpy(y)), batch_size=batch_size, shuffle=False)
    feats = []
    with torch.no_grad():
        for xb, _ in ds:
            feats.append(model.features(xb).numpy())
    F = np.concatenate(feats).astype(np.float32)
    stat = fisher_ratio(F, y)
    stat.update({"ckpt": os.path.basename(ckpt_path), "channels": ch, "dim": int(F.shape[1])})
    np.savez_compressed(out_path, F=F, y=y, ids=ids[te])
    with open(os.path.splitext(out_path)[0] + "_fdr.json", "w", encoding="utf-8") as f:
        json.dump(stat, f, ensure_ascii=False, indent=2)
    print("FEATURES", json.dumps(stat))


def project(F, perplexity=30.0, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(F)
    pca = PCA(n_components=2, random_state=seed).fit(X)
    perp = min(float(perplexity), max(1.0, (len(X) - 1) / 3.0))
    Z = TSNE(n_components=2, init="pca", perplexity=perp, random_state=seed,
             max_iter=1000).fit_transform(X)
    return pca.transform(X), Z, pca.explained_variance_ratio_


def export_projections(folder):
    """Rebuild the paper's projection data from the two seed-0 feature files."""
    from pathlib import Path
    folder = Path(folder)
    projections = {}
    for ch in ("100", "111"):
        key = "feat_" + ch
        with np.load(folder / (key + ".npz"), allow_pickle=False) as data:
            F, y, ids = data["F"], data["y"], data["ids"]
        if ch == "100":
            ref_ids, ref_y = ids, y
        elif not (np.array_equal(ids, ref_ids) and np.array_equal(y, ref_y)):
            raise ValueError("Feature files have different test sets or ordering")
        pca, tsne, ratios = project(F)
        projections[key] = {
            "fdr": fisher_ratio(F, y),
            "pca_var_ratio": ratios.tolist(), "y": y.tolist(),
            "pca_xy": pca.tolist(), "tsne_xy": tsne.tolist(),
        }
    path = folder / "feature_projection.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"projections": projections}, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    print("wrote", path)


def plot(paths, tags, out_dir, perplexity=30.0, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False

    os.makedirs(out_dir, exist_ok=True)
    for p, tag in zip(paths, tags):
        d = np.load(p, allow_pickle=False)
        F, y = d["F"], d["y"]
        Z_pca, Z_tsne, _ = project(F, perplexity, seed)
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=150)
        for ax, Z, title in ((axes[0], Z_pca, "PCA 降维"), (axes[1], Z_tsne, "t-SNE 降维")):
            for c, col, lab in ((0, "#4C78A8", "无漏洞样本"), (1, "#E45756", "含漏洞样本")):
                m = y == c
                ax.scatter(Z[m, 0], Z[m, 1], s=12, alpha=0.65, c=col, label=lab, edgecolors="none")
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("第 1 主成分" if "PCA" in title else "t-SNE 维度 1", fontsize=9)
            ax.set_ylabel("第 2 主成分" if "PCA" in title else "t-SNE 维度 2", fontsize=9)
            ax.legend(fontsize=8, loc="best", frameon=True)
        r = fisher_ratio(F, y)
        fig.suptitle("%s（测试集 n=%d，类间/类内离散度比 = %.4f）" % (tag, len(y), r["fdr_trace_Sb_over_Sw"]),
                     fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        base = os.path.join(out_dir, "feature_%s" % tag)
        fig.savefig(base + ".png", dpi=300)
        fig.savefig(base + ".pdf")
        plt.close(fig)
        print("saved:", base + ".png / .pdf", "FDR:", round(r["fdr_trace_Sb_over_Sw"], 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--images", default="data/images.npz")
    ap.add_argument("--channels", default="")
    ap.add_argument("--out")
    ap.add_argument("--export-projections", metavar="RESULTS_DIR")
    ap.add_argument("--plot", nargs="+")
    ap.add_argument("--tags", nargs="+")
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()
    if args.compute:
        if not args.ckpt or not args.out:
            raise SystemExit("--compute needs --ckpt and --out")
        compute(args.ckpt, args.images, args.out, args.channels or None)
    elif args.export_projections:
        export_projections(args.export_projections)
    elif args.plot:
        tags = args.tags if args.tags else [os.path.splitext(os.path.basename(p))[0] for p in args.plot]
        plot(args.plot, tags, args.out_dir)


if __name__ == "__main__":
    main()
