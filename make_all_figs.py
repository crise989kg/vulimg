"""Generate all paper figures (300 dpi PNG + vector PDF/SVG) and paper_numbers.json
directly from repository-local results/*.json files (no external downloads needed)."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.size"] = 9


def save_all(fig, out_dir, name):
    """Save on the fixed figure canvas (no tight bbox) so SVG aspect matches docx frame."""
    os.makedirs(out_dir, exist_ok=True)
    fig.canvas.draw()
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=400)
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    fig.savefig(os.path.join(out_dir, name + ".svg"))
    plt.close(fig)
    print("saved", name)


def mean_std(vals):
    v = np.asarray(vals, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def load_all():
    groups = {"100": [], "110": [], "101": [], "111": []}
    perts = {"100": [], "111": []}
    for fp in sorted(glob.glob(os.path.join(HERE, "results", "cnn_*.json"))):
        d = json.load(open(fp, encoding="utf-8"))
        if d.get("run_id", "").startswith("gen"):
            continue
        ch = d["channels"]
        groups[ch].append(d)
    gen = json.load(open(os.path.join(HERE, "results", "gen_holdout_gemma7b.json"), encoding="utf-8"))
    tfidf = json.load(open(os.path.join(HERE, "results", "tfidf_svm.json"), encoding="utf-8"))
    tf_extra = json.load(open(os.path.join(HERE, "results", "tfidf_extra.json"), encoding="utf-8"))
    raw_fdr = json.load(open(os.path.join(HERE, "results", "raw_fdr.json"), encoding="utf-8"))
    sub_stats = json.load(open(os.path.join(HERE, "data", "subset_stats.json"), encoding="utf-8"))
    proj = json.load(open(os.path.join(HERE, "results", "feature_projection.json"), encoding="utf-8"))["projections"]
    return groups, gen, tfidf, tf_extra, raw_fdr, sub_stats, proj


def fig_encoding(out_dir):
    sys.path.insert(0, HERE)
    from render import code_to_image
    code = "\n".join([
        "void copy(char *src) {",
        "    char buf[8];",
        "    if (src != NULL) {",
        "        strcpy(buf, src);",
        "    }",
        "    return;",
        "}",
    ])
    H, W = 8, 26
    img, _, _ = code_to_image(code, H=H, W=W)
    lines = code.split("\n")
    fig = plt.figure(figsize=(10.2, 3.4), dpi=150)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.42, 1, 1, 1], wspace=0.22, left=0.02, right=0.99, top=0.88, bottom=0.17)
    ax0 = fig.add_subplot(gs[0])
    ax0.axis("off")
    ax0.set_xlim(0, 1)
    ax0.set_ylim(H - 0.5, -0.5)
    ax0.text(0.0, -0.9, "(a) 归一化后的 C 代码", fontsize=9.5, va="center", fontweight="bold")
    for r in range(len(lines)):
        col = "#000000" if "strcpy" in lines[r] else "#222222"
        ax0.text(0.0, r, "%d  %s" % (r + 1, lines[r]),
                 family="DejaVu Sans Mono", fontsize=8.5, va="center", color=col,
                 fontweight="bold" if "strcpy" in lines[r] else "normal")
    titles = [("(b) 通道 $C_1$", "词法强度：关键字 1.0、运算符 0.8\n标识符 0.5、数字 0.4、字面量 0.25"),
              ("(c) 通道 $C_2$", "结构深度：行首花括号深度 $d$\n映射为 $0.10+0.90 min(d,8)/8$"),
              ("(d) 通道 $C_3$", "风险先验：敏感 API 词元为 1\n命中行其余非空字符为 0.5")]
    for idx, (title, lab) in enumerate(titles, start=1):
        ax = fig.add_subplot(gs[idx])
        ax.imshow(img[idx - 1].astype(float) / 255.0, cmap="Greys", vmin=0, vmax=1,
                  aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_ylim(H - 0.5, -0.5)
        ax.set_xlim(-0.5, W - 0.5)
        ax.set_yticks(range(H))
        ax.set_yticklabels([str(i + 1) for i in range(H)], fontsize=7)
        ax.set_xlabel(lab, fontsize=7)
    save_all(fig, out_dir, "fig1_encoding_scheme")


def fig_main_ablation(stats, out_dir):
    order = ["tfidf", "100", "110", "101", "111"]
    labels = ["TF-IDF+\nLinearSVC", "$C_1$\n(基线)", "$C_1$+$C_2$", "$C_1$+$C_3$", "三通道\n$C_1$+$C_2$+$C_3$"]
    colors = ["0.85", "0.62", "0.45", "0.28", "0.15"]
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), dpi=150)
    for ax, key, title in ((axes[0], "f1", "(a) 测试集 F1"), (axes[1], "auc", "(b) 测试集 ROC-AUC")):
        vals = [stats[k][key][0] for k in order]
        errs = [stats[k][key][1] for k in order]
        ax.bar(x, vals, yerr=errs, capsize=4, color=colors, edgecolor="black", linewidth=0.7, width=0.58,
               error_kw={"lw": 1.0, "ecolor": "black"}, zorder=2)
        for i, k in enumerate(order):
            pts = stats[k][key + "_all"]
            jitter = np.linspace(-0.13, 0.13, len(pts))
            ax.scatter(np.full(len(pts), x[i]) + jitter, pts, facecolor="white", edgecolor="black",
                       linewidth=0.6, s=18, zorder=5)
            top = max(max(pts), vals[i] + errs[i]) + 0.022
            ax.text(x[i], top, "%.4f" % vals[i], ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0.45, 1.07)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("指标值", fontsize=9.5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
    fig.tight_layout(rect=[0, 0.01, 1, 1])
    save_all(fig, out_dir, "fig2_main_ablation")


def fig_projections(proj, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.8), dpi=150)
    for row, (key, title) in enumerate((("feat_100", "单通道 $C_1$ 特征"), ("feat_111", "三通道特征"))):
        p = proj[key]
        y = np.array(p["y"])
        fdr = p["fdr"]["fdr_trace_Sb_over_Sw"]
        for col, (xy, meth, dim) in enumerate(((p["pca_xy"], "PCA", "主成分"), (p["tsne_xy"], "t-SNE", "维度"))):
            ax = axes[row, col]
            Z = np.array(xy)
            for c, lab in ((0, "无漏洞样本"), (1, "含漏洞样本")):
                m = y == c
                if c == 0:
                    ax.scatter(Z[m, 0], Z[m, 1], s=18, marker="o", facecolors="white",
                               edgecolors="0.35", linewidths=0.6, label=lab)
                else:
                    ax.scatter(Z[m, 0], Z[m, 1], s=18, marker="^", c="0.05",
                               alpha=0.85, label=lab, edgecolors="none")
            tag = ("(a)" if col == 0 else "(b)") if row == 0 else ("(c)" if col == 0 else "(d)")
            ax.set_title("%s %s（%s 降维）\nFisher 判别比 $J=%.4f$" % (tag, title, meth, fdr), fontsize=9.5)
            ax.set_xlabel("%s 1" % dim, fontsize=8.5)
            ax.set_ylabel("%s 2" % dim, fontsize=8.5)
            ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    save_all(fig, out_dir, "fig3_feature_projection")


def fig_robust_gen(rstats, gen_test, in_dist_gemma, tf_extra, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), dpi=150)

    ax = axes[0]
    labels = ["单通道 $C_1$ CNN", "三通道 CNN", "TF-IDF+\nLinearSVC"]
    clean = [rstats["100"]["f1"][0], rstats["111"]["f1"][0], tf_extra["normalized_text"]["f1"]]
    pert = [rstats["100"]["pf1"][0], rstats["111"]["pf1"][0], tf_extra["train_norm_test_perturbed"]["f1"]]
    ce = [rstats["100"]["f1"][1], rstats["111"]["f1"][1], 0.0]
    pe = [rstats["100"]["pf1"][1], rstats["111"]["pf1"][1], 0.0]
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, clean, w, yerr=ce, capsize=3, color="white", edgecolor="black", hatch="//", label="正常排版测试")
    ax.bar(x + w / 2, pert, w, yerr=pe, capsize=3, color="0.55", edgecolor="black", label="花括号风格扰动测试")
    for i in range(3):
        ax.text(i - w / 2, clean[i] + ce[i] + 0.012, "%.3f" % clean[i], ha="center", fontsize=7.5)
        ax.text(i + w / 2, pert[i] + pe[i] + 0.012, "%.3f" % pert[i], ha="center", fontsize=7.5)
    ax.set_ylim(0, 1.26)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("测试集 F1 值", fontsize=9.5)
    ax.set_title("(a) 排版扰动前后的 F1 对比", fontsize=10)
    ax.legend(loc="upper center", fontsize=7.8, ncol=2, columnspacing=0.8, handletextpad=0.4)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    ax = axes[1]
    x2 = np.arange(2)
    w2 = 0.34
    ind = [in_dist_gemma["f1"][0], in_dist_gemma["auc"][0]]
    outd = [gen_test["f1"], gen_test["auc"]]
    ax.bar(x2 - w2 / 2, ind, w2, yerr=[in_dist_gemma["f1"][1], in_dist_gemma["auc"][1]],
           capsize=3, color="white", edgecolor="black", hatch="//", label="同分布测试")
    ax.bar(x2 + w2 / 2, outd, w2, color="0.55", edgecolor="black", label="跨模型留出测试")
    for i in range(2):
        ax.text(i - w2 / 2, ind[i] + in_dist_gemma[["f1", "auc"][i]][1] + 0.018, "%.4f" % ind[i], ha="center", fontsize=8)
        ax.text(i + w2 / 2, outd[i] + 0.018, "%.4f" % outd[i], ha="center", fontsize=8)
    ax.set_ylim(0, 1.26)
    ax.set_xticks(x2)
    ax.set_xticklabels(["F1 值", "ROC-AUC"], fontsize=9)
    ax.set_title("(b) 对未见生成模型 gemma7b 的泛化表现", fontsize=10)
    ax.legend(loc="upper center", fontsize=8, ncol=2, columnspacing=0.8, handletextpad=0.4)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    fig.tight_layout()
    save_all(fig, out_dir, "fig4_robust_generalization")


def fig_architecture(out_dir):
    """Three aligned channels feed a residual classifier. Thin dashed lines denote analysis."""
    from matplotlib.patches import Rectangle, FancyArrowPatch
    fig = plt.figure(figsize=(8, 3.3))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 576), ylim=(238, 0))
    ax.axis("off")

    def txt(x, y, label, size=10, **kw):
        ax.text(x, y, label, ha="center", va="center", fontsize=size, **kw)

    def box(x, y, w, h, label, sub=None, shade="1"):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=shade, edgecolor="0.15", lw=.85))
        txt(x+w/2, y+h/2-(7 if sub else 0), label, 10.5)
        if sub:
            txt(x+w/2, y+h/2+7, sub, 9.5)

    def arrow(x1, y1, x2, y2, dashed=False):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", lw=1,
                                    linestyle="--" if dashed else "-", color=".12",
                                    shrinkA=0, shrinkB=.5, mutation_scale=8))

    def path(*points):
        ax.plot(*zip(*points), lw=.9, color=".12")

    box(3, 25, 74, 38, "C 源程序", "由 LLM 生成")
    arrow(77, 44, 92, 44)
    box(92, 25, 92, 38, "源码归一化", "去注释与空行")
    path((184, 44), (196, 44))
    path((196, 13), (196, 75))
    for i, name in enumerate(("词法强度", "花括号深度", "敏感 API 先验")):
        y = 13 + 31*i
        arrow(196, y, 211, y)
        box(211, y-11, 114, 22, "$C_%d$   %s" % (i+1, name))
        path((325, y), (338, y))
    path((338, 13), (338, 75))
    arrow(338, 44, 353, 44)
    box(353, 25, 102, 38, "对齐与通道掩码", "3 × 128 × 128", ".92")
    arrow(455, 44, 473, 44)
    box(473, 25, 100, 38, "3 × 3 卷积", "32 × 64 × 64", ".92")
    path((523, 63), (523, 98), (53, 98))
    arrow(53, 98, 53, 113)
    for i, (name, shape) in enumerate((("残差组 1", "32 × 64 × 64"), ("残差组 2", "64 × 32 × 32"),
                                        ("残差组 3", "128 × 16 × 16"))):
        x = 3 + i*116
        box(x, 113, 100, 39, name+" × 2 块", shape, ".92")
        arrow(x+100, 132.5, x+116, 132.5)
    box(351, 113, 104, 39, "全局平均池化", "128 维特征", ".92")
    arrow(455, 132.5, 473, 132.5)
    box(473, 113, 100, 39, "Dropout + 全连接", "128 → 1")
    arrow(523, 152, 523, 185)
    box(473, 185, 100, 39, "Sigmoid", "分类阈值 0.5")
    arrow(473, 204.5, 455, 204.5)
    box(351, 185, 104, 39, "含漏洞 / 无漏洞", "程序级预测", ".84")
    ax.plot([403, 403, 267], [152, 168, 168], lw=.9, color=".12", linestyle="--")
    arrow(267, 168, 267, 185, True)
    box(201, 185, 132, 39, "特征可分性分析", "Fisher 比、PCA、t-SNE")
    txt(94, 194, "残差块内的捷径连接", 10)
    txt(94, 214, r"$x \longmapsto \mathrm{ReLU}(F(x)+P(x))$", 11)
    save_all(fig, out_dir, "architecture")


def fig_confusion(stats, text, out_dir):
    """Use one scale across all panels, showing actual counts and row-wise rates."""
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(8, 2.14))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 576), ylim=(154, 0))
    ax.axis("off")
    def label(x, y, s, size=10, color="black"):
        ax.text(x, y, s, ha="center", va="center", fontsize=size, color=color)

    label(24, 32, "预测 →")
    label(24, 13, "真实 ↓")
    label(24, 66, "含漏洞")
    label(24, 119, "无漏洞")
    panels = [("100", "(a)  单通道"), ("101", "(b)  词法 + 风险"),
              ("111", "(c)  三通道"), ("tfidf", "(d)  文本基线")]
    for i, (mask, title) in enumerate(panels):
        x = 50 + 133*i
        cm = text if mask == "tfidf" else stats[mask]["cm_mean"]
        label(x+61, 12, title, 11)
        for j, name in enumerate(("含漏洞", "无漏洞")):
            label(x+30.5+61*j, 32, name)
        for row, keys in enumerate((("tp", "fn"), ("fp", "tn"))):
            total = sum(cm[k] for k in keys)
            for col, k in enumerate(keys):
                a, b = x+61*col, 40+53*row
                v = cm[k]
                rate = v/total
                shade = 1-.88*rate
                ax.add_patch(Rectangle((a, b), 61, 53, facecolor=str(shade), lw=.6, edgecolor=".35"))
                ink = "white" if shade < .52 else "black"
                label(a+30.5, b+19, f"{v:.1f}" if i < 3 else str(v), 13.5, ink)
                label(a+30.5, b+36, f"{rate:.1%}", 10, ink)
    save_all(fig, out_dir, "confusion_matrix")




def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figures")
    groups, gen, tfidf, tf_extra, raw_fdr, sub_stats, proj = load_all()

    stats = {}
    for ch in ("100", "110", "101", "111"):
        ts = [d["test"] for d in groups[ch]]
        s = {}
        for k in ("acc", "precision", "recall", "f1", "auc"):
            s[k] = mean_std([t[k] for t in ts])
            s[k + "_all"] = [t[k] for t in ts]
        s["cm_mean"] = {k: float(np.mean([t[k] for t in ts])) for k in ("tp", "fp", "fn", "tn")}
        if ch in ("100", "111"):
            ps = [d["perturb"] for d in groups[ch]]
            s["pf1"] = mean_std([p["f1"] for p in ps])
            s["pauc"] = mean_std([p["auc"] for p in ps])
            s["pacc"] = mean_std([p["acc"] for p in ps])
            s["paired_f1_drop"] = float(np.mean([t["f1"] - p["f1"] for t, p in zip(ts, ps)]))
            s["paired_f1_drops_all"] = [t["f1"] - p["f1"] for t, p in zip(ts, ps)]
        stats[ch] = s

    tt = tfidf["test"]
    stats["tfidf"] = {k: (tt[k], 0.0) for k in ("acc", "precision", "recall", "f1", "auc")}
    for k in ("acc", "precision", "recall", "f1", "auc"):
        stats["tfidf"][k + "_all"] = [tt[k]]

    pm_111 = [d["per_model_test"] for d in groups["111"]]
    gemma_pm = [m["gemma7b"] for m in pm_111]
    in_dist_gemma = {
        "f1": mean_std([m["f1"] for m in gemma_pm]),
        "auc": mean_std([m["auc"] for m in gemma_pm]),
        "acc": mean_std([m["acc"] for m in gemma_pm]),
        "n": gemma_pm[0]["n"],
    }

    # per-model averaged over 3 seeds for 111 and 100
    per_model_rows = []
    tf_pm = tf_extra["raw_source_per_model"]
    for m in sorted(pm_111[0].keys()):
        per_model_rows.append({
            "model": m, "n": pm_111[0][m]["n"],
            "c1_f1": mean_std([d["per_model_test"][m]["f1"] for d in groups["100"]])[0],
            "our_f1": mean_std([pm[m]["f1"] for pm in pm_111])[0],
            "our_auc": mean_std([pm[m]["auc"] for pm in pm_111])[0],
            "tfidf_f1": tf_pm[m]["f1"],
        })

    nums = {
        "stats": {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_all")} for k, v in stats.items()},
        "gen": {"test": gen["test"], "n_train": gen["n_train"], "n_val": gen["n_val"], "n_test": gen["n_test"]},
        "in_dist_gemma7b": in_dist_gemma,
        "per_model": per_model_rows,
        "tfidf_extra": {k: tf_extra[k] for k in ("raw_source", "normalized_text", "train_norm_test_perturbed")},
        "raw_fdr": {k: v["fdr_trace_Sb_over_Sw"] for k, v in raw_fdr.items()},
        "feature_fdr": {k: proj[k]["fdr"]["fdr_trace_Sb_over_Sw"] for k in ("feat_100", "feat_111")},
        "pca_var": {k: proj[k]["pca_var_ratio"] for k in ("feat_100", "feat_111")},
        "subset_stats": sub_stats,
        "tfidf_vocab_size": tfidf["config"]["vocab_size"],
    }
    os.makedirs(out_dir, exist_ok=True)
    json.dump(nums, open(os.path.join(out_dir, "paper_numbers.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    fig_architecture(out_dir)
    fig_confusion(stats, tf_extra["raw_source"], out_dir)
    fig_encoding(out_dir)
    fig_main_ablation(stats, out_dir)
    fig_projections(proj, out_dir)
    fig_robust_gen(stats, gen["test"], in_dist_gemma, tf_extra, out_dir)
    print("wrote paper_numbers.json")


if __name__ == "__main__":
    main()
