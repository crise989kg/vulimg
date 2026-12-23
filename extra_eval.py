"""Extra CPU-cheap evaluations for the paper:
  1) TF-IDF + LinearSVC on normalized (comment-free) text and on brace-style perturbed text
  2) Per-generator-model breakdown for TF-IDF on the test split
  3) Fisher discriminant ratio in raw image space (C1 vs C1+C2+C3, no network)
"""
import json
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.svm import LinearSVC

from datasplit import split_of
from feature_analysis import fisher_ratio
from render import load_subset, normalize_lines


def metrics(scores, ys):
    pred = (scores >= 0).astype(int)
    tp = int(((pred == 1) & (ys == 1)).sum())
    fp = int(((pred == 1) & (ys == 0)).sum())
    fn = int(((pred == 0) & (ys == 1)).sum())
    tn = int(((pred == 0) & (ys == 0)).sum())
    return {
        "acc": float(accuracy_score(ys, pred)),
        "precision": float(precision_score(ys, pred, zero_division=0)),
        "recall": float(recall_score(ys, pred, zero_division=0)),
        "f1": float(f1_score(ys, pred, zero_division=0)),
        "auc": float(roc_auc_score(ys, scores)),
        "n": int(len(ys)), "pos": int(ys.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def run_tfidf(texts, y, tr, te):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3),
                          max_features=30000, sublinear_tf=True, lowercase=False)
    X_tr = vec.fit_transform([texts[i] for i in tr])
    X_te = vec.transform([texts[i] for i in te])
    clf = LinearSVC(C=1.0, max_iter=5000)
    clf.fit(X_tr, y[tr])
    return clf.decision_function(X_te), clf, vec, X_te


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "results"), exist_ok=True)
    recs = load_subset(os.path.join(here, "data", "subset.jsonl"))
    sp = np.array([split_of(r["id"]) for r in recs])
    y = np.array([int(r["label"]) for r in recs])
    models = np.array([str(r["model"]) for r in recs])
    tr, te = np.where(sp == 0)[0], np.where(sp == 2)[0]

    norm_texts = ["\n".join(normalize_lines(r["source_code"], False)) for r in recs]
    pert_texts = ["\n".join(normalize_lines(r["source_code"], True)) for r in recs]

    out = {}
    s_raw, clf, vec, X_te_raw = run_tfidf([r["source_code"] for r in recs], y, tr, te)
    out["raw_source"] = metrics(s_raw, y[te])
    per_m = {}
    tm = models[te]
    for m in sorted(set(tm.tolist())):
        sel = tm == m
        if sel.sum() >= 10 and len(set(y[te][sel].tolist())) > 1:
            mm = metrics(s_raw[sel], y[te][sel])
            per_m[m] = {k: mm[k] for k in ("n", "acc", "f1", "auc")}
    out["raw_source_per_model"] = per_m

    s_norm, _, _, _ = run_tfidf(norm_texts, y, tr, te)
    out["normalized_text"] = metrics(s_norm, y[te])
    s_pert, _, _, _ = run_tfidf(pert_texts, y, tr, te)
    out["perturbed_text"] = metrics(s_pert, y[te])
    # Cross condition matching CNN setup: both comment-free; train normal brace style, test merged brace style
    vec2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3),
                           max_features=30000, sublinear_tf=True, lowercase=False)
    X_tr_n = vec2.fit_transform([norm_texts[i] for i in tr])
    clf2 = LinearSVC(C=1.0, max_iter=5000).fit(X_tr_n, y[tr])
    out["train_norm_test_perturbed"] = metrics(clf2.decision_function(vec2.transform([pert_texts[i] for i in te])), y[te])

    with open(os.path.join(here, "results", "tfidf_extra.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("TFIDF_EXTRA", json.dumps(out))

    d = np.load(os.path.join(here, "data", "images.npz"), allow_pickle=False)
    imgs, labels = d["imgs"], d["labels"]
    xraw = imgs[te].astype(np.float32).reshape(len(te), 3, 64, 2, 64, 2).mean(axis=(3, 5)) / 255.0
    xte = xraw
    yte = labels[te]
    fdr = {
        "C1_raw": fisher_ratio(xte[:, 0].reshape(len(te), -1), yte),
        "C1_C2_raw": fisher_ratio(xte[:, :2].reshape(len(te), -1), yte),
        "C1_C2_C3_raw": fisher_ratio(xte.reshape(len(te), -1), yte),
    }
    with open(os.path.join(here, "results", "raw_fdr.json"), "w", encoding="utf-8") as f:
        json.dump(fdr, f, ensure_ascii=False, indent=2)
    print("RAW_FDR", json.dumps(fdr))


if __name__ == "__main__":
    main()
