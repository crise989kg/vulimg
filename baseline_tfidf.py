"""Classic text baseline: TF-IDF (char n-grams) + LinearSVC, same split as the CNN."""
import argparse
import json
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.svm import LinearSVC

from datasplit import split_of


def load_jsonl(path):
    recs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="data/subset.jsonl")
    ap.add_argument("--out", default="results/tfidf_svm.json")
    ap.add_argument("--max-features", type=int, default=30000)
    ap.add_argument("--ngram-max", type=int, default=3)
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    t0 = time.time()
    recs = load_jsonl(args.subset)
    sp = np.array([split_of(r["id"]) for r in recs])
    texts = [r["source_code"] for r in recs]
    y = np.array([int(r["label"]) for r in recs])
    tr, te = np.where(sp == 0)[0], np.where(sp == 2)[0]

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, args.ngram_max),
                          max_features=args.max_features, sublinear_tf=True, lowercase=False)
    X_tr = vec.fit_transform([texts[i] for i in tr])
    X_te = vec.transform([texts[i] for i in te])
    clf = LinearSVC(C=args.C, max_iter=5000)
    clf.fit(X_tr, y[tr])
    scores = clf.decision_function(X_te)
    pred = (scores >= 0).astype(int)
    yt = y[te]
    auc = float(roc_auc_score(yt, scores)) if len(set(yt.tolist())) > 1 else float("nan")
    m = {"acc": float(accuracy_score(yt, pred)),
         "precision": float(precision_score(yt, pred, zero_division=0)),
         "recall": float(recall_score(yt, pred, zero_division=0)),
         "f1": float(f1_score(yt, pred, zero_division=0)),
         "auc": auc, "n": int(len(yt)), "pos": int(yt.sum())}
    res = {"run_id": "tfidf_svm", "kind": "tfidf", "channels": "", "seed": 0,
           "config": {"analyzer": "char_wb", "ngram_range": [1, args.ngram_max],
                      "max_features": args.max_features, "C": args.C,
                      "vocab_size": int(X_tr.shape[1])},
           "n_train": int(len(tr)), "n_test": int(len(te)),
           "test": m, "elapsed_s": round(time.time() - t0, 1)}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("RESULT tfidf_svm", json.dumps(m))
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
