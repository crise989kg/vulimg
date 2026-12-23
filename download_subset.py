"""Sample a small balanced subset from the FormAI-v2 JSON in a streaming pass."""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter

from fsutil import iter_json_array

FILE_RE = re.compile(r"^(.+?)-\d+\.c$")


def norm_code(code):
    return re.sub(r"\s+", "", code)


def sha(s):
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()[:12]


def add_reservoir(res, item, seen_count, k, rng):
    if len(res) < k:
        res.append(item)
    else:
        j = rng.randrange(seen_count)
        if j < k:
            res[j] = item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="path to FormAI-v2.json")
    ap.add_argument("--out", required=True, help="output .jsonl")
    ap.add_argument("--n", type=int, default=5000, help="total samples (balanced by label)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default="", help="comma separated whitelist of model prefixes")
    ap.add_argument("--pos-categories", default="VULNERABLE",
                    help="comma separated category values treated as positive (others ignored)")
    ap.add_argument("--neg-categories", default="NON-VULNERABLE",
                    help="comma separated category values treated as negative (others ignored)")
    ap.add_argument("--progress", type=int, default=20000)
    args = ap.parse_args()

    pos_set = {c.strip().upper() for c in args.pos_categories.split(",") if c.strip()}
    neg_set = {c.strip().upper() for c in args.neg_categories.split(",") if c.strip()}
    allowed = {m.strip() for m in args.models.split(",") if m.strip()}
    rng = random.Random(args.seed)

    res = {0: [], 1: []}
    seen_per_label = {0: 0, 1: 0}
    seen_hash = set()
    cats = Counter()
    models_all = Counter()
    dedup = 0
    no_code = 0
    skipped_cat = 0
    scanned = 0

    for obj in iter_json_array(args.input):
        scanned += 1
        if args.progress and scanned % args.progress == 0:
            print("scanned=%d  pos=%d neg=%d  dedup=%d" % (
                scanned, seen_per_label[1], seen_per_label[0], dedup), flush=True)
        cat = str(obj.get("category", "")).strip()
        cats[cat] += 1
        fname = str(obj.get("file_name", ""))
        m = FILE_RE.match(fname)
        model = str(obj.get("model") or (m.group(1) if m else "unknown"))
        models_all[model] += 1
        code = obj.get("source_code") or ""
        if not isinstance(code, str) or not code.strip():
            no_code += 1
            continue
        cu = cat.upper()
        if cu not in pos_set and cu not in neg_set:
            skipped_cat += 1
            continue
        if allowed and model not in allowed:
            continue
        y = 1 if cu in pos_set else 0
        key = sha(norm_code(code))
        if key in seen_hash:
            dedup += 1
            continue
        seen_hash.add(key)
        item = {
            "id": key,
            "model": model,
            "label": y,
            "category": cat,
            "error_type": str(obj.get("error_type", ""))[:80],
            "file_name": fname,
            "num_lines": obj.get("num_lines"),
            "vulnerable_line": obj.get("vulnerable_line"),
            "function": obj.get("function"),
            "cyclomatic_complexity": obj.get("cyclomatic_complexity"),
            "source_code": code,
        }
        seen_per_label[y] += 1
        add_reservoir(res[y], item, seen_per_label[y], max(args.n, 10), rng)

    P, N = res[1], res[0]
    half = args.n // 2
    take_pos = min(len(P), half)
    take_neg = min(len(N), args.n - take_pos)
    if take_pos + take_neg < args.n:
        take_pos = min(len(P), args.n - take_neg)
    final = rng.sample(P, take_pos) + rng.sample(N, take_neg)
    rng.shuffle(final)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "input": os.path.basename(args.input),
        "scanned": scanned,
        "categories_all": dict(cats),
        "models_all": models_all.most_common(),
        "dedup_skipped": dedup,
        "skipped_no_code": no_code,
        "skipped_category_not_in_whitelist": skipped_cat,
        "subset_size": len(final),
        "subset_label_counts": {"positive": sum(r["label"] for r in final),
                                "negative": sum(1 - r["label"] for r in final)},
        "subset_model_counts": Counter(r["model"] for r in final).most_common(),
        "subset_error_types_top": Counter(r["error_type"].split(":")[0]
                                          for r in final if r["error_type"]).most_common(10),
        "label_pool_sizes": {"positive": len(P), "negative": len(N)},
        "args": vars(args),
    }
    with open(os.path.splitext(args.out)[0] + "_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: stats[k] for k in (
        "scanned", "subset_size", "subset_label_counts", "subset_model_counts",
        "categories_all")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
