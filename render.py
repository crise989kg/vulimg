"""Code -> three-channel code image ("code imaging").

One source line becomes one row of pixels; a character position becomes a column.
Channels (per character / per row):
  C1 lexical strength : keyword 1.0, punct 0.8, identifier 0.5, number 0.4, literal 0.25, space 0.0
  C2 structure depth  : brace nesting depth at the beginning of the row, 0.10 + 0.90 * min(d,8)/8
  C3 risk prior       : dangerous-API names hit by a small dictionary (1.0 on the token,
                        0.5 on the rest of that line)

All values are stored as uint8 (value * 255) in a [3, H, W] array.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

DANGEROUS = set("""
strcpy strcat sprintf vsprintf sprintf_s gets scanf sscanf fscanf vscanf vsscanf vfscanf
strncpy strncat snprintf vsnprintf memcpy memmove memset alloca system popen execl execlp execle
execv execvp atoi atol atof rand srand free realloc malloc calloc tmpnam mktemp getchar getenv
fopen fread read recv recvfrom setuid setgid chroot
""".split())

KEYWORDS = set("""
auto break case char const continue default do double else enum extern float for goto if inline int
long register restrict return short signed sizeof static struct switch typedef union unsigned void
volatile while bool true false NULL size_t ssize_t FILE uint8_t uint16_t uint32_t uint64_t
int8_t int16_t int32_t int64_t
""".split())

TOKEN_RE = re.compile(r"""
      [A-Za-z_][A-Za-z0-9_]*
    | 0[xX][0-9a-fA-F]+
    | \d+\.\d*(?:[eE][+-]?\d+)? | \.\d+(?:[eE][+-]?\d+)? | \d+[uUlL]*
    | "(?:\\.|[^"\\])*"
    | '(?:\\.|[^'\\])*'
    | [ \t]+
    | .
""", re.X)


def strip_comments(code):
    out = []
    i, n = 0, len(code)
    state = 0  # 0 code, 1 line comment, 2 block comment, 3 string, 4 char literal
    while i < n:
        c = code[i]
        if state == 0:
            if c == "/" and i + 1 < n and code[i + 1] == "/":
                state = 1
                i += 2
                continue
            if c == "/" and i + 1 < n and code[i + 1] == "*":
                state = 2
                i += 2
                continue
            if c == '"':
                state = 3
            elif c == "'":
                state = 4
            out.append(c)
            i += 1
        elif state == 1:
            if c == "\n":
                state = 0
                out.append(c)
            i += 1
        elif state == 2:
            if c == "*" and i + 1 < n and code[i + 1] == "/":
                state = 0
                i += 2
            else:
                i += 1
        elif state == 3:
            out.append(c)
            i += 1
            if c == "\\" and i < n:
                out.append(code[i])
                i += 1
            elif c == '"':
                state = 0
        else:  # 4
            out.append(c)
            i += 1
            if c == "\\" and i < n:
                out.append(code[i])
                i += 1
            elif c == "'":
                state = 0
    return "".join(out)


def normalize_lines(code, perturb=False):
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    code = strip_comments(code)
    code = code.replace("\t", "    ")
    lines = [ln.rstrip() for ln in code.split("\n")]
    lines = [ln for ln in lines if ln.strip()]
    if perturb:
        # Join selected brace lines to the preceding line for the layout perturbation.
        merged = []
        for ln in lines:
            s = ln.strip()
            if merged and (s == "{" or s == "}" or s.startswith("} else") or s == "};"):
                merged[-1] = merged[-1] + " " + s
            else:
                merged.append(ln)
        lines = merged
    return lines


def _line_channels(ln, depth):
    n = len(ln)
    c1 = np.zeros(n, np.float32)
    c3 = np.zeros(n, np.float32)
    danger_spans = []
    braces = 0
    for m in TOKEN_RE.finditer(ln):
        s, e = m.span()
        tok = ln[s:e]
        ch = tok[0]
        if ch.isalpha() or ch == "_":
            if tok in KEYWORDS:
                c1[s:e] = 1.0
            else:
                c1[s:e] = 0.5
                if tok in DANGEROUS:
                    danger_spans.append((s, e))
        elif ch.isdigit() or (ch == "." and len(tok) > 1 and tok[1].isdigit()):
            c1[s:e] = 0.4
        elif ch == '"' or ch == "'":
            c1[s:e] = 0.25
        elif ch in " \t":
            c1[s:e] = 0.0
        else:
            c1[s:e] = 0.8
            if tok == "{":
                braces += 1
            elif tok == "}":
                braces -= 1
    c2v = 0.10 + 0.90 * min(max(depth, 0), 8) / 8.0
    if danger_spans:
        c3[:] = 0.5
        c3[c1 <= 0.0] = 0.0
        for s, e in danger_spans:
            c3[s:e] = 1.0
    c2 = np.full(n, c2v, np.float32)
    return c1, c2, c3, braces


def code_to_image(code, H=128, W=128, perturb=False):
    """Return (uint8 array [3,H,W], truncated flag, number of rows used)."""
    lines = normalize_lines(code, perturb=perturb)
    rows = []
    depth = 0
    for ln in lines:
        c1, c2, c3, braces = _line_channels(ln, depth)
        depth = max(0, depth + braces)
        n = len(ln)
        for k in range(0, n, W):
            rows.append((c1[k:k + W], c2[k:k + W], c3[k:k + W]))
    n_rows = len(rows)
    trunc = n_rows > H
    rows = rows[:H]
    img = np.zeros((3, H, W), np.uint8)
    for r, (a, b, c) in enumerate(rows):
        L = min(W, len(a))
        img[0, r, :L] = (np.clip(a[:L], 0, 1) * 255).astype(np.uint8)
        img[1, r, :L] = (np.clip(b[:L], 0, 1) * 255).astype(np.uint8)
        img[2, r, :L] = (np.clip(c[:L], 0, 1) * 255).astype(np.uint8)
    return img, trunc, n_rows


def load_subset(path):
    recs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def build_dataset(subset, out, H=128, W=128, perturb=False, limit=0, quiet=False):
    recs = load_subset(subset)
    if limit:
        recs = recs[:limit]
    N = len(recs)
    imgs = np.zeros((N, 3, H, W), np.uint8)
    labels = np.zeros(N, np.int8)
    trunc = np.zeros(N, np.int8)
    rows_count = np.zeros(N, np.int16)
    ids = []
    models = []
    for i, r in enumerate(recs):
        img, tr, nr = code_to_image(r["source_code"], H, W, perturb)
        imgs[i] = img
        labels[i] = int(r["label"])
        trunc[i] = int(tr)
        rows_count[i] = min(nr, 32767)
        ids.append(r["id"])
        models.append(str(r["model"])[:32])
        if not quiet and (i + 1) % 500 == 0:
            print("rendered %d / %d" % (i + 1, N), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, imgs=imgs, labels=labels, trunc=trunc, rows=rows_count,
                        ids=np.array(ids), models=np.array(models),
                        H=np.int32(H), W=np.int32(W), perturb=np.int8(int(perturb)))
    # Record aggregate counts only. Wrapping happens before height truncation.
    from datasplit import split_ids
    split = np.asarray(split_ids(ids))
    stats = {"height": H, "width": W, "perturb": bool(perturb)}
    for i, name in enumerate(("train", "val", "test", "overall")):
        mask = split == i if i < 3 else np.ones(N, dtype=bool)
        n = int(mask.sum())
        count = int(trunc[mask].sum())
        stats[name] = {"n": n, "positive": int(labels[mask].sum()),
                       "truncated": count, "truncation_rate": count / n if n else None}
    with open(os.path.splitext(out)[0] + "_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")
    print("saved %s : N=%d shape=%s  trunc_rate=%.3f  mean_rows=%.1f  file=%.1f MB" % (
        out, N, (N, 3, H, W), float(trunc.mean()) if N else 0.0,
        float(rows_count.mean()) if N else 0.0, os.path.getsize(out) / 1e6), flush=True)
    return recs


def make_preview(subset, idxs, out_dir, H=128, W=128):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as e:  # pragma: no cover
        print("PIL not available, skip preview:", e)
        return
    recs = load_subset(subset)
    os.makedirs(out_dir, exist_ok=True)
    names = ["C1 lexical", "C2 depth", "C3 risk"]
    for idx in idxs:
        r = recs[idx]
        img, _, nr = code_to_image(r["source_code"], H, W, perturb=False)
        scale = 2
        gap = 12
        top = 24
        Wc, Hc = W * scale, H * scale
        canvas = Image.new("RGB", (3 * Wc + 4 * gap, Hc + top + gap), (255, 255, 255))
        dr = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.load_default(size=16)
        except Exception:
            font = ImageFont.load_default()
        for c in range(3):
            arr = 255 - img[c].astype(np.int32) * 255 // 255  # invert: blank=white, ink=dark
            im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L").resize(
                (Wc, Hc), Image.NEAREST).convert("RGB")
            x0 = gap + c * (Wc + gap)
            canvas.paste(im, (x0, top))
            dr.text((x0 + 4, 4), "%s  rows=%d  label=%d" % (names[c], nr, r["label"]),
                    fill=(0, 0, 0), font=font)
        p = os.path.join(out_dir, "sample_%02d_id_%s_label%d.png" % (idx, r["id"], r["label"]))
        canvas.save(p)
        print("preview ->", p)
        with open(os.path.join(out_dir, "sample_%02d.txt" % idx), "w", encoding="utf-8") as f:
            f.write("id=%s model=%s label=%s error=%s\n\n" % (
                r["id"], r["model"], r["label"], r["error_type"]))
            f.write("\n".join(normalize_lines(r["source_code"], False)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--out", default="data/images.npz")
    ap.add_argument("--h", type=int, default=128)
    ap.add_argument("--w", type=int, default=128)
    ap.add_argument("--perturb", action="store_true", help="brace-style perturbation")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--preview-idx", default="0,1,2")
    ap.add_argument("--preview-dir", default="preview")
    args = ap.parse_args()
    if args.preview:
        idxs = [int(x) for x in args.preview_idx.split(",") if x.strip() != ""]
        make_preview(args.subset, idxs, args.preview_dir, args.h, args.w)
    else:
        build_dataset(args.subset, args.out, args.h, args.w, args.perturb, args.limit)


if __name__ == "__main__":
    main()
