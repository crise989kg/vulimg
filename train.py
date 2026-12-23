"""Train / evaluate the code-image CNN on rendered images (.npz from render.py)."""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from datasplit import split_of
from model import CodeImageNet


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def apply_mask(imgs, mask):
    """mask is a 3-char string like '111' / '100' / '110' / '101'."""
    if mask == "111":
        return imgs
    out = imgs.copy()
    for c in range(3):
        if mask[c] == "0":
            out[:, c] = 0
    return out


def to_tensor(imgs_uint8, mask):
    x = apply_mask(imgs_uint8, mask).astype(np.float32) / 255.0
    return torch.from_numpy(x)


def predict(model, loader, device):
    model.eval()
    logits, ys = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits.append(model(xb.to(device)).float().cpu().numpy())
            ys.append(yb.numpy())
    return np.concatenate(logits), np.concatenate(ys).astype(int)


def metrics_from_logits(logits, ys):
    probs = 1.0 / (1.0 + np.exp(-logits))
    pred = (probs >= 0.5).astype(int)
    auc = float(roc_auc_score(ys, probs)) if len(set(ys.tolist())) > 1 else float("nan")
    tp = int(((pred == 1) & (ys == 1)).sum())
    fp = int(((pred == 1) & (ys == 0)).sum())
    fn = int(((pred == 0) & (ys == 1)).sum())
    tn = int(((pred == 0) & (ys == 0)).sum())
    return {
        "acc": float(accuracy_score(ys, pred)),
        "precision": float(precision_score(ys, pred, zero_division=0)),
        "recall": float(recall_score(ys, pred, zero_division=0)),
        "f1": float(f1_score(ys, pred, zero_division=0)),
        "auc": auc,
        "n": int(len(ys)),
        "pos": int(ys.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def subset_indices(ids, models, train_models, test_models):
    """Indices for (train, val, test). Same rule as baseline_tfidf.py."""
    sp = np.array([split_of(i) for i in ids])
    if train_models:
        tm = {m.strip() for m in train_models.split(",") if m.strip()}
        in_tm = np.array([str(m) in tm for m in models])
        tr = np.where((sp == 0) & in_tm)[0]
        va = np.where((sp == 1) & in_tm)[0]
        if test_models:
            te_set = {m.strip() for m in test_models.split(",") if m.strip()}
            te = np.where(np.array([str(m) in te_set for m in models]))[0]
        else:
            te = np.where((sp == 2) & in_tm)[0]
        return tr, va, te
    return np.where(sp == 0)[0], np.where(sp == 1)[0], np.where(sp == 2)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/images.npz")
    ap.add_argument("--channels", default="111", help="which of C1C2C3 to keep, e.g. 111 / 100")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--widths", default="32,64,128")
    ap.add_argument("--blocks", default="2,2,2")
    ap.add_argument("--train-models", default="")
    ap.add_argument("--test-models", default="")
    ap.add_argument("--eval-images", default="", help="optional perturbed image set to also evaluate on")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    run_id = args.run_id or ("cnn_%s_s%d" % (args.channels, args.seed))
    out_path = args.out or ("results/%s.json" % run_id)
    ckpt_path = args.ckpt or ("results/%s.pt" % run_id)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)

    set_seed(args.seed)
    t0 = time.time()
    d = np.load(args.images, allow_pickle=False)
    imgs, labels, ids, models = d["imgs"], d["labels"].astype(np.float32), d["ids"], d["models"]
    tr, va, te = subset_indices(ids, models, args.train_models, args.test_models)
    if len(tr) == 0 or len(te) == 0:
        raise SystemExit("empty split: train=%d val=%d test=%d" % (len(tr), len(va), len(te)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tr, y_tr = to_tensor(imgs[tr], args.channels), torch.from_numpy(labels[tr])
    x_va, y_va = to_tensor(imgs[va], args.channels), torch.from_numpy(labels[va])
    x_te, y_te = to_tensor(imgs[te], args.channels), torch.from_numpy(labels[te])

    g = torch.Generator()
    g.manual_seed(args.seed)
    dl_tr = DataLoader(TensorDataset(x_tr, y_tr), batch_size=args.batch_size, shuffle=True, generator=g)
    dl_va = DataLoader(TensorDataset(x_va, y_va), batch_size=128, shuffle=False)
    dl_te = DataLoader(TensorDataset(x_te, y_te), batch_size=128, shuffle=False)

    widths = tuple(int(x) for x in args.widths.split(","))
    blocks = tuple(int(x) for x in args.blocks.split(","))
    model = CodeImageNet(in_ch=3, widths=widths, blocks=blocks, drop=args.drop).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc, best_state, best_epoch = -1.0, None, -1
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()
        if len(va) > 0:
            vlog, vy = predict(model, dl_va, device)
            vm = metrics_from_logits(vlog, vy)
        else:
            vy = np.zeros(0, int)
            vm = {"auc": float("nan"), "f1": float("nan")}
        history.append({"epoch": ep, "loss": tot / max(nb, 1), "val_auc": vm["auc"], "val_f1": vm["f1"]})
        if len(vy) and (vm["auc"] > best_auc or best_state is None):
            best_auc, best_epoch = vm["auc"], ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print("ep %02d loss=%.4f val_auc=%.4f val_f1=%.4f" % (ep, tot / max(nb, 1), vm["auc"], vm["f1"]),
              flush=True)

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    tlog, ty = predict(model, dl_te, device)
    test_m = metrics_from_logits(tlog, ty)
    te_models = np.array([str(models[i]) for i in te])
    per_model = {}
    for m in sorted(set(te_models.tolist())):
        sel = te_models == m
        if sel.sum() >= 10 and len(set(ty[sel].tolist())) > 1:
            mm = metrics_from_logits(tlog[sel], ty[sel])
            per_model[m] = {k: mm[k] for k in ("n", "acc", "f1", "auc")}

    res = {
        "run_id": run_id,
        "kind": "cnn",
        "channels": args.channels,
        "seed": args.seed,
        "config": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                   "weight_decay": args.weight_decay, "drop": args.drop,
                   "widths": args.widths, "blocks": args.blocks, "n_params": n_params,
                   "device": str(device),
                   "train_models": args.train_models, "test_models": args.test_models},
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "best_epoch": best_epoch, "val_auc": float(best_auc),
        "test": test_m,
        "per_model_test": per_model,
        "elapsed_s": round(time.time() - t0, 1),
        "history": history,
    }

    if args.eval_images and os.path.exists(args.eval_images):
        de = np.load(args.eval_images, allow_pickle=False)
        eimgs, elabels, eids, emodels = de["imgs"], de["labels"].astype(np.float32), de["ids"], de["models"]
        _, _, ete = subset_indices(eids, emodels, args.train_models, args.test_models)
        xe = to_tensor(eimgs[ete], args.channels)
        ye = torch.from_numpy(elabels[ete])
        dle = DataLoader(TensorDataset(xe, ye), batch_size=128, shuffle=False)
        elog, ey = predict(model, dle, device)
        res["perturb"] = dict(metrics_from_logits(elog, ey))
        res["perturb"]["set"] = os.path.basename(args.eval_images)
        print("perturb:", json.dumps(res["perturb"]))

    torch.save({"state_dict": best_state, "channels": args.channels, "args": vars(args)}, ckpt_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("RESULT", run_id, json.dumps(test_m))
    print("saved ->", out_path, "ckpt ->", ckpt_path, "elapsed %.1fs" % res["elapsed_s"])


if __name__ == "__main__":
    main()
