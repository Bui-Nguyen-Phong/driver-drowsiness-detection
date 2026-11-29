"""Kiểm chứng thêm cho phương án thầy-trò của distill2.py (trò `dynamic`, chỉ camera).

1. Kiểm định hoán vị cho TOÀN BỘ quy trình LOSO lồng nhau (cả bước chọn cấu hình), không chỉ cho
   1 cấu hình cố định: hoán vị KSS giữa các phiên, chạy lại chọn cấu hình + thầy + trò từ đầu.
2. Bootstrap theo người (lấy mẫu lại 14 người có hoàn lại) cho:
   bal_acc, AUC của thầy / trò có thầy / trò không thầy, và các hiệu số.
3. Từng cấu hình có thầy so với trò không thầy (LOSO ngoài): bao nhiêu cấu hình >= mốc,
   và AUC / log-loss (liên tục, ít nhiễu hơn bal_acc trên 36 phiên).

    python verify.py --perm 20 --jobs 7
"""
import argparse
import itertools
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score

import distill as d
import distill2 as d2

FEATS = "dynamic"
TEACHERS = ["F_pvt", "F_pvtface_eeg", "F_nooeye"]
T_CFGS = [(t, m, K, a, FEATS, 0.3) for t, m, a in itertools.product(TEACHERS, ["session", "kss_split"], [0.5, 0.0])
          for K in ([0] if m == "session" else [2, 4])]
NT_CFGS = [(None, "session", 0, 1.0, FEATS, C) for C in (0.1, 0.3, 1.0)]
BAGS = None
N = 2


def _fold(args):
    bags, cfgs, s = args
    tr = [b for b in bags if b["subject"] != s]
    best, best_acc = None, -1
    for cfg in cfgs:
        acc = d2.metrics(tr, d2.evaluate(tr, cfg, N), N)["bacc"]
        if acc > best_acc + 1e-9:
            best, best_acc = cfg, acc
    f = d2.fit_student([dict(b) for b in tr], best, N)
    return s, best, {i: f(b["X"].mean(0)[None])[0] for i, b in enumerate(bags) if b["subject"] == s}


def nested(bags, cfgs, pool):
    P = np.zeros((len(bags), N))
    chosen = []
    for s, best, out in pool.map(_fold, [(bags, cfgs, s) for s in sorted({b["subject"] for b in bags})]):
        chosen.append(best)
        for i, p in out.items():
            P[i] = p
    return P, chosen


def permute(bags, rng):
    perm = rng.permutation(len(bags))
    return [{**b, "y": bags[j]["y"], "kss": bags[j]["kss"]} for b, j in zip(bags, perm)]


def bacc(y, P):
    return balanced_accuracy_score(y, P.argmax(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=20)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--skip_configs", action="store_true", help="chỉ chạy LOSO lồng nhau + bootstrap")
    args = ap.parse_args()
    bags = d.load(N)
    y = np.array([b["y"] for b in bags])
    subj = np.array([b["subject"] for b in bags])

    with Pool(args.jobs) as pool:
        t0 = time.time()
        P_T, chosen = nested(bags, T_CFGS, pool)
        P_NT, _ = nested(bags, NT_CFGS, pool)
        P_teach = d2.teacher_loso(bags, "F_pvtface_eeg", N)
        print(f"[{time.time() - t0:.0f}s] LOSO lồng nhau xong", flush=True)
        res = {"thầy F_pvtface_eeg": P_teach, "trò ← thầy (lồng nhau)": P_T, "trò không thầy (lồng nhau)": P_NT}
        print(f"{'model':<28} {'bal_acc':>7} {'AUC':>6} {'logloss':>8}")
        for k, P in res.items():
            print(f"{k:<28} {bacc(y, P):7.3f} {roc_auc_score(y, P[:, 1]):6.3f} {log_loss(y, P.clip(1e-6)):8.3f}")

        # ---- 2. bootstrap theo người ----
        rng = np.random.default_rng(0)
        us = np.unique(subj)
        stats = {k: [] for k in ["T", "S", "NT", "T-S", "S-NT"]}
        aucs = {k: [] for k in ["T", "S", "NT", "S-NT"]}
        for _ in range(args.boot):
            idx = np.concatenate([np.where(subj == u)[0] for u in rng.choice(us, len(us))])
            yy = y[idx]
            if len(np.unique(yy)) < 2:
                continue
            a = {k: bacc(yy, P[idx]) for k, P in zip(["T", "S", "NT"], res.values())}
            stats["T"].append(a["T"]); stats["S"].append(a["S"]); stats["NT"].append(a["NT"])
            stats["T-S"].append(a["T"] - a["S"]); stats["S-NT"].append(a["S"] - a["NT"])
            au = {k: roc_auc_score(yy, P[idx][:, 1]) for k, P in zip(["T", "S", "NT"], res.values())}
            for k in ("T", "S", "NT"):
                aucs[k].append(au[k])
            aucs["S-NT"].append(au["S"] - au["NT"])
            aucs.setdefault("T-S", []).append(au["T"] - au["S"])
            ll = {k: log_loss(yy, P[idx].clip(1e-6), labels=[0, 1]) for k, P in zip(["T", "S"], res.values())}
            br = {k: np.mean((P[idx][:, 1] - yy) ** 2) for k, P in zip(["T", "S"], res.values())}
            aucs.setdefault("logloss S-T", []).append(ll["S"] - ll["T"])
            aucs.setdefault("Brier S-T", []).append(br["S"] - br["T"])
        print(f"\nBootstrap theo người ({args.boot} lần), khoảng tin cậy 95%:")
        for k, v in stats.items():
            v = np.array(v)
            print(f"  bal_acc {k:<5} {np.mean(v):.3f}  [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
                  f"  P(>0)={np.mean(v > 0):.2f}" if "-" in k else
                  f"  bal_acc {k:<5} {np.mean(v):.3f}  [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
                  f"  P(>0.85)={np.mean(v > 0.85):.2f}")
        for k, v in aucs.items():
            v = np.array(v)
            print(f"  {k:<13} {np.mean(v):.3f}  [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
                  f"  P(>0)={np.mean(v > 0):.2f}")

        if args.skip_configs:
            return
        # ---- 3. từng cấu hình có thầy vs mốc không thầy (LOSO ngoài) ----
        print("\nTừng cấu hình (LOSO ngoài, không dùng để chọn):")
        base = d2.evaluate(bags, NT_CFGS[1], N)
        bb, ba = bacc(y, base), roc_auc_score(y, base[:, 1])
        print(f"  mốc không thầy C=0.3: bal_acc={bb:.3f} AUC={ba:.3f}")
        rows = pool.starmap(d2.evaluate, [(bags, c, N) for c in T_CFGS])
        nb = na = 0
        for c, P in zip(T_CFGS, rows):
            b_, a_ = bacc(y, P), roc_auc_score(y, P[:, 1])
            nb += b_ >= bb - 1e-9
            na += a_ >= ba - 1e-9
            print(f"  {d2.fmt(c)}  bal_acc={b_:.3f} AUC={a_:.3f}")
        print(f"  {nb}/{len(T_CFGS)} cấu hình có thầy có bal_acc >= mốc, {na}/{len(T_CFGS)} có AUC >= mốc", flush=True)

        # ---- 1. hoán vị toàn bộ quy trình lồng nhau ----
        if args.perm:
            print(f"\nHoán vị toàn bộ quy trình lồng nhau ({args.perm} lần):", flush=True)
            real = bacc(y, P_T)
            null = []
            rng = np.random.default_rng(1)
            for k in range(args.perm):
                pb = permute(bags, rng)
                Pp, _ = nested(pb, T_CFGS, pool)
                null.append(bacc(np.array([b["y"] for b in pb]), Pp))
                print(f"  perm {k + 1}: {null[-1]:.3f}  [{time.time() - t0:.0f}s]", flush=True)
            null = np.array(null)
            print(f"  thật={real:.3f}  null max={null.max():.3f} mean={null.mean():.3f}  "
                  f"p={(1 + np.sum(null >= real)) / (1 + len(null)):.3f}")


if __name__ == "__main__":
    main()
