"""Đánh giá: đặc trưng khuôn mặt (mô phỏng ESP) có đoán được KSS không, và MIL có giúp không.

Mọi đánh giá là leave-one-subject-out (LOSO): train 13 người, test người còn lại, lặp 14 lần.
Nhãn chỉ là KSS thật của từng phiên (phương án C: không tự gán nhãn cho từng cửa sổ).

So sánh:
  majority          luôn đoán lớp nhiều nhất của tập train
  test_index        "lần đo 2/3 thì buồn ngủ" (KHÔNG dùng camera, chỉ để biết mức "dễ")
  perclos_thr       1 ngưỡng PERCLOS trung bình phiên (THAM CHIẾU: dùng tín hiệu nhắm mắt, không dùng trên ESP)
  lr_mean           hồi quy logistic trên trung bình các cửa sổ của phiên
  mil               MLP cho từng cửa sổ + attention pooling (MIL), ensemble nhiều seed
Mỗi cái chạy với 2 kiểu chuẩn hoá:
  raw               không calibration cá nhân
  enroll            trừ baseline cá nhân = 3 cửa sổ đầu của phiên sớm nhất của người đó
                    (trên ESP tương ứng: đăng ký khuôn mặt 2 phút lúc tỉnh táo)

    python train.py                 # nhị phân KSS<=5 / >=6, 13 đặc trưng (không nhắm mắt)
    python train.py --classes 3     # <=4 / 5-7 / 8-9
    python train.py --source kinect # cùng pipeline nhưng mắt lấy từ landmark Kinect (tham chiếu)
    python train.py --perm 50       # thêm kiểm định hoán vị nhãn
"""
import argparse
import warnings

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

from features import DEVICE_FEATURES, FEATURE_SETS, build

warnings.filterwarnings("ignore")
FEATS = DEVICE_FEATURES
torch.set_num_threads(4)


def to_class(kss, n):
    if n == 2:
        return int(kss >= 6)
    return 0 if kss <= 4 else (1 if kss <= 7 else 2)


def normalize(bags, mode):
    out = []
    for b in bags:
        X = b["X"].copy()
        extra = {}
        if mode == "enroll":
            first = min((o for o in bags if o["subject"] == b["subject"]), key=lambda o: o["test"])
            X = X - np.nanmedian(first["X"][:3], 0)
            if "perclos" in b:
                extra["perclos"] = b["perclos"] - np.nanmedian(first["perclos"][:3])
        out.append({**b, "X": np.nan_to_num(X), **extra})
    return out


# ---------------- models ----------------

def fit_predict_majority(tr, te, n):
    y = np.array([b["y"] for b in tr])
    c = np.bincount(y, minlength=n).argmax()
    P = np.zeros((len(te), n))
    P[:, c] = 1
    return P, None


def fit_predict_test_index(tr, te, n):
    P = np.zeros((len(te), n))
    for i, b in enumerate(te):
        P[i, min(b["test"] - 1, n - 1) if n == 3 else int(b["test"] >= 2)] = 1
    return P, None


def fit_predict_perclos(tr, te, n):
    f = lambda bs: np.array([b["perclos"].mean() for b in bs])   # tham chiếu: tín hiệu nhắm mắt
    xtr, ytr = f(tr), np.array([b["y"] for b in tr])
    cand = np.unique(xtr)
    if n == 2:
        best = max(cand, key=lambda c: balanced_accuracy_score(ytr, (xtr >= c).astype(int)))
        pred = (f(te) >= best).astype(int)
    else:
        best = max(((a, c) for a in cand for c in cand if c > a),
                   key=lambda ac: balanced_accuracy_score(ytr, np.digitize(xtr, ac)))
        pred = np.digitize(f(te), best)
    return np.eye(n)[pred], None


def _std(tr):
    Z = np.concatenate([b["X"] for b in tr])
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    return lambda X: (X - mu) / sd


def fit_predict_lr(tr, te, n):
    z = _std(tr)
    xtr = np.array([z(b["X"]).mean(0) for b in tr])
    m = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced").fit(xtr, [b["y"] for b in tr])
    P = m.predict_proba(np.array([z(b["X"]).mean(0) for b in te]))
    inst = [m.predict_proba(z(b["X"])) for b in te]          # dùng lại model cho từng cửa sổ
    return P, inst


class MIL(nn.Module):
    """Mỗi cửa sổ -> logit (cái sẽ chạy trên ESP); phiên = trung bình có trọng số attention."""

    def __init__(self, f, n, h=8):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(f, h), nn.Tanh(), nn.Dropout(0.2))
        self.cls = nn.Linear(h, n)
        self.att = nn.Sequential(nn.Linear(h, 4), nn.Tanh(), nn.Linear(4, 1))

    def forward(self, x):                   # x: [n_win, F]
        h = self.enc(x)
        inst = self.cls(h)
        a = torch.softmax(self.att(h).squeeze(-1), 0)
        return (a[:, None] * inst).sum(0), inst


def fit_predict_mil(tr, te, n, seeds=5, epochs=150):
    z = _std(tr)
    Xtr = [torch.tensor(z(b["X"]), dtype=torch.float32) for b in tr]
    ytr = torch.tensor([b["y"] for b in tr])
    w = torch.tensor(len(ytr) / (n * np.bincount(ytr.numpy(), minlength=n).clip(1)), dtype=torch.float32)
    Xte = [torch.tensor(z(b["X"]), dtype=torch.float32) for b in te]
    P = np.zeros((len(te), n))
    inst = [np.zeros((len(b["X"]), n)) for b in te]
    for s in range(seeds):
        torch.manual_seed(s)
        m = MIL(Xtr[0].shape[1], n)
        opt = torch.optim.Adam(m.parameters(), lr=1e-2, weight_decay=1e-2)
        lossf = nn.CrossEntropyLoss(weight=w)
        for _ in range(epochs):
            m.train()
            out = torch.stack([m(x)[0] for x in Xtr])
            loss = lossf(out, ytr)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            for i, x in enumerate(Xte):
                bag, ins = m(x)
                P[i] += torch.softmax(bag, 0).numpy() / seeds
                inst[i] += torch.softmax(ins, 1).numpy() / seeds
    return P, inst


MODELS = dict(majority=fit_predict_majority, test_index=fit_predict_test_index,
              perclos_thr=fit_predict_perclos, lr_mean=fit_predict_lr, mil=fit_predict_mil)


# ---------------- evaluation ----------------

def loso(bags, n, fn):
    P = np.zeros((len(bags), n))
    inst = [None] * len(bags)
    for s in sorted({b["subject"] for b in bags}):
        tr = [b for b in bags if b["subject"] != s]
        te_idx = [i for i, b in enumerate(bags) if b["subject"] == s]
        p, ins = fn(tr, [bags[i] for i in te_idx], n)
        for k, i in enumerate(te_idx):
            P[i] = p[k]
            inst[i] = None if ins is None else ins[k]
    return P, inst


def score(bags, P, inst, n):
    y = np.array([b["y"] for b in bags])
    kss = np.array([b["kss"] for b in bags])
    pred = P.argmax(1)
    expv = P @ np.arange(n)                       # điểm buồn ngủ liên tục
    r = dict(bacc=balanced_accuracy_score(y, pred), f1=f1_score(y, pred, average="macro"))
    r["rho_kss"] = spearmanr(expv, kss)[0] if expv.std() > 0 else np.nan
    # trong từng người: điểm có xếp đúng thứ tự các lần đo của cùng 1 người không
    subj = np.array([b["subject"] for b in bags])
    ce, ck = expv.copy(), kss.astype(float)
    for s in np.unique(subj):
        m = subj == s
        ce[m] -= ce[m].mean()
        ck[m] -= ck[m].mean()
    r["rho_within"] = spearmanr(ce, ck)[0] if ce.std() > 0 else np.nan
    # kiểm chứng độc lập: điểm từng cửa sổ vs thời gian phản xạ PVT, trong cùng phiên
    if inst is not None and inst[0] is not None:
        a, b_ = [], []
        for bag, ins in zip(bags, inst):
            s_ = ins @ np.arange(n)
            rt = bag["pvt"][:, 0]
            ok = ~np.isnan(rt)
            a.append(s_[ok] - s_[ok].mean())
            b_.append(rt[ok] - rt[ok].mean())
        a, b_ = np.concatenate(a), np.concatenate(b_)
        r["rho_win_pvt"] = spearmanr(a, b_)[0] if a.std() > 0 else np.nan
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", type=int, default=2, choices=[2, 3])
    ap.add_argument("--source", default="device", choices=["device", "kinect"])
    ap.add_argument("--win", type=float, default=60)
    ap.add_argument("--stride", type=float, default=30)
    ap.add_argument("--perm", type=int, default=0, help="số lần hoán vị nhãn cho kiểm định")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--features", default="all", help="nhóm đặc trưng: " + ", ".join(FEATURE_SETS))
    args = ap.parse_args()
    n = args.classes

    raw = build(args.win, args.stride, args.source)
    global FEATS
    FEATS = FEATURE_SETS[args.features]
    cols = [DEVICE_FEATURES.index(k) for k in FEATS]
    j_perclos = DEVICE_FEATURES.index("perclos")
    for b in raw:
        b["y"] = to_class(b["kss"], n)
        b["perclos"] = b["X"][:, j_perclos]
        b["X"] = b["X"][:, cols]
    print(f"[{args.features}: {len(FEATS)} đặc trưng] {len(raw)} phiên, {sum(len(b['X']) for b in raw)} cửa sổ, nguồn mắt = {args.source}, "
          f"phân bố lớp = {np.bincount([b['y'] for b in raw])}")
    print(f"{'model':<12} {'norm':<7} {'bal_acc':>7} {'F1':>6} {'rho_KSS':>8} {'rho_trong_nguoi':>15} {'rho_cuaso_PVT':>13}")
    for norm in ("raw", "enroll"):
        bags = normalize(raw, norm)
        for name in args.models.split(","):
            if norm == "enroll" and name in ("majority", "test_index"):
                continue
            P, inst = loso(bags, n, MODELS[name])
            r = score(bags, P, inst, n)
            line = (f"{name:<12} {norm:<7} {r['bacc']:7.2f} {r['f1']:6.2f} {r['rho_kss']:8.2f} "
                    f"{r['rho_within']:15.2f} {r.get('rho_win_pvt', np.nan):13.2f}")
            if args.perm and name in ("lr_mean", "mil", "perclos_thr"):
                rng = np.random.default_rng(0)
                null = []
                for _ in range(args.perm):
                    perm = rng.permutation(len(bags))
                    pb = [{**b, "y": bags[j]["y"], "kss": bags[j]["kss"]} for b, j in zip(bags, perm)]
                    Pp, _ = loso(pb, n, MODELS[name])
                    null.append(balanced_accuracy_score([b["y"] for b in pb], Pp.argmax(1)))
                line += f"   p_perm={(1 + np.sum(np.array(null) >= r['bacc'])) / (1 + args.perm):.3f}"
            print(line, flush=True)


if __name__ == "__main__":
    main()
