"""Thầy-trò phiên bản 2: thầy ghép muộn nhiều nguồn, trò học trên các ĐOẠN của phiên.

Ý tưởng
-------
- Thầy = trung bình xác suất của nhiều logistic nhỏ, mỗi cái trên một nhóm tín hiệu (ghép muộn,
  ít overfit hơn một logistic lớn). Các nhóm có thể dùng đặc trưng mặt, PVT, EEG, EOG, nhắm mắt.
- Trò chỉ dùng đặc trưng mặt (không nhắm mắt). Ba kiểu học từ thầy:
    session   : 1 mẫu / phiên, nhãn mềm = a*onehot(KSS) + (1-a)*P_thầy(phiên)
    chunk     : chia phiên thành các đoạn K cửa sổ liên tiếp (K=4 ~ 2.5 phút), mỗi đoạn 1 mẫu,
                nhãn mềm = a*onehot(KSS phiên) + (1-a)*P_thầy(đoạn)
    kss_split : "chia KSS theo đoạn": thầy hồi quy KSS; KSS_đoạn = KSS_phiên + (r_đoạn - mean r các đoạn),
                nên trung bình KSS các đoạn vẫn bằng KSS phiên; nhãn đoạn = lớp của KSS_đoạn
  Dự đoán phiên: áp trò lên đặc trưng trung bình của cả phiên (giống lr_mean).
- Tính đúng đắn: bỏ 1 người lồng nhau. Nhãn thầy cho người u được tạo bởi thầy train không có
  người test và không có u. Chọn cấu hình (--nested) bằng LOSO bên trong 13 người train.

    python distill2.py --survey                      # khảo sát mọi cấu hình (LOSO ngoài, KHÔNG dùng để chọn)
    python distill2.py --nested                      # chọn cấu hình bằng LOSO lồng nhau -> con số trung thực
"""
import argparse
import itertools
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score
from scipy.stats import spearmanr

import distill as d
from features import FEATURE_SETS
from train import to_class

warnings.filterwarnings("ignore")

# Nhóm tín hiệu của thầy (ghép muộn: mỗi nhóm 1 logistic, lấy trung bình xác suất)
G = {
    "face": FEATURE_SETS["all"],
    "pvt": d.PVT_FEATURES,
    "eeg+face": d.EEG_FEATURES + FEATURE_SETS["all"],
    "pvt+face": d.PVT_FEATURES + FEATURE_SETS["all"],
    "eye": d.EYE_FEATURES,
    "eog": d.EOG_FEATURES,
}
TEACHERS = {
    "F_pvt": ["face", "pvt"],
    "F_pvt_eeg": ["face", "pvt", "eeg+face"],
    "F_pvtface_eeg": ["pvt+face", "eeg+face"],
    "F_all": ["face", "pvt", "eeg+face", "eye"],
    "F_nooeye": ["pvt+face", "eeg+face", "pvt"],
}


def _fit_lr(X, y, C, w=None):
    return LogisticRegression(C=C, max_iter=3000, class_weight=None if w is not None else "balanced").fit(
        X, y, sample_weight=w)


class Teacher:
    """Ghép muộn các logistic trên trung bình phiên. Áp được cho đoạn bất kỳ (trung bình cửa sổ)."""

    def __init__(self, tr, groups, n, C=0.3):
        self.parts = []
        for g in groups:
            c = d.cols(G[g])
            Z = np.concatenate([b["X"][:, c] for b in tr])
            mu, sd = Z.mean(0), Z.std(0) + 1e-6
            Xs = np.array([((b["X"][:, c] - mu) / sd).mean(0) for b in tr])
            ys = np.array([b["y"] for b in tr])
            m = _fit_lr(Xs, ys, C)
            r = Ridge(alpha=1.0 / C).fit(Xs, [b["kss"] for b in tr])
            self.parts.append((c, mu, sd, m, r))

    def proba(self, Xmean):                       # Xmean: [k, F_all] (mỗi dòng = trung bình 1 đoạn)
        return np.mean([m.predict_proba((Xmean[:, c] - mu) / sd) for c, mu, sd, m, _ in self.parts], 0)

    def kss(self, Xmean):
        return np.mean([r.predict((Xmean[:, c] - mu) / sd) for c, mu, sd, _, r in self.parts], 0)


def chunks(X, K):
    """Các đoạn K cửa sổ liên tiếp, không chồng nhau (đoạn cuối gộp phần dư)."""
    n = len(X)
    if K <= 0 or K >= n:
        return [X.mean(0)]
    starts = list(range(0, n - K + 1, K))
    out = [X[s:s + K].mean(0) for s in starts]
    if starts[-1] + K < n:
        out[-1] = X[starts[-1]:].mean(0)
    return out


def student_fit(tr, labels, feats, n, C):
    """labels: list (theo phiên) các mảng [k_đoạn, n] nhãn mềm; tr[i]['chunks'] = [k_đoạn, F_all]."""
    c = d.cols(feats)
    X = np.concatenate([b["chunks"][:, c] for b in tr])
    Y = np.concatenate(labels)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    ys = np.array([b["y"] for b in tr])
    cw = len(ys) / (n * np.bincount(ys, minlength=n).clip(1))
    sw = np.concatenate([np.full(len(b["chunks"]), cw[b["y"]] / len(b["chunks"])) for b in tr])
    Xz = (X - mu) / sd
    Xd = np.concatenate([Xz] * n)
    yd = np.repeat(np.arange(n), len(Xz))
    wd = np.concatenate([Y[:, k] * sw for k in range(n)])
    keep = wd > 1e-6
    if len(np.unique(yd[keep])) < 2:
        keep[:] = True
    m = _fit_lr(Xd[keep], yd[keep], C, wd[keep] * len(tr) + 1e-9)
    return lambda Xm: m.predict_proba((Xm[:, c] - mu) / sd)


def make_labels(b, teacher, mode, alpha, n):
    k = len(b["chunks"])
    onehot = np.eye(n)[np.full(k, b["y"])]
    if teacher is None or alpha >= 1:
        return onehot
    if mode in ("session", "chunk"):
        return alpha * onehot + (1 - alpha) * teacher.proba(b["chunks"])
    if mode == "kss_split":
        r = teacher.kss(b["chunks"])
        kc = b["kss"] + (r - r.mean())
        hard = np.eye(n)[[to_class(int(np.clip(np.rint(v), 1, 9)), n) for v in kc]]
        return alpha * onehot + (1 - alpha) * hard
    raise ValueError(mode)


def prepare(bags, K):
    for b in bags:
        b["chunks"] = np.array(chunks(b["X"], K if K > 0 else 0))
        b["smean"] = b["X"].mean(0)[None]
    return bags


def fit_student(tr, cfg, n):
    """Train trò trên tập tr (nhãn thầy tạo theo kiểu out-of-fold trong tr)."""
    tname, mode, K, alpha, feats, C = cfg
    prepare(tr, 0 if mode == "session" else K)
    labels = []
    for b in tr:
        T = None
        if tname and alpha < 1:
            T = Teacher([o for o in tr if o["subject"] != b["subject"]], TEACHERS[tname], n)
        labels.append(make_labels(b, T, mode, alpha, n))
    return student_fit(tr, labels, FEATURE_SETS[feats], n, C)


def evaluate(bags, cfg, n):
    """LOSO ngoài cho 1 cấu hình. Trả về P phiên."""
    P = np.zeros((len(bags), n))
    for s in sorted({b["subject"] for b in bags}):
        tr = [dict(b) for b in bags if b["subject"] != s]
        f = fit_student(tr, cfg, n)
        for i, b in enumerate(bags):
            if b["subject"] == s:
                P[i] = f(b["X"].mean(0)[None])[0]
    return P


def teacher_loso(bags, tname, n):
    P = np.zeros((len(bags), n))
    for s in sorted({b["subject"] for b in bags}):
        T = Teacher([b for b in bags if b["subject"] != s], TEACHERS[tname], n)
        for i, b in enumerate(bags):
            if b["subject"] == s:
                P[i] = T.proba(b["X"].mean(0)[None])[0]
    return P


def metrics(bags, P, n):
    y = np.array([b["y"] for b in bags])
    kss = np.array([b["kss"] for b in bags])
    subj = np.array([b["subject"] for b in bags])
    e = P @ np.arange(n)
    ce, ck = e.copy(), kss.astype(float)
    for s in np.unique(subj):
        m = subj == s
        ce[m] -= ce[m].mean()
        ck[m] -= ck[m].mean()
    return dict(bacc=balanced_accuracy_score(y, P.argmax(1)), f1=f1_score(y, P.argmax(1), average="macro"),
                rho=spearmanr(e, kss)[0], rho_w=spearmanr(ce, ck)[0])


def grid(args):
    teachers = args.teachers.split(",")
    for feats in args.student.split(","):
        if not args.teacher_only:
            for C in map(float, args.Cs.split(",")):                   # trò không thầy, nhiều mức C
                yield (None, "session", 0, 1.0, feats, C)
        if args.no_teacher_only:
            continue
        for t, mode, a in itertools.product(teachers, args.modes.split(","), map(float, args.alphas.split(","))):
            for K in ([0] if mode == "session" else map(int, args.K.split(","))):
                yield (t, mode, K, a, feats, args.C)


def fmt(cfg):
    t, mode, K, a, feats, C = cfg
    return f"{feats:<8} " + (f"không thầy C={C}" if t is None else f"{t:<14} {mode:<9} K={K:<2} a={a}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", type=int, default=2)
    ap.add_argument("--student", default="dynamic,head,all")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    ap.add_argument("--modes", default="session,chunk,kss_split")
    ap.add_argument("--K", default="2,4")
    ap.add_argument("--alphas", default="0.5,0.0")
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--Cs", default="0.3", help="các mức C cho trò không thầy")
    ap.add_argument("--no_teacher_only", action="store_true")
    ap.add_argument("--teacher_only", action="store_true", help="lưới chỉ gồm cấu hình có thầy")
    ap.add_argument("--fixed", default="", help="kiểm định hoán vị cho 1 cấu hình: teacher,mode,K,alpha,feats")
    ap.add_argument("--survey", action="store_true")
    ap.add_argument("--nested", action="store_true")
    ap.add_argument("--perm", type=int, default=0)
    args = ap.parse_args()
    n = args.classes
    bags = d.load(n)
    print(f"{len(bags)} phiên, {n} mức")

    print("== Thầy (LOSO) ==")
    for t in args.teachers.split(","):
        r = metrics(bags, teacher_loso(bags, t, n), n)
        print(f"  {t:<14} bal_acc={r['bacc']:.2f} F1={r['f1']:.2f} rho={r['rho']:.2f} rho_trong_nguoi={r['rho_w']:.2f}",
              flush=True)

    if args.survey:
        print("== Trò (LOSO ngoài, khảo sát) ==")
        for cfg in grid(args):
            r = metrics(bags, evaluate(bags, cfg, n), n)
            print(f"  {fmt(cfg)}  bal_acc={r['bacc']:.2f} F1={r['f1']:.2f} rho={r['rho']:.2f} rho_w={r['rho_w']:.2f}",
                  flush=True)

    if args.nested:
        print("== Trò, chọn cấu hình bằng LOSO lồng nhau ==")
        for feats in args.student.split(","):
            a2 = argparse.Namespace(**{**vars(args), "student": feats})
            cfgs = list(grid(a2))
            P = np.zeros((len(bags), n))
            chosen = []
            for s in sorted({b["subject"] for b in bags}):
                tr = [b for b in bags if b["subject"] != s]
                best, best_acc = None, -1
                for cfg in cfgs:
                    acc = metrics(tr, evaluate(tr, cfg, n), n)["bacc"]
                    if acc > best_acc + 1e-9:
                        best, best_acc = cfg, acc
                chosen.append(fmt(best))
                f = fit_student([dict(b) for b in tr], best, n)
                for i, b in enumerate(bags):
                    if b["subject"] == s:
                        P[i] = f(b["X"].mean(0)[None])[0]
            r = metrics(bags, P, n)
            print(f"  trò {feats}: bal_acc={r['bacc']:.2f} F1={r['f1']:.2f} rho={r['rho']:.2f} rho_w={r['rho_w']:.2f}")
            for c in sorted(set(chosen)):
                print(f"     chọn {chosen.count(c)}/14 lần: {c}")

    if args.fixed:
        t, mode, K, a, feats = args.fixed.split(",")
        cfg = (None if t == "none" else t, mode, int(K), float(a), feats, args.C)
        r = metrics(bags, evaluate(bags, cfg, n), n)
        print(f"== Cấu hình cố định {fmt(cfg)}: bal_acc={r['bacc']:.2f} F1={r['f1']:.2f} rho={r['rho']:.2f} "
              f"rho_w={r['rho_w']:.2f}", flush=True)
        if args.perm:
            rng = np.random.default_rng(0)
            null = []
            for k in range(args.perm):
                perm = rng.permutation(len(bags))       # hoán vị KSS giữa các phiên: thầy và trò đều học nhãn sai
                pb = [{**b, "y": bags[j]["y"], "kss": bags[j]["kss"]} for b, j in zip(bags, perm)]
                null.append(metrics(pb, evaluate(pb, cfg, n), n)["bacc"])
                print(f"   perm {k + 1}/{args.perm}: {null[-1]:.2f}", flush=True)
            print(f"   p_perm={(1 + np.sum(np.array(null) >= r['bacc'])) / (1 + args.perm):.3f}")


if __name__ == "__main__":
    main()
