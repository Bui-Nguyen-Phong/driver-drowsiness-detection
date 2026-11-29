"""Teacher-student: teacher dùng thêm nhắm mắt/EOG/EEG/PVT, student chỉ dùng 13 đặc trưng mặt.

Teacher  = logistic trên trung bình cửa sổ của phiên ([mặt + thông tin đặc quyền]) -> KSS phiên.
           Thông tin đặc quyền gồm cả tín hiệu nhắm mắt (model mắt), EOG, EEG, PVT.
           Áp lên từng cửa sổ để ra xác suất mềm theo từng phút.
Student  = logistic trên TỪNG cửa sổ, chỉ 13 đặc trưng mặt (KHÔNG có tín hiệu nhắm mắt), nhãn mềm:
              y = alpha * onehot(KSS phiên) + (1 - alpha) * P_teacher(cửa sổ)
           Điểm của phiên = trung bình xác suất các cửa sổ. Model chạy trên ESP không đổi (~23 tham số).
alpha = 1 là student không teacher (cùng cách train theo cửa sổ) -> mốc so sánh công bằng.

LOSO lồng nhau: với người test s, mọi teacher dùng để gán nhãn cho người u (trong tập train) được train
trên 12 người còn lại (không có s, không có u). Người test không bao giờ lọt vào teacher hay student.

    python distill.py                # 2 mức
    python distill.py --classes 3
"""
import argparse
import warnings

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from features import DEVICE_FEATURES, EYE_FEATURES, STUDENT_FEATURES, build
from privileged import EEG_FEATURES, EOG_FEATURES, PRIV_FEATURES, PVT_FEATURES, session_priv
from train import fit_predict_lr, loso, normalize, score, to_class

warnings.filterwarnings("ignore")
C = 0.3

TEACHERS = {
    "T_eye": EYE_FEATURES,                     # tín hiệu nhắm mắt: trò không được dùng, thầy thì được
    "T_eog": EOG_FEATURES,
    "T_eog_eeg": EOG_FEATURES + EEG_FEATURES,
    "T_pvt": PVT_FEATURES,
    # không có bất kỳ dữ liệu nào về mắt (không model mắt, không EOG):
    "T_eeg": EEG_FEATURES,
    "T_eeg_pvt": EEG_FEATURES + PVT_FEATURES,
    "T_full": EOG_FEATURES + EEG_FEATURES + PVT_FEATURES,
    "T_all": EYE_FEATURES + EOG_FEATURES + EEG_FEATURES + PVT_FEATURES,
}


def load(n_cls, win=60.0, stride=30.0):
    bags = build(win, stride, "device")
    for b in bags:
        edges, F = session_priv(f"{b['subject']}-{b['test']}", win, stride)
        idx = [int(np.argmin(np.abs(edges[:, 0] - e[0]))) for e in b["edges"]]
        b["X"] = np.c_[b["X"], F[idx]]                     # cột: đặc trưng mặt (trò + nhắm mắt) + 14 đặc quyền
        b["y"] = to_class(b["kss"], n_cls)
    return normalize(bags, "enroll")


ALL = DEVICE_FEATURES + PRIV_FEATURES
FACE = [DEVICE_FEATURES.index(k) for k in STUDENT_FEATURES]   # đặc trưng của trò (không có nhắm mắt)


def cols(names):
    return [ALL.index(k) for k in names]


def sub(bags, c):
    return [{**b, "X": b["X"][:, c]} for b in bags]


def teacher_fit(tr, c, n):
    """Logistic trên trung bình phiên. Trả về hàm: X cửa sổ -> xác suất."""
    Z = np.concatenate([b["X"][:, c] for b in tr])
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(
        np.array([((b["X"][:, c] - mu) / sd).mean(0) for b in tr]), [b["y"] for b in tr])
    return lambda X: m.predict_proba((X[:, c] - mu) / sd)


def student_fit(tr, soft, n):
    """Logistic theo cửa sổ với nhãn mềm (nhân bản mỗi cửa sổ thành n mẫu có trọng số)."""
    X = np.concatenate([b["X"][:, FACE] for b in tr])
    Y = np.concatenate(soft)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xz = (X - mu) / sd
    # cân bằng lớp theo phiên, mỗi phiên tổng trọng số như nhau
    ys = np.array([b["y"] for b in tr])
    cw = len(ys) / (n * np.bincount(ys, minlength=n).clip(1))
    sw = np.concatenate([np.full(len(b["X"]), cw[b["y"]] / len(b["X"])) for b in tr])
    Xd = np.concatenate([Xz] * n)
    yd = np.repeat(np.arange(n), len(Xz))
    wd = np.concatenate([Y[:, k] * sw for k in range(n)])
    keep = wd > 1e-6
    m = LogisticRegression(C=C, max_iter=3000).fit(Xd[keep], yd[keep], sample_weight=wd[keep] * len(tr))
    return lambda X: m.predict_proba((X[:, FACE] - mu) / sd)


def run(bags, n, teacher_cols, alpha):
    subjects = sorted({b["subject"] for b in bags})
    P = np.zeros((len(bags), n))
    inst = [None] * len(bags)
    for s in subjects:
        tr = [b for b in bags if b["subject"] != s]
        soft = []
        for b in tr:
            onehot = np.eye(n)[np.full(len(b["X"]), b["y"])]
            if alpha >= 1 or teacher_cols is None:
                soft.append(onehot)
                continue
            t_tr = [o for o in tr if o["subject"] != b["subject"]]     # teacher không thấy s, không thấy u
            soft.append(alpha * onehot + (1 - alpha) * teacher_fit(t_tr, teacher_cols, n)(b["X"]))
        f = student_fit(tr, soft, n)
        for i, b in enumerate(bags):
            if b["subject"] == s:
                inst[i] = f(b["X"])
                P[i] = inst[i].mean(0)
    return P, inst


def teacher_loso(bags, n, c):
    P = np.zeros((len(bags), n))
    inst = [None] * len(bags)
    for s in sorted({b["subject"] for b in bags}):
        f = teacher_fit([b for b in bags if b["subject"] != s], c, n)
        for i, b in enumerate(bags):
            if b["subject"] == s:
                inst[i] = f(b["X"])
                P[i] = inst[i].mean(0)
    return P, inst


def win_rho(bags, inst, n, j):
    """Spearman trong phiên giữa điểm cửa sổ và cột j (đã trừ trung bình phiên)."""
    a, b_ = [], []
    for bag, ins in zip(bags, inst):
        s = ins @ np.arange(n)
        v = bag["X"][:, j]
        a.append(s - s.mean())
        b_.append(v - v.mean())
    a, b_ = np.concatenate(a), np.concatenate(b_)
    return spearmanr(a, b_)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", type=int, default=2, choices=[2, 3])
    ap.add_argument("--alphas", default="0.7,0.5,0.3,0.0")
    ap.add_argument("--teachers", default=",".join(TEACHERS))
    args = ap.parse_args()
    n = args.classes
    bags = load(n)
    j_rt, j_eog = ALL.index("pvt_rt_mean"), ALL.index("eog_blink_dur_mean")
    j_eeg = ALL.index("eeg_log_tab")

    print(f"{len(bags)} phiên, {sum(len(b['X']) for b in bags)} cửa sổ, {n} mức, calibration cá nhân (enroll)")
    hdr = f"{'model':<28} {'bal_acc':>7} {'F1':>5} {'rhoKSS':>7} {'rho_ng':>7} {'w~PVT':>6} {'w~EOG':>6} {'w~EEG':>6}"
    print(hdr + "\n" + "-" * len(hdr))

    def show(name, P, inst):
        r = score(bags, P, None, n)
        print(f"{name:<28} {r['bacc']:7.2f} {r['f1']:5.2f} {r['rho_kss']:7.2f} {r['rho_within']:7.2f} "
              f"{win_rho(bags, inst, n, j_rt):6.2f} {win_rho(bags, inst, n, j_eog):6.2f} "
              f"{win_rho(bags, inst, n, j_eeg):6.2f}", flush=True)

    # tham chiếu: model hiện tại (logistic trên trung bình phiên, chỉ mặt)
    face = sub(bags, FACE)
    P, inst = loso(face, n, fit_predict_lr)
    show("hien_tai lr_mean (mat)", P, inst)
    P, inst = run(bags, n, None, 1.0)
    show("student alpha=1 (khong T)", P, inst)
    print()
    for tname in args.teachers.split(","):
        feats = TEACHERS[tname]
        c = FACE + cols(feats)
        P, inst = teacher_loso(bags, n, c)
        show(f"{tname} (teacher, mat+)", P, inst)
        for a in map(float, args.alphas.split(",")):
            P, inst = run(bags, n, c, a)
            show(f"  student <- {tname} a={a}", P, inst)
        print()


if __name__ == "__main__":
    main()
