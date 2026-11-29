"""Đặc trưng theo cửa sổ thời gian từ output của extract.py.

Chỉ dùng những gì ESP tính được: P(nhắm) của model mắt, landmark PFLD (EAR/MAR/tư thế đầu thô),
box mặt. Tất cả tính theo GIÂY, không theo số frame, để không phụ thuộc fps của video.
Có thêm bộ đặc trưng 'kinect' (cùng công thức nhưng lấy "nhắm" từ EAR của landmark Kinect)
chỉ để so sánh: ESP không có tín hiệu này.
"""
import datetime as dt
import os

import numpy as np

DROZY = os.path.expanduser(os.environ.get("DROZY", "~/Downloads/DROZY"))
HERE = os.path.dirname(os.path.abspath(__file__))
FEAT_DIR = os.path.join(HERE, "features")
MISSING = {"9-1", "10-2", "12-2", "12-3", "13-3", "7-1"}
SESSIONS = [(s, t) for s in range(1, 15) for t in range(1, 4) if f"{s}-{t}" not in MISSING]

EYE_CLOSED_P, EYE_OPEN_P = 0.60, 0.40     # hysteresis như firmware
EMA = 0.5                                  # METRIC_SMOOTHING của firmware
LONG_CLOSURE_S = 0.5
NOD_DELTA = 0.10                           # gật: pitch vượt trung vị cửa sổ + 0.10 (theo khoảng cách 2 mắt)
# Nhóm đặc trưng (chọn bằng train.py --features)
# Tín hiệu nhắm mắt (model mắt) KHÔNG dùng cho model KSS: nhắm mắt đã có cảnh báo riêng, model KSS phải
# phát hiện buồn ngủ TRƯỚC khi người lái nhắm mắt. Nhóm này chỉ còn để so sánh (--features eye / with_eye).
# EAR từ PFLD cũng không dùng (landmark mắt của PFLD không đủ chính xác).
EYE_FEATURES = ["perclos", "p_mean", "blink_rate", "blink_dur_mean", "blink_dur_p90", "long_closure"]
MOUTH_FEATURES = ["mar_p95", "yawn_frac"]
HEAD_FEATURES = ["pitch_mean", "pitch_std", "nod_rate", "yaw_mean", "yaw_std", "roll_std", "motion", "scale_std"]
BROW_FEATURES = ["brow_mean", "brow_std", "brow_p95"]
STUDENT_FEATURES = MOUTH_FEATURES + HEAD_FEATURES + BROW_FEATURES          # 13 đặc trưng của model trên ESP
DEVICE_FEATURES = STUDENT_FEATURES + EYE_FEATURES                          # mọi cột được tính
# Bỏ các đặc trưng "mức tuyệt đối" (phụ thuộc vị trí camera / tư thế ngồi), chỉ giữ dao động và sự kiện
LEVEL_FEATURES = {"pitch_mean", "yaw_mean", "brow_mean"}
FEATURE_SETS = {
    "all": STUDENT_FEATURES,
    "dynamic": [k for k in STUDENT_FEATURES if k not in LEVEL_FEATURES],
    "head": HEAD_FEATURES,
    "brow": BROW_FEATURES,
    "head_brow": HEAD_FEATURES + BROW_FEATURES,
    "mouth+head": MOUTH_FEATURES + HEAD_FEATURES,
    "mouth+brow": MOUTH_FEATURES + BROW_FEATURES,
    # chỉ để so sánh, KHÔNG dùng cho model trên ESP:
    "eye": EYE_FEATURES,
    "with_eye": STUDENT_FEATURES + EYE_FEATURES,
}


def kss_table():
    return np.loadtxt(f"{DROZY}/KSS.txt", dtype=int)


def ema(x, a=EMA):
    y = np.empty_like(x)
    prev = np.nan
    for i, v in enumerate(x):
        if np.isnan(v):
            y[i] = prev
            continue
        prev = v if np.isnan(prev) else a * v + (1 - a) * prev
        y[i] = prev
    return y


def hysteresis(p, hi=EYE_CLOSED_P, lo=EYE_OPEN_P):
    out = np.zeros(len(p), bool)
    state = False
    for i, v in enumerate(p):
        if not np.isnan(v):
            state = v > hi if not state else v > lo
        out[i] = state
    return out


def episodes(closed, t):
    """Danh sách độ dài (giây) các đoạn nhắm liên tục."""
    d = np.diff(np.r_[0, closed.astype(int), 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]      # e = chỉ số đầu tiên sau đoạn nhắm
    dt_ = np.median(np.diff(t)) if len(t) > 1 else 1 / 12
    return np.array([t[b - 1] - t[a] + dt_ for a, b in zip(s, e)]), s


def session_series(name, source="device"):
    d = np.load(f"{FEAT_DIR}/{name}.npz")
    t = d["t"]
    pts = d["pts"]
    if source == "device":
        p = np.nanmean(np.c_[d["p_closed_l"], d["p_closed_r"]], 1)
        closed = hysteresis(ema(p))
    else:   # kinect: "nhắm" khi EAR Kinect < 60 % P90 của phiên (chỉ để so sánh)
        ek = d["ear_kinect"]
        p = (ek < np.nanpercentile(ek, 90) * 0.6).astype(float)
        closed = p > 0.5
    eyes_c = (pts[:, 36:48].mean(1))
    iod = np.linalg.norm(pts[:, 36:42].mean(1) - pts[:, 42:48].mean(1), axis=1)
    pitch = (pts[:, 30, 1] - eyes_c[:, 1]) / iod           # mũi thấp xuống so với mắt khi cúi đầu
    yaw = (pts[:, 30, 0] - eyes_c[:, 0]) / iod             # mũi lệch trái/phải khi quay đầu
    eye_l, eye_r = pts[:, 36:42].mean(1), pts[:, 42:48].mean(1)
    roll = np.degrees(np.arctan2(eye_r[:, 1] - eye_l[:, 1], eye_r[:, 0] - eye_l[:, 0]))   # nghiêng đầu
    # nhướn mày: khoảng cách dọc từ lông mày (17-21 / 22-26) xuống tâm mắt, chia khoảng cách 2 mắt
    brow = ((eye_l[:, 1] - pts[:, 17:22, 1].mean(1)) + (eye_r[:, 1] - pts[:, 22:27, 1].mean(1))) / (2 * iod)
    box = d["box"]
    bw = np.maximum(box[:, 2] - box[:, 0], 1)
    ctr = np.c_[(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2] / bw[:, None]
    valid = d["face"] & ~np.isnan(pts[:, 30, 0])          # có mặt + có landmark (không phụ thuộc model mắt)
    return dict(t=t, p=p, closed=closed & valid, valid=valid, mar=ema(d["mar_pfld"]),
                pitch=ema(pitch), yaw=ema(yaw), roll=ema(roll), brow=ema(brow), ctr=ctr, scale=bw)


def window_features(S, a, b, mar_base):
    m = (S["t"] >= a) & (S["t"] < b)
    t = S["t"][m]
    v = S["valid"][m]
    if v.mean() < 0.5 or len(t) < 10:
        return None
    c = S["closed"][m]
    dur, _ = episodes(c, t)
    minutes = (b - a) / 60
    mar = S["mar"][m][v]
    pitch = S["pitch"][m][v]
    ctr = S["ctr"][m][v]
    yaw, roll, brow, scale = (S[k][m][v] for k in ("yaw", "roll", "brow", "scale"))
    nod = hysteresis(pitch, np.nanmedian(pitch) + NOD_DELTA, np.nanmedian(pitch) + NOD_DELTA / 2)
    return dict(
        nod_rate=np.sum(np.diff(nod.astype(int)) == 1) / minutes,
        yaw_mean=np.nanmean(np.abs(yaw)),
        yaw_std=np.nanstd(yaw),
        roll_std=np.nanstd(roll),
        scale_std=np.nanstd(scale) / np.nanmean(scale),
        brow_mean=np.nanmean(brow),
        brow_std=np.nanstd(brow),
        brow_p95=np.nanpercentile(brow, 95) - np.nanmedian(brow),
        valid=v.mean(),
        perclos=c[v].mean(),
        p_mean=np.nanmean(S["p"][m][v]),
        blink_rate=len(dur) / minutes,
        blink_dur_mean=dur.mean() if len(dur) else 0.0,
        blink_dur_p90=np.percentile(dur, 90) if len(dur) else 0.0,
        long_closure=dur[dur > LONG_CLOSURE_S].sum() / (b - a),
        mar_p95=np.nanpercentile(mar, 95),
        yawn_frac=np.mean(mar > mar_base + 0.15),
        pitch_mean=np.nanmean(pitch),
        pitch_std=np.nanstd(pitch),
        motion=np.nanmean(np.linalg.norm(np.diff(ctr, axis=0), axis=1)) if len(ctr) > 2 else 0.0,
    )


def pvt_windows(name, edges):
    """Thời gian phản xạ trung bình và số lần chậm (>500 ms) trong từng cửa sổ (chỉ để kiểm chứng)."""
    T = lambda s: dt.datetime.strptime(s.strip(), "%Y-%m-%d_%H.%M.%S.%f")
    L = open(f"{DROZY}/pvt-rt/{name}.csv").read().strip().split("\n")
    t0 = T(L[0])
    ev = [(T(x), T(y)) for x, y in (l.split(";") for l in L[1:])]
    pt = np.array([(x - t0).total_seconds() for x, _ in ev])
    rt = np.array([(y - x).total_seconds() * 1000 for x, y in ev])
    out = []
    for a, b in edges:
        m = (pt >= a) & (pt < b)
        out.append((rt[m].mean() if m.any() else np.nan, (rt[m] > 500).sum() if m.any() else np.nan))
    return np.array(out)


def build(win_s=60.0, stride_s=30.0, source="device"):
    """Trả về list các phiên: dict(subject, test, kss, X[n_win, F], pvt[n_win, 2])."""
    K = kss_table()
    bags = []
    for s, t in SESSIONS:
        name = f"{s}-{t}"
        S = session_series(name, source)
        mar_base = np.nanmedian(S["mar"][S["valid"]][: int(12 * 60)])   # MAR "ngậm miệng" ~ phút đầu
        edges = [(a, a + win_s) for a in np.arange(0, 600 - win_s + 1e-6, stride_s)]
        rows, keep = [], []
        for e in edges:
            f = window_features(S, *e, mar_base)
            if f is not None:
                rows.append([f[k] for k in DEVICE_FEATURES])
                keep.append(e)
        bags.append(dict(subject=s, test=t, kss=int(K[s - 1, t - 1]), X=np.array(rows, float),
                         edges=np.array(keep), pvt=pvt_windows(name, keep)))
    return bags
