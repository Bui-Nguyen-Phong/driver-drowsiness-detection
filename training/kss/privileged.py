"""Đặc trưng "chỉ có lúc train" cho teacher: EOG, EEG, PVT theo cửa sổ thời gian.

Gốc thời gian = lúc bắt đầu PVT (giống features.py). EDF bắt đầu cùng giây với PVT
(lệch < 1 s, đã kiểm tra), không đáng kể với cửa sổ 60 s.

Kết quả được cache ở features/priv_<SUBJECT-TEST>.npz cho mọi cửa sổ [a, a + WIN) với
a = 0, STRIDE, 2*STRIDE, ...
"""
import datetime as dt
import os

import numpy as np
import pyedflib
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

from features import DROZY, FEAT_DIR, SESSIONS

FS = 512
EEG_CH = ["Fz", "Cz", "C3", "C4", "Pz"]
EOG_FEATURES = ["eog_blink_rate", "eog_blink_dur_mean", "eog_blink_dur_p90", "eog_blink_amp",
                "eog_long_blink", "eog_sem"]
EEG_FEATURES = ["eeg_theta", "eeg_alpha", "eeg_beta", "eeg_log_ab", "eeg_log_tab"]
PVT_FEATURES = ["pvt_rt_mean", "pvt_speed", "pvt_lapses"]
PRIV_FEATURES = EOG_FEATURES + EEG_FEATURES + PVT_FEATURES


def _T(s):
    return dt.datetime.strptime(s.strip(), "%Y-%m-%d_%H.%M.%S.%f")


def _blinks(eogv):
    """Phát hiện chớp mắt trên EOG dọc: lọc 0.5-15 Hz, đỉnh nổi bật > 5 x độ lệch chuẩn ước lượng bằng MAD.
    Chiều của chớp mắt (dương/âm) chọn theo phía có đuôi dài hơn."""
    x = sosfiltfilt(butter(2, [0.5, 15], "bandpass", fs=FS, output="sos"), eogv)
    med = np.median(x)
    if np.percentile(x, 99.5) - med < med - np.percentile(x, 0.5):
        x = -x
    sigma = 1.4826 * np.median(np.abs(x - np.median(x)))
    pk, prop = find_peaks(x, prominence=5 * sigma, distance=int(0.15 * FS), width=(0.03 * FS, 1.5 * FS),
                          rel_height=0.5)
    return pk / FS, prop["widths"] / FS, prop["prominences"]


def session_priv(name, win=60.0, stride=30.0):
    cache = f"{FEAT_DIR}/priv_{name}_{int(win)}_{int(stride)}.npz"
    if os.path.exists(cache):
        d = np.load(cache)
        return d["edges"], d["F"]
    f = pyedflib.EdfReader(f"{DROZY}/psg/{name}.edf")
    lab = f.getSignalLabels()
    sig = {c: f.readSignal(lab.index(c)) for c in EEG_CH + ["EOG-V", "EOG-H"]}
    start = f.getStartdatetime()
    f.close()

    L = open(f"{DROZY}/pvt-rt/{name}.csv").read().strip().split("\n")
    t0 = _T(L[0])
    shift = (t0 - start).total_seconds()            # t_pvt = t_edf - shift
    ev = [(_T(a), _T(b)) for a, b in (l.split(";") for l in L[1:])]
    pt = np.array([(a - t0).total_seconds() for a, _ in ev])
    rt = np.array([(b - a).total_seconds() * 1000 for a, b in ev])

    bt, bw, bp = _blinks(sig["EOG-V"])
    bt = bt - shift
    eogh = sosfiltfilt(butter(2, [0.1, 0.6], "bandpass", fs=FS, output="sos"), sig["EOG-H"])
    eeg = np.array([sig[c] for c in EEG_CH])

    edges, rows = [], []
    for a in np.arange(0, 600 - win + 1e-6, stride):
        b = a + win
        i0, i1 = int((a + shift) * FS), int((b + shift) * FS)
        mb = (bt >= a) & (bt < b)
        w, p = bw[mb], bp[mb]
        fr, P = welch(eeg[:, max(i0, 0):i1], FS, nperseg=2 * FS)
        P = P.mean(0)
        band = lambda lo, hi: P[(fr >= lo) & (fr < hi)].sum()
        tot = band(1, 30)
        th, al, be = band(4, 8) / tot, band(8, 13) / tot, band(13, 30) / tot
        mp = (pt >= a) & (pt < b)
        r = rt[mp]
        rows.append([
            mb.sum() / (win / 60), w.mean() if len(w) else 0.0, np.percentile(w, 90) if len(w) else 0.0,
            np.median(p) if len(p) else 0.0, np.mean(w > 0.4) if len(w) else 0.0,
            np.log(np.var(eogh[max(i0, 0):i1]) + 1e-9),
            th, al, be, np.log(al / be), np.log((th + al) / be),
            r.mean() if len(r) else np.nan, np.mean(1000 / r) if len(r) else np.nan,
            (r > 500).sum() if len(r) else np.nan,
        ])
        edges.append((a, b))
    F = np.array(rows, float)
    for j in range(F.shape[1]):                      # cửa sổ không có kích thích PVT: lấy trung bình phiên
        F[np.isnan(F[:, j]), j] = np.nanmean(F[:, j])
    np.savez(cache, edges=np.array(edges), F=F)
    return np.array(edges), F


if __name__ == "__main__":
    for s, t in SESSIONS:
        e, F = session_priv(f"{s}-{t}")
        print(f"{s}-{t}", " ".join(f"{k}={v:.2f}" for k, v in zip(PRIV_FEATURES, F.mean(0))), flush=True)
