"""Bước 0: mô phỏng pipeline trên ESP (YuNet -> PFLD -> open_closed_eye) trên video DROZY.

Lấy mẫu theo thời gian ở SAMPLE_HZ (mặc định 12 Hz, gần tốc độ PFLD trên ESP), bất kể video
15 hay 30 fps, để đặc trưng không phụ thuộc fps. Detector chạy mỗi DET_EVERY mẫu (ESP: ~5 lần/s)
và dùng lại box ở giữa, giống firmware.

Tiền xử lý khớp main/face_pipeline.cpp:
  - PFLD: box vuông nới x1.2, resize 112x112, RGB, x/255; output (x,y) chuẩn hoá [0,1] theo crop.
  - Mắt: crop vuông xoay theo 2 khoé mắt, cạnh = 2 x độ rộng mắt, 32x32 bilinear, gray,
    (g-127)/255 nhân 3 kênh; logits[0] = nhắm, [1] = mở.

Output: features/<SUBJECT-TEST>.npz, một dòng cho mỗi mẫu.
    python extract.py            # cả 36 phiên, chạy song song
    python extract.py 1-2 4-2    # chỉ vài phiên
"""
import datetime as dt
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import onnxruntime as ort

DROZY = os.path.expanduser(os.environ.get("DROZY", "~/Downloads/DROZY"))
EYE_ONNX = os.path.expanduser(os.environ.get(
    "EYE_ONNX", "~/Documents/open_close_eye/models/open_closed_eye_logits.onnx"))
PFLD_ONNX = f"{DROZY}/models/pfld_pruned16.onnx"      # = models/pfld.espdl của firmware
YUNET_ONNX = f"{DROZY}/models/face_detection_yunet_2023mar.onnx"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "features")

SAMPLE_HZ = 12.0
DET_EVERY = 2            # 12 Hz / 2 = 6 Hz detector
FACE_EXPAND = 1.2
EYE_CROP_SCALE = 2.0
YUNET_SIZE = 640         # model 2023mar có input cố định 640x640: pad frame 512x424 vào

MISSING = {"9-1", "10-2", "12-2", "12-3", "13-3", "7-1"}
SESSIONS = [f"{s}-{t}" for s in range(1, 15) for t in range(1, 4) if f"{s}-{t}" not in MISSING]


def ts_to_dt(r):
    return dt.datetime(*map(int, r[:6]), int(r[6]) * 1000)


def pvt_t0(name):
    head = open(f"{DROZY}/pvt-rt/{name}.csv").readline().strip()
    return dt.datetime.strptime(head, "%Y-%m-%d_%H.%M.%S.%f")


def make_crop(box, w, h):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * FACE_EXPAND
    return (max(0, round(cx - side / 2)), max(0, round(cy - side / 2)),
            min(w, round(cx + side / 2)), min(h, round(cy + side / 2)))


def eye_crop(gray, pts, eye):
    """Giống eye_cls_run(): crop vuông xoay, sampling tâm pixel kiểu cv2, bilinear, replicate biên."""
    first = 42 if eye else 36
    c = pts[first:first + 6].mean(0)
    d = pts[first + 3] - pts[first]
    w = float(np.hypot(*d))
    if w < 4:
        return None
    if d[0] < 0:
        d = -d
    u = d / w
    v = np.array([-u[1], u[0]])
    side = w * EYE_CROP_SCALE
    k = (np.arange(32) + 0.5) * side / 32 - side / 2
    ox, oy = np.meshgrid(k, k)
    mx = (c[0] + ox * u[0] + oy * v[0] - 0.5).astype(np.float32)
    my = (c[1] + ox * u[1] + oy * v[1] - 0.5).astype(np.float32)
    # remap coi pixel i nằm ở toạ độ i, đúng như x0 = floor(sx) trong firmware
    g = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    g = np.clip(np.round(g), 0, 255).astype(np.float32)
    x = (g - 127.0) / 255.0
    return np.repeat(x[None, None], 3, axis=1)


def aspect6(p, o):
    w = np.hypot(*(p[o] - p[o + 3]))
    return (np.hypot(*(p[o + 1] - p[o + 5])) + np.hypot(*(p[o + 2] - p[o + 4]))) / (2 * w) if w > 1 else np.nan


def aspect8(p, o):
    w = np.hypot(*(p[o] - p[o + 4]))
    return sum(np.hypot(*(p[o + i] - p[o + 8 - i])) for i in (1, 2, 3)) / (3 * w) if w > 1 else np.nan


def kinect_ear(a):
    p = a.reshape(-1, 68, 2)

    def e(o):
        v = np.linalg.norm(p[:, o + 1] - p[:, o + 5], axis=1) + np.linalg.norm(p[:, o + 2] - p[:, o + 4], axis=1)
        return v / (2 * np.linalg.norm(p[:, o] - p[:, o + 3], axis=1) + 1e-6)
    return (e(36) + e(42)) / 2


def process(name):
    os.makedirs(OUT, exist_ok=True)
    out_path = f"{OUT}/{name}.npz"
    if os.path.exists(out_path):
        return name, "skip"
    cv2.setNumThreads(1)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    pfld = ort.InferenceSession(PFLD_ONNX, so, providers=["CPUExecutionProvider"])
    eye = ort.InferenceSession(EYE_ONNX, so, providers=["CPUExecutionProvider"])
    det = cv2.FaceDetectorYN.create(YUNET_ONNX, "", (YUNET_SIZE, YUNET_SIZE), 0.6, 0.3, 50)

    ts = np.loadtxt(f"{DROZY}/timestamps/{name}.txt")
    t0 = pvt_t0(name)
    ft = np.array([(ts_to_dt(r) - t0).total_seconds() for r in ts])     # giây, gốc = lúc bắt đầu PVT
    kin = kinect_ear(np.loadtxt(f"{DROZY}/annotations-auto/{name}-s2.txt"))

    grid = np.arange(max(ft[0], 0.0), ft[-1], 1.0 / SAMPLE_HZ)
    want = np.unique(np.searchsorted(ft, grid).clip(0, len(ft) - 1))     # frame đầu tiên >= mỗi tick
    want_set = set(want.tolist())

    cols = {k: [] for k in ("t", "frame", "det_run", "face", "score", "box", "pts",
                            "p_closed_l", "p_closed_r", "ear_pfld", "mar_pfld", "ear_kinect")}
    cap = cv2.VideoCapture(f"{DROZY}/videos_i8/{name}.mp4")
    box, score, n_sample, idx = None, 0.0, 0, -1
    canvas = np.zeros((YUNET_SIZE, YUNET_SIZE, 3), np.uint8)
    while True:
        ok = cap.grab()
        if not ok:
            break
        idx += 1
        if idx not in want_set:
            continue
        _, frame = cap.retrieve()
        h, w = frame.shape[:2]
        gray = frame[:, :, 0]

        det_run = n_sample % DET_EVERY == 0
        if det_run:
            canvas[:] = 0
            canvas[:h, :w] = frame
            _, faces = det.detect(canvas)
            if faces is not None and len(faces):
                f = max(faces, key=lambda r: r[2] * r[3])        # mặt lớn nhất, như firmware
                box = (f[0], f[1], f[0] + f[2], f[1] + f[3])
                score = float(f[14])
            else:
                box, score = None, 0.0
        n_sample += 1

        row = dict(t=ft[idx], frame=idx, det_run=det_run, face=box is not None, score=score,
                   box=np.full(4, np.nan), pts=np.full((68, 2), np.nan),
                   p_closed_l=np.nan, p_closed_r=np.nan, ear_pfld=np.nan, mar_pfld=np.nan,
                   ear_kinect=kin[idx] if idx < len(kin) else np.nan)
        if box is not None:
            x1, y1, x2, y2 = make_crop(box, w, h)
            if x2 - x1 > 8 and y2 - y1 > 8:
                crop = cv2.resize(frame[y1:y2, x1:x2], (112, 112), interpolation=cv2.INTER_LINEAR)
                x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                o = pfld.run(None, {"input": x.transpose(2, 0, 1)[None]})[0].reshape(68, 2)
                pts = o * [x2 - x1, y2 - y1] + [x1, y1]
                row["box"] = np.array(box, float)
                row["pts"] = pts
                row["ear_pfld"] = (aspect6(pts, 36) + aspect6(pts, 42)) / 2
                row["mar_pfld"] = aspect8(pts, 60)
                for e, key in ((0, "p_closed_l"), (1, "p_closed_r")):
                    inp = eye_crop(gray, pts, e)
                    if inp is not None:
                        lg = eye.run(None, {"input": inp})[0].reshape(2)
                        row[key] = float(1 / (1 + np.exp(lg[1] - lg[0])))
        for k in cols:
            cols[k].append(row[k])

    np.savez_compressed(out_path, **{k: np.array(v) for k, v in cols.items()},
                        sample_hz=SAMPLE_HZ, n_video_frames=idx + 1)
    return name, f"{n_sample} mẫu, có mặt {np.mean(cols['face']) * 100:.1f}%"


if __name__ == "__main__":
    names = sys.argv[1:] or SESSIONS
    with Pool(min(len(names), max(1, os.cpu_count() - 1))) as pool:
        for name, msg in pool.imap_unordered(process, names):
            print(name, msg, flush=True)
