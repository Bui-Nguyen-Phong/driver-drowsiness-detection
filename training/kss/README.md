# Ước lượng mức buồn ngủ (KSS) từ khuôn mặt — tổng quan

Mục tiêu: bổ sung cho firmware (đang có cảnh báo **nhắm mắt** và **ngáp**) một model ước lượng
**mức buồn ngủ hiện tại** theo 2–3 mức, chỉ dùng camera, để cảnh báo sớm trước khi người dùng
nhắm mắt hay ngủ gật. Model được train và đánh giá trên bộ DROZY, với đặc trưng tính bằng **đúng
các model chạy trên ESP** (mô phỏng bằng Python).

Kết quả chính (14 người, đánh giá leave-one-subject-out):

| Bài toán | Đoán bừa | Model tốt nhất (logistic, 22 đặc trưng, calibration cá nhân) |
|---|---|---|
| 2 mức: KSS ≤ 5 / ≥ 6 | 0.50 | **0.87** độ chính xác cân bằng (p = 0.01 theo kiểm định hoán vị) |
| 3 mức: ≤ 4 / 5–7 / 8–9 | 0.33 | **0.65** |

---

## 1. Bộ dữ liệu DROZY

Vị trí: `~/Downloads/DROZY` (đổi bằng biến môi trường `DROZY=...`).

### 1.1 Thiết kế thí nghiệm

- 14 người, mỗi người làm 3 bài test, mỗi bài là **PVT 10 phút** (bấm chuột khi có kích thích
  trên màn hình).
- Người tham gia thức liên tục ~30 giờ. Lần đo 1 vào buổi sáng (~10h), lần 2 vào ban đêm (~3h30), lần 3 trưa
  hôm sau (~12h). Các lần đo cách nhau ~8 giờ.
- Bị thiếu 6 phiên (9-1, 10-2, 12-2, 12-3, 13-3, 7-1 chưa từng ghi) → **36 phiên dùng được**.

### 1.2 Thành phần

| Thư mục / file | Nội dung | Có trên ESP? | Dùng trong pipeline |
|---|---|---|---|
| `KSS.txt` | **1 điểm KSS (1–9) cho mỗi phiên**, tự đánh giá | — | **Nhãn** |
| `videos_i8/*.mp4` | Video hồng ngoại gần (NIR) 512×424, 8 bit. 30 fps, riêng lần 2–3 của người 1–8 là 15 fps | ✓ (camera OV5647 NoIR cũng là NIR) | **Đầu vào chính** |
| `timestamps/*.txt` | Thời điểm từng frame | — | Đồng bộ video với PVT, lấy mẫu theo thời gian |
| `annotations-auto/*-s2.txt` | 68 landmark 2D cho từng frame (Kinect, chất lượng cao) | ✗ | Chỉ làm **tham chiếu** (ước lượng trần) |
| `annotations-auto/*-s3.txt` | 68 landmark 3D | ✗ | Chưa dùng |
| `annotations-manual/` | Landmark gán tay (ít frame) | ✗ | Chưa dùng |
| `psg/*.edf` | 512 Hz: EEG (Fz, Cz, C3, C4, Pz), EOG-V/H, EMG, ECG, tín hiệu đồng bộ camera và PVT | ✗ | Đã phân tích, chưa dùng để train |
| `pvt-rt/*.csv` | ~90–100 lần phản xạ / phiên (thời điểm kích thích + thời điểm bấm) | ✗ | **Kiểm chứng độc lập** theo cửa sổ |
| `interpIndices/` | Chỉ số nội suy frame về lưới 30 fps | — | Không cần (đã lấy mẫu theo timestamp) |
| `kinect-intrinsics.yaml` | Thông số nội camera Kinect | — | Chưa dùng |
| `models/` | YuNet, PFLD (onnx/espdl) do mình thêm vào | — | Dùng cho mô phỏng |

Phân bố KSS trên 36 phiên (giá trị 1→9): `0 4 7 4 1 5 8 5 2`.

### 1.3 Dữ liệu nào hữu ích (phân tích ban đầu, tương quan Spearman với KSS)

| Tín hiệu (tính trên cả phiên) | Thô | Sau khi trừ trung bình của từng người |
|---|---|---|
| Thời gian phản xạ PVT trung vị | 0.56 | **0.80** |
| Số lần phản xạ chậm > 500 ms | 0.62 | 0.72 |
| PERCLOS (từ landmark Kinect) | 0.38 | **0.77** |
| EEG α/β | 0.37 | 0.35 |
| EEG (θ+α)/β | 0.25 (không có ý nghĩa) | 0.17 (không có ý nghĩa) |

Kết luận rút ra:
1. **Khác biệt giữa người với người lớn hơn khác biệt giữa tỉnh và buồn ngủ** → bắt buộc phải
   có calibration theo người.
2. EEG tính thô trên cả phiên **yếu hơn tín hiệu mắt**. Nếu dùng EEG làm "teacher" thì teacher
   còn kém hơn chính student. Vì vậy hướng teacher-student với EEG đã bị gác lại.
3. PVT là nhãn khách quan theo từng phút → dùng để **kiểm chứng**, không dùng để train (phương án C).

### 1.4 Giới hạn của dữ liệu

- **Chỉ có 36 nhãn KSS**, mỗi phiên 10 phút chỉ 1 nhãn → chỉ nên phân loại 2–3 mức.
- **Không dự báo trước được.** Quá trình từ tỉnh sang buồn ngủ diễn ra trong 8 giờ giữa
  các lần đo, không được ghi lại. Trong một phiên, nửa đầu và nửa sau gần như giống nhau
  (ρ = 0.94 với thời gian phản xạ), nên "dự báo" chỉ học được rằng "tương lai = hiện tại".
- **Lẫn fps với nhãn.** Lần 2–3 của người 1–8 quay ở 15 fps, lần 1 ở 30 fps, và KSS tăng theo
  lần đo → mọi đặc trưng phải tính theo **giây**, lấy mẫu cố định theo thời gian.
- **Lẫn quy trình với nhãn.** Chỉ cần biết "lần đo thứ mấy" đã đoán được 0.82 (nhị phân).
  Model phải được kiểm tra xem có thật sự nhìn mặt hay không (mục 5.3).
- Mặt trong video nhỏ (rộng ~60 px), nhỏ hơn nhiều so với trên OV5647 800×800.

---

## 2. Ý tưởng bài toán

> **Phân loại trạng thái buồn ngủ hiện tại (2–3 mức, tương ứng KSS) từ hành vi khuôn mặt trong
> ~1 phút gần nhất, có calibration theo người, để cảnh báo sớm.**

```
Tỉnh ──► Mệt dần ──► Rất buồn ngủ ──► Nhắm mắt / ngủ gật
         ▲                             ▲
         model KSS (mới)               cảnh báo hiện tại (nhắm ≥ 0.8 s, ngáp ≥ 1.5 s)
         chớp chậm, đầu dao động,
         nhướn mày, gật đầu...
```

Cảnh báo hiện tại **phản ứng** khi sự việc đã xảy ra. Model KSS **phát hiện sớm** trạng thái mệt
khi mắt vẫn còn mở. Đây là ước lượng trạng thái hiện tại chứ không phải dự báo theo thời gian.

### Các phương án đã cân nhắc

| Phương án | Mô tả | Quyết định |
|---|---|---|
| Teacher (EEG/EOG/PVT + mặt) → student (chỉ mặt) | Distillation với thông tin chỉ có lúc train | Đã thử (mục 4.5): teacher không giỏi hơn student, không cải thiện |
| A. Nhãn theo cửa sổ từ PVT/EOG | Chia lại KSS của phiên theo phản xạ từng phút | Khả thi, để sau |
| Nhãn theo cửa sổ từ EAR | Gán KSS cho từng cửa sổ dựa vào EAR | **Loại**: rò rỉ nhãn (model học lại quy tắc gán nhãn) |
| **C. Giữ nhãn KSS theo phiên** | Model nhìn mọi cửa sổ của phiên, gộp lại để đoán KSS | **Đang dùng** |

---

## 3. Pipeline

```
video DROZY ──► [extract.py] mô phỏng ESP ở 12 Hz ──► features/<phiên>.npz (từng mẫu)
                                                           │
                       [features.py] cửa sổ 60 s, trượt 30 s, 22 đặc trưng
                                                           │
                       calibration theo người (trừ baseline 2 phút lúc tỉnh)
                                                           │
           [train.py] logistic (trung bình cửa sổ) / MIL, đánh giá leave-one-subject-out
```

### 3.1 Mô phỏng phần cứng — `extract.py`

Chạy đúng chuỗi model của firmware trên từng video:

| Bước | Model | Tiền xử lý (khớp `main/face_pipeline.cpp`) |
|---|---|---|
| Phát hiện mặt | `face_detection_yunet_2023mar.onnx` (pad 640×640), mặt lớn nhất | Chạy 6 Hz, dùng lại box ở giữa (ESP ~5 Hz) |
| Landmark | `pfld_pruned16.onnx` (= `models/pfld.espdl`, đã đối chiếu checksum), 68 điểm | Box vuông × 1.2, resize 112×112, RGB/255 |
| Mắt mở/nhắm | `open_closed_eye_logits.onnx` | Crop vuông xoay theo 2 khoé mắt, cạnh = 2 × độ rộng mắt, 32×32 gray, (g−127)/255; logit[0] = nhắm |

- Lấy mẫu **12 Hz theo timestamp**, không phụ thuộc video 15 hay 30 fps.
- Tỉ lệ có mặt: 99–100% số mẫu.
- Kiểm tra nhanh trên 2 phiên: P(nhắm) > 0.5 khớp với "nhắm" theo landmark Kinect với precision ~0.9.
  EAR từ PFLD tương quan ρ ≈ 0.7 với EAR từ Kinect.
- Thời gian chạy: ~3 phút/phiên, 7 tiến trình song song → ~20 phút cho 36 phiên.

### 3.2 Input của model — 22 đặc trưng cho mỗi cửa sổ 60 s

Tất cả tính từ output của 3 model trên, **tính được trên ESP**:

| Nhóm | Đặc trưng | Ý nghĩa |
|---|---|---|
| Mắt (model mắt) | `valid` | Tỉ lệ mẫu có mặt + mắt hợp lệ |
| | `perclos` | Tỉ lệ thời gian nhắm (P(nhắm) qua EMA 0.5, ngưỡng trễ 0.6/0.4 như firmware) |
| | `p_mean` | P(nhắm) trung bình (PERCLOS "mềm") |
| | `blink_rate` | Số lần nhắm mỗi phút |
| | `blink_dur_mean`, `blink_dur_p90` | Độ dài một lần nhắm (giây) |
| | `long_closure` | Tỉ lệ thời gian nằm trong các lần nhắm > 0.5 s |
| Mắt (landmark) | `ear_med`, `ear_std` | EAR từ PFLD |
| Miệng | `mar_p95`, `yawn_frac` | MAR cao, tỉ lệ thời gian MAR > baseline + 0.15 |
| Đầu | `pitch_mean`, `pitch_std` | Cúi/ngửa: (mũi − tâm mắt) theo trục dọc / khoảng cách 2 mắt |
| | `nod_rate` | Số lần gật mỗi phút (pitch vượt trung vị + 0.1) |
| | `yaw_mean`, `yaw_std` | Quay trái/phải: mũi lệch ngang so với giữa 2 mắt |
| | `roll_std` | Nghiêng đầu: góc đường nối 2 mắt |
| | `motion` | Dịch chuyển box mặt giữa các mẫu |
| | `scale_std` | Dao động kích thước mặt (ngả tới/lùi) |
| Lông mày | `brow_mean`, `brow_std`, `brow_p95` | Khoảng cách lông mày → mắt / khoảng cách 2 mắt; `p95` bắt các lần nhướn mày |

Các nhóm có thể chọn bằng `--features`:
`eye`, `landmark`, `head_brow`, `eye+mouth`, `eye+head`, `eye+brow`, `v1`, `all`, và `dynamic`
(bỏ 4 đặc trưng mức tuyệt đối `ear_med`, `pitch_mean`, `yaw_mean`, `brow_mean`, vốn phụ thuộc
vị trí camera và tư thế ngồi).

**Calibration cá nhân (`enroll`):** trừ đi trung vị của 3 cửa sổ đầu (khoảng 2 phút đầu) trong phiên
sớm nhất của người đó. Trên ESP, việc này tương ứng một lần **đăng ký ~2 phút khi đang tỉnh**.
Chế độ `raw` không có calibration.

### 3.3 Output

- 2 mức: `0 = tỉnh (KSS ≤ 5)`, `1 = buồn ngủ (KSS ≥ 6)`. Phân bố 16 / 20 phiên.
- 3 mức: `0 = KSS ≤ 4`, `1 = 5–7`, `2 = 8–9`. Phân bố 15 / 14 / 7 phiên.
- Kèm theo là xác suất từng lớp. Có thể đổi ra điểm liên tục bằng `Σ k · P(k)` để vẽ xu hướng.

### 3.4 Hướng training

Nhãn chỉ là KSS của phiên (phương án C). Các model được so sánh:

| Model | Mô tả | Chạy trên ESP |
|---|---|---|
| `majority` | Luôn đoán lớp nhiều nhất của tập train | — |
| `test_index` | "Lần đo 2/3 = buồn ngủ" (**không dùng camera**, chỉ để biết mức dễ của dữ liệu) | — |
| `perclos_thr` | Một ngưỡng PERCLOS trung bình phiên, chọn trên tập train | Rất nhẹ |
| `lr_mean` | Chuẩn hoá z-score → trung bình các cửa sổ trong phiên → hồi quy logistic (C = 0.3, cân bằng lớp). Khi chạy, áp cùng model lên từng cửa sổ | ~23 tham số, vài phép nhân |
| `mil` | Multiple-instance learning: MLP 22→8 cho từng cửa sổ, cộng có trọng số attention lên cấp phiên. Ensemble 5 seed, Adam, 150 epoch | ~250 tham số |

**Đánh giá:**
- **Leave-one-subject-out**: train trên 13 người, test trên người còn lại, lặp 14 lần. Không bao giờ có
  dữ liệu của người đang test trong tập train.
- Các chỉ số:
  - `bal_acc`: độ chính xác cân bằng giữa các lớp;
  - `F1`: macro-F1;
  - `rho_KSS`: Spearman giữa điểm dự đoán và KSS;
  - `rho_trong_nguoi`: như trên, nhưng sau khi trừ trung bình của từng người (có xếp đúng thứ tự 3 lần đo
    của cùng một người không);
  - `rho_cuaso_PVT`: Spearman giữa điểm **từng cửa sổ** và thời gian phản xạ PVT trong cửa sổ đó,
    trong cùng phiên. Đây là kiểm chứng độc lập, vì PVT không được dùng để train.
- `p_perm`: kiểm định hoán vị nhãn (train lại với KSS bị xáo trộn, lặp 100–200 lần).

---

## 4. Kết quả chi tiết

### 4.1 Nhị phân KSS ≤ 5 / ≥ 6, 22 đặc trưng (`--features all`)

| Model | Calibration | bal_acc | F1 | ρ KSS | ρ trong người | ρ cửa sổ–PVT | p_perm |
|---|---|---|---|---|---|---|---|
| majority | — | 0.50 | 0.36 | — | — | — | |
| test_index (không camera) | — | 0.82 | 0.82 | 0.68 | 0.66 | — | |
| perclos_thr | không | 0.61 | 0.61 | 0.25 | 0.20 | — | 0.12 |
| lr_mean | không | 0.72 | 0.72 | 0.44 | 0.57 | 0.26 | 0.04 |
| mil | không | 0.70 | 0.69 | 0.36 | 0.45 | 0.13 | |
| perclos_thr | có | 0.74 | 0.72 | 0.50 | 0.59 | — | 0.005 |
| **lr_mean** | **có** | **0.87** | 0.86 | 0.70 | **0.69** | 0.25 | **0.01** |
| mil | có | 0.88 | 0.89 | 0.72 | 0.68 | 0.19 | |

### 4.2 Ba mức ≤ 4 / 5–7 / 8–9, 22 đặc trưng

| Model | Calibration | bal_acc | F1 | ρ KSS | ρ trong người |
|---|---|---|---|---|---|
| majority | — | 0.27 | 0.17 | — | — |
| test_index (không camera) | — | 0.67 | 0.64 | 0.76 | 0.82 |
| perclos_thr | không / có | 0.44 / 0.50 | 0.45 / 0.50 | 0.30 / 0.43 | 0.14 / 0.40 |
| lr_mean | không / có | 0.58 / **0.65** | 0.58 / 0.66 | 0.41 / **0.72** | 0.60 / 0.65 |
| mil | không / có | 0.56 / 0.60 | 0.56 / 0.61 | 0.42 / 0.56 | 0.55 / 0.57 |

### 4.3 So sánh theo nhóm đặc trưng (nhị phân, `lr_mean`)

| Nhóm | Số đặc trưng | Không calibration | Có calibration | ρ trong người (có calib.) |
|---|---|---|---|---|
| `eye` (chỉ model mắt) | 7 | 0.68 | 0.71 | 0.40 |
| `eye+mouth` | 9 | 0.62 | 0.74 | 0.39 |
| `v1` (bộ đầu tiên) | 14 | 0.62 | 0.79 | 0.56 |
| `eye+head` | 15 | 0.62 | 0.82 | 0.65 |
| `dynamic` (bỏ đặc trưng mức tuyệt đối) | 18 | 0.68 | 0.84 (p = 0.01) | 0.61 |
| `head_brow` (**không dùng model mắt**) | 11 | 0.67 | 0.87 | 0.72 |
| `landmark` (mọi thứ từ PFLD) | 15 | 0.64 | 0.89 | 0.75 |
| `eye+brow` | 10 | 0.72 | 0.90 | 0.61 |
| **`all`** | 22 | 0.72 | **0.87** (p = 0.01) | 0.69 |

Đã thử 8 nhóm. Chọn nhóm cao nhất sau khi nhìn kết quả sẽ lạc quan quá mức. Con số trung thực là
**0.87 của `all`**, bộ đã định sẵn trước khi chạy.

### 4.4 Tham chiếu: tín hiệu "nhắm mắt" từ landmark Kinect (ESP không có)

Cùng pipeline, chỉ thay P(nhắm) của model mắt bằng "EAR Kinect < 60% P90" (bộ `v1`):

| Nhị phân, có calibration | Mắt từ ESP | Mắt từ Kinect |
|---|---|---|
| perclos_thr | 0.74 | 0.81 |
| lr_mean | 0.76 | 0.87 |
| mil | 0.72 | 0.81 |

→ Khoảng **10 điểm %** bị mất do tín hiệu mắt trên ESP kém hơn. Với 22 đặc trưng, phần đầu và mày
đã bù lại được phần lớn khoảng cách này.

### 4.5 Teacher-student (`distill.py`)

**Thiết kế.**
- **Teacher:** logistic trên [22 đặc trưng mặt + đặc trưng chỉ có lúc train], dự đoán KSS của phiên. Áp
  teacher lên từng cửa sổ để có xác suất mềm theo từng phút. Đặc trưng chỉ có lúc train
  ([privileged.py](privileged.py)), tính cho từng cửa sổ 60 s:
  - EOG-V: tốc độ chớp, độ dài chớp trung bình và P90, biên độ, tỉ lệ chớp > 0.4 s;
  - EOG-H: chuyển động mắt chậm (công suất 0.1–0.6 Hz);
  - EEG: θ/α/β tương đối, log α/β, log (θ+α)/β, trung bình 5 kênh;
  - PVT: thời gian phản xạ trung bình, tốc độ 1/RT, số lần chậm.
- **Student:** logistic **theo từng cửa sổ**, chỉ 22 đặc trưng mặt, với nhãn mềm
  `y = α·onehot(KSS phiên) + (1−α)·P_teacher(cửa sổ)`. Điểm của phiên là trung bình các cửa sổ.
  Model trên ESP không đổi (~23 tham số). α = 1 là student không có teacher, dùng làm mốc công bằng.
- **Bỏ 1 người lồng nhau:** nhãn mềm cho người u lấy từ một teacher train **không có** người test s
  và **không có** u.
- Có calibration cá nhân cho mọi đặc trưng.

**Nhị phân** (bal_acc / ρ trong người). `w~PVT` và `w~EOG` là Spearman trong phiên giữa điểm từng cửa sổ
và thời gian phản xạ hoặc độ dài chớp EOG:

| Model | bal_acc | ρ KSS | ρ trong người | w~PVT | w~EOG |
|---|---|---|---|---|---|
| Hiện tại: lr_mean (mặt) | 0.87 | 0.70 | 0.69 | 0.25 | 0.34 |
| Student không teacher (α=1) | 0.87 | 0.72 | 0.70 | 0.21 | 0.22 |
| Teacher T_eog (mặt+EOG) | 0.82 | 0.63 | 0.67 | 0.27 | 0.43 |
| Teacher T_eog_eeg | 0.85 | 0.69 | 0.71 | 0.24 | 0.36 |
| Teacher T_pvt (mặt+PVT) | **0.90** | 0.76 | 0.74 | 0.52* | 0.32 |
| Teacher T_full (mặt+EOG+EEG+PVT) | 0.85 | 0.76 | **0.79** | 0.47* | 0.33 |
| Student ← T_eog, α = 0.7 / 0.5 / 0.3 / 0 | 0.84 / 0.84 / 0.82 / 0.74 | 0.69–0.64 | 0.67–0.63 | 0.24–0.26 | 0.29–0.39* |
| Student ← T_eog_eeg, α = 0.7 / 0.5 / 0.3 / 0 | 0.87 / 0.82 / 0.82 / 0.74 | 0.72–0.68 | 0.70–0.65 | 0.24–0.27 | 0.28–0.37* |
| Student ← T_pvt, α = 0.7 / 0.5 / 0.3 / 0 | 0.87 / 0.84 / 0.84 / 0.84 | 0.72–0.69 | 0.69–0.64 | 0.23–0.24* | 0.28–0.36 |
| Student ← T_full, α = 0.7 / 0.5 / 0.3 / 0 | 0.87 / 0.84 / 0.82 / 0.82 | 0.72–0.69 | 0.69–0.66 | 0.23–0.25* | 0.28–0.37* |

\* không độc lập: teacher đã dùng chính tín hiệu đó.

**Ba mức:**

| Model | bal_acc | ρ KSS | ρ trong người | w~PVT | w~EOG |
|---|---|---|---|---|---|
| Hiện tại: lr_mean (mặt) | 0.65 | 0.72 | 0.65 | 0.26 | 0.37 |
| Student không teacher (α=1) | 0.69 | 0.76 | 0.75 | 0.21 | 0.28 |
| Teacher T_eog / T_eog_eeg / T_pvt / T_full | 0.62 / 0.60 / 0.67 / 0.62 | 0.63–0.79 | 0.63–0.75 | | |
| Student ← T_eog, α = 0.7 / 0.5 / 0.3 / 0 | 0.69 / 0.64 / 0.53 / 0.53 | 0.75–0.65 | 0.73–0.62 | 0.26–0.29 | 0.36–0.40* |
| Student ← T_eog_eeg, α = 0.7 / 0.5 / 0.3 / 0 | 0.69 / 0.67 / 0.62 / 0.53 | 0.77–0.69 | 0.74–0.65 | 0.26–0.30 | 0.34–0.39* |
| Student ← T_pvt, α = 0.7 / 0.5 / 0.3 / 0 | 0.69 / 0.67 / 0.67 / 0.67 | 0.76–0.70 | 0.75–0.67 | 0.25–0.29* | 0.34–0.40 |
| Student ← T_full, α = 0.7 / 0.5 / 0.3 / 0 | **0.74** / 0.62 / 0.62 / 0.55 | 0.77–0.69 | 0.74–0.67 | 0.26–0.29* | 0.34–0.39* |

**Kiểm tra độ ổn định** (đổi mức regularization C của logistic), bal_acc của student không teacher
so với student ← T_full (α=0.7):

| | C = 0.1 | C = 0.3 | C = 1.0 |
|---|---|---|---|
| 2 mức | 0.87 / 0.87 | 0.87 / 0.87 | 0.90 / 0.87 |
| 3 mức | 0.72 / 0.72 | 0.69 / 0.74 | 0.69 / 0.72 |

**Kết luận teacher-student:**
1. **Teacher gần như không giỏi hơn student.** Thêm EOG/EEG làm teacher *kém đi* (0.82–0.85), vì tăng
   số đặc trưng trong khi chỉ có 36 phiên. Chỉ PVT giúp teacher nhích lên (0.90 nhị phân; ρ trong người 0.79 với T_full).
   Teacher không biết nhiều hơn thì không có gì để dạy.
2. **Student không tăng độ chính xác theo phiên.** Tốt nhất là ngang mức hiện tại với α = 0.7; α càng
   nhỏ (nghe teacher nhiều hơn) càng kém. Ô 0.74 (3 mức, T_full) là một trong 16 cấu hình. Khi đổi C, chênh
   lệch dao động từ 0 đến 5 điểm, tương đương ~1–2 phiên, nằm trong mức nhiễu ±8%. **Không phải cải thiện ổn định.**
3. **Tác dụng nhất quán duy nhất là ở mức từng cửa sổ.** Student có teacher bám độ dài chớp mắt
   (đo bằng EOG) tốt hơn student α = 1 (0.22 → 0.28–0.39), kể cả khi teacher chỉ dùng PVT (đây là kiểm chứng
   độc lập). Nhưng model `lr_mean` hiện tại (train trên trung bình phiên) đã đạt mức tương đương (0.34–0.37).
4. **EEG không giúp:** trong cùng phiên, điểm của model và (θ+α)/β tương quan âm nhẹ (−0.1 đến −0.2).
   EEG đo bằng điện cực ở da đầu có nhiều nhiễu do chớp mắt và cơ, nên khó dùng ở mức từng phút.

→ Với DROZY, **giữ model `lr_mean` hiện tại**. Teacher-student chỉ đáng thử lại khi có dữ liệu dài hơn
hoặc nhiều người hơn: khi đó teacher có thể vượt hẳn student, và nhãn theo từng phút mới có ý nghĩa.

---

## 5. Diễn giải và kiểm tra yếu tố gây nhiễu

### 5.1 Những gì đã rõ
1. **Calibration theo người là yếu tố quyết định.** Không có nó, model gần như không vượt được
   mức may mắn (p ≈ 0.04–0.17).
2. **Đầu và lông mày mạnh hơn tín hiệu mắt.** Chỉ đầu + mày được 0.87, chỉ mắt được 0.71.
   Landmark PFLD nhiễu ở từng điểm nhưng vẫn bắt được các thay đổi lớn như tư thế đầu hay mày.
3. **MIL không hơn logistic.** Nhị phân ngang nhau (0.88 so với 0.87), 3 mức kém hơn (0.60 so với 0.65).
   36 phiên quá ít cho attention. → Chọn **logistic trên trung bình cửa sổ**.

### 5.2 Ánh sáng (lần đo 2 vào ban đêm)
- Độ sáng vùng mặt theo lần đo: 93 / 88 / 91 (gần như không đổi).
- Độ sáng không liên quan đến KSS (ρ trong người = 0.01). Model chỉ dùng độ sáng: 0.26.
- Điểm của các model không tương quan với độ sáng (ρ trong người ≈ 0.05–0.10).

→ **Không phải do ánh sáng.**

### 5.3 Lần đo thứ mấy
Trong **cùng một lần đo** (không còn khác biệt về quy trình), điểm của model vẫn tương quan với KSS:

| Bộ đặc trưng | Lần 1 | Lần 2 | Lần 3 |
|---|---|---|---|
| `eye` | 0.21 | 0.62 | 0.48 |
| `head_brow` | 0.26 | 0.73 | 0.68 |
| `all` | 0.36 | 0.72 | 0.82 |

Ghép thêm "lần đo thứ mấy" vào model (bộ `v1`) chỉ tăng 0.76 → 0.79, nghĩa là khuôn mặt và quy trình
phần lớn mang cùng thông tin. Lần 1 có tương quan yếu vì KSS lúc đó ít thay đổi (chủ yếu 2–4).

### 5.4 Vị trí camera và tư thế ngồi
Các đặc trưng mức tuyệt đối (góc cúi trung bình, vị trí mày...) có thể chỉ phản ánh việc camera được đặt khác nhau
giữa các lần đo. Bỏ chúng (`dynamic`) vẫn được 0.84 → phần lớn tín hiệu đến từ **chuyển động**:
đầu dao động, nghiêng, gật, người ngả tới lui, nhướn mày.

### 5.5 Hạn chế còn lại
- 36 phiên: mỗi phiên đoán sai làm thay đổi ~3 điểm %, nên sai số khoảng **±8%**.
- Điểm theo từng cửa sổ chỉ tương quan yếu với PVT (ρ ≈ 0.2–0.26). Model đáng tin ở mức
  trạng thái chung (vài phút), chưa bắt được dao động từng phút.
- Đếm chớp mắt bị lệch (~6–9 lần/phút, người bình thường 15–20). EMA cùng ngưỡng trễ ở 12 Hz làm mất các cái chớp
  ngắn. Firmware hiện tại cũng gặp đúng vấn đề này.
- Domain gap: mặt DROZY nhỏ (~60 px), video Kinect NIR, bài PVT trong phòng thí nghiệm chứ không phải lái xe.
  Bắt buộc phải thử nghiệm thực tế trên thiết bị.

---

## 6. Hướng tiếp theo

1. **Đưa lên firmware:** logistic `all` hoặc `dynamic`. Xuất trọng số và chuẩn hoá ra header C. Trên ESP cần bộ
   đệm vòng 60 s cho P(nhắm), landmark và box; tính đặc trưng mỗi 10–30 s. Cần thêm bước **đăng ký 2 phút**
   lúc tỉnh để lấy baseline. Hiển thị mức buồn ngủ và xu hướng trên web UI.
2. **Cải thiện tín hiệu mắt:** đếm chớp mắt từ P(nhắm) thô (không qua EMA), kiểm chứng bằng EOG-V.
3. ~~Teacher-student / phương án A~~: đã thử (mục 4.5), không cải thiện trên DROZY.
4. **Dữ liệu thêm** (nếu cần dự báo hoặc tổng quát hoá tốt hơn): bản ghi lái mô phỏng dài, có nhãn dày.

---

## 7. Cách chạy

```bash
cd training/kss
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python numpy scipy pyedflib opencv-python-headless onnxruntime scikit-learn
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu

.venv/bin/python extract.py                       # ~20 phút, ghi features/*.npz
.venv/bin/python train.py --features all          # nhị phân, mọi model, raw + enroll
.venv/bin/python train.py --features all --classes 3
.venv/bin/python train.py --features dynamic --models lr_mean --perm 100
.venv/bin/python train.py --source kinect --features v1   # tham chiếu landmark Kinect
.venv/bin/python distill.py                       # teacher-student, ~1 phút
.venv/bin/python distill.py --classes 3
```

Model và dữ liệu ngoài repo:
- `~/Downloads/DROZY/models/face_detection_yunet_2023mar.onnx`, `pfld_pruned16.onnx`
- `~/Documents/open_close_eye/models/open_closed_eye_logits.onnx` (đổi bằng `EYE_ONNX=...`)

| File | Vai trò |
|---|---|
| `extract.py` | Mô phỏng pipeline ESP trên video → đặc trưng từng mẫu |
| `features.py` | Đặc trưng theo cửa sổ, nhóm đặc trưng, nhãn PVT theo cửa sổ |
| `train.py` | Các model, calibration, đánh giá leave-one-subject-out, kiểm định hoán vị |
| `privileged.py` | Đặc trưng EOG/EEG/PVT theo cửa sổ cho teacher (cache `features/priv_*.npz`) |
| `distill.py` | Teacher-student, bỏ 1 người lồng nhau |
