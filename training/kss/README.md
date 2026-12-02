# Ước lượng mức buồn ngủ (KSS) từ khuôn mặt — tổng quan

Mục tiêu: bổ sung cho firmware (đang có cảnh báo **nhắm mắt** và **ngáp**) một model ước lượng
**mức buồn ngủ hiện tại** theo 2–3 mức, chỉ dùng camera, để đưa ra đề xuất **trước khi** người lái
nhắm mắt. Vì vậy model **không dùng tín hiệu nhắm mắt**: nhắm mắt đã có cảnh báo riêng, và khi đã nhắm
mắt thì model không còn ý nghĩa. Model được train và đánh giá trên bộ DROZY, với đặc trưng tính bằng
**đúng các model chạy trên ESP** (mô phỏng bằng Python).

Kết quả chính (14 người, đánh giá leave-one-subject-out):

| Bài toán | Đoán bừa | Model (logistic, 13 đặc trưng đầu/mày/miệng, calibration cá nhân) |
|---|---|---|
| 2 mức: KSS ≤ 5 / ≥ 6 | 0.50 | **0.92** độ chính xác cân bằng (p = 0.005 theo kiểm định hoán vị), sai 3/36 phiên |
| 3 mức: ≤ 4 / 5–7 / 8–9 | 0.33 | **0.67** |

Chỉ dùng tín hiệu nhắm mắt (PERCLOS) thì được 0.74. Đầu, lông mày và miệng là dấu hiệu sớm,
mạnh hơn nhắm mắt.

Thầy-trò (mục 4.5), 2 mức, chọn cấu hình bằng LOSO lồng nhau:

| Model | Dữ liệu | bal_acc |
|---|---|---|
| Thầy | camera + PVT + EEG (không dữ liệu mắt) | 0.925 |
| **Trò ← thầy** (`dynamic`, 10 đặc trưng) | chỉ camera | **0.894** (hoán vị cả quy trình: p = 0.048) |
| Trò không thầy (`dynamic`) | chỉ camera | 0.844 |

Thầy hơn trò ở mọi thước đo, nhưng khoảng cách (+0.03) chưa có ý nghĩa thống kê với 14 người.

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
| `annotations-auto/*-s2.txt` | 68 landmark 2D cho từng frame (Kinect, chất lượng cao) | ✗ | Chỉ để kiểm tra model mắt |
| `annotations-auto/*-s3.txt` | 68 landmark 3D | ✗ | Chưa dùng |
| `annotations-manual/` | Landmark gán tay (ít frame) | ✗ | Chưa dùng |
| `psg/*.edf` | 512 Hz: EEG (Fz, Cz, C3, C4, Pz), EOG-V/H, EMG, ECG, tín hiệu đồng bộ camera và PVT | ✗ | Đặc trưng cho **thầy** (mục 4.4) |
| `pvt-rt/*.csv` | ~90–100 lần phản xạ / phiên (thời điểm kích thích + thời điểm bấm) | ✗ | Cho **thầy**, và **kiểm chứng độc lập** theo cửa sổ |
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
   có calibration theo người (mục 3.3).
2. EEG tính thô trên cả phiên yếu hơn tín hiệu hành vi.
3. PVT là nhãn khách quan theo từng phút: dùng cho thầy và để kiểm chứng.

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

> **Phân loại trạng thái buồn ngủ hiện tại (2–3 mức, tương ứng KSS) từ hành vi đầu, lông mày và
> miệng trong ~1 phút gần nhất, có calibration theo người, để đề xuất nghỉ trước khi người lái nhắm mắt.**

```
Tỉnh ──► Mệt dần ──► Rất buồn ngủ ──► Nhắm mắt / ngủ gật
         ▲                             ▲
         model KSS (mới)               cảnh báo hiện tại (nhắm ≥ 0.8 s, ngáp ≥ 1.5 s)
         đầu dao động, gật, nghiêng,
         nhướn mày, ngả người, ngáp
```

Hai phần tách bạch:
- **Cảnh báo** (đã có trong firmware): nhắm mắt và ngáp, phản ứng tức thời.
- **Model KSS** (mới): mức buồn ngủ theo xu hướng vài phút, **không dùng tín hiệu nhắm mắt**
  (P(nhắm), PERCLOS, chớp mắt) cũng như EAR tính từ PFLD (landmark mắt không đủ chính xác).

### Các phương án đã cân nhắc

| Phương án | Mô tả | Quyết định |
|---|---|---|
| Thầy (nhắm mắt/EOG/EEG/PVT + mặt) → trò (chỉ mặt) | Distillation với thông tin chỉ có lúc train | Đã thử (mục 4.4): thầy không giỏi hơn trò, không cải thiện |
| Nhãn theo cửa sổ từ EAR | Gán KSS cho từng cửa sổ dựa vào EAR | **Loại**: rò rỉ nhãn (model học lại quy tắc gán nhãn) |
| **C. Giữ nhãn KSS theo phiên** | Model nhìn mọi cửa sổ của phiên, gộp lại để đoán KSS | **Đang dùng** |

---

## 3. Pipeline

```
video DROZY ──► [extract.py] mô phỏng ESP ở 12 Hz ──► features/<phiên>.npz (từng mẫu)
                                                           │
                       [features.py] cửa sổ 60 s, trượt 30 s, 13 đặc trưng
                                                           │
                       calibration theo người (trừ baseline 2 phút lúc tỉnh)
                                                           │
           [train.py] logistic (trung bình cửa sổ), đánh giá leave-one-subject-out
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
- Output của model mắt được lưu lại nhưng **chỉ dùng cho mốc tham chiếu và cho thầy**, không dùng cho model KSS.
- Thời gian chạy: ~3 phút/phiên, 7 tiến trình song song → ~20 phút cho 36 phiên.

### 3.2 Input của model — 13 đặc trưng cho mỗi cửa sổ 60 s

**Tầng 1, tín hiệu cho từng mẫu (12 Hz):**

| Tín hiệu | Công thức |
|---|---|
| `iod` | khoảng cách giữa tâm mắt trái (trung bình điểm 36–41) và tâm mắt phải (42–47) |
| `mar` | (‖61−67‖ + ‖62−66‖ + ‖63−65‖) / (3·‖60−64‖), EMA 0.5 |
| `pitch` | (y mũi[30] − y tâm hai mắt) / iod, EMA 0.5 (tăng khi cúi đầu) |
| `yaw` | (x mũi[30] − x tâm hai mắt) / iod, EMA 0.5 (quay trái/phải) |
| `roll` | góc đường nối tâm 2 mắt (độ), EMA 0.5 (nghiêng đầu) |
| `brow` | [(y tâm mắt trái − y trung bình 17–21) + (y tâm mắt phải − y trung bình 22–26)] / (2·iod), EMA 0.5 |
| `ctr`, `scale` | tâm box mặt / bề rộng box; bề rộng box |

Mẫu hợp lệ = có mặt và có landmark. Cửa sổ có dưới 50% mẫu hợp lệ thì bị bỏ.

**Tầng 2, 13 đặc trưng cho mỗi cửa sổ:**

| Nhóm | Đặc trưng | Cách tính |
|---|---|---|
| Miệng (2) | `mar_p95` | phân vị 95 của `mar` |
| | `yawn_frac` | tỉ lệ mẫu có `mar` > MAR nền + 0.15. MAR nền = trung vị `mar` trong phút đầu của phiên |
| Đầu (8) | `pitch_mean`, `pitch_std` | trung bình, độ lệch chuẩn của `pitch` |
| | `nod_rate` | số lần gật mỗi phút: `pitch` vượt trung vị cửa sổ + 0.10, hết gật khi xuống dưới trung vị + 0.05 |
| | `yaw_mean`, `yaw_std` | trung bình \|`yaw`\|, độ lệch chuẩn `yaw` |
| | `roll_std` | độ lệch chuẩn `roll` |
| | `motion` | trung bình độ dịch chuyển của `ctr` giữa 2 mẫu liên tiếp |
| | `scale_std` | std(`scale`) / mean(`scale`) (ngả tới/lùi) |
| Lông mày (3) | `brow_mean`, `brow_std` | trung bình, độ lệch chuẩn của `brow` |
| | `brow_p95` | phân vị 95 − trung vị của `brow` (độ lớn các lần nhướn mày) |

**Không dùng cho model** (chỉ để tham chiếu và cho thầy): `perclos`, `p_mean`, `blink_rate`,
`blink_dur_mean`, `blink_dur_p90`, `long_closure` (từ model mắt), và EAR từ PFLD.

Các nhóm chọn bằng `--features`:
- `all` (13, mặc định);
- `dynamic` (bỏ 3 đặc trưng mức tuyệt đối `pitch_mean`, `yaw_mean`, `brow_mean`, vốn phụ thuộc vị trí camera);
- `head`, `brow`, `head_brow`, `mouth+head`, `mouth+brow`;
- chỉ để so sánh: `eye` (tín hiệu nhắm mắt), `with_eye` (13 + nhắm mắt).

### 3.3 Calibration cá nhân (`enroll`)

Mỗi người có "mức nền" riêng (dáng mặt, góc camera, thói quen), lớn hơn khác biệt giữa tỉnh và buồn ngủ.
Vì vậy model nhìn **độ lệch so với lúc tỉnh** thay vì giá trị tuyệt đối:

1. Lấy phiên **sớm nhất** của người đó (thường là lần đo 1, buổi sáng).
2. Baseline = trung vị của 13 đặc trưng trên **3 cửa sổ đầu** (~2 phút đầu).
3. Mọi cửa sổ trong mọi phiên của người đó: `đặc trưng − baseline`.

Calibration **không dùng nhãn KSS**, chỉ dùng video của chính người đó, nên đánh giá vẫn hợp lệ.

- **Trên ESP:** đăng ký **một lần** khoảng 2 phút khi đang tỉnh, lưu vào NVS (giống điều kiện đã kiểm chứng:
  baseline từ một phiên khác, cách vài giờ).
- **Không nên** đo baseline ở đầu mỗi chuyến: nếu người lái đã buồn ngủ từ đầu, baseline thành "buồn ngủ".
- Khác với calibration 3 s đang có trong firmware: cái đó đặt ngưỡng EAR/MAR cho cảnh báo tức thời.

Hạn chế: người 7 và 9 không có lần đo 1 (baseline lấy từ lần 2, KSS 4 và 6); người 13 có KSS 6 ngay lần 1.
2 phút làm baseline cũng nằm trong phiên được chấm điểm (3/~19 cửa sổ), nên kết quả hơi lạc quan.

### 3.4 Output

- 2 mức: `0 = tỉnh (KSS ≤ 5)`, `1 = buồn ngủ (KSS ≥ 6)`. Phân bố 16 / 20 phiên.
- 3 mức: `0 = KSS ≤ 4`, `1 = 5–7`, `2 = 8–9`. Phân bố 15 / 14 / 7 phiên.
- Kèm theo là xác suất từng lớp. Có thể đổi ra điểm liên tục bằng `Σ k · P(k)` để vẽ xu hướng.

### 3.5 Training và đánh giá

Nhãn chỉ là KSS của phiên. Các model được so sánh:

| Model | Mô tả | Chạy trên ESP |
|---|---|---|
| `majority` | Luôn đoán lớp nhiều nhất của tập train | — |
| `test_index` | "Lần đo 2/3 = buồn ngủ" (**không dùng camera**, chỉ để biết mức dễ của dữ liệu) | — |
| `perclos_thr` | Một ngưỡng PERCLOS trung bình phiên (**tham chiếu: chỉ dùng nhắm mắt**) | — |
| `lr_mean` | Chuẩn hoá z-score → trung bình các cửa sổ trong phiên → hồi quy logistic (C = 0.3, cân bằng lớp). Khi chạy, áp cho từng cửa sổ | **14 tham số** (13 trọng số + bias) |
| `mil` | Multiple-instance learning: MLP 13→8 cho từng cửa sổ, attention pooling lên cấp phiên. Ensemble 5 seed | ~170 tham số |

**Đánh giá:**
- **Leave-one-subject-out**: train trên 13 người, test trên người còn lại, lặp 14 lần.
- Các chỉ số:
  - `bal_acc`: độ chính xác cân bằng giữa các lớp; `F1`: macro-F1;
  - `ρ KSS`: Spearman giữa điểm dự đoán và KSS;
  - `ρ trong người`: như trên, nhưng sau khi trừ trung bình của từng người;
  - `ρ cửa sổ–PVT`: Spearman giữa điểm **từng cửa sổ** và thời gian phản xạ PVT, trong cùng phiên
    (kiểm chứng độc lập, PVT không dùng để train model trò).
- `p_perm`: kiểm định hoán vị nhãn (train lại với KSS bị xáo trộn, lặp 100–200 lần).

---

## 4. Kết quả chi tiết

### 4.1 Nhị phân KSS ≤ 5 / ≥ 6, 13 đặc trưng (`--features all`)

| Model | Calibration | bal_acc | F1 | ρ KSS | ρ trong người | ρ cửa sổ–PVT | p_perm |
|---|---|---|---|---|---|---|---|
| majority | — | 0.50 | 0.36 | — | — | — | |
| test_index (không camera) | — | 0.82 | 0.82 | 0.68 | 0.66 | — | |
| perclos_thr (chỉ nhắm mắt) | không | 0.61 | 0.61 | 0.25 | 0.20 | — | |
| lr_mean | không | 0.64 | 0.64 | 0.36 | 0.64 | 0.22 | 0.10 |
| mil | không | 0.56 | 0.56 | 0.17 | 0.25 | 0.16 | |
| perclos_thr (chỉ nhắm mắt) | có | 0.74 | 0.72 | 0.50 | 0.59 | — | |
| **lr_mean** | **có** | **0.92** | **0.92** | 0.69 | **0.73** | 0.24 | **0.005** |
| mil | có | 0.81 | 0.80 | 0.67 | 0.65 | 0.15 | |

Phiên bị đoán sai (bỏ 1 người, `lr_mean` có calibration): 6-3 (KSS 7), 9-2 (KSS 6), 13-2 (KSS 3).

### 4.2 Ba mức ≤ 4 / 5–7 / 8–9, 13 đặc trưng

| Model | Calibration | bal_acc | F1 | ρ KSS | ρ trong người |
|---|---|---|---|---|---|
| majority | — | 0.27 | 0.17 | — | — |
| test_index (không camera) | — | 0.67 | 0.64 | 0.76 | 0.82 |
| perclos_thr (chỉ nhắm mắt) | không / có | 0.44 / 0.50 | 0.45 / 0.50 | 0.30 / 0.43 | 0.14 / 0.40 |
| lr_mean | không / có | 0.53 / **0.67** | 0.53 / 0.65 | 0.40 / **0.70** | 0.66 / 0.68 |
| mil | không / có | 0.37 / 0.60 | 0.36 / 0.61 | 0.23 / 0.67 | 0.47 / 0.66 |

### 4.3 So sánh theo nhóm đặc trưng (`lr_mean`, có calibration)

| Nhóm | Số đặc trưng | 2 mức | ρ trong người | Ghi chú |
|---|---|---|---|---|
| `eye` (chỉ nhắm mắt) | 6 | 0.77 | 0.51 | Tham chiếu, không dùng |
| `head` | 8 | 0.84 | 0.70 | |
| `brow` | 3 | 0.88 | 0.59 | |
| `head_brow` | 11 | 0.87 | 0.72 | |
| `mouth+head` | 10 | 0.87 | 0.73 | |
| `mouth+brow` | 5 | 0.90 | 0.59 | |
| `dynamic` (bỏ mức tuyệt đối) | 10 | 0.87 (p = 0.01) | 0.65 | 3 mức: 0.55 |
| **`all`** | **13** | **0.92** (p = 0.005) | **0.73** | 3 mức: 0.67 |
| `with_eye` (13 + nhắm mắt) | 19 | 0.84 | 0.69 | Thêm nhắm mắt làm **kém đi** |

Các nhóm nhỏ hơn cho kết quả 0.84–0.90, nên con số thực tế hợp lý là **khoảng 0.87–0.92**, sai số ±8%
(36 phiên, mỗi phiên sai làm thay đổi ~3 điểm).

### 4.4 Thầy-trò (`distill.py`)

**Thiết kế.**
- **Thầy:** logistic trên [13 đặc trưng của trò + thông tin chỉ có lúc train], dự đoán KSS của phiên, rồi
  áp lên từng cửa sổ để có xác suất mềm theo từng phút. Thông tin chỉ có lúc train
  ([privileged.py](privileged.py)), tính cho từng cửa sổ 60 s:
  - **nhắm mắt** (model mắt): PERCLOS, chớp mắt... (trò bị cấm dùng, thầy thì được);
  - EOG-V: tốc độ chớp, độ dài chớp trung bình và P90, biên độ, tỉ lệ chớp > 0.4 s; EOG-H: chuyển động mắt chậm;
  - EEG: θ/α/β tương đối, log α/β, log (θ+α)/β, trung bình 5 kênh;
  - PVT: thời gian phản xạ trung bình, tốc độ 1/RT, số lần chậm.
- **Trò:** logistic **theo từng cửa sổ**, chỉ 13 đặc trưng, nhãn mềm
  `y = α·onehot(KSS phiên) + (1−α)·P_thầy(cửa sổ)`. Điểm của phiên là trung bình các cửa sổ. α = 1 là trò
  không có thầy.
- **Bỏ 1 người lồng nhau:** nhãn mềm cho người u lấy từ một thầy train **không có** người test s và **không có** u.

**Nhị phân** (`w~PVT`, `w~EOG`: Spearman trong phiên giữa điểm từng cửa sổ và thời gian phản xạ / độ dài chớp EOG):

| Model | bal_acc | ρ KSS | ρ trong người | w~PVT | w~EOG |
|---|---|---|---|---|---|
| **`lr_mean` (trò, train theo phiên)** | **0.92** | 0.69 | 0.73 | 0.24 | 0.31 |
| Trò theo cửa sổ, không thầy (α=1) | 0.82 | 0.71 | 0.70 | 0.19 | 0.23 |
| Thầy T_eye (+ nhắm mắt) | 0.82 | 0.68 | 0.66 | 0.25 | 0.32 |
| Thầy T_eog (+ EOG) | 0.79 | 0.58 | 0.69 | 0.27 | 0.40* |
| Thầy T_eog_eeg | 0.88 | 0.74 | 0.76 | 0.23 | 0.33* |
| Thầy T_pvt (+ PVT) | 0.90 | 0.76 | 0.77 | 0.56* | 0.33 |
| Thầy T_full (+ EOG + EEG + PVT) | 0.90 | 0.76 | **0.84** | 0.50* | 0.32* |
| Thầy T_all (+ nhắm mắt + EOG + EEG + PVT) | 0.85 | 0.77 | 0.80 | 0.50* | 0.33* |
| Trò ← T_eye, α = 0.7 / 0.5 / 0.3 / 0 | 0.84 / 0.84 / 0.84 / 0.82 | 0.72–0.76 | 0.70–0.72 | 0.21–0.23 | 0.27–0.31 |
| Trò ← T_eog, α = 0.7 / 0.5 / 0.3 / 0 | 0.84 / 0.87 / 0.87 / 0.85 | 0.71–0.76 | 0.70–0.72 | 0.22–0.23 | 0.27–0.31* |
| Trò ← T_eog_eeg, α = 0.7 / 0.5 / 0.3 / 0 | 0.84 / 0.84 / 0.84 / 0.85 | 0.72–0.75 | 0.71–0.72 | 0.21–0.24 | 0.26–0.32* |
| Trò ← T_pvt, α = 0.7 / 0.5 / 0.3 / 0 | 0.87 / 0.87 / 0.89 / 0.87 | 0.71–0.74 | 0.70–0.71 | 0.21–0.22* | 0.26–0.31 |
| Trò ← T_full, α = 0.7 / 0.5 / 0.3 / 0 | 0.82 / 0.84 / 0.84 / 0.89 | 0.71–0.73 | 0.70–0.73 | 0.21–0.23* | 0.26–0.32* |
| Trò ← T_all, α = 0.7 / 0.5 / 0.3 / 0 | 0.84 / 0.84 / 0.82 / 0.82 | 0.72–0.73 | 0.70–0.72 | 0.21–0.23* | 0.26–0.32* |

\* không độc lập: thầy đã dùng chính tín hiệu đó.

**Ba mức:**

| Model | bal_acc | ρ KSS | ρ trong người |
|---|---|---|---|
| **`lr_mean` (trò, train theo phiên)** | **0.67** | 0.70 | 0.68 |
| Trò theo cửa sổ, không thầy (α=1) | 0.62 | 0.69 | 0.67 |
| Các thầy | 0.57–0.67 | 0.62–0.82 | 0.66–0.80 |
| Trò ← thầy, α = 0.7 | 0.60–0.69 | 0.68–0.69 | 0.68–0.70 |
| Trò ← thầy, α ≤ 0.5 | 0.46–0.64 | 0.69–0.76 | 0.66–0.70 |

**Thầy không có bất kỳ dữ liệu nào về mắt** (không model mắt, không EOG; `--teachers T_eeg,T_pvt,T_eeg_pvt`):

| Model | 2 mức | ρ trong người | 3 mức |
|---|---|---|---|
| **`lr_mean` (trò, train theo phiên)** | **0.92** | 0.73 | **0.67** |
| Trò theo cửa sổ, không thầy (α=1) | 0.82 | 0.70 | 0.62 |
| Thầy T_eeg (13 + EEG) | 0.89 | 0.73 | 0.53 |
| Thầy T_pvt (13 + PVT) | 0.90 | 0.77 | 0.67 |
| Thầy T_eeg_pvt (13 + EEG + PVT) | 0.90 | 0.79 | 0.67 |
| Trò ← T_eeg, α = 0.7 / 0.5 / 0.3 / 0 | 0.82 / 0.87 / 0.87 / 0.82 | 0.69–0.73 | 0.62 / 0.60 / 0.60 / 0.55 |
| Trò ← T_pvt, α = 0.7 / 0.5 / 0.3 / 0 | 0.87 / 0.87 / 0.89 / 0.87 | 0.70–0.71 | 0.64 / 0.64 / 0.60 / 0.57 |
| Trò ← T_eeg_pvt, α = 0.7 / 0.5 / 0.3 / 0 | 0.84 / 0.84 / 0.89 / 0.89 | 0.70–0.71 | 0.62 / 0.55 / 0.55 / 0.62 |

Kết luận giống các thầy khác: thầy (≤ 0.90) không vượt `lr_mean` (0.92), trò học từ thầy không vượt quá 0.89.

**Kết luận thầy-trò:**
1. **Thầy không giỏi hơn trò.** Thầy tốt nhất đạt 0.90 (T_pvt, T_full), dưới mức 0.92 của `lr_mean`.
   Thêm tín hiệu nhắm mắt vào thầy (T_eye, T_all) cũng không giúp: 0.82–0.85.
2. **Thầy có giúp trò train theo cửa sổ** (0.82 → 0.84–0.89 khi có thầy), nhưng trò theo cửa sổ vẫn **thua
   `lr_mean` train theo phiên** (0.92). Với 3 mức, kết quả dao động 0.46–0.69, không ổn định.
3. **Ở mức từng cửa sổ không có cải thiện độc lập**: w~PVT của trò 0.19–0.24, ngang `lr_mean`.
4. **EEG không giúp**: trong cùng phiên, điểm của model tương quan âm nhẹ với (θ+α)/β.

→ Với trò đủ 13 đặc trưng: **giữ `lr_mean`**. Với trò rút gọn thì thầy có giúp, xem mục 4.5.

### 4.5 Thầy-trò ghép muộn, trò rút gọn (`distill2.py`)

`distill.py` không cho thấy lợi ích vì trò 13 đặc trưng đã gần trần (0.92). Ở đây trò dùng **ít đặc trưng hơn**
và nhãn KSS được **chia nhỏ theo đoạn** nhờ thầy.

**Thầy, ghép muộn.** Mỗi nhóm đặc trưng có một logistic riêng trên trung bình phiên (C = 0.3, cân bằng lớp),
kèm một Ridge hồi quy KSS. Thầy lấy trung bình xác suất và KSS dự đoán của các nhóm.
Thầy không dùng bất kỳ tín hiệu nào về mắt: không có model mắt, không có EOG.

| Thầy | Các nhóm | bal_acc LOSO | ρ trong người |
|---|---|---|---|
| F_pvt | mặt 13 · PVT | 0.90 | 0.80 |
| F_nooeye | PVT + mặt · EEG + mặt · PVT | 0.90 | 0.81 |
| **F_pvtface_eeg** | PVT + mặt · EEG + mặt | **0.93** | 0.76 |

**Trò.** Chỉ dùng camera (`dynamic`: 10 đặc trưng, bỏ các mức tuyệt đối `pitch_mean`, `yaw_mean`,
`brow_mean`). Đây là logistic trên trung bình phiên, giống hệt mô hình sẽ chạy trên ESP.
Có ba cách thầy dạy trò:
- `session`: nhãn mềm của phiên = α·onehot(KSS) + (1−α)·P_thầy(phiên).
- `kss_split`: cắt phiên thành các đoạn K cửa sổ (K = 2 hoặc 4, tức 1.5–2.5 phút).
  KSS của đoạn = KSS phiên + (KSS_thầy(đoạn) − trung bình KSS_thầy của phiên).
  - Trung bình theo phiên vẫn đúng bằng KSS người tham gia tự báo cáo.
  - Thầy chỉ phân bổ lại KSS giữa các đoạn: đoạn nào PVT/EEG cho thấy mệt hơn thì nhận KSS cao hơn.
- Nhãn của người u trong tập train do một thầy **không thấy u và không thấy người test** gán.

**Chọn cấu hình không gian lận.** Dùng LOSO lồng nhau:
- Với mỗi người test, cấu hình được chọn bằng LOSO trên 13 người còn lại.
- Cấu hình gồm: thầy × {session, kss_split} × K ∈ {2, 4} × α ∈ {0.5, 0}.
- Con số báo cáo là kết quả trên người test. Không có con số nào được chọn sau khi nhìn kết quả test.

| Model (2 mức, LOSO lồng nhau) | bal_acc | F1 | ρ KSS | ρ trong người |
|---|---|---|---|---|
| Thầy F_pvtface_eeg (camera + PVT + EEG) | **0.93** | 0.92 | 0.78 | 0.76 |
| **Trò `dynamic` ← thầy** (chỉ camera, 10 đặc trưng) | **0.89** | 0.89 | 0.69 | 0.68 |
| Trò `dynamic`, không thầy (chọn C ∈ {0.1, 0.3, 1}) | 0.84 | 0.83 | 0.66 | 0.78 |
| Trò `dynamic`, lưới gồm cả có thầy và không thầy | 0.87 | 0.86 | 0.71 | 0.73 |
| Trò `head_brow` ← thầy / không thầy | 0.84 / 0.79 | | | |
| Trò `brow` ← thầy / không thầy | 0.84 / 0.87 | | | |

Cấu hình được chọn nhiều nhất cho `dynamic` là thầy F_pvt, `kss_split` K = 2, α = 0.5 (6/14 lần).
Lần nào cũng có α = 0.5 hoặc `session` α = 0, tức là thầy luôn đóng vai trò trong nhãn.

**Kiểm định hoán vị** cho một cấu hình cố định (thầy F_pvtface_eeg, `kss_split` K = 4, α = 0.5):
- 30 lần hoán vị KSS giữa các phiên; thầy và trò đều học lại trên nhãn đã hoán vị.
- Kết quả thật: 0.87. Phân phối ngẫu nhiên: 0.30–0.59.
- p = 0.032. Đây là mức nhỏ nhất đo được với 30 lần; 1 trong 31 trường hợp là chính kết quả thật.

**Kiểm chứng thêm (`verify.py`, ~70 phút):**

| | Thầy F_pvtface_eeg | Trò ← thầy (lồng nhau) | Trò không thầy (lồng nhau) |
|---|---|---|---|
| bal_acc | **0.925** | **0.894** | 0.844 |
| AUC | 0.938 | 0.909 | 0.866 |
| log-loss (thấp = xác suất đáng tin hơn) | 0.376 | 0.429 | 0.812 |
| Bootstrap theo người, khoảng 95 % của bal_acc | [0.83, 1.00] | [0.80, 0.98] | [0.75, 0.94] |
| Tỉ lệ bootstrap có bal_acc > 0.85 | 95 % | 82 % | 45 % |

- **Hoán vị toàn bộ quy trình lồng nhau.** Mỗi lần hoán vị chạy lại từ đầu cả bước chọn cấu hình, thầy và trò.
  - 20 lần hoán vị cho trung bình 0.47 và lớn nhất 0.675. Kết quả thật là 0.894.
  - p = 0.048. Với 20 lần hoán vị thì p không thể nhỏ hơn mức này.
  - Như vậy chính con số 0.89 đã được kiểm định, không chỉ một cấu hình cố định.
- **Thầy có giúp trò không:**
  - Hiệu số trò có thầy − trò không thầy (bootstrap theo người): bal_acc +0.049, khoảng 95 % [0.00, +0.11]; AUC +0.046, khoảng 95 % [0.00, +0.12].
  - Xét **từng cấu hình riêng lẻ**, 17/18 cấu hình có thầy có AUC cao hơn trò không thầy (0.87). Kiểm định dấu cho p < 0.001.
  - bal_acc thì chỉ 5/18 cấu hình bằng hoặc hơn mốc 0.87: ngưỡng 0.5 trên 36 phiên rất nhiễu.
  - Log-loss giảm một nửa (0.81 → 0.43): trò học từ thầy cho xác suất ít "tự tin sai" hơn.
- **Thầy hơn trò:** 0.925 so với 0.894, tức +0.03. Khoảng 95 % [−0.05, +0.11], 71 % mẫu bootstrap thầy hơn trò.
  Đúng chiều nhưng chưa có ý nghĩa thống kê với 14 người.
  - Kiểm tra trên các thước đo liên tục (bootstrap cặp theo người), thầy hơn trò ở cả bốn thước đo:

    | Thước đo | Thầy hơn trò | Khoảng 95 % | Tỉ lệ bootstrap thầy hơn |
    |---|---|---|---|
    | bal_acc | +0.03 | [−0.05, +0.11] | 71 % |
    | AUC | +0.026 | [−0.02, +0.10] | 73 % |
    | log-loss | −0.053 | [−0.06, +0.16] | 83 % |
    | Brier | −0.027 | [−0.02, +0.07] | 88 % |

  - Khoảng cách nhất quán nhưng nhỏ hơn mức DROZY phân giải được. Với 14 người, chỉ khác biệt khoảng ≥ 0.1 mới kiểm định được.
  - Không chọn thêm cấu hình để nới khoảng cách: làm vậy là tối ưu trên chính tập đánh giá.

**Kết luận và điều cần nói rõ:**
1. **Trò cuối cùng 0.89 (> 0.85)**, chỉ dùng camera, không có tín hiệu nhắm mắt.
   Hoán vị toàn bộ quy trình cho p = 0.048. Khoảng 95 % [0.80, 0.98].
2. **Thầy 0.93 > trò 0.89 > trò không thầy 0.84.** Thầy dùng PVT và EEG, những thứ ESP không có.
3. **Lợi ích của thầy rõ nhất ở AUC và log-loss** (17/18 cấu hình), ít rõ ở bal_acc.
   - Với 36 phiên, mỗi phiên sai thêm hay bớt làm bal_acc thay đổi khoảng 3%.
   - Trò không thầy với C = 0.3 cố định cũng đạt 0.87.
   - Khoảng cách thầy − trò (0.03) và trò − không thầy (0.05) đều đúng chiều nhưng chưa chắc chắn thống kê.
   - Cần thêm người để khẳng định.
4. **Chọn trò `dynamic` là quyết định thiết kế, không phải tối ưu trên kết quả:**
   - Lý do: bỏ mức tuyệt đối làm model ít phụ thuộc vào vị trí camera (mục 5.4).
   - Trò 13 đặc trưng không thầy (`lr_mean`, 0.92) vẫn là số cao nhất. Ở đó thầy không vượt được trò.
5. Bộ `brow` (3 đặc trưng) bị thầy làm kém đi. Bộ `head_brow` có cải thiện (0.79 → 0.84) nhưng chưa đạt 0.85.
6. Khác biệt kỹ thuật:
   - `distill2` chuẩn hoá đặc trưng của trò theo thống kê trung bình đoạn/phiên.
   - `lr_mean` chuẩn hoá theo thống kê từng cửa sổ.
   - Vì vậy số "không thầy" ở đây hơi khác bảng 4.3.

---

## 5. Diễn giải và kiểm tra yếu tố gây nhiễu

### 5.1 Những gì đã rõ
1. **Calibration theo người là yếu tố quyết định**: không có nó, model không vượt được mức may mắn
   (0.64, p = 0.10). Có calibration: 0.92, p = 0.005.
2. **Đầu, lông mày, miệng mạnh hơn tín hiệu nhắm mắt**: 0.92 so với 0.77 (`eye`) và 0.74 (`perclos_thr`).
   Thêm nhắm mắt vào còn làm kém đi (0.84). Như vậy model phát hiện buồn ngủ qua **hành vi trước khi nhắm mắt**,
   đúng mục tiêu đề xuất sớm.
3. **MIL kém logistic** (0.81 so với 0.92; 3 mức 0.60 so với 0.67): 36 phiên quá ít cho attention.

### 5.2 Ánh sáng (lần đo 2 vào ban đêm)
Kiểm tra trên bộ đặc trưng trước đó (có cùng các đặc trưng đầu và mày):
- Độ sáng vùng mặt theo lần đo: 93 / 88 / 91 (gần như không đổi).
- Độ sáng không liên quan đến KSS (ρ trong người = 0.01). Model chỉ dùng độ sáng: 0.26.
- Điểm của model không tương quan với độ sáng (ρ trong người ≈ 0.05–0.10).

→ **Không phải do ánh sáng.**

### 5.3 Lần đo thứ mấy
Trong **cùng một lần đo** (không còn khác biệt về quy trình), điểm của `lr_mean` 13 đặc trưng vẫn
tương quan với KSS: ρ = **0.28 / 0.73 / 0.67** cho lần 1 / 2 / 3. Model thật sự phân biệt được người mệt
hơn trong cùng điều kiện. Lần 1 yếu vì KSS lúc đó ít thay đổi (chủ yếu 2–4).

### 5.4 Vị trí camera và tư thế ngồi
Bỏ các đặc trưng mức tuyệt đối (`dynamic`) vẫn được 0.87 (p = 0.01) → phần lớn tín hiệu đến từ
**chuyển động**: đầu dao động, nghiêng, gật, ngả tới lui, nhướn mày.

### 5.5 Hạn chế còn lại
- 36 phiên: sai số khoảng **±8%**. Con số hợp lý là 0.87–0.92 (2 mức), 0.55–0.67 (3 mức).
- Điểm theo từng cửa sổ chỉ tương quan yếu với PVT (ρ ≈ 0.2). Model đáng tin ở mức trạng thái chung
  (vài phút), chưa bắt được dao động từng phút.
- Domain gap: mặt DROZY nhỏ (~60 px), video Kinect NIR, bài PVT trong phòng thí nghiệm chứ không phải lái xe.
  Bắt buộc phải thử nghiệm thực tế trên thiết bị.

---

## 6. Hướng tiếp theo

1. **Đưa lên firmware:** logistic `all` (13 đặc trưng) hoặc `dynamic` (10, an toàn hơn với vị trí camera).
   - Xuất trọng số, trung bình và độ lệch chuẩn chuẩn hoá ra header C.
   - Trên ESP: bộ đệm vòng 60 s cho landmark và box (không cần P(nhắm)); tính đặc trưng mỗi 10–30 s.
   - Thêm bước **đăng ký 2 phút** lúc tỉnh để lấy baseline, lưu NVS.
   - Hiển thị mức buồn ngủ và xu hướng trên web UI, tách riêng với cảnh báo nhắm mắt/ngáp.
2. Thử nghiệm trên thiết bị thật để đo domain gap.
3. Thầy-trò: với trò đầy đủ 13 đặc trưng thì không cải thiện (mục 4.4). Với trò rút gọn `dynamic`, thầy
   PVT/EEG giúp trò đạt 0.89 (mục 4.5). Nếu dùng `dynamic` trên ESP thì xuất trọng số của trò học từ thầy.

---

## 7. Cách chạy

```bash
cd training/kss
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python numpy scipy pyedflib opencv-python-headless onnxruntime scikit-learn
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu

.venv/bin/python extract.py                       # ~20 phút, ghi features/*.npz
.venv/bin/python train.py                         # 2 mức, 13 đặc trưng, mọi model, raw + enroll
.venv/bin/python train.py --classes 3
.venv/bin/python train.py --features dynamic --models lr_mean --perm 100
.venv/bin/python train.py --features with_eye --models lr_mean     # so sánh: thêm nhắm mắt
.venv/bin/python distill.py                       # thầy-trò, ~1 phút
.venv/bin/python distill.py --classes 3
# thầy-trò ghép muộn, trò dynamic, chọn cấu hình bằng LOSO lồng nhau (~15 phút)
.venv/bin/python distill2.py --nested --teacher_only --student dynamic \
    --teachers F_pvt,F_pvtface_eeg,F_nooeye --modes session,kss_split --K 2,4 --alphas 0.5,0.0
.venv/bin/python distill2.py --nested --no_teacher_only --student dynamic --Cs 0.1,0.3,1 --teachers F_pvt
.venv/bin/python distill2.py --teachers F_pvtface_eeg --fixed F_pvtface_eeg,kss_split,4,0.5,dynamic --perm 30
.venv/bin/python verify.py --perm 20 --jobs 7            # hoán vị toàn bộ quy trình lồng nhau + bootstrap (~70 phút)
```

Model và dữ liệu ngoài repo:
- `~/Downloads/DROZY/models/face_detection_yunet_2023mar.onnx`, `pfld_pruned16.onnx`
- `~/Documents/open_close_eye/models/open_closed_eye_logits.onnx` (đổi bằng `EYE_ONNX=...`)

| File | Vai trò |
|---|---|
| `extract.py` | Mô phỏng pipeline ESP trên video → tín hiệu từng mẫu |
| `features.py` | Đặc trưng theo cửa sổ, nhóm đặc trưng, nhãn PVT theo cửa sổ |
| `train.py` | Các model, calibration, đánh giá leave-one-subject-out, kiểm định hoán vị |
| `privileged.py` | Đặc trưng EOG/EEG/PVT theo cửa sổ cho thầy (cache `features/priv_*.npz`) |
| `distill.py` | Thầy-trò, bỏ 1 người lồng nhau |
| `verify.py` | Kiểm chứng distill2: hoán vị cả quy trình lồng nhau, bootstrap theo người, từng cấu hình |
| `distill2.py` | Thầy ghép muộn, trò rút gọn, chia KSS theo đoạn, chọn cấu hình lồng nhau, kiểm định hoán vị |
