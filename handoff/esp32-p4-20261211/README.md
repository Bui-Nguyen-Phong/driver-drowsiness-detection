# Hai gói thử camera trên ESP32-P4

Tải **từng ZIP bên dưới**, giải nén vào hai thư mục riêng và làm theo `README.md` bên trong. Cả hai dùng **ESP-IDF 5.5.2**, **OV5647 nối MIPI-CSI**. Đây là hai dự án độc lập để nạp thử lần lượt, chưa phải một chương trình chạy đồng thời cả KSS và PVT.

| Gói | Chức năng | Dung lượng ZIP | Firmware có sẵn |
|---|---|---:|---|
| [KSS_FROZEN120](KSS_FROZEN120_OV5647_MIPI_CSI_ESP32_P4_20261211.zip) | Phân loại mức buồn ngủ theo nhãn KSS, dùng lịch sử camera 120 giây | 61.538.193 byte, khoảng 61,54 MB | pre3 (v0.1–v1.x) và rev3 (v3.x) |
| [PVT36_EEG_STUDENT](PVT36_EEG_STUDENT_OV5647_MIPI_CSI_ESP32_P4_20261211.zip) | Tạo 36 đầu vào từ camera; dự báo thời gian phản ứng PVT trung bình ≥450 ms trong khoảng 30–60 giây phía trước | 119.337.662 byte, khoảng 119,34 MB | pre3 (v0.1–v1.x); rev3 có mã nguồn/cấu hình để build |

KSS là thang tự đánh giá buồn ngủ; PVT là bài kiểm tra thời gian phản ứng. Gói KSS không học từ EEG. Gói PVT đã học từ EEG (điện não đồ) khi huấn luyện, nhưng **khi chạy chỉ cần camera**.

## Tải đúng tệp

Hai ZIP được lưu bằng **Git LFS**, cơ chế lưu tệp lớn của Git. Trên GitHub, mở từng tệp và chọn **Download raw file**. Nếu tệp tải về chỉ khoảng 130 byte và chứa dòng `version https://git-lfs.github.com/spec/v1`, đó chỉ là tệp trỏ; chưa phải ZIP đầy đủ. Không dùng nút `Code → Download ZIP` để thay cho hai gói riêng này, vì bản tải cả kho có thể chỉ chứa các tệp trỏ LFS.

Nếu tải bằng Git, cài Git LFS rồi chạy:

```powershell
git lfs install
git clone --branch codex/esp32-p4-camera-packages --single-branch https://github.com/Bui-Nguyen-Phong/driver-drowsiness-detection.git
cd driver-drowsiness-detection
git lfs pull
cd handoff/esp32-p4-20261211
Get-FileHash -Algorithm SHA256 -Path *.zip
```

So sánh mã SHA-256 (mã kiểm tra nội dung tệp) với [SHA256SUMS.txt](SHA256SUMS.txt). Tệp [packages.json](packages.json) cũng ghi kích thước và mã kiểm tra của từng gói. Hai ZIP giữ nguyên từng byte của bản bàn giao ngày 11/12/2026; không đóng gói lại khi đưa lên nhánh này.

## Trước khi nạp

1. Xác định phiên bản chip P4, tên kit, flash/PSRAM và chân điều khiển camera. Chọn đúng `pre3` hoặc `rev3`; không ép nạp firmware sai phiên bản chip.
2. Giải nén cả gói, đọc README bên trong; không lấy riêng thư mục `models`. Mỗi gói đã có mã nguồn, thư viện, mô hình, hướng dẫn và công cụ ghi kết quả.
3. Chạy `python tools/verify_package.py` trong từng dự án để kiểm tệp trước khi sửa cấu hình hoặc build.
4. Dùng terminal ESP-IDF 5.5.2 để cấu hình, build và nạp theo hướng dẫn trong gói. SDK ESP-IDF và bộ công cụ biên dịch cần cài riêng.
5. Giữ lại log khởi động và log chạy camera để đối chiếu tốc độ, bộ nhớ và kết quả.

**PVT cần flash 16 MB và PSRAM 32 MB theo cấu hình hiện tại.** Ứng dụng pre3 là 15.552.048 byte, phân vùng ứng dụng còn 176.592 byte; không tự thêm mô hình hoặc giao diện lớn mà bỏ qua kiểm dung lượng. ZIP lớn vì còn kèm mã nguồn, thư viện và mô hình gốc để đối chiếu; không nạp toàn bộ ZIP lên bo.

**Cả hai gói chưa được nạp hoặc thử trên bo thật.** Đã kiểm biên dịch và số học trên máy tính; tốc độ thực tế, RAM đỉnh và độ đúng trên P4 chưa đo. Chỉ số BA lịch sử 67,66% của phương pháp PVT không phải độ đúng đã đo trên firmware này.

Riêng PVT rev3 chưa có firmware sẵn vì bước chạy trình biên dịch trong môi trường chuẩn bị bị lỗi hệ thống duyệt lệnh; thử trong môi trường giới hạn gặp lỗi Windows DLL 623. Có mã nguồn và cấu hình `--revision rev3` để người nhận build đúng cho chip v3. Chi tiết bằng chứng kiểm và giới hạn nằm trong `docs/VALIDATION.md` của từng gói.
