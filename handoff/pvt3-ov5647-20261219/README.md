# Phong tự chạy bài PVT với ESP32-P4 và OV5647

**[Tải PVT3_Phong.zip (3,24 MB)](https://github.com/Bui-Nguyen-Phong/driver-drowsiness-detection/raw/refs/heads/codex/esp32-p4-camera-packages/handoff/pvt3-ov5647-20261219/PVT3_Phong.zip)** · [Tệp đối chiếu SHA-256](./PVT3_Phong.zip.sha256) · Bản 19/12/2026

PVT (Psychomotor Vigilance Task) là bài đo thời gian phản ứng. Khi chấm đỏ hiện trên màn hình, Phong bấm phím cách. Máy tính đo thời gian từ lúc hiện chấm đến khi nhận phím. Cùng lúc đó, bo ESP32-P4 dùng ảnh từ OV5647 để dự báo phản ứng chậm. Cuối bài, ứng dụng đối chiếu dự báo với các lần bấm.

| Phong muốn làm gì? | Cần chuẩn bị | Kết quả |
|---|---|---|
| Tập bấm 60 giây | Máy tính có màn hình và bàn phím, làm mục 1 rồi mở ứng dụng ở mục 3 | Làm quen với tín hiệu, chưa có kết quả dự báo |
| Tự thử cả hệ thống | Thêm bo, camera, cáp dữ liệu. Làm lần lượt mục 1 đến 4 | Một phiên kỹ thuật 10 phút, tối đa 8 mốc đối chiếu |
| Đo thăm dò với người mới | Thống nhất người tham gia và cách đo với Ngọc trước khi bắt đầu | Kết quả được tổng hợp riêng ở mục 4 |

> **Trước khi nạp bo**<br>
> Gói có sẵn chương trình chạy trên bo (firmware) và hai mô hình. Không cần huấn luyện lại, webcam máy tính hay thiết bị đo điện não (EEG). Bản thử dùng cáp USB, không có trang web, Wi-Fi hoặc loa cảnh báo. **Nạp sẽ ghi đè chương trình khởi động, bảng phân vùng và ứng dụng cũ.** Hãy giữ bản khôi phục và sao lưu dữ liệu cần thiết trước. Nếu chưa có cách khôi phục, chỉ tập bấm trên máy tính hoặc dùng bo dự phòng. Hai bản đã biên dịch và kiểm tra bằng phần mềm, chưa xác nhận chạy trên bo thật.

## 1. Tải, giải nén và kiểm tra trên máy tính

1. Bấm **Tải PVT3_Phong.zip** ở trên. Nếu gặp trang xem tệp, mở [tệp ZIP](./PVT3_Phong.zip) rồi chọn **Download raw file**. Nếu GitHub báo 404, đăng nhập tài khoản có quyền xem kho rồi thử lại. Không cần tải toàn bộ kho bằng *Code → Download ZIP* hoặc lấy thêm hai gói ngày 11/12.
2. Giải nén toàn bộ vào thư mục mới, đường dẫn ngắn. Vào đúng thư mục có `verify.py`, `pc`, `board` và `firmware`. Giữ nguyên cấu trúc thư mục. Đừng chạy tệp từ cửa sổ xem bên trong ZIP.
3. Mở cửa sổ dòng lệnh đã kích hoạt **ESP-IDF 5.5.2** (bộ công cụ lập trình ESP32). Máy cần Python từ 3.10, Tk để mở giao diện và pySerial 3.5 để đọc cổng USB. Nếu chỉ tập bấm thì Python có đủ hai thư viện này là được.

### Windows · PowerShell trong môi trường ESP-IDF

Ví dụ đã giải nén vào `D:\PVT3`. Thay đường dẫn nếu cần.

```powershell
Set-Location D:\PVT3
python --version
python -B -X utf8 verify.py
python -c "import tkinter,serial; print(serial.VERSION)"
.\KIEM_TRA.cmd
```

### Linux · cửa sổ dòng lệnh có ESP-IDF

Ví dụ đã giải nén vào `~/PVT3`. Dùng máy có giao diện đồ họa và tài khoản có quyền mở cổng USB. Trong môi trường dùng `python3` thay cho `python`, đổi đồng nhất trong các lệnh dưới đây.

```bash
cd ~/PVT3
python --version
python -B -X utf8 verify.py
python -c "import tkinter,serial; print(serial.VERSION)"
python -B -X utf8 pc/kiem_tra.py
python -B -X utf8 pc/test_station.py
(cd pc && python -B -X utf8 -c "import phong; print(phong.BUNDLE)")
```

**Chỉ đi tiếp khi** kiểm tra tệp báo `PASS 58 files`, phiên bản pySerial là `3.5`, các bài kiểm tra bằng dữ liệu giả lập chạy thành công và mã mô hình là `e7058e645d97274e`. Các lệnh này chưa ghi gì lên bo.

- Thiếu `serial` thì chạy `python -m pip install -r pc/requirements.txt` trong chính môi trường đang dùng rồi kiểm tra lại. Thiếu `tkinter` thì dùng bản Python có Tcl/Tk hoặc cài gói Tk tương ứng với Python trên Linux.
- Nếu báo `Check failed`, giải nén lại vào thư mục trống. Để kiểm tra ZIP trước khi giải nén, tại thư mục tải về chạy `Get-FileHash .\PVT3_Phong.zip -Algorithm SHA256` trên Windows hoặc `sha256sum PVT3_Phong.zip` trên Linux. Mã SHA-256 dùng để phát hiện tệp tải thiếu hoặc bị thay đổi. Kết quả cần trùng `c3c7fdb5f009ebda5f50f230789acb01d39b3de6f39bced7455473b5f4b15bba`.

## 2. Chọn đúng bản cho bo và nạp một lần

**Kiểm tra phần cứng trước.** Ngắt nguồn khi lắp cáp camera. Đối chiếu chiều cáp, nguồn và cấu hình bên dưới. Nếu khác cấu hình hoặc bo có bảo vệ nạp riêng, dừng trước lệnh ghi và gửi Ngọc thông tin bo.

| Thành phần | Cấu hình của gói |
|---|---|
| Camera | OV5647 qua cổng camera MIPI-CSI, cấu hình cảm biến 800 × 800 ở 50 ảnh/giây |
| Chân điều khiển | SDA 7, SCL 8, bus 0 ở 100 kHz, reset và PWDN đặt −1 |
| Bộ nhớ | Flash 16 MB chế độ DIO 80 MHz, bộ nhớ ngoài PSRAM 32 MB ở 200 MHz |

Cắm cáp **truyền dữ liệu** vào cổng USB Serial/JTAG của P4. Đóng ứng dụng PVT và chương trình theo dõi cổng. Chạy `python -m serial.tools.list_ports` trước và sau khi cắm để tìm cổng vừa xuất hiện. Thay `COM7` hoặc `/dev/ttyACM0` bằng cổng thực tế trong mọi lệnh.

**Đọc phiên bản chip và dung lượng flash.** Chọn đúng nhóm lệnh theo hệ điều hành.

```powershell
# Windows
python -m esptool --chip esp32p4 -p COM7 chip_id
python -m esptool --chip esp32p4 -p COM7 flash_id
```

```bash
# Linux
python -m esptool --chip esp32p4 -p /dev/ttyACM0 chip_id
python -m esptool --chip esp32p4 -p /dev/ttyACM0 flash_id
```

Đọc dòng có chữ `revision` của chip và dung lượng flash. Nếu chưa đọc được hoặc dung lượng khác 16 MB, dừng ở đây. Chọn thư mục theo **phiên bản chip**, không dựa vào tên in trên bo.

| Phiên bản chip ESP32-P4 | Chọn đúng một thư mục |
|---|---|
| v0.1 đến v1.99, gồm v1.3 | `firmware/pre3` |
| v3.0 đến v3.99 | `firmware/rev3` |
| v0.0, 2.x, chưa rõ hoặc ngoài hai dải trên | Không nạp các bản này |

**Nạp sau khi đã sao lưu.** Ví dụ dưới đây dùng `pre3`. Nếu chip là v3.x, đổi `pre3` thành `rev3` ở dòng đầu. Chỉ chạy một nhóm lệnh. Giữ dấu ngoặc kép quanh `"@flash_args"`. Tệp này chứa vị trí ghi của từng phần.

```powershell
# Windows
Set-Location firmware/pre3
python -m esptool --chip esp32p4 -p COM7 -b 460800 --before default_reset --after hard_reset write_flash "@flash_args"
Set-Location ../..
```

```bash
# Linux
cd firmware/pre3
python -m esptool --chip esp32p4 -p /dev/ttyACM0 -b 460800 --before default_reset --after hard_reset write_flash "@flash_args"
cd ../..
```

Đợi ghi và kiểm tra xong, bo khởi động lại. Nếu báo lỗi, lưu dòng lỗi đầu tiên, kiểm tra cáp, cổng và phiên bản chip. Không ép nạp hoặc xóa toàn bộ flash. Khi đo các phiên tiếp theo với cùng bản đã nạp, chuyển thẳng sang mục 3.

## 3. Phong tự làm bài lần đầu

Mở `MO_PVT.cmd` trên Windows hoặc chạy lệnh sau từ thư mục có `verify.py` trên cả hai hệ điều hành.

```text
python -B -X utf8 pc/phong.py
```

1. **Kiểm tra trước khi đo.** Ngồi tại bàn, đặt OV5647 gần màn hình, đủ sáng, chỉ một người trong khung. Chọn đúng cổng rồi bấm **Kết nối / thử lại**. Quan sát khoảng 2 phút. Cần thấy **Đã nối**, **1 mặt**, **Mắt rõ** và ít nhất 6 mẫu/giây ổn định. Nếu chỉ tập bấm, có thể bỏ qua kết nối.
2. **Nhập mã người** như `P101`, không nhập tên thật. Dùng 1–32 ký tự gồm chữ không dấu, số, gạch ngang hoặc gạch dưới. Chỉ tích ô đồng ý khi người tham gia đã hiểu và đồng ý lưu số đo. **Khi Phong tự thử, để trống ô “Phiên của người mới đã đăng ký”.**
3. **Bấm “1. Tập bấm 60 giây”.** Nhìn dấu cộng. Mỗi khi thấy chấm đỏ, bấm và nhả phím cách (SPACE) một lần nhanh nhất có thể. Không giữ phím, không đoán trước. Tập đủ 60 giây.
4. **Giữ nguyên mã người và cửa sổ ứng dụng.** Khi đã tập xong và tín hiệu đạt yêu cầu, bấm **“2. Đo với bo 10 phút”**. Sau 2 giây chuẩn bị, làm giống lúc tập. Máy tính tự gửi giờ bắt đầu và bo đặt lại mốc cá nhân. Không cần gõ lệnh nào khác. Điểm dự báo được ẩn trong bài.
5. **Giữ cửa sổ ở phía trước suốt bài.** Không chuyển cửa sổ, rút dây, khởi động lại bo hoặc khóa màn hình. Nhấn Esc nếu cần dừng. Chỉ thử tại chỗ, không cố gây buồn ngủ. Nếu gián đoạn, ghi lý do và giữ lượt đó riêng.
6. **Đợi hết 600 giây.** Ghi lại dòng “Thử kỹ thuật • Chấm được …/8 mốc” và xem thư mục kết quả ở mục 4. Ví dụ 6/8 nghĩa là có đủ dữ liệu để đối chiếu ở 6 mốc, chưa cho biết dự báo đúng bao nhiêu mốc.

## 4. Lấy kết quả gửi Ngọc

**Phong tự thử** → mở `pc/data/`, tìm thư mục mới nhất có đuôi `_pvt` và `scope.txt` ghi `technical`. Thư mục `_practice` chỉ là lượt tập. Gửi riêng cho Ngọc **`slide.csv` và `tung_moc.csv` của phiên vừa đo** nếu được phép chia sẻ. Lượt kỹ thuật có kết quả riêng và được loại khỏi bảng tổng hợp người mới.

Mẫu tin nhắn để gửi kèm kết quả, thay phần trong ngoặc vuông bằng số thực tế.

> Phong tự thử kỹ thuật · P4 [phiên bản chip] + OV5647 · PVT3 e7058e645d97274e<br>
> Đã thử [số lượt], hoàn thành [số lượt], gián đoạn [số lượt và lý do].<br>
> Phiên [mã] chấm được [số mốc]/8. Tốc độ quan sát trước bài [số mẫu/giây]. Vấn đề gặp phải [nếu có].

**Khi đo thăm dò người mới** → dùng mã riêng cho mỗi người. Chỉ tích ô người mới khi đã đăng ký lượt đó trước khi làm bài. Không lựa chọn lượt theo kết quả đã xem. Sau khi hoàn tất, chạy `TONG_HOP.cmd` hoặc `python -B -X utf8 pc/result.py`. Gửi hai tệp `slide.csv` và `tung_moc.csv` trong `pc/tong_hop_...` cùng số lượt gián đoạn, thiếu dữ liệu hoặc bị loại và lý do. Báo riêng số người và số lượt.

Ứng dụng không lưu video hay âm thanh. Các tệp vẫn chứa thời gian phản ứng và số đo khuôn mặt, mắt. Giữ dữ liệu gốc tại máy, không đăng lên GitHub. Chỉ chia sẻ riêng những tệp đã được đồng ý. Tệp `sessions.csv` tổng có đường dẫn trên máy, không cần gửi.

### Nếu gặp lỗi

| Dấu hiệu | Cách xử lý |
|---|---|
| Không thấy cổng hoặc cổng đang bận | Kiểm tra cáp dữ liệu, cổng USB Serial/JTAG, quyền mở cổng và tên cổng sau khi bo khởi động lại. Đóng cửa sổ theo dõi cổng trước khi kết nối lại. |
| Không nhận dữ liệu | Đóng ứng dụng, mở trình theo dõi USB ở 115200, nhấn reset. Tìm `PVT3 dual model PASS`, `PFLD embedded-vector check PASS`, `Eye embedded-vector check PASS` rồi các dòng `health`. Ghi dòng lỗi đầu tiên và đóng trình theo dõi trước khi mở ứng dụng. |
| Sai phiên bản mô hình | Kiểm tra ứng dụng và bản nạp đều từ ZIP này, mã `e7058e645d97274e`. |
| Chưa thấy rõ mặt, mắt hoặc dưới 6 mẫu/giây | Chỉnh hướng camera, ánh sáng, khoảng cách và bỏ người thứ hai khỏi khung. Đợi tín hiệu ổn định. |
| Ứng dụng yêu cầu tập lại hoặc chờ đồng bộ | Tập đủ 60 giây trong cùng cửa sổ với cùng mã người. Nếu đang kiểm tra giờ qua USB, đợi thêm ít nhất 5 giây rồi thử lại. |
| Mất tiêu điểm, mất tín hiệu hoặc không đồng bộ được giờ | Ghi nhận phiên gián đoạn. Kiểm tra kết nối, đóng ứng dụng nặng và làm lại từ đầu khi máy ổn định. |
| 0/8 mốc hoặc thiếu mốc | Xem cột `reason` trong `predictions.csv` và đối chiếu `tung_moc.csv`. Kiểm tra đủ 720 mẫu miệng hợp lệ ban đầu, tỷ lệ quan sát mắt ít nhất 80% ở từng nửa phút, tốc độ và số lần bấm hợp lệ. |
| “Chưa có bài người mới hoàn tất và đạt kiểm tra” | Đây là tình huống dự kiến khi mới tự thử. Dùng hai tệp của từng phiên kỹ thuật ở `pc/data/`. Không đổi nhãn phiên để đưa vào tổng hợp. |

## 5. Đọc số liệu để trình bày

Từ giây 120 đến giây 540, mỗi phút có một mốc dự báo. Ví dụ tại giây 120, hệ thống đối chiếu với phản ứng từ giây 150 đến trước giây 180. Khoảng tương lai này và 60 giây ngay trước mốc dự báo đều cần ít nhất 3 lần bấm hợp lệ mỗi khoảng. Tín hiệu và lần bấm tương ứng phải cùng nằm trong khoảng, thời gian phản ứng từ 100 mili giây. Trung bình từ 450 mili giây được quy ước là phản ứng chậm. “Mới chậm” nghĩa là trước đó bình thường và sau đó chậm. Không quy `UNKNOWN` hoặc thiếu dữ liệu thành bình thường.

- `slide.csv` có hai dòng cho hai cách học trên cùng một phiên. `scored/planned` là số mốc chấm được trên số dự kiến. `detected/slow` là số phát hiện đúng trên số mốc chậm. `false_alarm/normal` là số báo nhầm trên số mốc bình thường. `new_detected/new_slow` xét riêng các mốc mới chuyển chậm. `ba_pct` là trung bình hai tỷ lệ nhận đúng lớp chậm và bình thường, ghi `NA` nếu thiếu một lớp.
- `tung_moc.csv` đối chiếu từng mốc. `predictions.csv` giữ điểm, ngưỡng và trạng thái dự báo. `lock.json` ghi mã kiểm tệp và độ lệch giờ ước lượng. `board.jsonl`, `events.jsonl` và `sync.json` giữ dữ liệu bo, thao tác phím và đồng bộ giờ. Nếu thiếu `scope.txt`, phiên chưa được chấm hoàn chỉnh.
- Trên slide, ghi rõ số người, số lượt và số mốc đủ dữ liệu. Một lượt Phong tự thử chỉ cho biết hệ thống hoạt động thế nào trong lượt đó. Phản ứng chậm chưa xác nhận người tham gia ngủ sinh lý.

## 6. Thông tin kỹ thuật để tra cứu

- Firmware độc lập lấy mẫu mặt tối đa khoảng 12 lần/giây và mắt khoảng 5 lần/giây. Bo chạy HumanFaceDetect, PFLD và open-closed-eye-0001 số nguyên 8 bit, 36 số gồm tỷ lệ mẫu mở miệng M0, kết hợp trung bình điểm 36 và điểm riêng từ 6 số mắt. Nguồn điểm mặt trên bo khác khung mặt YuNet dùng khi chấm DROZY.
- Bản `direct` học nhãn phản ứng. Bản `eeg` học 75% nhãn và 25% điểm thầy điện não. Đã học lại hai bộ trên đủ 13 người, 217 mốc DROZY lịch cũ mắt 96. Ngưỡng lấy từ điểm ngoài người học cho từng cách học, giới hạn tỷ lệ nhầm trong chọn ngưỡng 20%. Ngưỡng direct 0,5154348426, eeg 0,5196037888. Cả hai chỉ dùng camera lúc chạy. Không gán độ đúng 72,73% cho bộ cố định này hoặc cho bo.
- Giờ bo là giờ nhận khung từ bộ đệm. Bài PVT dùng giờ phần mềm vẽ và nhận phím. Máy tính chọn lần trao đổi USB có thời gian khứ hồi ngắn, hẹn giờ bắt đầu và kiểm lại trong phiên. Loại khi độ lệch ước lượng cộng nửa thời gian khứ hồi vượt 50 mili giây, thiếu kiểm đầu/cuối hoặc mất đồng bộ. Đây là quy tắc kỹ thuật thăm dò, chưa đo độ trễ vật lý.
- Đã biên dịch hai bản. Kiểm C/Python trên 217 đầu vào lưu sẵn cho cùng quyết định cả hai cách học, sai khác điểm thành phần lớn nhất khoảng 1,27 × 10⁻⁷. Đã thử số giả lập 600 giây, thiếu dữ liệu, gói lỗi và sai giờ. **Chưa thử trên bo thật**. Ghi rõ đây là phép thử bổ sung và tình trạng phần cứng khi báo cáo.

Mã nghiên cứu xuất hệ số cần có dữ liệu gốc trên máy Ngọc. Phong không cần chạy bước huấn luyện. Xem `NGUON.md` trong ZIP để biết các thành phần sử dụng.

Nếu cần tự biên dịch, chạy `python board/tools/build_firmware.py --revision pre3 build` hoặc đổi `pre3` thành `rev3` theo chip. Cần truy cập kho thư viện Espressif nếu máy chưa có các thư viện trong `board/dependencies.lock`. Thao tác này không tự cập nhật hai bản nạp sẵn trong `firmware/`.
