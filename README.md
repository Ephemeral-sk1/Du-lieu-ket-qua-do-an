# Dữ liệu, kết quả đồ án — Phát hiện dữ liệu bất thường và đánh giá độ tin cậy của hệ thống thị giác UAV

- **Sinh viên thực hiện:** Thái Kinh Bang (MSSV: 2410200)
- **Đơn vị:** Trường Đại học Bách Khoa — ĐHQG TP.HCM
- **Giảng viên hướng dẫn:** GS. Phan Thành An, ThS. Trần Anh Dũng, ThS. Nguyễn Văn Gia Thịnh
- **Đề tài:** Chủ đề 17 — *Phát hiện dữ liệu bất thường và đánh giá độ tin cậy của hệ thống thị giác UAV*

---

## Hệ thống 3 repository liên kết của đồ án

Do dung lượng dữ liệu ảnh và trọng số mô hình vượt khuyến nghị cho một repository đơn lẻ trên GitHub, toàn bộ đồ án được tổ chức thành 3 repository liên quan chặt chẽ với nhau:

| Repository | Nội dung | Dung lượng |
|---|---|---|
| [**Du-lieu-ket-qua-do-an**](https://github.com/Ephemeral-sk1/Du-lieu-ket-qua-do-an) *(repo này)* | Mã nguồn thực nghiệm (`.py`), bảng số liệu (`.csv`, `.txt`, `.npz`), hình ảnh báo cáo | ~3 MB |
| [**Du-lieu-MidAir-Split**](https://github.com/Ephemeral-sk1/Du-lieu-MidAir-Split) | Bộ dữ liệu 1.600 ảnh RGB (camera trái Mid-Air) đã chia theo quỹ đạo (`train/`, `val/`, `test/`) | ~337 MB |
| [**Ket-qua-PatchCore-CV**](https://github.com/Ephemeral-sk1/Ket-qua-PatchCore-CV) | Kết quả dự đoán và trọng số mô hình (`model.ckpt`) của 4 cách chia quỹ đạo (`A_67`, `B_12`, `C_34`, `D_56`) | ~557 MB |

---

## Cấu trúc thư mục trong repository này

### 1. Mã nguồn thực nghiệm (Chương 3)
- `prepare_dataset.py` — Lấy mẫu 100 ảnh cách đều theo thời gian từ mỗi quỹ đạo Mid-Air và chia theo quỹ đạo (`MidAir_Split`, Mục 3.1).
- `train_midair.py` — Huấn luyện mô hình PatchCore (`backbone="resnet18"`) qua thư viện Anomalib (Mục 3.2).
- `score_image.py` — Chấm điểm bất thường thô cho từng ảnh (`diem_tung_anh.csv`).
- `cv_splits.py` — Thực nghiệm lặp lại trên 4 cách chia quỹ đạo sunny: `A_67`, `B_12`, `C_34`, `D_56` (Mục 3.1, 3.4).
- `simple_stats.py` — Tính 5 phép đo ảnh đơn giản không cần huấn luyện: độ sáng, độ tương phản, độ bão hòa màu, độ nét (Laplacian), kênh tối (Mục 3.3, 3.4).
- `make_report_table.py` — Tổng hợp toàn bộ bảng số liệu Mục 3.4 (Bảng 3–8) và vẽ biểu đồ phân phối (`hinh_phan_phoi.png` — Hình 1).
- `doichung.py` — Thí nghiệm đối chứng với 5 kiểu bất thường nhân tạo trên cách chia `A_67` (Mục 3.5, Bảng 9).
- `anomaly_map.py` — Phân tích khoảng cách theo patch `d(p)` và vẽ bản đồ bất thường (`ket_qua_buoc2/`, Mục 3.6, Bảng 10, Hình 3–4).
- `check_size.py`, `test.py`, `test_setup.py` — Script tiện ích kiểm tra kích thước ảnh, tạo ảnh tổng quan quỹ đạo (`contact.jpg`) và kiểm tra cài đặt Anomalib.

### 2. Dữ liệu kết quả & hình ảnh báo cáo
- `bang_so_lieu_muc3.txt` — Tổng hợp đầy đủ các bảng số liệu Mục 3.4 (Bảng 3–8).
- `cv_A_67.csv`, `cv_B_12.csv`, `cv_C_34.csv`, `cv_D_56.csv` — Điểm bất thường từng ảnh cho từng cách chia quỹ đạo.
- `cv_tom_tat.csv` — Bảng tóm tắt image-AUROC trung bình và độ lệch chuẩn qua 4 cách chia (Bảng 3).
- `dac_trung_don_gian.csv` — Giá trị 5 phép đo ảnh đơn giản trên toàn bộ 1.600 ảnh (Bảng 4).
- `diem_tung_anh.csv`, `ket_qua_theo_nhom.csv` — Kết quả chấm điểm từng ảnh và lần chạy đầu theo nhóm.
- `scores_A67.npz`, `scores_noise256.npz` — Số liệu thí nghiệm đối chứng với bất thường nhân tạo (Bảng 9).
- `hinh_phan_phoi.png` — Hình 1 trong báo cáo (phân phối điểm PatchCore, độ bão hòa màu, độ tương phản theo quỹ đạo).
- `contact.jpg` — Ảnh xem nhanh 13 quỹ đạo `midair1`–`midair13`.
- `ket_qua_buoc2/` — Hình 3 (`hinh1_anomaly_map.png`), Hình 4 (`hinh2_phan_bo.png`) và số liệu phân tích theo patch (`so_lieu_buoc2.npz`).

---

## Tóm tắt kết quả chính (Bảng 3 — image-AUROC qua 4 cách chia)

| Nhóm bất thường | PatchCore (TB ± độ lệch) | Phép đo đơn giản tốt nhất |
|---|---:|---|
| `sunset` | `0.716 ± 0.091` (0.609 – 0.809) | Tương phản: `0.950` |
| `foggy` | `0.487 ± 0.118` (0.366 – 0.594) | Bão hòa: `0.949` |
| `cloudy` | `0.343 ± 0.126` (0.210 – 0.514) | Tương phản: `0.703` |
| `ple` | `0.968 ± 0.010` (0.959 – 0.981) | Bão hòa: `0.962` |

---

## Hướng dẫn tái lập nhanh

1. Tải bộ dữ liệu đã chia từ [**Du-lieu-MidAir-Split**](https://github.com/Ephemeral-sk1/Du-lieu-MidAir-Split) và đặt vào thư mục `datasets/MidAir_Split/`.
2. **Lưu ý cấu hình đường dẫn:** Trước khi chạy lại các script thực nghiệm/huấn luyện trên máy cục bộ, hãy cập nhật biến đường dẫn gốc `BASE` / `ROOT` (hiện đang đặt theo máy tác giả tại `D:\BKU\doxan\...`) trong `prepare_dataset.py`, `train_midair.py`, `simple_stats.py`, `check_size.py` và `test.py` cho khớp với thư mục `datasets/MidAir_Split/` trên máy của bạn.
3. (Tuỳ chọn) Tải sẵn trọng số mô hình 4 cách chia từ [**Ket-qua-PatchCore-CV**](https://github.com/Ephemeral-sk1/Ket-qua-PatchCore-CV) và đặt vào `results/Patchcore/`.
4. Tạo lại toàn bộ bảng số liệu và Hình 1 từ các file `.csv` có sẵn:
```bash
python make_report_table.py
```
5. Ảnh bất thường nhân tạo (`synthetic_A67`, ~1.31 GB) không lưu trực tiếp trên GitHub nhưng có thể tái tạo bằng `doichung.py` từ tập `sunny6`, `sunny7` trong `Du-lieu-MidAir-Split`.

---

## Giấy phép (License)

- Mã nguồn trong kho lưu trữ này được phát hành theo giấy phép **MIT** (xem tệp `LICENSE`).
- Các hình ảnh và đầu ra trực quan tạo từ bộ dữ liệu **Mid-Air** tuân theo giấy phép gốc `CC BY-NC-SA 4.0` (Fonder & Van Droogenbroeck, CVPRW 2019, https://midair.ulg.ac.be).
