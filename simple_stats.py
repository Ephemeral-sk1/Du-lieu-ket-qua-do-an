"""
So sánh PatchCore với các phép đo ảnh ĐƠN GIẢN (không cần học gì, không cần Anomalib).

Cách chạy:
    python simple_stats.py

Với mỗi ảnh đo 5 con số: độ sáng, độ tương phản, độ bão hòa màu, độ nét, độ mờ sương (kênh tối).
Sau đó tính AUROC của từng con số theo đúng 4 cách chia trong cv_splits.py
(so với ảnh sunny giữ lại, gộp 2 quỹ đạo), rồi in cạnh kết quả PatchCore (cv_tom_tat.csv).
Lần chạy đầu đọc ~1600 ảnh (khoảng 1 phút); kết quả lưu ở dac_trung_don_gian.csv và lần sau dùng lại.
"""
import csv
import os
import sys

import cv2
import numpy as np

ROOT = r"D:\BKU\doxan\Newfolder\MidAir_PatchCore_Project\datasets\MidAir_Split"
OUT_CSV = "dac_trung_don_gian.csv"
SIZE = 256   # thu nhỏ về 256x256 (cùng cỡ PatchCore nhìn thấy) cho nhanh và công bằng

SUBDIRS = ["train/normal", "val/normal", "test/normal", "val/abnormal",
           "test/abnormal_sunset", "test/abnormal_foggy",
           "test/abnormal_cloudy", "test/abnormal_ple"]

FEATURES = {                       # khóa -> tên hiển thị
    "do_sang":    "Độ sáng",
    "tuong_phan": "Tương phản",
    "bao_hoa":    "Bão hòa",
    "do_net":     "Độ nét",
    "kenh_toi":   "Kênh tối",
}


def measure(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = cv2.erode(img.min(axis=2), np.ones((15, 15), np.uint8))   # kênh tối: sương mù làm nó sáng lên
    return {
        "do_sang":    float(gray.mean()),
        "tuong_phan": float(gray.std()),
        "bao_hoa":    float(hsv[:, :, 1].mean()),
        "do_net":     float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "kenh_toi":   float(dark.mean()),
    }


def collect(root):
    rows = []
    for sub in SUBDIRS:
        folder = os.path.join(root, *sub.split("/"))
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        for i, f in enumerate(files):
            m = measure(os.path.join(folder, f))
            if m is None:
                print(f"  [bỏ qua] không đọc được: {f}")
                continue
            rows.append({"traj": f.split("_")[0], "file": f, **m})
        print(f"  {sub:24s} {len(files)} ảnh")
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["traj", "file"] + list(FEATURES))
        w.writeheader()
        w.writerows(rows)
    print(f"Đã lưu: {OUT_CSV}")
    return rows


def load_csv():
    with open(OUT_CSV, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in FEATURES:
            r[k] = float(r[k])
    return rows


def analyze(rows):
    from cv_splits import SPLITS, GROUPS, auroc, mean_sd

    # by[traj][feature] = danh sách giá trị
    by = {}
    for r in rows:
        d = by.setdefault(r["traj"], {k: [] for k in FEATURES})
        for k in FEATURES:
            d[k].append(r[k])

    def vals(trajs, f):
        return [v for t in trajs if t in by for v in by[t][f]]

    #Bảng 1: giá trị trung bình thực tế
    sunny_all = [t for t in by if t.startswith("sunny")]
    print("\n=== GIÁ TRỊ TRUNG BÌNH CỦA TỪNG NHÓM ẢNH ===")
    print(f"{'nhóm':10s} " + " ".join(f"{n:>11s}" for n in FEATURES.values()))
    for name, trajs in [("sunny", sunny_all)] + list(GROUPS.items()):
        print(f"{name:10s} " + " ".join(f"{np.mean(vals(trajs, f)):11.2f}" for f in FEATURES))

    #Bảng 2: AUROC từng đặc trưng, qua 4 cách chia ----
    # a[g][f] = [AUROC ở từng cách chia]
    a = {g: {f: [] for f in FEATURES} for g in GROUPS}
    for name, held_ids in SPLITS.items():
        held_trajs = [f"sunny{i}" for i in held_ids]
        for g, ts in GROUPS.items():
            for f in FEATURES:
                a[g][f].append(auroc(vals(held_trajs, f), vals(ts, f)))

    print("\n=== KHẢ NĂNG TÁCH KHỎI ẢNH NẮNG CỦA TỪNG PHÉP ĐO (AUROC, trung bình 4 cách chia) ===")
    print("Mũi tên = ảnh của nhóm đó có số đo CAO hơn (↑) hay THẤP hơn (↓) ảnh nắng. Trong ngoặc = cách chia tệ nhất.")
    print(f"{'nhóm':8s} " + " ".join(f"{n:>14s}" for n in FEATURES.values()))
    best = {}
    for g in GROUPS:
        cells = []
        for f in FEATURES:
            v = a[g][f]
            m, _ = mean_sd(v)
            arrow = "↑" if m >= 0.5 else "↓"
            sep = v if m >= 0.5 else [1 - x for x in v]     # đưa về cùng chiều để so sánh
            sm, _ = mean_sd(sep)
            cells.append(f"{sm:.2f}{arrow}({min(sep):.2f})")
            if g not in best or sm > best[g][1]:
                best[g] = (FEATURES[f], sm)
        print(f"{g:8s} " + " ".join(f"{c:>14s}" for c in cells))

    print("\n=== PHÉP ĐO ĐƠN GIẢN TỐT NHẤT CHO TỪNG NHÓM ===")
    pc = {}
    if os.path.exists("cv_tom_tat.csv"):
        with open("cv_tom_tat.csv", encoding="utf-8") as fh:
            pc = {r["group"]: float(r["mean_AUROC"]) for r in csv.DictReader(fh)}
    print(f"{'nhóm':8s} {'phép đo tốt nhất':>18s} {'AUROC':>7s} {'PatchCore':>10s}")
    for g in GROUPS:
        p = f"{pc[g]:.3f}" if g in pc else "(chưa có)"
        print(f"{g:8s} {best[g][0]:>18s} {best[g][1]:7.3f} {p:>10s}")
    print("\nLưu ý: AUROC của phép đo đơn giản đã chọn chiều tốt nhất (↑ hoặc ↓) nên hơi lạc quan;"
          "\nAUROC của PatchCore có chiều cố định (điểm cao = bất thường), không được chọn lại chiều.")


def main():
    global ROOT
    if len(sys.argv) > 1:
        ROOT = sys.argv[1]
    if os.path.exists(OUT_CSV):
        print(f"Dùng lại {OUT_CSV} (xóa file này nếu muốn đo lại).")
        rows = load_csv()
    else:
        print("Đo đặc trưng từng ảnh...")
        rows = collect(ROOT)
    analyze(rows)


if __name__ == "__main__":
    main()