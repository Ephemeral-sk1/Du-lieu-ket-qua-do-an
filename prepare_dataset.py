import os
import shutil

# ============================================================
# Chia dữ liệu Mid-Air THEO QUỸ ĐẠO (mỗi thư mục midairN.frames = 1 quỹ đạo)
#   Bình thường = sunny.  Bất thường = sunset / foggy / cloudy (+ ple làm thử nghiệm cực hạn)
# ============================================================
BASE = r"D:\BKU\doxan\Newfolder\MidAir_PatchCore_Project\datasets"
OUT = os.path.join(BASE, "MidAir_Split")   # thư mục MỚI, không đụng vào MidAir_Custom cũ
IMAGES_PER_FOLDER = 100                    # số ảnh rút ra từ mỗi quỹ đạo (cách đều theo thời gian)
EXTS = (".jpg", ".jpeg", ".png")

# (thư mục nguồn, thư mục đích bên trong OUT, tiền tố tên file)
PLAN = [
    # --- TRAIN: chỉ ảnh sunny ---
    ("midair1.frames", "train/normal", "sunny1"),
    ("midair2.frames", "train/normal", "sunny2"),
    ("midair3.frames", "train/normal", "sunny3"),
    ("midair4.frames", "train/normal", "sunny4"),
    ("midair5.frames", "train/normal", "sunny5"),

    # --- KIỂM ĐỊNH (val): chọn ngưỡng. Quỹ đạo khác hẳn train và test ---
    ("midair6.frames",  "val/normal",   "sunny6"),
    ("midair8.frames",  "val/abnormal", "sunset8"),
    ("midair10.frames", "val/abnormal", "foggy10"),
    ("midair12.frames", "val/abnormal", "cloudy12"),

    # --- KIỂM THỬ (test): lấy kết quả cuối cho báo cáo, mỗi nhóm thời tiết 1 thư mục riêng ---
    ("midair7.frames",  "test/normal",          "sunny7"),
    ("midair9.frames",  "test/abnormal_sunset", "sunset9"),
    ("midair11.frames", "test/abnormal_foggy",  "foggy11"),
    ("midair13.frames", "test/abnormal_cloudy", "cloudy13"),

    # --- CỰC HẠN: môi trường khác hẳn (ple), báo cáo riêng ---
    ("ple1", "test/abnormal_ple", "ple1_fall"),
    ("ple2", "test/abnormal_ple", "ple2_spring"),
    ("ple3", "test/abnormal_ple", "ple3_winter"),
]


def list_frames(folder):
    """Quét cả thư mục con (giống test.py), trả về danh sách ảnh đã sắp xếp theo thứ tự."""
    out = []
    for root, _, files in os.walk(folder):
        out += [os.path.join(root, f) for f in files if f.lower().endswith(EXTS)]
    return sorted(out)


def pick_evenly(items, n):
    """Chọn n phần tử cách đều. Nếu có ít hơn n ảnh thì lấy hết (không bị lỗi bước nhảy = 0)."""
    total = len(items)
    n = min(n, total)
    return [items[i * total // n] for i in range(n)]


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"'{OUT}' đã tồn tại. Hãy xóa hoặc đổi tên rồi chạy lại để tránh trộn dữ liệu cũ.")

    counts = {}
    for src_name, dst_rel, prefix in PLAN:
        src = os.path.join(BASE, src_name)
        if not os.path.isdir(src):
            print(f"[BỎ QUA] Không thấy thư mục: {src}")
            continue

        frames = list_frames(src)
        if not frames:
            print(f"[BỎ QUA] Không có ảnh trong: {src}")
            continue

        chosen = pick_evenly(frames, IMAGES_PER_FOLDER)
        dst_dir = os.path.join(OUT, *dst_rel.split("/"))
        os.makedirs(dst_dir, exist_ok=True)

        for k, path in enumerate(chosen):
            new_name = f"{prefix}_{k:03d}_{os.path.basename(path)}"
            shutil.copy2(path, os.path.join(dst_dir, new_name))

        counts[dst_rel] = counts.get(dst_rel, 0) + len(chosen)
        print(f"{src_name:16s} -> {dst_rel:22s} | {len(chosen)} ảnh (từ {len(frames)} gốc)")

    print("\n=== TỔNG KẾT SỐ ẢNH THEO THƯ MỤC ===")
    for k, v in counts.items():
        print(f"{k:24s} {v}")
    print(f"\nXong! Dữ liệu nằm ở: {OUT}")


if __name__ == "__main__":
    main()