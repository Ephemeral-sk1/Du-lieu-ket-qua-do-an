"""
Chạy PatchCore với NHIỀU cách chia quỹ đạo sunny (đổi quỹ đạo nào là train, quỹ đạo nào giữ lại làm
'bình thường để so'), rồi lấy trung bình và độ lệch AUROC cho từng nhóm thời tiết.

Cách chạy (một lệnh duy nhất):
    python cv_splits.py              # chạy các cách chia chưa có kết quả, rồi in bảng tổng hợp
    python cv_splits.py --report     # chỉ in bảng tổng hợp từ các file cv_*.csv đã có
Mỗi cách chia chạy trong một tiến trình riêng (xong là giải phóng RAM). Nếu bị ngắt giữa chừng,
chạy lại lệnh: cách chia nào đã có file cv_<tên>.csv sẽ được bỏ qua.
"""
import csv
import os
import shutil
import ssl
import statistics
import subprocess
import sys
ssl._create_default_https_context = ssl._create_unverified_context

# Quỹ đạo sunny được GIỮ LẠI làm 'bình thường để so' ở mỗi cách chia (5 quỹ đạo còn lại dùng để train)
SPLITS = {
    "A_67": [6, 7],   # cách chia hiện tại
    "B_12": [1, 2],
    "C_34": [3, 4],
    "D_56": [5, 6],
}

# Nhóm bất thường: tên nhóm -> tiền tố quỹ đạo (phần trước dấu "_" đầu tiên của tên file)
GROUPS = {
    "sunset": ["sunset8", "sunset9"],
    "foggy":  ["foggy10", "foggy11"],
    "cloudy": ["cloudy12", "cloudy13"],
    "ple":    ["ple1", "ple2", "ple3"],
}

# Các thư mục bất thường có sẵn trong MidAir_Split (không đổi giữa các cách chia)
ABNORMAL_FOLDERS = ["val/abnormal", "test/abnormal_sunset", "test/abnormal_foggy",
                    "test/abnormal_cloudy", "test/abnormal_ple"]


def csv_name(name):
    return f"cv_{name}.csv"


# ---------------------------------------------------------------
# Tạo thư mục train / giữ-lại cho một cách chia (dùng liên kết cứng, không tốn thêm dung lượng)
# ---------------------------------------------------------------
def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_split_dirs(root, name, heldout):
    base = os.path.join(root, "_cv", name)
    if os.path.isdir(base):
        shutil.rmtree(base)
    train_dir = os.path.join(base, "train")
    held_dir = os.path.join(base, "heldout")
    os.makedirs(train_dir)
    os.makedirs(held_dir)

    for sub in ("train/normal", "val/normal", "test/normal"):
        folder = os.path.join(root, *sub.split("/"))
        for f in os.listdir(folder):
            prefix = f.split("_")[0]                       # ví dụ "sunny3"
            if not prefix.startswith("sunny"):
                continue
            n = int(prefix[len("sunny"):])
            dst = held_dir if n in heldout else train_dir
            link_or_copy(os.path.join(folder, f), os.path.join(dst, f))

    n_train, n_held = len(os.listdir(train_dir)), len(os.listdir(held_dir))
    print(f"[{name}] train: {n_train} ảnh | giữ lại: {n_held} ảnh (quỹ đạo {heldout})")
    return f"_cv/{name}/train", f"_cv/{name}/heldout"


# ---------------------------------------------------------------
# Chạy MỘT cách chia (tiến trình con, cần Anomalib)
# ---------------------------------------------------------------
def run_split(name):
    from anomalib.data import Folder
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from train_midair import ROOT

    try:
        from lightning.pytorch import seed_everything
        seed_everything(42, workers=True)
    except ImportError:
        pass

    train_rel, held_rel = build_split_dirs(ROOT, name, SPLITS[name])

    dm = Folder(
        name=f"midair_cv_{name}",
        root=ROOT,
        normal_dir=train_rel,
        normal_test_dir=held_rel,
        abnormal_dir="val/abnormal",      # chỉ để bước kiểm định chạy được; điểm gốc không dùng ngưỡng
        val_split_mode="same_as_test",
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,
    )

    try:
        model = Patchcore(backbone="resnet18", post_processor=False)
    except TypeError:
        print("Bản Anomalib này không nhận post_processor=False: dùng điểm đã chuẩn hóa.")
        model = Patchcore(backbone="resnet18")

    engine = Engine()
    engine.fit(datamodule=dm, model=model)

    rows = []
    for rel in [held_rel] + ABNORMAL_FOLDERS:
        folder = os.path.join(ROOT, *rel.split("/"))
        preds = engine.predict(model=model, data_path=folder, return_predictions=True)
        n = 0
        for b in preds:
            scores = b.pred_score.flatten().tolist()
            for p, s in zip(b.image_path, scores):
                fname = os.path.basename(str(p))
                rows.append({"traj": fname.split("_")[0], "file": fname, "score": float(s)})
                n += 1
        print(f"[{name}] {rel:26s} {n} ảnh")

    with open(csv_name(name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["traj", "file", "score"])
        w.writeheader()
        w.writerows(rows)
    print(f"[{name}] Đã lưu {csv_name(name)}")


# ---------------------------------------------------------------
# Tổng hợp (không cần Anomalib)
# ---------------------------------------------------------------
def auroc(normal_scores, abnormal_scores):
    """Xác suất một ảnh bất thường bị chấm điểm CAO hơn một ảnh bình thường (hòa = 0.5)."""
    wins = 0.0
    for a in abnormal_scores:
        for n in normal_scores:
            wins += 1.0 if a > n else (0.5 if a == n else 0.0)
    return wins / (len(abnormal_scores) * len(normal_scores))


def load_split(name):
    by = {}
    with open(csv_name(name), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by.setdefault(r["traj"], []).append(float(r["score"]))
    held = [s for t, v in by.items() if t.startswith("sunny") for s in v]
    return by, held


def mean_sd(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def report():
    names = [n for n in SPLITS if os.path.exists(csv_name(n))]
    if not names:
        print("Chưa có file cv_*.csv nào.")
        return

    group_au = {g: [] for g in GROUPS}                     # g -> [AUROC mỗi cách chia]
    traj_au = {t: [] for ts in GROUPS.values() for t in ts}
    held_mean = []

    print("\n=== AUROC THEO TỪNG CÁCH CHIA (so với ảnh sunny giữ lại, gộp 2 quỹ đạo) ===")
    print(f"{'cách chia':10s} {'giữ lại':8s} " + " ".join(f"{g:>8s}" for g in GROUPS) + f" {'điểm TB sunny':>14s}")
    for n in names:
        by, held = load_split(n)
        held_mean.append(statistics.mean(held))
        cells = []
        for g, ts in GROUPS.items():
            scores = [s for t in ts for s in by.get(t, [])]
            a = auroc(held, scores)
            group_au[g].append(a)
            cells.append(f"{a:8.3f}")
        for t in traj_au:
            if t in by:
                traj_au[t].append(auroc(held, by[t]))
        print(f"{n:10s} {str(SPLITS[n]):8s} " + " ".join(cells) + f" {held_mean[-1]:14.2f}")

    print(f"\n=== TỔNG HỢP QUA {len(names)} CÁCH CHIA ===")
    print(f"{'nhóm':8s} {'trung bình':>11s} {'độ lệch':>8s} {'nhỏ nhất':>9s} {'lớn nhất':>9s}")
    summary = []
    for g, v in group_au.items():
        m, sd = mean_sd(v)
        print(f"{g:8s} {m:11.3f} {sd:8.3f} {min(v):9.3f} {max(v):9.3f}")
        summary.append({"group": g, "mean_AUROC": round(m, 4), "std": round(sd, 4),
                        "min": round(min(v), 4), "max": round(max(v), 4), "n_splits": len(v)})

    print("\n=== TỪNG QUỸ ĐẠO BẤT THƯỜNG (trung bình AUROC qua các cách chia) ===")
    for t, v in traj_au.items():
        if v:
            m, sd = mean_sd(v)
            print(f"{t:10s} {m:7.3f}  ± {sd:.3f}")

    with open("cv_tom_tat.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["group", "mean_AUROC", "std", "min", "max", "n_splits"])
        w.writeheader()
        w.writerows(summary)
    print("\nĐã lưu: cv_tom_tat.csv")


# ---------------------------------------------------------------
def main():
    args = sys.argv[1:]
    if args[:1] == ["--run"]:
        run_split(args[1])
        return
    if args[:1] != ["--report"]:
        for name in SPLITS:
            if os.path.exists(csv_name(name)):
                print(f"[{name}] đã có {csv_name(name)}, bỏ qua.")
                continue
            print(f"\n== Chạy cách chia {name}: giữ lại quỹ đạo sunny {SPLITS[name]} ==")
            code = subprocess.run([sys.executable, os.path.abspath(__file__), "--run", name]).returncode
            if code != 0:
                print(f"[{name}] LỖI (mã {code}). Hãy gửi mình dòng lỗi ở trên; chạy lại lệnh để tiếp tục.")
                sys.exit(code)
    report()


if __name__ == "__main__":
    main()