import csv
import os
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

OUT_CSV = "diem_tung_anh.csv"

# Các thư mục cần chấm điểm (bên trong MidAir_Split)
FOLDERS = [
    "val/normal", "test/normal", "val/abnormal",
    "test/abnormal_sunset", "test/abnormal_foggy",
    "test/abnormal_cloudy", "test/abnormal_ple",
]

# Thứ tự in bảng (tên quỹ đạo = phần trước dấu "_" đầu tiên của tên file)
ORDER = ["sunny6", "sunny7", "sunset8", "sunset9", "foggy10", "foggy11",
         "cloudy12", "cloudy13", "ple1", "ple2", "ple3"]


# ---------------------------------------------------------------
# Phần 1: chấm điểm từng ảnh bằng PatchCore (cần Anomalib)
# ---------------------------------------------------------------
def collect_scores():
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from train_midair import make_dm, ROOT

    try:
        model = Patchcore(backbone="resnet18", post_processor=False)
        print("Dùng điểm GỐC (chưa chuẩn hóa).")
    except TypeError:
        model = Patchcore(backbone="resnet18")
        print("Bản Anomalib này không nhận post_processor=False: dùng điểm đã chuẩn hóa "
              "(có thể bị chặn ở 0 và 1, nhiều ảnh bằng điểm nhau).")

    engine = Engine()
    print("Huấn luyện lại (khoảng vài chục giây)...")
    engine.fit(datamodule=make_dm("midair_val", "val/normal", "val/abnormal"), model=model)

    rows = []
    for rel in FOLDERS:
        folder = os.path.join(ROOT, *rel.split("/"))
        preds = engine.predict(model=model, data_path=folder, return_predictions=True)
        n = 0
        for b in preds:
            scores = b.pred_score.flatten().tolist()
            for p, s in zip(b.image_path, scores):
                name = os.path.basename(str(p))
                rows.append({"folder": rel, "traj": name.split("_")[0],
                             "file": name, "score": float(s)})
                n += 1
        print(f"  {rel:24s} {n} ảnh")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["folder", "traj", "file", "score"])
        w.writeheader()
        w.writerows(rows)
    print(f"Đã lưu: {OUT_CSV}")
    return rows


# ---------------------------------------------------------------
# Phần 2: phân tích (không cần Anomalib)
# ---------------------------------------------------------------
def auroc(normal_scores, abnormal_scores):
    """Xác suất một ảnh bất thường bị chấm điểm CAO hơn một ảnh bình thường (hòa = 0.5)."""
    wins = 0.0
    for a in abnormal_scores:
        for n in normal_scores:
            wins += 1.0 if a > n else (0.5 if a == n else 0.0)
    return wins / (len(abnormal_scores) * len(normal_scores))


def median(xs):
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def analyze(rows):
    by = {}
    for r in rows:
        by.setdefault(r["traj"], []).append(r["score"])
    trajs = [t for t in ORDER if t in by]

    print("\n=== ĐIỂM BẤT THƯỜNG THEO TỪNG QUỸ ĐẠO (điểm càng cao = càng 'lạ') ===")
    print(f"{'quỹ đạo':10s} {'số ảnh':>6s} {'trung bình':>11s} {'trung vị':>9s} {'nhỏ nhất':>9s} {'lớn nhất':>9s}")
    for t in trajs:
        v = by[t]
        print(f"{t:10s} {len(v):6d} {sum(v)/len(v):11.4f} {median(v):9.4f} {min(v):9.4f} {max(v):9.4f}")

    if "sunny6" in by and "sunny7" in by:
        print("\n=== HAI QUỸ ĐẠO NẮNG SO VỚI NHAU ===")
        print(f"AUROC(sunny6 là 'bình thường', sunny7 là 'bất thường') = "
              f"{auroc(by['sunny6'], by['sunny7']):.3f}   (gần 0.5 = hai quỹ đạo nắng chấm như nhau)")

    print("\n=== AUROC TỪNG QUỸ ĐẠO BẤT THƯỜNG, ĐỐI CHIẾU VỚI TỪNG QUỸ ĐẠO NẮNG ===")
    print(f"{'quỹ đạo':10s} {'vs sunny6':>10s} {'vs sunny7':>10s}")
    for t in trajs:
        if t.startswith("sunny"):
            continue
        a6 = auroc(by["sunny6"], by[t]) if "sunny6" in by else float("nan")
        a7 = auroc(by["sunny7"], by[t]) if "sunny7" in by else float("nan")
        print(f"{t:10s} {a6:10.3f} {a7:10.3f}")

    if "sunny7" in by:
        top = sorted([r for r in rows if r["traj"] == "sunny7"], key=lambda r: -r["score"])[:5]
        print("\n5 ảnh sunny7 bị chấm 'lạ' nhất (hãy mở ra xem):")
        for r in top:
            print(f"  {r['score']:.4f}  {r['file']}")


def main():
    rows = collect_scores()
    analyze(rows)


if __name__ == "__main__":
    main()