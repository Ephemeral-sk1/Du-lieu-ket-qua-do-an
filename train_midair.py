import csv
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

from anomalib.data import Folder
from anomalib.models import Patchcore
from anomalib.engine import Engine

ROOT = r"D:\BKU\doxan\Newfolder\MidAir_PatchCore_Project\datasets\MidAir_Split"

# Các nhóm test (mỗi nhóm = 1 thư mục bất thường riêng, ghép với cùng tập sunny test)
GROUPS = ["sunset", "foggy", "cloudy", "ple"]


def make_dm(name, normal_test_dir, abnormal_dir):
    """Tạo datamodule: train luôn là train/normal; phần đánh giá chỉ định qua 2 thư mục."""
    return Folder(
        name=name,
        root=ROOT,
        normal_dir="train/normal",
        normal_test_dir=normal_test_dir,   # ảnh bình thường dùng để đánh giá (quỹ đạo chưa thấy khi train)
        abnormal_dir=abnormal_dir,
        val_split_mode="same_as_test",     # tập đánh giá cũng dùng làm tập chọn ngưỡng
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,
    )


def main():
    print("1. Khởi tạo PatchCore (resnet18)...")
    model = Patchcore(backbone="resnet18")
    engine = Engine()

    print("2. HUẤN LUYỆN: học sunny (train/normal), chọn ngưỡng trên tập VAL (midair6 + 8/10/12)...")
    dm_val = make_dm("midair_val", "val/normal", "val/abnormal")
    engine.fit(datamodule=dm_val, model=model)

    print("3. KIỂM THỬ từng nhóm (cùng tập sunny test midair7)...")
    rows = []
    for g in GROUPS:
        print(f"   -> nhóm: {g}")
        dm_test = make_dm(f"midair_test_{g}", "test/normal", f"test/abnormal_{g}")
        result = engine.test(datamodule=dm_test, model=model)
        row = {"group": g}
        row.update(result[0])
        rows.append(row)

    print("\n=== KẾT QUẢ ===")
    for r in rows:
        print(r)

    fields = ["group"] + sorted({k for r in rows for k in r if k != "group"})
    with open("ket_qua_theo_nhom.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("Đã lưu: ket_qua_theo_nhom.csv")


if __name__ == "__main__":
    main()