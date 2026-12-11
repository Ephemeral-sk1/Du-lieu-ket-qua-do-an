
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)


# ---------- Các kiểu làm hỏng ảnh ----------
def occlude(img, rng):
    """Che một khối đen chiếm ~25% diện tích ảnh."""
    w, h = img.size
    bw, bh = int(w * 0.5), int(h * 0.5)
    x, y = rng.randint(0, w - bw), rng.randint(0, h - bh)
    arr = np.array(img)
    arr[y:y + bh, x:x + bw] = 0
    return Image.fromarray(arr)


def noise(img, rng):
    """Thêm nhiễu Gauss mạnh (sigma = 50 trên thang 0-255)."""
    arr = np.array(img).astype(np.float32)
    gen = np.random.default_rng(rng.randint(0, 10**9))
    arr += gen.normal(0, 50, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def blur(img, rng):
    """Làm mờ mạnh."""
    return img.filter(ImageFilter.GaussianBlur(radius=8))


def glare(img, rng):
    """Chói sáng ở một góc: tô trắng dần một vùng tròn."""
    w, h = img.size
    arr = np.array(img).astype(np.float32)
    cx, cy = rng.choice([0, w]), rng.choice([0, h])
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = np.clip(1 - d / (0.5 * max(w, h)), 0, 1)[..., None]
    arr = arr * (1 - mask) + 255 * mask
    return Image.fromarray(arr.astype(np.uint8))


def noise256(img, rng):
    """Thu nhỏ ảnh về 256x256 (độ phân giải mô hình nhìn thấy) RỒI mới thêm nhiễu sigma = 50.
    Dùng để kiểm tra nghi vấn: nhiễu ở 1024x1024 bị làm mịn khi mô hình thu nhỏ ảnh."""
    return noise(img.resize((256, 256), Image.LANCZOS), rng)


CORRUPTIONS = {"occlusion": occlude, "noise": noise, "blur": blur, "glare": glare,
               "noise256": noise256}
DEFAULT = ["occlusion", "noise", "blur", "glare"]


def cmd_make(args):
    rng = random.Random(args.seed)
    paths = list_images(args.src)
    if not paths:
        raise SystemExit(f"Không thấy ảnh trong {args.src}")
    for name in (args.only or DEFAULT):
        fn = CORRUPTIONS[name]
        out_dir = Path(args.out) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in paths:
            fn(Image.open(p).convert("RGB"), rng).save(out_dir / f"{p.stem}.png")
        print(f"[make] {name}: {len(paths)} ảnh -> {out_dir}")


# ---------- Chấm điểm bằng Anomalib ----------
def _extract_scores(batch):
    """Lấy điểm ảnh từ kết quả predict; hỗ trợ cả Anomalib v1 (dict) và v2 (object)."""
    for key in ("pred_scores", "pred_score"):
        v = batch.get(key) if isinstance(batch, dict) else getattr(batch, key, None)
        if v is not None:
            return np.asarray(v.detach().cpu()).reshape(-1)
    raise RuntimeError(
        "Không tìm thấy pred_score trong kết quả predict. "
        "Hãy in ra batch để xem tên khóa trong phiên bản Anomalib của bạn."
    )


def score_folder(engine, model, folder, ckpt):
    preds = engine.predict(model=model, data_path=str(folder), ckpt_path=ckpt)
    return np.concatenate([_extract_scores(b) for b in preds])


def cmd_score(args):
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    model = Patchcore(backbone="resnet18", post_processor=False)
    engine = Engine()
    result = {"normal": score_folder(engine, model, args.src, args.ckpt)}
    for name in (args.only or DEFAULT):
        result[name] = score_folder(engine, model, Path(args.out) / name, args.ckpt)
    np.savez(args.save, **result)
    print(f"[score] đã lưu điểm vào {args.save}")


# ---------- Đánh giá ----------
def auroc(neg, pos):
    """AUROC = xác suất ảnh bất thường có điểm cao hơn ảnh bình thường (hòa điểm tính 0.5)."""
    neg, pos = np.asarray(neg), np.asarray(pos)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq


def cmd_eval(args):
    data = np.load(args.scores)
    normal = data["normal"]
    names = [k for k in data.files if k != "normal"]
    rng = np.random.default_rng(0)
    print(f"Ảnh sunny giữ lại: {len(normal)} ảnh\n")
    print("== Đối chứng dương: sunny vs sunny đã bị làm hỏng ==")
    for name in names:
        pos = data[name]
        n_tied = int((pos == pos.max()).sum() + (normal == normal.max()).sum())
        print(f"  {name:10s} AUROC = {auroc(normal, pos):.3f}")
        if n_tied > 3:
            print(f"    ! {n_tied} ảnh có điểm bằng đúng giá trị lớn nhất -> nghi điểm bị cắt tại 1; "
                  "hãy dùng điểm thô.")
    print("\n== Đối chứng âm: xáo nhãn (nên ~0.5) ==")
    for name in names:
        pooled = np.concatenate([normal, data[name]])
        vals = []
        for _ in range(500):
            rng.shuffle(pooled)
            vals.append(auroc(pooled[: len(normal)], pooled[len(normal):]))
        print(f"  {name:10s} AUROC xáo nhãn = {np.mean(vals):.3f} ± {np.std(vals):.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("make")
    m.add_argument("--src", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--only", nargs="*", choices=list(CORRUPTIONS), help="chỉ tạo các kiểu này")
    m.set_defaults(fn=cmd_make)

    s = sub.add_parser("score")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--src", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--save", default="scores.npz")
    s.add_argument("--only", nargs="*", choices=list(CORRUPTIONS), help="chỉ chấm các kiểu này")
    s.set_defaults(fn=cmd_score)

    e = sub.add_parser("eval")
    e.add_argument("--scores", required=True)
    e.set_defaults(fn=cmd_eval)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()