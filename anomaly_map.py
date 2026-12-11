"""
Bước 2: kiểm tra giả thuyết "sương mù khó phát hiện vì điểm lấy max theo patch".

Với mỗi ảnh, script tính khoảng cách d(p) của TỪNG patch tới patch gần nhất trong kho nhớ
(lưới 32x32 = 1024 patch với ảnh 256x256), rồi:
  1. Vẽ anomaly map cho vài ảnh sunny và foggy (cùng thang màu để so sánh công bằng).
  2. Vẽ phân bố d(p) gộp theo nhóm và điểm ảnh s = max d(p) theo độ nét.
  3. So sánh AUROC (foggy vs sunny) khi gộp điểm bằng max / trung bình top-10 / trung bình / trung vị.
  4. Tính tương quan hạng (Spearman) giữa điểm ảnh và độ nét.

Cách chạy:
  python buoc2_anomaly_map.py --ckpt MODEL.ckpt --sunny THU_MUC_SUNNY --foggy THU_MUC_FOGGY --out ket_qua_buoc2

Kiểm tra nhanh phần vẽ/thống kê mà không cần mô hình:  python buoc2_anomaly_map.py --selftest
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace, zoom
from scipy.stats import spearmanr

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
SIZE = 256  # Anomalib thu nhỏ ảnh về 256x256 (đã kiểm tra bằng print(pre_processor))


def list_images(folder, n=None):
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)
    return paths[:n] if n else paths


def sharpness(gray256):
    """Phương sai Laplacian trên ảnh xám 256x256 (thang 0-255)."""
    return float(laplace(gray256.astype(np.float64)).var())


def auroc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


# ---------- Phần cần mô hình (chỉ chạy khi không phải --selftest) ----------
def compute_records(ckpt, folders, n, batch_size):
    import torch
    from torchvision.transforms import Normalize, Resize
    from torchvision.transforms.functional import pil_to_tensor
    from anomalib.models import Patchcore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Patchcore(backbone="resnet18", post_processor=False)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    pm = model.model

    need = ("feature_extractor", "feature_pooler", "generate_embedding", "reshape_embedding", "nearest_neighbors")
    missing = [a for a in need if not hasattr(pm, a)]
    if missing:
        raise RuntimeError(f"Phiên bản Anomalib của bạn thiếu: {missing}. Gửi mình thông báo này để chỉnh script.")

    resize = Resize((SIZE, SIZE), antialias=True)
    norm = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    @torch.no_grad()
    def patch_scores(x):
        feats = pm.feature_extractor(x)
        feats = {k: pm.feature_pooler(v) for k, v in feats.items()}
        emb = pm.generate_embedding(feats)
        b, _, w, h = emb.shape
        emb = pm.reshape_embedding(emb)
        ps, _ = pm.nearest_neighbors(embedding=emb, n_neighbors=1)
        return ps.reshape(b, w, h).cpu().numpy()

    records = {}
    checked = False
    for group, folder in folders.items():
        paths = list_images(folder, n)
        recs = []
        for i in range(0, len(paths), batch_size):
            chunk = paths[i:i + batch_size]
            raw = [resize(pil_to_tensor(Image.open(p).convert("RGB")).float() / 255.0).clamp(0, 1) for p in chunk]
            x = torch.stack([norm(r) for r in raw]).to(device)
            d = patch_scores(x)
            n_c = len(chunk)
            s_max = d.reshape(n_c, -1).max(1)
            try:  # điểm chính thức của mô hình (có hệ số hiệu chỉnh, công thức (5))
                with torch.no_grad():
                    out = pm(x)
                s_model = np.asarray((out["pred_score"] if isinstance(out, dict) else out.pred_score).cpu()).reshape(-1)
            except Exception as e:
                s_model = np.full(n_c, np.nan)
                if not checked:
                    print("[kiểm tra] không lấy được điểm chính thức của mô hình:", repr(e))
            if not checked:
                ratio = s_model / s_max
                print(f"[kiểm tra] tỉ số (điểm mô hình) / (max d(p)): từ {np.nanmin(ratio):.3f} đến {np.nanmax(ratio):.3f}. "
                      "Kỳ vọng nằm trong khoảng 0.67-1.00 vì mô hình nhân thêm hệ số hiệu chỉnh ở công thức (5).")
                checked = True
            for j, (p, r, dd) in enumerate(zip(chunk, raw, d)):
                img = (r.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                gray = img @ np.array([0.299, 0.587, 0.114])
                recs.append({"name": p.name, "d": dd, "img": img, "sharp": sharpness(gray),
                             "s_model": float(s_model[j])})
        print(f"[{group}] đã xử lý {len(recs)} ảnh")
        records[group] = recs
    return records


# ---------- Phân tích và vẽ (không cần mô hình) ----------
def image_stats(rec):
    d = np.sort(rec["d"].reshape(-1))
    return {"max": d[-1], "top10": d[-10:].mean(), "mean": d.mean(), "median": np.median(d),
            "model": rec.get("s_model", np.nan)}


def analyze(records, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    groups = list(records)
    base, other = groups[0], groups[1]
    stats = {g: {k: np.array([image_stats(r)[k] for r in records[g]]) for k in ("max", "top10", "mean", "median", "model")}
             for g in groups}
    sharp = {g: np.array([r["sharp"] for r in records[g]]) for g in groups}

    # --- Bảng thống kê ---
    print(f"\n== Thống kê theo nhóm (trung vị qua ảnh) ==")
    print(f"{'nhóm':8s} {'n':>4s} {'max d(p)':>10s} {'top10':>8s} {'mean':>8s} {'median':>8s} {'độ nét':>9s}")
    for g in groups:
        s = stats[g]
        print(f"{g:8s} {len(records[g]):4d} {np.median(s['max']):10.2f} {np.median(s['top10']):8.2f} "
              f"{np.median(s['mean']):8.2f} {np.median(s['median']):8.2f} {np.median(sharp[g]):9.1f}")

    print(f"\n== AUROC của '{other}' (dương) so với '{base}' (âm), theo cách gộp điểm ==")
    for k, label in (("model", "điểm chính thức của mô hình (công thức 5)"),
                     ("max", "max d(p)  [công thức 4, chưa hiệu chỉnh]"), ("top10", "trung bình top-10 patch"),
                     ("mean", "trung bình mọi patch"), ("median", "trung vị mọi patch")):
        if np.isnan(stats[base][k]).any() or np.isnan(stats[other][k]).any():
            continue
        print(f"  {label:46s} {auroc(stats[base][k], stats[other][k]):.3f}")

    print("\n== Tương quan hạng Spearman giữa điểm ảnh (max d(p)) và độ nét ==")
    allS = np.concatenate([stats[g]["max"] for g in groups])
    allH = np.concatenate([sharp[g] for g in groups])
    for g in groups:
        rho, _ = spearmanr(stats[g]["max"], sharp[g])
        print(f"  riêng {g:8s} rho = {rho:+.2f}")
    rho, _ = spearmanr(allS, allH)
    print(f"  gộp cả hai nhóm   rho = {rho:+.2f}")

    # --- Hình 1: anomaly map ---
    all_d = np.concatenate([r["d"].reshape(-1) for g in groups for r in records[g]])
    vmin, vmax = np.percentile(all_d, 1), all_d.max()
    fig, axes = plt.subplots(2 * len(groups), 3, figsize=(10, 6.8 * len(groups) / 2 + 1))
    for gi, g in enumerate(groups):
        order = np.argsort(stats[g]["max"])
        picks = [order[0], order[len(order) // 2], order[-1]]
        for ci, idx in enumerate(picks):
            r = records[g][idx]
            m = zoom(r["d"], SIZE / r["d"].shape[0], order=1)
            m = gaussian_filter(m, sigma=4)
            ax = axes[2 * gi, ci]
            ax.imshow(r["img"]); ax.axis("off")
            ax.set_title(f"{g}: s={r['d'].max():.1f}, độ nét={r['sharp']:.0f}", fontsize=8)
            ax = axes[2 * gi + 1, ci]
            ax.imshow(m, cmap="jet", vmin=vmin, vmax=vmax); ax.axis("off")
            ax.set_title(["thấp nhất", "trung vị", "cao nhất"][ci] + " (điểm ảnh trong nhóm)", fontsize=8)
    fig.suptitle("Ảnh và anomaly map (cùng thang màu cho mọi ảnh)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "hinh1_anomaly_map.png", dpi=200)

    # --- Hình 2: phân bố ---
    colors = {base: "tab:green", other: "tab:blue"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    bins = np.linspace(all_d.min(), all_d.max(), 80)
    for g in groups:
        d_g = np.concatenate([r["d"].reshape(-1) for r in records[g]])
        axes[0].hist(d_g, bins=bins, density=True, histtype="step", color=colors[g], label=g, linewidth=1.6)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("d(p): khoảng cách patch tới kho nhớ"); axes[0].set_ylabel("mật độ (log)")
    axes[0].set_title("(a) Phân bố d(p) của mọi patch"); axes[0].legend()
    for g in groups:
        axes[1].hist(stats[g]["max"], bins=25, alpha=0.55, color=colors[g], label=g)
    axes[1].set_xlabel("điểm ảnh s = max d(p)"); axes[1].set_ylabel("số ảnh")
    axes[1].set_title("(b) Phân bố điểm ảnh"); axes[1].legend()
    for g in groups:
        axes[2].scatter(sharp[g], stats[g]["max"], s=10, alpha=0.6, color=colors[g], label=g)
    axes[2].set_xscale("log"); axes[2].set_xlabel("độ nét (phương sai Laplacian, log)")
    axes[2].set_ylabel("điểm ảnh s"); axes[2].set_title(f"(c) Điểm ảnh theo độ nét (rho={rho:+.2f})")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out / "hinh2_phan_bo.png", dpi=200)

    np.savez(out / "so_lieu_buoc2.npz",
             **{f"{g}_{k}": v for g in groups for k, v in stats[g].items()},
             **{f"{g}_sharp": sharp[g] for g in groups})
    print(f"\nĐã lưu: {out/'hinh1_anomaly_map.png'}, {out/'hinh2_phan_bo.png'}, {out/'so_lieu_buoc2.npz'}")


# ---------- Dữ liệu giả để thử phần vẽ/thống kê ----------
def fake_records(n=40, seed=0):
    rng = np.random.default_rng(seed)
    recs = {"sunny": [], "foggy": []}
    for g, tex in (("sunny", 1.0), ("foggy", 0.4)):
        for i in range(n):
            img = (rng.random((SIZE, SIZE, 3)) * 255 * tex + 60).clip(0, 255).astype(np.uint8)
            d = 15 + rng.gamma(2.0, 0.6 * tex, (32, 32))
            gray = img @ np.array([0.299, 0.587, 0.114])
            recs[g].append({"name": f"{g}{i}.png", "d": d, "img": img, "sharp": sharpness(gray),
                            "s_model": float(d.max() * 0.98)})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--sunny", help="thư mục ảnh sunny giữ lại (ví dụ ...\\_cv\\A_67\\heldout)")
    ap.add_argument("--foggy", help="thư mục ảnh foggy")
    ap.add_argument("--out", default="ket_qua_buoc2")
    ap.add_argument("--n", type=int, default=None, help="chỉ lấy n ảnh đầu mỗi nhóm (mặc định: tất cả)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        analyze(fake_records(), args.out)
        return
    if not (args.ckpt and args.sunny and args.foggy):
        raise SystemExit("Cần --ckpt, --sunny và --foggy (hoặc dùng --selftest).")
    records = compute_records(args.ckpt, {"sunny": args.sunny, "foggy": args.foggy}, args.n, args.batch)
    analyze(records, args.out)


if __name__ == "__main__":
    main()