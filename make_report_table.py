
import csv

import numpy as np

from cv_splits import SPLITS, GROUPS

FEATURES = {"do_sang": "Độ sáng", "tuong_phan": "Tương phản", "bao_hoa": "Bão hòa",
            "do_net": "Độ nét", "kenh_toi": "Kênh tối"}
OUT_TXT = "bang_so_lieu_muc3.txt"
OUT_PNG = "hinh_phan_phoi.png"
ORIGINAL = "A_67"          # cách chia gốc: hiệu chỉnh/so sánh trên sunny6, sunny7
LINES = []


def out(s=""):
    print(s)
    LINES.append(s)


# ---------------------------------------------------------------- đọc dữ liệu
def load_scores(split):
    by = {}
    with open(f"cv_{split}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by.setdefault(r["traj"], []).append(float(r["score"]))
    return {k: np.array(v) for k, v in by.items()}


def load_features():
    by = {}
    with open("dac_trung_don_gian.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = by.setdefault(r["traj"], {k: [] for k in FEATURES})
            for k in FEATURES:
                d[k].append(float(r[k]))
    return {t: {k: np.array(v) for k, v in d.items()} for t, d in by.items()}


def auc(neg, pos):
    """P(ảnh bất thường bị chấm cao hơn ảnh bình thường), hòa = 0.5."""
    neg = np.sort(neg)
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    return float(np.mean((lo + 0.5 * (hi - lo)) / len(neg)))


def cat(d, trajs, f=None):
    return np.concatenate([d[t] if f is None else d[t][f] for t in trajs])


def pct(v):
    v = np.array(v) * 100
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f} ({v.min():.0f} – {v.max():.0f})"


SC = {s: load_scores(s) for s in SPLITS}
FT = load_features()
SUNNY_ALL = [t for t in FT if t.startswith("sunny")]


#chọn phép đo đơn giản tốt nhất cho từng nhóm
def au_by_split(g, f):
    res = []
    for s, held in SPLITS.items():
        ht = [f"sunny{i}" for i in held]
        res.append(auc(cat(FT, ht, f), cat(FT, GROUPS[g], f)))
    return res


BEST = {}                                   # g -> (feature, "up"/"down", AUROC TB, AUROC tệ nhất)
for g in GROUPS:
    best = None
    for f in FEATURES:
        v = au_by_split(g, f)
        up = np.mean(v) >= 0.5
        sep = v if up else [1 - x for x in v]
        if best is None or np.mean(sep) > best[2]:
            best = (f, "up" if up else "down", float(np.mean(sep)), float(min(sep)))
    BEST[g] = best

#Bảng 3.1
out("=== Bảng 3.1. AUROC (trung bình qua 4 cách chia) ===")
out(f"{'nhóm':8s} {'PatchCore: TB ± độ lệch (nhỏ nhất – lớn nhất)':52s} {'phép đo đơn giản tốt nhất':32s}")
for g, ts in GROUPS.items():
    v = [auc(cat(SC[s], [f"sunny{i}" for i in held]), cat(SC[s], ts)) for s, held in SPLITS.items()]
    f, d, m, w = BEST[g]
    arrow = "cao hơn" if d == "up" else "thấp hơn"
    out(f"{g:8s} {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f} ({min(v):.3f} – {max(v):.3f})".ljust(61)
        + f"{FEATURES[f]}, {arrow} nắng: {m:.3f} (tệ nhất {w:.2f})")

#Bảng 3.2
out("\n=== Bảng 3.2. Giá trị trung bình của các phép đo đơn giản theo nhóm ===")
out(f"{'nhóm':8s} " + " ".join(f"{n:>11s}" for n in FEATURES.values()))
for name, trajs in [("sunny", SUNNY_ALL)] + list(GROUPS.items()):
    out(f"{name:8s} " + " ".join(f"{np.mean(cat(FT, trajs, f)):11.2f}" for f in FEATURES))

#Bảng 3.3
out("\n=== Bảng 3.3. Tỉ lệ phát hiện / báo nhầm (%) — ngưỡng từ một quỹ đạo sunny, kiểm tra trên quỹ đạo sunny còn lại ===")
out("(4 cách chia × 2 chiều đổi vai = 8 lần đo; TB ± độ lệch (nhỏ nhất – lớn nhất))")
tpr = {(m, g): [] for m in ("PC", "SM") for g in GROUPS}
fpr = {(m, g): [] for m in ("PC", "SM") for g in GROUPS}
for s, (a, b) in SPLITS.items():
    for cal, tst in ((a, b), (b, a)):
        c, t = SC[s][f"sunny{cal}"], SC[s][f"sunny{tst}"]
        thr = np.percentile(c, 95)
        for g, ts in GROUPS.items():
            ab = cat(SC[s], ts)
            tpr[("PC", g)].append(float((ab > thr).mean()))
            fpr[("PC", g)].append(float((t > thr).mean()))
            f, d, _, _ = BEST[g]
            cv_, tv, av = FT[f"sunny{cal}"][f], FT[f"sunny{tst}"][f], cat(FT, ts, f)
            if d == "up":
                thr2 = np.percentile(cv_, 95)
                flag = lambda x: x > thr2
            else:
                thr2 = np.percentile(cv_, 5)
                flag = lambda x: x < thr2
            tpr[("SM", g)].append(float(flag(av).mean()))
            fpr[("SM", g)].append(float(flag(tv).mean()))
out(f"{'nhóm':8s} {'PatchCore: phát hiện':28s} {'PatchCore: báo nhầm':24s} {'đơn giản: phát hiện':26s} {'đơn giản: báo nhầm':24s}")
for g in GROUPS:
    out(f"{g:8s} {pct(tpr[('PC', g)]):28s} {pct(fpr[('PC', g)]):24s} {pct(tpr[('SM', g)]):26s} {pct(fpr[('SM', g)]):24s}"
        f"   [{FEATURES[BEST[g][0]]}]")

#Bảng 3.4
out(f"\n=== Bảng 3.4. Ma trận nhầm lẫn và F1 (ngưỡng từ sunny6, kiểm thử trên sunny7) ===")
by = SC[ORIGINAL]
thr = np.percentile(by["sunny6"], 95)
out(f"{'nhóm':8s} {'phương pháp':12s} {'TN':>4s} {'FP':>4s} {'FN':>4s} {'TP':>4s} {'F1':>6s}")
for g, ts in GROUPS.items():
    ab = cat(by, ts)
    t = by["sunny7"]
    rows = [("PatchCore", int((t <= thr).sum()), int((t > thr).sum()), int((ab <= thr).sum()), int((ab > thr).sum()))]
    f, d, _, _ = BEST[g]
    cv_, tv, av = FT["sunny6"][f], FT["sunny7"][f], cat(FT, ts, f)
    if d == "up":
        thr2 = np.percentile(cv_, 95)
        flag = lambda x: x > thr2
    else:
        thr2 = np.percentile(cv_, 5)
        flag = lambda x: x < thr2
    rows.append((FEATURES[f], int((~flag(tv)).sum()), int(flag(tv).sum()), int((~flag(av)).sum()), int(flag(av).sum())))
    for name, tn, fp, fn, tp in rows:
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        out(f"{g:8s} {name:12s} {tn:4d} {fp:4d} {fn:4d} {tp:4d} {f1:6.2f}")
    n_ab = len(ab)
    out(f"{'':8s} {'(đoán hết = bất thường)':24s} F1 = {2 * n_ab / (2 * n_ab + len(by['sunny7'])):.2f}")

# ============================================================ Bảng 3.5 (bootstrap)
out("\n=== Bảng 3.5. image-AUROC cách chia gốc kèm khoảng tin cậy bootstrap 95% (1000 lần, hạt giống 0) ===")
rng = np.random.default_rng(0)


def boot(neg, pos, flip=False, B=1000):
    res = []
    for _ in range(B):
        x = auc(rng.choice(neg, len(neg)), rng.choice(pos, len(pos)))
        res.append(1 - x if flip else x)
    return np.percentile(res, [2.5, 97.5])


held = np.concatenate([by["sunny6"], by["sunny7"]])
out(f"{'nhóm':8s} {'PatchCore':24s} {'phép đo đơn giản tốt nhất':30s}")
for g, ts in GROUPS.items():
    ab = cat(by, ts)
    a = auc(held, ab)
    lo, hi = boot(held, ab)
    f, d, _, _ = BEST[g]
    hv = np.concatenate([FT["sunny6"][f], FT["sunny7"][f]])
    av = cat(FT, ts, f)
    a2 = auc(hv, av)
    a2 = a2 if d == "up" else 1 - a2
    lo2, hi2 = boot(hv, av, flip=(d == "down"))
    out(f"{g:8s} {a:.3f} [{lo:.3f}, {hi:.3f}]".ljust(34) + f"{a2:.3f} [{lo2:.3f}, {hi2:.3f}]  ({FEATURES[f]})")

# ============================================================ Bảng 3.6 (điểm tin cậy r)
out("\n=== Bảng 3.6. Điểm tin cậy r(x) = 1 − F_val(s(x)); r gần 0 = bất thường rõ rệt ===")
out(f"{'nhóm ảnh':28s} {'hiệu chỉnh sunny6: r trung vị':30s} {'% r<0.05':>9s}   {'hiệu chỉnh sunny7: r trung vị':30s} {'% r<0.05':>9s}")


def r_of(val, s):
    val = np.sort(val)
    return 1 - np.searchsorted(val, s, side="right") / len(val)


items = [("sunny còn lại (bình thường)", "SUNNY")] + [(g, g) for g in GROUPS]
for label, key in items:
    cells = []
    for val_name, test_name in (("sunny6", "sunny7"), ("sunny7", "sunny6")):
        s = by[test_name] if key == "SUNNY" else cat(by, GROUPS[key])
        r = r_of(by[val_name], s)
        cells.append((np.median(r), 100 * (r < 0.05).mean()))
    out(f"{label:28s} {cells[0][0]:30.2f} {cells[0][1]:9.0f}   {cells[1][0]:30.2f} {cells[1][1]:9.0f}")

# ============================================================ Hình 3.1
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["sunny6", "sunny7", "sunset8", "sunset9", "foggy10", "foggy11",
         "cloudy12", "cloudy13", "ple1", "ple2", "ple3"]
COLORS = {"sunny": "#4d8f3a", "sunset": "#e08a1e", "foggy": "#5b87b5", "cloudy": "#8a7fb3", "ple": "#a0522d"}
group_of = lambda t: next(g for g in COLORS if t.startswith(g))
panels = [("(a) Điểm bất thường của PatchCore", "điểm (càng cao càng “lạ”)", lambda t: by[t]),
          ("(b) Độ bão hòa màu", "độ bão hòa (0–255)", lambda t: FT[t]["bao_hoa"]),
          ("(c) Độ tương phản", "độ lệch chuẩn của độ sáng", lambda t: FT[t]["tuong_phan"])]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
for ax, (title, ylab, get) in zip(axes, panels):
    bp = ax.boxplot([get(t) for t in ORDER], patch_artist=True, widths=0.65, showfliers=False,
                    medianprops=dict(color="black", linewidth=1.4),
                    whiskerprops=dict(color="#555"), capprops=dict(color="#555"))
    for patch, t in zip(bp["boxes"], ORDER):
        patch.set_facecolor(COLORS[group_of(t)])
        patch.set_alpha(0.85)
        patch.set_edgecolor("#333")
    ax.axhline(np.median(np.concatenate([get("sunny6"), get("sunny7")])), color="#4d8f3a", linestyle="--", linewidth=1)
    ax.set_xticks(range(1, len(ORDER) + 1))
    ax.set_xticklabels(ORDER, rotation=45, ha="right")
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_ylabel(ylab)
handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="#333", alpha=0.85) for c in COLORS.values()]
fig.legend(handles, ["sunny (bình thường)", "sunset", "foggy", "cloudy", "ple"],
           loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=[0, 0.06, 1, 1])
fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight")

with open(OUT_TXT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(LINES) + "\n")
print(f"\nĐã lưu: {OUT_TXT}, {OUT_PNG}")