"""Vẽ các hình cho bài báo từ số liệu trong các bảng LaTeX (không sinh ảnh bằng AI).

Chạy:  python scripts/paper_figures/make_figures.py
Xuất:  artifacts/paper_figures/*.pdf (vector, dùng cho LaTeX) và *.png (xem nhanh)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "artifacts" / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300,
})
RAW, FULL, MID = "#9aa5b1", "#1f5fa8", "#e08a2c"

MODELS = ["YOLO11n", "YOLO11m", "YOLO26n", "YOLO26m", "RT-DETR-R50", "RT-DETR-R101"]
CLASSES = ["insulator", "insulator_broken", "insulator_flashover",
           "bird_nest", "foreign_object", "broken_strand"]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("saved", name)


def dumbbell(ax, labels, a, b, ca=RAW, cb=FULL, scale=100):
    """Vẽ dumbbell ngang a→b cho từng nhãn; dùng chung cho các hình so sánh 2 điều kiện."""
    y = np.arange(len(labels))
    for i in y:
        ax.plot([a[i], b[i]], [i, i], color="#d0d4d9", lw=3, zorder=1, solid_capstyle="round")
    ax.scatter(a, y, s=28, color=ca, zorder=3)
    ax.scatter(b, y, s=34, color=cb, zorder=4)
    span = max(max(a), max(b)) - min(min(a), min(b))
    for i in y:
        x = max(a[i], b[i]) + span * 0.03
        ax.text(x, i, f"{(b[i] - a[i]) * scale:+.1f}", va="center", fontsize=7, color=cb)
    ax.set_yticks(y, labels); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlim(min(min(a), min(b)) - span * 0.08, max(max(a), max(b)) + span * 0.22)


# ---------- Table 1: phân bố box theo lớp, raw vs curated train ----------
raw_box = [8665, 6236, 1249, 6136, 1491, 2030]
cur_box = [6724, 6236, 1248, 6110, 955, 1931]
val_box = [778, 791, 163, 821, 98, 252]
test_box = [1267, 809, 124, 178, 161, 134]

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]})
yy = np.arange(len(CLASSES))
ax = axes[0]
for i in yy:
    ax.plot([raw_box[i], cur_box[i]], [i, i], color="#d0d4d9", lw=3, zorder=1, solid_capstyle="round")
ax.scatter(raw_box, yy, s=28, color=RAW, zorder=3, label="Raw train")
ax.scatter(cur_box, yy, s=34, color=FULL, zorder=4, label="Curated train (8-rule)")
for i, (r, c) in enumerate(zip(raw_box, cur_box)):
    label = f"{(c - r) / r:+.1%}" if r != c else "unchanged"
    ax.text(max(r, c) + 250, i, label, va="center", fontsize=7, color=FULL if r != c else "grey")
ax.set_yticks(yy, CLASSES); ax.invert_yaxis(); ax.set_xlim(0, 10500)
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlabel("Training boxes"); ax.set_title("(a) Training boxes per class")
ax.legend(loc="lower right", fontsize=7.5)
ax = axes[1]
ax.barh(yy - 0.18, val_box, 0.36, color="#7fb3d5", label="Val")
ax.barh(yy + 0.18, test_box, 0.36, color="#2e4053", label="Test")
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False); ax.set_xlabel("Boxes")
ax.set_title("(b) Val / test boxes"); ax.legend(loc="lower right", fontsize=7.5)
fig.subplots_adjust(wspace=0.08)
save(fig, "fig_class_distribution")

# ---------- Table 3: kế toán curation theo rule ----------
rules = ["C  Person/object", "D  Synthetic", "E+G  Quarantine/review", "F  Tiny box"]
boxes_removed = [421, 1480, 532, 312]
imgs_removed = [100, 239, 92, 0]
fig, ax = plt.subplots(figsize=(3.5, 1.9))
yy = np.arange(len(rules))
ax.barh(yy - 0.18, boxes_removed, 0.36, color=FULL, label="Boxes removed")
ax.barh(yy + 0.18, imgs_removed, 0.36, color=MID, label="Images removed")
for i in yy:
    ax.text(boxes_removed[i] + 20, i - 0.18, str(boxes_removed[i]), va="center", fontsize=7)
    ax.text(imgs_removed[i] + 20, i + 0.18, str(imgs_removed[i]) if imgs_removed[i] else "–", va="center", fontsize=7)
ax.set_yticks(yy, rules); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlim(0, 1700); ax.set_xlabel("Count (reported)")
ax.legend(loc="lower right", fontsize=7.5)
save(fig, "fig_curation_rules")

# ---------- Table 4: seed-42 raw vs full ----------
perf = {  # model: (raw P,R,F1,m50,m5095,M5), (full ...)
    "YOLO11n": ((.8096, .6532, .7231, .7219, .3913, .7065), (.8173, .6742, .7389, .7495, .4130, .7154)),
    "YOLO11m": ((.8044, .7279, .7643, .7729, .4215, .7658), (.7990, .7367, .7666, .7847, .4368, .7518)),
    "YOLO26n": ((.8184, .7116, .7613, .7687, .4193, .7622), (.8289, .7254, .7737, .7851, .4342, .7562)),
    "YOLO26m": ((.8610, .7335, .7921, .7978, .4412, .7929), (.8619, .7601, .8078, .8224, .4645, .7963)),
    "RT-DETR-R50": ((.8451, .7248, .7803, .7376, .3998, .7325), (.8288, .7367, .7801, .7946, .4424, .7655)),
    "RT-DETR-R101": ((.9080, .4617, .6122, .7398, .3897, .7419), (.8178, .7601, .7879, .7962, .4389, .7727)),
}
from matplotlib.lines import Line2D
order42 = sorted(MODELS, key=lambda m: perf[m][1][3])
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
for ax, k, title in zip(axes, (3, 4), ("mAP$_{50}$", "mAP$_{50-95}$")):
    dumbbell(ax, order42, [perf[m][0][k] for m in order42], [perf[m][1][k] for m in order42])
    ax.set_title(title); ax.xaxis.set_major_locator(plt.MaxNLocator(4))
fig.subplots_adjust(wspace=0.1)
fig.legend([Line2D([], [], marker="o", ls="", color=RAW), Line2D([], [], marker="o", ls="", color=FULL)],
           ["Raw", "Full curation (Δ pp)"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=8)
save(fig, "fig_seed42_raw_vs_full")

# ---------- Precision-recall shift raw -> full ----------
fig, ax = plt.subplots(figsize=(3.4, 3.0))
colors = plt.cm.tab10(np.arange(len(MODELS)))
for m, c in zip(MODELS, colors):
    (pr, rr), (pf, rf) = perf[m][0][:2], perf[m][1][:2]
    ax.annotate("", xy=(rf, pf), xytext=(rr, pr), arrowprops=dict(arrowstyle="->", color=c, lw=1.2))
    ax.scatter([rr], [pr], color=c, marker="o", facecolor="white", zorder=3)
    ax.scatter([rf], [pf], color=c, marker="o", zorder=3, label=m)
rg = np.linspace(0.42, 0.82, 100)
for f1 in (0.65, 0.72, 0.79):  # đường iso-F1 giúp đọc trade-off P/R
    p = f1 * rg / (2 * rg - f1); ok = (p > 0.77) & (p <= 0.93)
    ax.plot(rg[ok], p[ok], color="grey", lw=0.6, ls=":")
    ax.text(rg[ok][0], 0.925, f"F1={f1}", fontsize=6, color="grey", ha="center")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0.77, 0.93)
ax.set_title("Raw (○) → Full (●), seed 42"); ax.legend(fontsize=6.5, loc="lower left")
save(fig, "fig_pr_shift")

# ---------- Table 5: heatmap delta theo seed ----------
delta = np.array([  # [model][seed][metric] metric: mAP50, mAP50-95, MEAN-5
    [[-0.23, 0.61, -2.78], [2.76, 2.17, 0.89], [-0.12, 1.04, -2.48]],
    [[5.26, 4.66, 3.59], [1.18, 1.53, -1.40], [1.78, 2.57, -0.56]],
    [[1.61, 2.13, -0.74], [1.64, 1.49, -0.60], [1.82, 2.41, -0.33]],
    [[0.62, 1.49, -1.97], [2.46, 2.33, 0.34], [2.72, 3.41, 0.63]],
    [[2.05, 2.44, -0.31], [5.70, 4.26, 3.30], [3.88, 5.05, 1.87]],
    [[6.15, 2.93, 4.83], [5.64, 4.92, 3.08], [2.88, 1.72, 0.38]],
])
seeds = ["36", "42", "85"]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)
vmax = np.abs(delta).max()
for j, (ax, name) in enumerate(zip(axes, ("mAP$_{50}$", "mAP$_{50-95}$", "MEAN-5"))):
    d = delta[:, :, j]
    im = ax.imshow(d, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    for (i, s), v in np.ndenumerate(d):
        ax.text(s, i, f"{v:+.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(v) > vmax * 0.6 else "black")
    ax.set_xticks(range(3), seeds); ax.set_xlabel("Seed"); ax.set_yticks(range(len(MODELS)), MODELS)
    ax.set_title(f"Δ {name} (pp)"); ax.grid(False)
fig.colorbar(im, ax=axes, shrink=0.85, label="Full − Raw (pp)")
save(fig, "fig_seed_delta_heatmap")

# ---------- Table 6: YOLO mean ± SD ----------
seed_stats = {  # model: raw (m50, sd, m5095, sd, M5, sd), full (...)
    "YOLO11n": ((.7321, .0096, .3978, .0057, .7187, .0111), (.7401, .0092, .4105, .0038, .7041, .0109)),
    "YOLO11m": ((.7591, .0191, .4111, .0160, .7484, .0234), (.7865, .0029, .4403, .0040, .7538, .0034)),
    "YOLO26n": ((.7662, .0023, .4146, .0041, .7586, .0032), (.7831, .0024, .4347, .0014, .7530, .0039)),
    "YOLO26m": ((.7980, .0036, .4380, .0057, .7930, .0048), (.8174, .0082, .4621, .0050, .7896, .0100)),
}
ym = list(seed_stats)
# Dạng ngang, dùng chung trục y: tên model chỉ ghi một lần, không phải xoay chữ
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), sharey=True)
y = np.arange(len(ym))
for j, (ax, name) in enumerate(zip(axes, ("mAP$_{50}$", "mAP$_{50-95}$", "MEAN-5"))):
    for off, idx, col, lab in ((0.13, 0, RAW, "Raw"), (-0.13, 1, FULL, "Full curation")):
        mu = [seed_stats[m][idx][2 * j] for m in ym]; sd = [seed_stats[m][idx][2 * j + 1] for m in ym]
        ax.errorbar(mu, y + off, xerr=sd, fmt="o", color=col, ecolor=col, elinewidth=1.2,
                    capsize=2.5, ms=4.5, label=lab)
    ax.set_title(name); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
axes[0].set_yticks(y, ym); axes[0].invert_yaxis()
fig.subplots_adjust(wspace=0.12)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=8)
fig.text(0.5, -0.06, "Mean ± sample SD over seeds 36, 42, 85 (V5 Full)", ha="center", fontsize=8)
save(fig, "fig_yolo_multiseed")

# ---------- Table 7: ablation YOLO26m ----------
abl = ["Raw", "Random removal", "Removal-only", "Eight-rule", "Full curation"]
abl_m50 = [.7978, .7951, .8007, .8055, .8224]
abl_m5095 = [.4412, .4353, .4420, .4415, .4645]
abl_m5 = [.7929, .7894, .7971, .8031, .7963]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
cols = [RAW, "#c0c6cc", "#7fb3d5", MID, FULL]
for ax, vals, name in zip(axes, (abl_m50, abl_m5095, abl_m5), ("mAP$_{50}$", "mAP$_{50-95}$", "MEAN-5")):
    bars = ax.bar(range(5), vals, color=cols)
    ax.axhline(vals[0], color="black", lw=0.7, ls="--")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=6)
    ax.set_ylim(min(vals) - 0.01, max(vals) + 0.008)
    # Bỏ nhãn trục x vì 5 nhãn dài sẽ chồng nhau; dùng legend chung bên dưới
    ax.set_xticks([]); ax.set_title(name)
fig.suptitle("YOLO26m, seed 42: data-curation controls (V5 Full)", y=1.02)
fig.subplots_adjust(wspace=0.35)
fig.legend(bars, abl, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), fontsize=8)
save(fig, "fig_curation_ablation")

# ---------- Table 8: raw -> eight-rule -> full (slope chart) ----------
eight = {"YOLO11n": (.7219, .7304, .7495), "YOLO11m": (.7729, .7608, .7847),
         "YOLO26n": (.7687, .7664, .7851), "YOLO26m": (.7978, .8055, .8224),
         "RT-DETR-R50": (.7376, .7539, .7946), "RT-DETR-R101": (.7398, .7606, .7962)}
# Dot plot ngang: mỗi model một hàng nên không có đường cắt chéo như slope chart
order = sorted(MODELS, key=lambda m: eight[m][2])
fig, ax = plt.subplots(figsize=(3.5, 2.4))
for i, m in enumerate(order):
    r, e, f = eight[m]
    ax.plot([min(r, e, f), max(r, e, f)], [i, i], color="#d0d4d9", lw=3, zorder=1, solid_capstyle="round")
    ax.scatter(r, i, s=28, color=RAW, zorder=3, label="Raw" if i == 0 else None)
    ax.scatter(e, i, s=28, color=MID, zorder=3, label="Eight-rule" if i == 0 else None)
    ax.scatter(f, i, s=34, color=FULL, zorder=4, label="Full" if i == 0 else None)
    ax.text(f + 0.003, i, f"+{(f - r) * 100:.1f}", va="center", fontsize=7, color=FULL)
ax.set_yticks(range(len(order)), order); ax.grid(axis="y", visible=False)
ax.set_xlabel("mAP$_{50}$ (V5 Full, seed 42)"); ax.set_xlim(0.715, 0.84)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=7.5,
          handletextpad=0.2, columnspacing=1.0)
save(fig, "fig_eight_rule_vs_full")

# ---------- Table 9: checkpoint selection sensitivity ----------
best50 = [.7495, .7847, .7851, .8224, .7946, .7962]; hand50 = [.7467, .7824, .7846, .8230, .7926, .8001]
best95 = [.4130, .4368, .4342, .4645, .4424, .4389]; hand95 = [.4149, .4355, .4331, .4663, .4305, .4474]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True, sharex=True)
yy = np.arange(len(MODELS))
for ax, b, h, name in zip(axes, (best50, best95), (hand50, hand95), ("AP$_{50}$", "AP$_{50-95}$")):
    d = (np.array(h) - b) * 100
    ax.barh(yy, d, 0.55, color=[FULL if v >= 0 else MID for v in d])
    for i, v in enumerate(d):
        ax.text(v + (0.05 if v >= 0 else -0.05), i, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7)
    ax.axvline(0, color="black", lw=0.7); ax.set_title(f"Δ {name}: hand-picked − best (pp)")
    ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False); ax.set_xlim(-1.6, 1.3)
axes[0].set_yticks(yy, MODELS); axes[0].invert_yaxis()
fig.subplots_adjust(wspace=0.08)
save(fig, "fig_checkpoint_selection")
