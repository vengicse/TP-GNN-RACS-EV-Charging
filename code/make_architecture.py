"""Fig. 1: architecture of the proposed TP-GNN + RACS framework (grayscale, journal style).

python code/make_architecture.py out.{png,pdf,svg,eps,tif}
Two-row reading order 1 -> 6 (top row left to right, bottom row right to left), main components only.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "svg.fonttype": "none",
                     "pdf.fonttype": 42, "ps.fonttype": 42})

INK, HEAD, BODY, EDGE = "#000000", "#3a3a3a", "#f3f3f3", "#3a3a3a"
W, H, HH = 2.05, 1.30, 0.34          # box width, height, header height (inches = data units)
XS = [0.06, 2.58, 5.10]              # column x positions
YT, YB = 1.62, 0.08                  # row y positions

fig = plt.figure(figsize=(7.2, 3.0))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 7.2); ax.set_ylim(0, 3.0); ax.axis("off")


def box(x, y, num, title, items):
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=BODY, ec=EDGE, lw=0.9, zorder=2))
    ax.add_patch(Rectangle((x, y + H - HH), W, HH, fc=HEAD, ec=EDGE, lw=0.9, zorder=3))
    ax.text(x + 0.10, y + H - HH / 2, f"{num}", color="white", fontsize=8.5, weight="bold",
            ha="left", va="center", zorder=4)
    ax.text(x + W / 2 + 0.06, y + H - HH / 2, title, color="white", fontsize=8.5, weight="bold",
            ha="center", va="center", zorder=4)
    for i, t in enumerate(items):
        ax.text(x + 0.14, y + H - HH - 0.21 - i * 0.255, "•  " + t, fontsize=7.6, color=INK,
                ha="left", va="center", zorder=4)


def arrow(p, q, label=None, off=(0, 0.09), ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1.0, color=INK,
                                 shrinkA=0, shrinkB=0, zorder=1))
    if label:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], label, fontsize=7.4,
                ha=ha, va="bottom", color=INK)


# top row: probabilistic forecasting
box(XS[0], YT, "1", "Input data", ["EV sessions (Caltech, JPL)", "Ambient temperature", "Calendar features"])
box(XS[1], YT, "2", "EVSE graph", ["Physical wiring $A^{\\mathrm{phys}}$", "Usage correlation",
                                     "Adaptive + dynamic relations"])
box(XS[2], YT, "3", "TP-GNN forecaster", ["Gated dilated TCN", "Relation-gated graph mixing",
                                            "Monotone quantile heads"])
# bottom row: scheduling and evaluation (read right to left)
box(XS[2], YB, "4", "Conformal calibration", ["Split-conformal (CQR)", "Validation residuals",
                                     "Calibrated quantiles"])
box(XS[1], YB, "5", "RACS scheduler", ["Virtual EVs at risk level $\\tau^{\\star}$", "Rolling LP every 15 min",
                                        "Rating limit $P(k) \\leq R$"])
box(XS[0], YB, "6", "Transformer evaluation", ["IEC 60076-7 thermal model", "Hot-spot temperature",
                                                "Loss of life"])

ym_t, ym_b = YT + (H - HH) / 2, YB + (H - HH) / 2
arrow((XS[0] + W, ym_t), (XS[1], ym_t), "$x_n(t)$")
arrow((XS[1] + W, ym_t), (XS[2], ym_t), "$S_1,\ldots,S_4$")
arrow((XS[2] + W / 2, YT), (XS[2] + W / 2, YB + H), "raw $\\hat{q}_{\\tau}$", off=(0.08, -0.06), ha="left")
arrow((XS[2], ym_b), (XS[1] + W, ym_b), "$\\hat{Q}^{\\mathrm{cal}}_{\\tau}$")
arrow((XS[1], ym_b), (XS[0] + W, ym_b), "$P(k)$")

out = sys.argv[1] if len(sys.argv) > 1 else "Fig1_architecture.png"
kw = {"dpi": 600}
if out.endswith((".tif", ".tiff")):
    kw["pil_kwargs"] = {"compression": "tiff_lzw"}
plt.savefig(out, facecolor="white", **kw)
