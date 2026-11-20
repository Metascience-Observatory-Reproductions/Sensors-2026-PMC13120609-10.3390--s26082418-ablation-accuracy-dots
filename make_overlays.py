"""Overlay the generated values on Figure 6 of the article PDF.

Left: the figure as published. Right: the same figure with
  - a red ring around every dot that replay.py reproduces,
  - a black + at the generated value (normal(mean, 0.8) from np.random.seed(42)), drawn at the dot's own
    x position and at the y position of the generated value,
  - a grey ring around every extracted dot that is not reproduced,
  - each variant labelled with its stream positions and constants.

Writes overlays/figure_6_overlay.png and overlays/figure_6_zoom_fmst.png. Needs PyMuPDF, NumPy and
matplotlib. Run extract_figure_points.py and replay.py first (they write the CSV files read here).
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26082418.pdf"
DOTS = HERE / "Sensors-2026-PMC13120609-10.3390--s26082418-ablation-accuracy-dots.csv"
OUT = HERE / "overlays"
PAGE = 20
ZOOM = 6          # render scale (pixels per pt)
TOL = 1e-5        # same tolerance as replay.py (direction accuracy, %)
LABELS = ["draws 0-39\n68.93 + 0.8 z", "draws 40-79\n70.14 + 0.8 z", "draws 80-119\n71.36 + 0.8 z",
          "draws 120-159\n74.56 + 0.8 z"]
RED = "#d62728"


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    gen = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
    pts = list(csv.DictReader(open(DOTS, encoding="utf-8")))
    ax_rows = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    # y position (pt) as a function of the axis value, from the grid lines
    p1, p0 = np.polyfit([float(r["tick_label"]) for r in ax_rows], [float(r["tick_y_pt"]) for r in ax_rows], 1)
    d = []
    for k, (p, g) in enumerate(zip(pts, gen)):
        diff = float(g["direction_accuracy_published"]) - float(g["direction_accuracy_generated"])
        d.append({"group": k // 40, "x": float(p["x_pt"]), "y": float(p["y_pt"]),
                  "ok": abs(diff) <= TOL, "diff": diff,
                  "y_gen": p1 * float(g["direction_accuracy_generated"]) + p0})
    sim = [r for r in d if r["ok"]]
    other = [r for r in d if not r["ok"]]

    page = fitz.open(PDF)[PAGE - 1]
    xs, ys = [r["x"] for r in d], [r["y"] for r in d]
    clip = fitz.Rect(max(min(xs) - 70, 0), max(min(ys) - 40, 0), min(max(xs) + 45, page.rect.width),
                     min(max(ys) + 90, page.rect.height))
    img = render(page, clip)
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]
    xy = lambda rows, k="y": ([r["x"] for r in rows], [r[k] for r in rows])

    w_in = 7.0
    h_in = w_in * clip.height / clip.width + 1.0
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=140)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 6 as published", fontsize=11)
    axes[1].set_title(f"Figure 6: {len(sim)} of {len(d)} dots reproduced by np.random.seed(42); np.random.normal()",
                      fontsize=11)
    ax = axes[1]
    if other:
        ax.scatter(*xy(other), s=40, facecolors="none", edgecolors="0.55", linewidths=0.8)
    ax.scatter(*xy(sim), s=44, facecolors="none", edgecolors=RED, linewidths=1.0)
    ax.scatter(*xy(sim, "y_gen"), s=18, marker="+", color="black", linewidths=0.8)
    for k, label in enumerate(LABELS):
        col = [r for r in sim if r["group"] == k]
        if col:
            ax.annotate(label, (np.mean([r["x"] for r in col]), min(r["y"] for r in col) - 8), ha="center",
                        va="bottom", fontsize=7, color=RED,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.5, alpha=0.95))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=9, frameon=False)
    fig.text(0.5, 0.075, f"largest |published - generated| in this figure: {max(abs(r['diff']) for r in sim):.1e} "
             "percentage points of direction accuracy (a dot is about 0.2 points wide)", ha="center", fontsize=8, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.15, wspace=0.03)
    fig.savefig(OUT / "figure_6_overlay.png")
    plt.close(fig)

    # close-up of one variant, to show that the crosses sit on the dots
    col = [r for r in sim if r["group"] == 3]
    cx, cy = xy(col)
    cyg = [r["y_gen"] for r in col]
    zc = fitz.Rect(min(cx) - 8, min(cy + cyg) - 8, max(cx) + 8, max(cy + cyg) + 8)
    zimg = render(page, zc)
    fz, axz = plt.subplots(figsize=(5, 5 * zc.height / zc.width + 0.7), dpi=200)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    axz.scatter(cx, cy, s=110, facecolors="none", edgecolors=RED, linewidths=0.8)
    axz.scatter(cx, cyg, s=60, marker="+", color="black", linewidths=0.8)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title("Figure 6, FMST (Full Model), close-up\nred ring = published dot, black + = 74.56 + 0.8 z[120:160]",
                  fontsize=8)
    fz.tight_layout()
    fz.savefig(OUT / "figure_6_zoom_fmst.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
