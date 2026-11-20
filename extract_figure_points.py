"""Read the plotted dots of Figure 6 (page 20) out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as sources/10.3390--s26082418.pdf
(open access, not redistributed with this repository). Writes three CSV files that the other
scripts read:

  <name>.csv   one row per dot (160): model variant, dot number, drawing order, PDF x and y (pt),
               the value read off the y axis (Direction Accuracy, %) and the x offset of the dot
               from the centre of its variant (in category widths, 1 = distance between variants)
  axes.csv     the y-axis grid lines used for the calibration (PDF y coordinate and tick label)
  boxes.csv    the box plot drawn behind the dots, in axis units: median, box edges and whisker caps

How it works: every dot of this seaborn/matplotlib figure is a filled circle (four Bezier curves,
3.4 pt wide); its centre is the centre of its bounding box. The y axis is calibrated from the five
horizontal grid lines (68, 70, 72, 74, 76): value = a + b * y_pt by least squares (the largest
residual is printed). Dots are kept in the order in which the PDF draws them, which is the order
of the rows of the plotted data: 40 per variant, left to right.

Run:  python extract_figure_points.py
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26082418.pdf"
OUT = HERE / "Sensors-2026-PMC13120609-10.3390--s26082418-ablation-accuracy-dots.csv"
AXES = HERE / "axes.csv"
BOXES = HERE / "boxes.csv"
PAGE = 20
TICKS = [68.0, 70.0, 72.0, 74.0, 76.0]
VARIANTS = ["w/o Multimodal Market-Sensor Representation", "w/o Cross-Modal Fusion Transformer",
            "w/o Federated Collaborative Learning", "FMST (Full Model)"]


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    dots, grid, hlines, vlines, quads = [], [], [], [], []
    order = 0
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group") or "rect" not in d:
            continue
        order += 1
        r, ops = d["rect"], "".join(it[0] for it in d["items"])
        if d["type"] == "fs" and ops == "c" * 8 and abs(r.width - 3.4) < 0.2 and abs(r.height - 3.4) < 0.2:
            dots.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2})
        elif d["type"] == "s" and ops == "l" and r.height == 0 and abs(r.width - 357.41) < 0.1 and 280 < r.y0 < 440:
            grid.append(r.y0)                       # grid lines of the plot area
        elif d["type"] == "s" and ops == "l" and r.height == 0 and r.width < 40 and r.y0 > 280:
            hlines.append((r.x0, r.x1, r.y0))       # whisker caps and median lines
        elif d["type"] == "s" and ops == "l" and r.width == 0 and r.y0 > 280:
            vlines.append((r.x0, r.y0, r.y1))       # whiskers
        elif d["type"] == "f" and ops == "llll" and abs(r.width - 35.74) < 0.2:
            quads.append((r.x0, r.x1, r.y0, r.y1))  # boxes
    grid.sort(reverse=True)                          # 68 is the lowest line on the page (largest y)
    if len(dots) != 160 or len(grid) != 5:
        sys.exit(f"unexpected page content: {len(dots)} dots, {len(grid)} grid lines")
    gy = np.array(grid)
    b, a = np.polyfit(gy, TICKS, 1)
    print(f"value = {a:.5f} + {b:.7f} * y_pt, largest grid-line residual {np.abs(a + b * gy - TICKS).max():.6f}")
    val = lambda y: a + b * y

    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["page", "tick_y_pt", "tick_label"])
        for y, t in zip(grid, TICKS):
            w.writerow([PAGE, f"{y:.3f}", f"{t:g}"])

    boxes = sorted(quads)                            # left to right
    centres = [(q[0] + q[1]) / 2 for q in boxes]
    spacing = float(np.mean(np.diff(centres)))
    rows = []
    for k, (q, c) in enumerate(zip(boxes, centres)):
        med = [h for h in hlines if abs((h[0] + h[1]) / 2 - c) < 0.5 and h[1] - h[0] > 30]
        caps = sorted(h[2] for h in hlines if abs((h[0] + h[1]) / 2 - c) < 0.5 and h[1] - h[0] < 30)
        rows.append({"variant": VARIANTS[k], "x_centre_pt": f"{c:.3f}", "median": f"{val(med[0][2]):.5f}",
                     "box_q1": f"{val(q[3]):.5f}", "box_q3": f"{val(q[2]):.5f}",
                     "whisker_low": f"{val(caps[-1]):.5f}", "whisker_high": f"{val(caps[0]):.5f}"})
    with open(BOXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    out = []
    for k, v in enumerate(VARIANTS):
        for i, d in enumerate(dots[40 * k:40 * k + 40], 1):
            c = centres[k]
            assert abs(d["x"] - c) < 0.2 * spacing, "dot outside its variant's column"
            out.append({"variant": v, "dot": i, "draw_order": d["order"], "x_pt": f"{d['x']:.3f}",
                        "y_pt": f"{d['y']:.4f}", "direction_accuracy": f"{val(d['y']):.6f}",
                        "x_offset": f"{(d['x'] - c) / spacing:.6f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {OUT.name}: {len(out)} dots, 4 variants x 40; wrote {AXES.name}, {BOXES.name}")


if __name__ == "__main__":
    main()
