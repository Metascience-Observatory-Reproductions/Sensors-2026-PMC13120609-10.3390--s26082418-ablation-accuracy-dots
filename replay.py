"""Regenerate the 160 plotted dots of Figure 6 from NumPy's np.random.seed(42), and the dots' horizontal
jitter from the same stream.

Paper: "Artificial Intelligence-Driven Multimodal Sensor Fusion for Complex Market Systems via
Federated Transformer-Based Learning", Sensors 26(8), 2418, 2026. https://doi.org/10.3390/s26082418

Figure 6 shows, for each of four FMST model variants, 40 dots of "Direction Accuracy (%)" over a box
plot. extract_figure_points.py reads the dots out of the article PDF into the CSV next to this
script. This script regenerates them with NumPy only:

    np.random.seed(42)
    y  = np.concatenate([np.random.normal(m, 0.8, 40) for m in (68.93, 70.14, 71.36, 74.56)])
    dx = np.random.uniform(-0.15, 0.15, 160)        # horizontal jitter, in category widths, continues the stream

and compares every dot with the generated value. A dot position in a PDF has no printed digits, so
the comparison uses a tolerance instead of a rounding step: TOL_Y = 1e-5 %-points of direction
accuracy (0.0002 pt on the page; the dot is 3.4 pt wide) and TOL_X = 1e-5 category widths. The
largest difference found is printed; it is about a third of the tolerance.

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Sensors-2026-PMC13120609-10.3390--s26082418-ablation-accuracy-dots.csv"
TOL_Y = 1e-5
TOL_X = 1e-5
MEANS = (68.93, 70.14, 71.36, 74.56)   # the DA (%) column of Table 6, in the order of the figure
SD = 0.8
N = 40

np.random.seed(42)
y = np.concatenate([np.random.normal(m, SD, N) for m in MEANS])   # draws 0-39, 40-79, 80-119, 120-159
dx = np.random.uniform(-0.15, 0.15, 160)                           # the next 160 draws of the stream

rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
assert len(rows) == 160
out, ok_y, ok_x, worst_y, worst_x = [], 0, 0, 0.0, 0.0
for i, r in enumerate(rows):
    py, px = float(r["direction_accuracy"]), float(r["x_offset"])
    dy, ddx = py - y[i], px - dx[i]
    worst_y, worst_x = max(worst_y, abs(dy)), max(worst_x, abs(ddx))
    ok_y += abs(dy) <= TOL_Y
    ok_x += abs(ddx) <= TOL_X
    out.append({"variant": r["variant"], "dot": r["dot"], "draw_index": i,
                "direction_accuracy_published": r["direction_accuracy"], "direction_accuracy_generated": repr(float(y[i])),
                "direction_accuracy_diff": "0" if dy == 0 else f"{dy:.2e}",
                "x_offset_published": r["x_offset"], "x_offset_generated": repr(float(dx[i])),
                "x_offset_diff": "0" if ddx == 0 else f"{ddx:.2e}"})
with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

for k, m in enumerate(MEANS):
    s = slice(40 * k, 40 * k + 40)
    n = sum(abs(float(r["direction_accuracy"]) - g) <= TOL_Y for r, g in zip(rows[s], y[s]))
    print(f"{rows[40 * k]['variant']}: {n} of 40 dots reproduced (draws {40 * k}-{40 * k + 39}, normal({m}, {SD}))")
print(f"largest |published - generated|: {worst_y:.2e} % (dot heights), {worst_x:.2e} category widths (jitter)")
print(f"\n{ok_y + ok_x} of {len(rows) * 2} plotted coordinates reproduced "
      f"({ok_y} of 160 dot heights, {ok_x} of 160 horizontal jitter offsets).")
sys.exit(0 if ok_y + ok_x == len(rows) * 2 else 1)
