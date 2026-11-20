"""Consistency checks on Figure 6 and Table 6 that need no generator of the paper's own.

Reads the plotted dots (extract_figure_points.py), the box plot read from the same figure (boxes.csv)
and Table 6 as printed (table6_ablation.csv). Prints numbered observations. Needs numpy only.
Run:  python checks.py
"""

import csv
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
dots = list(csv.DictReader(open(HERE / "Sensors-2026-PMC13120609-10.3390--s26082418-ablation-accuracy-dots.csv", encoding="utf-8")))
boxes = list(csv.DictReader(open(HERE / "boxes.csv", encoding="utf-8")))
t6 = list(csv.DictReader(open(HERE / "table6_ablation.csv", encoding="utf-8")))
variants = [b["variant"] for b in boxes]
v = {k: np.array([float(d["direction_accuracy"]) for d in dots if d["variant"] == k]) for k in variants}
x = {k: np.array([float(d["x_offset"]) for d in dots if d["variant"] == k]) for k in variants}
table = {r["Model Variant"]: tuple(float(s) for s in re.findall(r"\d+\.\d+", r["DA (%)"])) for r in t6}

print("1. Dots per variant: " + ", ".join(f"{len(a)}" for a in v.values()) + f" (total {sum(len(a) for a in v.values())}).")
print("   The text of Section 4.1.1 says: 'we implemented a 5-fold cross-validation strategy where the average performance "
      "across runs was reported as the final evaluation'; it gives no count of 40 runs.")

print("\n2. Mean and SD of the dots against the 'DA (%)' column of Table 6 (mean ± SD):")
for k in variants:
    m, s = table[k]
    print(f"   {k:45s} dots {v[k].mean():.3f} ± {v[k].std(ddof=1):.3f}   Table 6 {m:.2f} ± {s:.2f}   "
          f"difference of means {v[k].mean() - m:+.3f} ({(v[k].mean() - m) / (0.8 / np.sqrt(40)):+.1f} standard errors for SD 0.8)")

print("\n3. Least-squares fit of the dots against the standard normal draws z of np.random.seed(42) "
      "(dots = mean + sd * z):")
z = np.random.RandomState(42).standard_normal(160)
for i, k in enumerate(variants):
    sd, mean = np.polyfit(z[40 * i:40 * i + 40], v[k], 1)
    print(f"   {k:45s} mean {mean:.5f}, sd {sd:.5f}")
print("   The fitted means equal the Table 6 means to the printed 2 decimals; the common sd 0.8 is not any SD printed in Table 6.")

print("\n4. Box plot of Figure 6 against the dots (values read off the PDF; matplotlib/seaborn quartiles by linear interpolation):")
worst = 0.0
for b in boxes:
    a = v[b["variant"]]
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    iqr = q3 - q1
    lo = a[a >= q1 - 1.5 * iqr].min()
    hi = a[a <= q3 + 1.5 * iqr].max()
    diffs = [float(b["box_q1"]) - q1, float(b["median"]) - med, float(b["box_q3"]) - q3,
             float(b["whisker_low"]) - lo, float(b["whisker_high"]) - hi]
    worst = max(worst, max(abs(d) for d in diffs))
    print(f"   {b['variant']:45s} median {med:.4f}, box {q1:.4f}-{q3:.4f}, whiskers {lo:.4f}-{hi:.4f}; largest difference to the drawn box {max(abs(d) for d in diffs):.1e}")
print(f"   The drawn boxes are the quartiles and whiskers of the plotted dots (largest difference {worst:.1e} %-points); the box medians "
      f"({', '.join(f'{float(b['median']):.2f}' for b in boxes)}) differ from the Table 6 means.")

print("\n5. Horizontal jitter of the dots (offset from the variant centre, in category widths):")
allx = np.concatenate(list(x.values()))
rs = np.random.RandomState(42)
rs.normal(0, 1, 160)                      # the 160 normal draws (even number, so no cached value is left)
u = rs.random_sample(160)
b, a = np.polyfit(u, allx, 1)
print(f"   range {allx.min():.4f} to {allx.max():.4f}; against the 160 uniform draws that follow the 160 normal draws of the "
      f"same stream: offset = {a:.5f} + {b:.5f} * u, largest residual {np.abs(a + b * u - allx).max():.1e}, "
      f"correlation {np.corrcoef(u, allx)[0, 1]:.9f}.")
raw = np.random.RandomState(42).random_sample(400)
pos = [n for n in range(150, 240) if np.array_equal(raw[n:n + 160], u)]
print(f"   In raw 53-bit uniform doubles of RandomState(42) the 160 normal draws use the first {pos[0]} (polar method with rejection), "
      f"so the jitter is uniform draws {pos[0]}-{pos[0] + 159}.")
print("   Jitter is a plotting detail, not data. That it continues the stream after the dot heights fits one program that seeds "
      "once, draws the dots, then plots them.")

print("\n6. Other seeds: for each seed 0-9999, np.random.normal(68.93, 0.8, 5) against the first five dots of the figure (tolerance 1e-4).")
first = v[variants[0]][:5]
hits = [sd for sd in range(10000) if np.abs(np.random.RandomState(sd).normal(68.93, 0.8, 5) - first).max() <= 1e-4]
print(f"   seeds that reproduce them: {hits}")

print("\n7. Dots of each variant that lie inside the box drawn behind them (the middle half of the dots, by construction):")
for b in boxes:
    a = v[b["variant"]]
    print(f"   {b['variant']:45s} {int(((a >= float(b['box_q1'])) & (a <= float(b['box_q3']))).sum())} of 40")
