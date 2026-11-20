# Reproducing data in "Artificial Intelligence-Driven Multimodal Sensor Fusion for Complex Market Systems via Federated Transformer-Based Learning" with a random number generator

**Summary**

- All 160 dots of Figure 6 (page 20; "Direction Accuracy (%)", four model variants, 40 dots each) equal the output of NumPy's legacy seeded generator: `np.random.seed(42)` followed by four `np.random.normal(mean, 0.8, 40)` calls. The largest difference between a dot and its generated value is 3.3e-06 percentage points.
- The four means of the recipe (68.93, 70.14, 71.36, 74.56) are the "DA (%)" means printed in Table 6. The common SD 0.8 is not any SD printed there (0.91, 0.88, 0.85, 0.75).
- The horizontal jitter of the same 160 dots is the next 160 draws of the same stream, `np.random.uniform(-0.15, 0.15)`: one seeded program drew the heights and then the jitter.
- The paper presents the figure as the "Distribution of direction prediction accuracy" in its ablation experiment. It does not say the values were simulated, or how 40 values per variant were obtained; the Methods describe five-fold cross-validation.
- The box plots behind the dots are the quartiles and whiskers of the same dots (`checks.py`, item 4).

## Paper

Lei Shi, Mingran Tian, Yinfei Yi, Xinyi Hu, Xiaoya Wang, Yating Yang, Manzhou Li. "Artificial Intelligence-Driven Multimodal Sensor Fusion for Complex Market Systems via Federated Transformer-Based Learning". *Sensors* (Basel, Switzerland) 26(8), article 2418, 2026.
DOI: [10.3390/s26082418](https://doi.org/10.3390/s26082418) · Europe PMC: [PMC13120609](https://europepmc.org/article/PMC/PMC13120609)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 6 is a box plot with the individual results drawn as dots over it, one column per model variant of the ablation experiment. The values are the heights of the dots on the "Direction Accuracy (%)" axis (ticks 68 to 76). `extract_figure_points.py` reads them from the vector graphics of the article PDF; Table 6 as printed is in `table6_ablation.csv`.

What the paper says:

- Figure 6 caption: "Distribution of direction prediction accuracy for different FMST model variants in the ablation experiment."
- Table 6 caption: "Ablation study of different components in the proposed FMST framework (Mean ± SD)."
- Section 4.4: "The experimental results in Table 6 and Figure 6 show that removing the multimodal market-sensor representation module leads to the most significant performance degradation, with RMSE increasing to 0.1267, MAE increasing to 0.0936, and direction prediction accuracy decreasing to 68.93%".
- Section 4.1.1: "To ensure results were robust, we implemented a 5-fold cross-validation strategy where the average performance across runs was reported as the final evaluation."
- Data Availability Statement: the FMST source code repository is to be made public "immediately upon the formal acceptance of the manuscript"; processed data are available "from the corresponding author upon reasonable request".
- Nothing in the Methods, captions or data statement says the dots were simulated or generated with a seed. The only random elements mentioned are training-data augmentation ("random noise ϵt∼N(0,σ2) is added", Section 3.2), which does not describe these accuracies.

## Finding

The generating program (Python, NumPy; runs as it stands):

```python
import numpy as np

np.random.seed(42)
means = [68.93, 70.14, 71.36, 74.56]   # DA (%) column of Table 6, in the order of the figure
accuracy = [np.random.normal(m, 0.8, 40) for m in means]   # dot heights, draws 0-39, 40-79, 80-119, 120-159
jitter = np.random.uniform(-0.15, 0.15, 160)               # horizontal offsets, the next 160 draws

for m, a in zip(means, accuracy):
    print(m, a[:3].round(4))
print(jitter[:3].round(4))
```

- Dot heights: `normal(mean, 0.8)`, 40 per variant, left to right; stream positions 0-159 of `numpy_legacy:normal:even`, seed 42. Each block has its own mean and the common SD 0.8: least-squares fits of the dots to the draws give means 68.93000, 70.14000, 71.36000, 74.56000 and SD 0.80000 (`checks.py`, item 3). Seeds 0 to 9999 were tried on the first five dots: only 42 matches (item 6).
- Horizontal jitter: the next 160 draws, `uniform(-0.15, 0.15)`, as offsets from the variant's centre in category widths (item 5). A plotting detail, not data; it is listed because it continues the stream.
- The paper does not say the values were simulated.

Run `python replay.py`; it writes `compare.csv` and prints:

```
w/o Multimodal Market-Sensor Representation: 40 of 40 dots reproduced (draws 0-39, normal(68.93, 0.8))
w/o Cross-Modal Fusion Transformer: 40 of 40 dots reproduced (draws 40-79, normal(70.14, 0.8))
w/o Federated Collaborative Learning: 40 of 40 dots reproduced (draws 80-119, normal(71.36, 0.8))
FMST (Full Model): 40 of 40 dots reproduced (draws 120-159, normal(74.56, 0.8))
largest |published - generated|: 3.34e-06 % (dot heights), 1.83e-06 category widths (jitter)

320 of 320 plotted coordinates reproduced (160 of 160 dot heights, 160 of 160 horizontal jitter offsets).
```

## Published vs generated values

First and last dot of each variant (all 160 are in `compare.csv`), shown to 4 decimals:

<table>
<tr><th rowspan="2">Model variant</th><th rowspan="2">dot</th><th colspan="2">Direction Accuracy (%)</th><th colspan="2">Jitter (category widths)</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>w/o Multimodal Market-Sensor Representation</td><td>1</td><td>69.3274</td><td>69.3274</td><td>0.0637</td><td>0.0637</td></tr>
<tr><td>w/o Multimodal Market-Sensor Representation</td><td>40</td><td>69.0875</td><td>69.0875</td><td>-0.0549</td><td>-0.0549</td></tr>
<tr><td>w/o Cross-Modal Fusion Transformer</td><td>1</td><td>70.7308</td><td>70.7308</td><td>-0.0992</td><td>-0.0992</td></tr>
<tr><td>w/o Cross-Modal Fusion Transformer</td><td>40</td><td>68.5499</td><td>68.5499</td><td>-0.0419</td><td>-0.0419</td></tr>
<tr><td>w/o Federated Collaborative Learning</td><td>1</td><td>71.1843</td><td>71.1843</td><td>-0.1119</td><td>-0.1119</td></tr>
<tr><td>w/o Federated Collaborative Learning</td><td>40</td><td>71.9615</td><td>71.9615</td><td>-0.1152</td><td>-0.1152</td></tr>
<tr><td>FMST (Full Model)</td><td>1</td><td>75.1928</td><td>75.1928</td><td>-0.1362</td><td>-0.1362</td></tr>
<tr><td>FMST (Full Model)</td><td>40</td><td>75.0852</td><td>75.0852</td><td>0.0549</td><td>0.0549</td></tr>
</table>

## Figure overlays

Red ring: published dot that the generator reproduces; black `+`: the generated value, drawn at the dot's own horizontal position; grey ring: extracted dot that is not reproduced (none here).

![Figure 6: 160 of 160 points reproduced](overlays/figure_6_overlay.png)

Figure 6 of Shi et al. 2026 (CC BY 4.0), with markers added.

![Figure 6, FMST (Full Model): 40 of 40 points reproduced](overlays/figure_6_zoom_fmst.png)

Close-up of the FMST (Full Model) column. Figure 6 of Shi et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. Each variant has 40 dots (160 in all). The paper reports five-fold cross-validation and does not state a count of 40 results per variant.
2. The dots' own means and SDs are 68.755 ± 0.762, 70.117 ± 0.772, 71.368 ± 0.690 and 74.534 ± 0.784. Table 6 prints 68.93 ± 0.91, 70.14 ± 0.88, 71.36 ± 0.85 and 74.56 ± 0.75. The recipe means equal the Table 6 means; the SDs printed in Table 6 are not the spread of the plotted dots.
3. Least-squares fits of each variant's dots to the seed-42 normal draws give the recipe constants to five decimals.
4. The boxes and whiskers drawn in Figure 6 equal the quartiles and 1.5 IQR whiskers of the plotted dots (largest difference 8.0e-06 percentage points); the drawn medians (68.74, 70.16, 71.34, 74.72) are medians of the dots, not the Table 6 means.
5. The jitter offsets lie within ±0.15 and equal `-0.15 + 0.30 u` for the 160 uniform draws that follow the 160 normal draws (largest residual 1.6e-06 category widths).
6. Of seeds 0-9999, only 42 reproduces the first five dots.

## Not explained

- How the generated values came to be in Figure 6. The Methods mention five-fold cross-validation, not 40 values per variant or a seed. The match does not say whether the experiment was run, whether the figure was drawn as an illustration of the Table 6 means, or something else.
- The detector's screen of the whole PDF reported only Figure 6. Table 6's other numbers (RMSE, MAE, R2, and the DA SDs) were not tested with a generator; the printed DA SDs differ from the plotted spread (item 2).
- The paper's other plots (the scatter plots of Figures 4 and 5, Figure 7) and tables were not tested; see Open checks.

## Open checks

- Whether the plotting library the authors used draws its jitter from the global NumPy generator; the paper names Matplotlib 3.7.2 but not seaborn.
- The 300-point scatter panels of Figures 4 and 5 (vector dots in the PDF) and Figure 7 were not screened in this review.
- The authors' code repository, announced in the Data Availability Statement, would show how Figure 6 was made.

## Technical notes

- `numpy_legacy:normal:even`: `np.random.seed(42)` seeds the Mersenne Twister; `np.random.normal` uses the legacy polar method, so the 160 normal draws use the first 214 raw uniform doubles of the stream and the 160 jitter draws are uniform doubles 214-373 (`checks.py`, item 5). `normal(m, 0.8, 40)` is `m + 0.8 * z`.
- Axis calibration: the five grid lines at 68 to 76 (value = 93.73999 - 0.0601773 y, y in page points; `axes.csv`). Jitter is in category widths: 1 = 89.35 pt, the distance between neighbouring box centres. Dots are read in the order the PDF draws them, which matches the order of the draws.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Related reproductions

- [Metascience-Observatory-Reproductions/Sensors-2026-PMC13074706-10.3390--s26072045-seed-viability-dots](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13074706-10.3390--s26072045-seed-viability-dots): Lei Shi, Zhiyuan Chen, Chengze Li, Yang Hu, Xintong Wang, Haibo Wang, Yihong Song, "An AI-Driven Dual-Spectral Vision–Language Sensing Framework for Intelligent Agricultural Phenotyping", *Sensors* 26(7), 2045, 2026. Shared author: Lei Shi (same affiliations). Its Figure 7 dots also equal `np.random.seed(42)` normal draws, with means from a results table.
- [Metascience-Observatory-Reproductions/Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot](https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13120463-10.3390--s26082319-ablation-f1-boxplot): Hanzhi Sun, Jiarui Zhang, Wei Hong, Yihan Fang, Mengqi Ma, Kehan Shi, Manzhou Li, "A Cross-Modal Temporal Alignment Framework for Artificial Intelligence-Driven Sensing in Multilingual Risk Monitoring", *Sensors* 26(8), 2319, 2026. Shared author: Manzhou Li (same affiliations). Its Figure 6 box-plot dots and their jitter also equal seed-42 NumPy draws.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13120609.1/PMC13120609.1.pdf [page 20], y 'p20-fam0' | `np.random.seed(42)`, then `412.28172227033156 + -13.294057404503176 * np.random.standard_normal(40)` | — | 0–39 | 0 of 38 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13120609.1/PMC13120609.1.pdf [page 20], y 'p20-fam0' | `np.random.seed(42)`, then `392.1744780271429 + -13.294058301003913 * np.random.standard_normal(80)` | — | 40–79 | 0 of 39 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13120609.1/PMC13120609.1.pdf [page 20], y 'p20-fam0' | `np.random.seed(42)`, then `371.90103424795853 + -13.29405319434617 * np.random.standard_normal(120)` | — | 80–119 | 0 of 38 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13120609.1/PMC13120609.1.pdf [page 20], y 'p20-fam0' | `np.random.seed(42)`, then `318.7248140384354 + -13.294052813946317 * np.random.standard_normal(160)` | — | 120–159 | 0 of 39 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Sensors-2026-PMC13120609-10.3390--s26082418-ablation-accuracy-dots.csv` | the 160 dots of Figure 6 read from the PDF: variant, dot, PDF position, value, jitter offset |
| `table6_ablation.csv` | Table 6 as printed |
| `axes.csv`, `boxes.csv` | axis calibration and the box plot of Figure 6 read from the PDF |
| `extract_figure_points.py` | reads the dots, grid lines and boxes from `sources/10.3390--s26082418.pdf` |
| `replay.py` | regenerates the 160 dot heights and 160 jitter offsets with NumPy; writes `compare.csv`; exits non-zero on any mismatch |
| `compare.csv` | published, generated and difference for every dot |
| `checks.py` | consistency checks (items above) |
| `make_overlays.py`, `overlays/` | figure overlays |
| `requirements.txt` | numpy, pymupdf, matplotlib |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "This research was funded by National Natural Science Foundation of China grant number 61202479."
