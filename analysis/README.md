# Analysis and plotting commands

Run from the repository root after installing code/requirements.txt. Folder
labels R1_C1 through R1_C7 identify successive reproducibility diagnostics.
They contain scientific scripts and outputs, not referee reports or correspondence.

```bash
python analysis/omujest_main_review.py data/main_results.zip recomputed/main_audit
python analysis/R1_C1/analyze_R1_C1.py --source . --out recomputed/input_levels
python analysis/R1_C2/analyze_R1_C2.py --source . --out recomputed/codeword_errors
python analysis/R1_C3/analyze_R1_C3.py --source . --out recomputed/bit_significance
python analysis/R1_C4/analyze_R1_C4.py --source . --out recomputed/residual_frames
python analysis/R1_C5/analyze_R1_C5.py --source . --out recomputed/stoi_bands
```

The main audit recalculates saved-result summaries and creates historical
plots and auxiliary draft text. Its plots precede the current publication
redraw. Use the dedicated commands below for the current figures.

- Input levels: descriptive RMS/crest-factor/quantizer use, not P.56 or LUFS normalization.
- Codeword errors: 1,600 existing depth evaluations at raw BER .01 and GE L=16.
- Bit significance: 2,040 isolated-flip cases and 400 existing GE L=64, raw BER .05, D=1 trials.
- Residual frames: 1,600 existing GE-16/GE-64 comparisons at D=1 and raw BER .005/.01.
- STOI bands: all 20 existing noiseless references; internal band contributions are not independent intelligibility scores.

Ground-truth sign-bit/LSB restoration is an offline counterfactual, not an
operational receiver or an implemented unequal-error-protection result.
The 20 ms diagnostic frames are not STOI's internal analysis windows.

## Current figures

Install Inkscape for SVG-to-PDF/EPS/EMF exports used by Figures 1–5.

```bash
python figures/draw_figure1.py --out recomputed/figures
python analysis/R1_C7/redraw_line_charts.py --source . --out recomputed/figures --analysis recomputed/plot_checks
python analysis/R1_C4/plot_R1_C4.py --analysis analysis/R1_C4 --out recomputed/figures
```

The Figure 6 plotting script only adds portable input/output path arguments;
its plotted summaries and plotting calculations are unchanged. Original figure
exports are retained in figures/. Plot coordinates and full-precision intervals
for Figures 2–5 are recorded in analysis/R1_C7/plot_points_R1_C7.csv.
