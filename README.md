# Split-Beam Sachs Ray-Bundle Optics, Late-Time Inertial Void Percolation, and 2D vs. 3D BAO Diagnostics in $\Lambda \equiv 0$ General Relativity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25466358.svg)](https://doi.org/10.5281/zenodo.25466358)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Manuscript License: CC BY 4.0](https://img.shields.io/badge/Manuscript%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**Author:** Kyle Torres (ORCID: `0009-0004-9076-5353`, `Kyle.bernard@outlook.com`)

## Repository Contents
- `Paper1_Split_Beam_Sachs_Standalone.pdf` — Compiled standalone manuscript (6 pages).
- `Paper1_Split_Beam_Sachs_Standalone.tex` — Self-contained LaTeX source (`natbib`, `amsmath`, `graphicx`, `booktabs`, `hyperref`).
- `paper1_figures/fig1_pantheon_split_beam.pdf` through `fig4_falsification_sl_gw.pdf` — Publication-ready vector PDF figures.
- `paper1_sachs_and_figures.py` — 100% standalone Python script (zero local module dependencies) reproducing the `1580×1580` Pantheon+ Cholesky GLS likelihood, Planck `100*theta_*`, 15-pt 2D BAOtr, DESI DR1/DR2 diagnostics, Modes B / B0 / A SALT2 standardization audit, `paper1_sachs_metrics.json`, and all 4 figures.
- `paper1_sachs_metrics.json` — Exact archived metrics from the audited split-beam Sachs percolation run.

## Requirements
- Python 3.9+ (`pip install -r requirements.txt`: `numpy>=1.24`, `scipy>=1.10`, `matplotlib>=3.7`)

## Public Data Setup
1. **Pantheon+SH0ES (`N = 1580` cosmological SNe + full `1580×1580` STAT+SYS covariance):**
   Download `Pantheon+SH0ES.dat` and `Pantheon+SH0ES_STAT+SYS.cov` from the official public GitHub release (`https://github.com/PantheonPlusSH0ES/DataRelease`, under `Pantheon+_Data/4_DISTANCES_AND_COVAR/`) and place both files in `./data_cache/` (or `./Pantheon+/`, `./data/`, or directly alongside `paper1_sachs_and_figures.py`).
2. **BAO Benchmarks:**
   The published 15-point 2D un-reconstructed angular BAOtr compilation (Nunes et al. 2020; Bernui et al. 2023) and DESI DR1/DR2 3D BAO distance ratios (`https://data.desi.lbl.gov/doc/releases/`) are embedded directly in `paper1_sachs_and_figures.py`.

## Regenerating Metrics & All 4 Figures
Run the fast default deterministic verification command (evaluates the exact $1580\times 1580$ Cholesky GLS likelihood, 3-probe-joint $\Lambda\mathrm{CDM}$ Nelder--Mead optimization, Modes B / B0 / A SALT2 deviance audit, and regenerates all 4 PDFs in ~20 s):

```bash
python paper1_sachs_and_figures.py
```

To additionally run a live outer Nelder--Mead re-optimization of the Split-Beam GR parameters and live $\beta_{\mathrm{age}}$ profile scan from scratch (~2–3 min), pass `--reoptimize`:

```bash
python paper1_sachs_and_figures.py --reoptimize
```

This deterministically reproduces `paper1_sachs_metrics.json` (`N = 1596` 3-probe `z_CMB` Split-Beam GR `chi^2 = 1433.96`, `AIC = 1447.96`, `BIC = 1485.58` vs. 3-probe-joint Flat LCDM `1454.64 / 1460.64 / 1476.77` and Planck+BAOtr Flat LCDM `1464.37 / 1470.37 / 1486.50`; Mode B0 nonlinear-profiled unpinned `beta_age = 0.0431 ± 0.0081 mag/Gyr`, Mode B `0.0441 ± 0.0082 mag/Gyr`) and regenerates all 4 PDFs in `paper1_figures/`.

## Licensing
- **Code (`*.py`, `*.json`):** MIT License (see [LICENSE](LICENSE)).
- **Manuscript & Figures (`*.tex`, `*.pdf`):** Creative Commons Attribution 4.0 International (CC-BY-4.0).
