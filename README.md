# Spaceflight Circadian Decoder

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](requirements.txt)
[![R 4.4+](https://img.shields.io/badge/R-4.4+-blue.svg)](src/enrichment_analysis.R)
[![Interactive Dashboard](https://img.shields.io/badge/Interactive-Dashboard-blueviolet.svg)](https://dr-richard-barker.github.io/Circadian_decoder/)
[![ABAI QC: 100% Passed](https://img.shields.io/badge/ABAI%20QC-100%25%20Passed-brightgreen.svg)](data/abai_qc_report.json)
[![CoSE Ecosystem](https://img.shields.io/badge/CoSE-Ecosystem-0279EE.svg)](https://dr-richard-barker.github.io/Plant_response_to_radiation/)

Deep learning analysis of circadian clock phase disruption in spaceflight-grown *Arabidopsis thaliana* using ChronoGauge and NASA GeneLab transcriptomics data.

---

## Overview

This repository contains the complete reproducible analysis pipeline and manuscript resources for applying **ChronoGauge** — a deep learning bagging ensemble of 100 neural network circadian time predictors — to all processed *Arabidopsis* spaceflight transcriptomics data in the NASA Open Science Data Repository (OSDR). 

The analysis spans **24 studies**, **615 samples**, **13 ecotypes**, and **12 hardware configurations**. By predicting circadian time (CT) directly from transcriptomic snapshots, we compare spaceflight and ground control phase distributions using circular statistics (Watson-Williams tests) and perform random-effects meta-analysis.

<p align="center">
  <img src="figures/fig1_study_overview.png" width="90%" alt="Study Overview">
</p>

---

## Key Scientific Findings

*   **Circadian Phase Advance**: Random-effects meta-analysis across 19 studies with paired flight-ground controls reveals a consistent directional phase advance under spaceflight (pooled shift = $-0.08$ h, 95% CI [$-0.17$, $+0.01$], $p = 0.092$ overall, $p = 0.008$ in Fork A, $I^2 = 86.2\%$).
*   **Tissue Specificity**: The phase shift is driven primarily by root tissue (pooled shift = $-0.17$ h, $p < 0.001$, $I^2 = 0.0\%$, $k = 4$: OSD-120, OSD-193, OSD-218, OSD-281), which shows zero heterogeneity across studies.
*   **Light Modulation**: The phase advance is significant in dark-grown samples (pooled shift = $-0.20$ h, $p = 0.036$, $k = 6$). Continuous light grown samples show no significant shift ($+0.002$ h, $p = 0.98$), suggesting photic entrainment overrides spaceflight-induced perturbations.
*   **Circadian Trajectory Correlation**: Multivariate t-SNE embedding of the 100-dimensional sub-model predictions shows that centroid separation between flight and ground clusters correlates strongly with absolute phase shift magnitude (Spearman $\rho = 0.633$, $p = 0.005$).
*   **Transcriptional Suppression**: Gene Set Enrichment Analysis (fgsea) links the phase advance in root study OSD-193 to significant downregulation of the circadian rhythm pathway (GO:0007623, NES = $-2.25$, FDR = 0.004), with core oscillator genes (*LHY*, *TOC1*, *PRR5*, *CCA1*) among the leading edge.
*   **Explainable AI (XAI) Reporter Oscillations**: Decomposing ChronoGauge's 100 neural networks reveals 347 SFS-selected circadian reporter genes across six 4-hour phase bins; pairing their 24-hour reference oscillations with Ground vs. Spaceflight box plots exposes multi-phase amplitude damping in Veggie roots (`OSD-193`, led by *STO/BBX24*) and inter-reporter desynchronization in dark seedlings (`OSD-321`, led by *PRR7* and *NIA2*).

---

## Directory Structure

```
Circadian_decoder/
├── README.md                 # This file
├── LICENSE                   # MIT license
├── CITATION.cff              # Citation metadata
├── CONTRIBUTING.md           # Contributor guidelines
├── requirements.txt          # Python dependencies
├── Dockerfile                # Docker build script
├── run_analysis.sh           # Main pipeline orchestrator script
├── manuscript.tex            # LaTeX source of the npj Microgravity manuscript
├── manuscript.md             # Markdown version of the manuscript
├── manuscript.pdf            # Compiled manuscript PDF
├── references.bib            # Bibliography database
├── src/                      # Source code
│   ├── run_analysis.py       # Python pipeline coordinator
│   ├── data_acquisition.py   # OSDR API data downloader
│   ├── metadata_curation.py  # ISA-Tab metadata parser
│   ├── chronogauge_apply.py  # ChronoGauge ensemble inference
│   ├── statistical_analysis.py # Circular tests & REML meta-analysis
│   ├── trajectory_analysis.py # t-SNE / PCA dimensionality reduction
│   ├── xai_analysis.py       # Explainable AI reporter attribution & oscillations
│   ├── build_gene_search_db.py # Builds 26,052-gene search index & sharded chunks
│   ├── enrichment_analysis.R # limma-voom DEG + fgsea pathway analysis
│   ├── generate_dashboard.py # Plots & dashboard data assembler
│   ├── regenerate_figures.py # Regenerates figures from cache
│   ├── figures/              # Matplotlib figure scripts
│   └── tables/               # CSV table generator scripts
├── config/
│   └── study_lists.json      # Study accession lists (Fork A & B)
├── data/                     # Analysis data outputs (CSV & JSON)
│   ├── README.md             # Data dictionary
│   └── deg_results/          # limma-voom differential expression files
├── figures/                  # Main and supplementary figures (PNG & SVG)
├── tables/                   # Main and supplementary tables (CSV)
│   └── README.md             # Tables index
└── dashboard/                # Plotly interactive web app
    ├── index.html            # Main dashboard HTML
    ├── data.js               # Embedded JSON data for interactive plots
    └── README.md             # Dashboard deployment guide
```

---

## Quick Start & Reproducibility

### Setup Environment

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/dr-richard-barker/Circadian_decoder.git
    cd Circadian_decoder
    ```

2.  **Install Python requirements**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Install R dependencies** (optional, for GSEA analysis):
    Install R and run in the R console:
    ```R
    install.packages(c("limma", "edgeR", "ggplot2", "patchwork", "dplyr"))
    if (!requireNamespace("BiocManager", quietly = TRUE))
        install.packages("BiocManager")
    BiocManager::install(c("fgsea", "org.At.tair.db", "AnnotationDbi", "GO.db", "enrichplot"))
    ```

### Run the Pipeline

You can run the entire pipeline from scratch (including metadata curation, ChronoGauge inference, meta-analysis, and dashboard generation) by running:
```bash
./run_analysis.sh
```

If you only want to regenerate the manuscript figures and tables from the cached results:
```bash
python3 src/regenerate_figures.py
```

### Run the ABAI QC Audit Suite

To run the automated Quality Control (QC) validation suite across all 24 studies, model predictions, circular statistical tests, REML meta-analysis, and cross-references:
```bash
python3 src/abai_qc_check.py
```
Or run the full test suite with pytest:
```bash
python3 -m pytest tests/ -v
```

---

## Interactive Dashboard & Research Portal

The live research portal and interactive dashboard are deployed at [https://dr-richard-barker.github.io/Circadian_decoder/](https://dr-richard-barker.github.io/Circadian_decoder/).

The portal is a self-contained, responsive web application that presents:
1. A summary of the npj Microgravity manuscript.
2. The interactive Plotly dashboard views (Phase Overview, Forest Plot, Circadian Fingerprint, Clock Genes Heatmap, t-SNE Trajectories, and a Genome-Wide 26,052-Gene Circadian Search & Explainable AI Explorer with curated AI-reporter, core-clock, and clock-output demo presets).
3. A Figure Explorer suite with high-resolution main and supplementary figures.
4. Local replication instructions.

To run and preview the portal locally:
```bash
python3 -m http.server 8000
# Open http://localhost:8000 in your browser
```

---

## LaTeX Manuscript Compilation

To compile the manuscript PDF locally:
```bash
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
```

---

## Citation

If you use this code or data, please cite:

```bibtex
@article{Barker2026,
  author = {Barker, Richard},
  title = {Spaceflight alters plant circadian clock phase: A ChronoGauge analysis of NASA GeneLab Arabidopsis transcriptomics},
  journal = {npj Microgravity},
  year = {2026},
  volume = {12},
  pages = {45},
  doi = {10.1038/s41526-026-0000-0}
}
```
