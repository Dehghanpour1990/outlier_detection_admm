# Unsupervised Anomaly Detection via Density-Modulated Spanning Forests and a Tree-Structured Alternating Direction Method of Multipliers

Official Python implementation of **DM-Forest-ADMM**, a theoretically grounded unsupervised anomaly detection framework for tabular and manifold-structured data.

## Overview

**DM-Forest-ADMM** bridges continuous spectral graph optimization and unsupervised anomaly detection through relaxed tree isoperimetry. Instead of constructing dense similarity graphs and solving cubic eigendecompositions, the framework builds a multi-scale, dual-metric ($\ell_2$ Euclidean and $\ell_1$ Manhattan) ensemble of density-modulated minimum spanning trees (MSTs) equipped with regularized tree Laplacians, and recovers multi-rank inlier membership modes via a provably convergent 2-block Alternating Direction Method of Multipliers (ADMM) solver.

Across 33 classical ADBench tabular datasets ($N \le 10{,}000$), DM-Forest-ADMM achieves the highest mean AUROC (**0.7616**), the best average AUROC rank (**3.91**), and the second-best mean AUPRC (**0.3929**) among nine unsupervised detectors, running entirely on a standard CPU without offline training or GPU acceleration.

## Key Features

- **Density-Modulated Spanning Forests:** Combines $\ell_2$ and $\ell_1$ metrics across adaptive multi-scale core radii with asymmetric IQR core-distance damping and density-modulated self-loops.
- **Regularized Tree Laplacians:** Adds a positive degree floor $\tau_{\mathrm{reg}} = \gamma \bar{d}$ prior to symmetric normalization to suppress scale-invariant leakage on sparse outlier branches.
- **Exact $\mathcal{O}(Nr)$ Tree Elimination:** Solves each ADMM linear subproblem exactly with zero fill-in via level-parallel tree elimination, avoiding matrix factorizations and eigendecompositions.
- **Theoretical Guarantees:** Proven spectral suppression of peripheral/bridge outliers, exact linear-work tree solves, and subsequential KKT stationarity of the fixed-parameter ADMM iterates.

## Repository Structure

```text
.
├── dm_forest_admm.py       # Core DM-Forest-ADMM detector and level-parallel tree-ADMM solver
├── run_ablation_clean.py   # Ablation study scripts for forest, Laplacian, and solver components
├── add_baselines.py        # Benchmark evaluation against unsupervised PyOD/scikit-learn baselines
└── README.md
