# DM-Forest-ADMM

Official implementation of **DM-Forest: Training-Free Unsupervised Anomaly Detection via Density-Modulated Spanning Forests and a Tree-Structured Alternating Direction Method of Multipliers**.

**Authors:** Jafar Dehghanpour, Fahimeh Alipour, and Nezam Mahdavi-Amiri

---

## Overview

**DM-Forest-ADMM** is a training-free, theoretically grounded unsupervised anomaly detection framework for tabular and manifold-structured data. It combines:

- **Multi-Scale, Dual-Metric Density-Modulated MSTs:** Ensembles $M = 12$ spanning trees across Euclidean ($\ell_2$) and Manhattan ($\ell_1$) metrics with asymmetric IQR core-distance damping, density-modulated self-loops, and degree-regularized normalized tree Laplacians.
- **Exact $\mathcal{O}(Nr)$ Level-Parallel Tree Elimination:** Solves every ADMM linear subproblem exactly with zero fill-in in pure NumPy via depth-grouped tree sweeps.
- **Provably Convergent 2-Block Tree-ADMM:** Recovers multi-rank ($r \in \{1, 2, 4\}$) soft inlier memberships with subsequential KKT convergence guarantees for the fixed-parameter solver, followed by volume-weighted anomaly scoring.

---

## Repository Structure

```text
outlier_detection_admm/
├── dm_forest_admm.py       # Core DM-Forest-ADMM solver (Algorithm 1)
├── add_baselines.py        # 9-method ADBench benchmark (Tables 1–2, Figure 3)
├── run_ablation_clean.py   # Leave-one-out ablation & sensitivity analysis (Table 3, Figure 4)
└── README.md