import csv
import glob
import os
import time
import warnings

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
from scipy.stats import rankdata, skew, wilcoxon
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

try:
    from pyod.models.copod import COPOD as PyOD_COPOD
    from pyod.models.hbos import HBOS as PyOD_HBOS
    from pyod.models.pca import PCA as PyOD_PCA
    from pyod.models.ocsvm import OCSVM as PyOD_OCSVM
    HAS_PYOD = True
except ImportError:
    HAS_PYOD = False


# ============================================================================
# 1. Four Additional Baselines (PyOD if available, else exact NumPy/sklearn)
# ============================================================================
def copod_score(X, seed=0):
    if HAS_PYOD:
        clf = PyOD_COPOD()
        clf.fit(X)
        return clf.decision_scores_
    # Pure-NumPy COPOD (Li et al., ICDM 2020)
    n, d = X.shape
    U_l = np.ones((n, d))
    U_r = np.ones((n, d))
    skews = np.zeros(d)
    for j in range(d):
        col = X[:, j]
        if np.std(col) < 1e-12:
            continue
        U_l[:, j] = rankdata(col, method="max") / n
        U_r[:, j] = rankdata(-col, method="max") / n
        skews[j] = skew(col)
    O_l = -np.log(np.clip(U_l, 1e-12, 1.0))
    O_r = -np.log(np.clip(U_r, 1e-12, 1.0))
    O_skew = np.where(skews < 0, O_l, O_r)
    return np.maximum(np.maximum(O_l, O_r), O_skew).sum(axis=1)


def hbos_score(X, seed=0):
    if HAS_PYOD:
        clf = PyOD_HBOS(n_bins=10)
        clf.fit(X)
        return clf.decision_scores_
    # Pure-NumPy HBOS (Goldstein & Dengel, 2012)
    n, d = X.shape
    n_bins = 10
    scores = np.zeros(n, dtype=np.float64)
    for j in range(d):
        col = X[:, j]
        if np.std(col) < 1e-12:
            continue
        hist, bin_edges = np.histogram(col, bins=n_bins, density=False)
        hist = hist.astype(np.float64) / n
        bin_idx = np.clip(np.digitize(col, bin_edges[1:-1]), 0, n_bins - 1)
        scores += -np.log(hist[bin_idx] + 1e-6)
    return scores


def pca_score(X, seed=0):
    X_s = StandardScaler().fit_transform(X)
    if HAS_PYOD:
        clf = PyOD_PCA(random_state=seed)
        clf.fit(X_s)
        return clf.decision_scores_
    # Standard PyOD-style PCA anomaly score (weighted squared projections)
    n, d = X_s.shape
    n_comp = min(n, d)
    pca = SklearnPCA(n_components=n_comp, random_state=seed)
    proj = pca.fit_transform(X_s)
    var = np.maximum(pca.explained_variance_, 1e-6)
    return np.sum((proj ** 2) / var[None, :], axis=1)


def ocsvm_score(X, seed=0):
    X_s = StandardScaler().fit_transform(X)
    if HAS_PYOD:
        clf = PyOD_OCSVM(kernel="rbf", nu=0.5)
        clf.fit(X_s)
        return clf.decision_scores_
    clf = OneClassSVM(kernel="rbf", nu=0.5)
    clf.fit(X_s)
    return -clf.decision_function(X_s)


# ============================================================================
# 2. Load Existing Results & Merge New Baselines
# ============================================================================
def _tex_escape(s):
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def generate_latex_table(out_path, metric_name, ds_meta, method_names, metric_mat, n_seeds):
    n_ds, n_m, _ = metric_mat.shape
    means = metric_mat.mean(axis=2)
    stds = metric_mat.std(axis=2)
    ranks = np.array([rankdata(-means[i]) for i in range(n_ds)])
    is_det = stds.max(axis=0) < 1e-9  # True for deterministic baselines

    ours_flat = metric_mat[:, 0, :].ravel()
    pvals = ["--"]
    for j in range(1, n_m):
        diff = ours_flat - metric_mat[:, j, :].ravel()
        try:
            _, p = wilcoxon(diff, alternative="greater")
            pvals.append(f"{p:.2e}")
        except ValueError:
            pvals.append("1.00")

    def fmt_row_vals(row_means, row_stds=None, higher_is_better=True):
        order = np.argsort(-row_means if higher_is_better else row_means)
        best_j = order[0]
        second_j = order[1] if len(order) > 1 else -1
        cells = []
        for j in range(len(row_means)):
            if row_stds is not None and not is_det[j]:
                val = f"{row_means[j]:.4f} {{\\scriptsize$\\pm${row_stds[j]:.3f}}}"
            else:
                val = f"{row_means[j]:.4f}"
            if j == best_j:
                cells.append(f"\\textbf{{{val}}}")
            elif j == second_j:
                cells.append(f"\\underline{{{val}}}")
            else:
                cells.append(val)
        return cells

    col_spec = "lrrr" + "c" * n_m
    lines = [
        r"\begin{table}[p]",
        r"\centering",
        r"\setlength{\tabcolsep}{3.5pt}",
        f"\\caption{{{metric_name} (mean $\\pm$ std over {n_seeds} seeds; deterministic baselines have zero variance) "
        f"across all {n_ds} ADBench Classical datasets ($N \\le 10{{,}}000$). "
        r"Best results are in \textbf{bold}; second-best are \underline{underlined}.}",
        f"\\label{{tab:adbench_{metric_name.lower()}}}",
        r"\resizebox{\linewidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        "Dataset & $N$ & $d$ & Out. (\\%) & "
        + " & ".join(f"\\textbf{{{_tex_escape(m)}}}" for m in method_names)
        + r" \\",
        r"\midrule",
    ]

    for i, (name, n_s, n_f, ratio) in enumerate(ds_meta):
        clean_name = name.split(" (")[0]  # Drop redundant "(XXD)" since d has its own column
        cells = fmt_row_vals(means[i], stds[i], higher_is_better=True)
        lines.append(
            f"{_tex_escape(clean_name)} & {n_s} & {n_f} & {100.0 * ratio:.1f} & "
            + " & ".join(cells) + r" \\"
        )

    mean_row = fmt_row_vals(means.mean(axis=0), higher_is_better=True)
    rank_row = fmt_row_vals(ranks.mean(axis=0), higher_is_better=False)

    lines.extend([
        r"\midrule",
        f"\\textbf{{Mean {metric_name}}} & -- & -- & -- & " + " & ".join(mean_row) + r" \\",
        r"\textbf{Avg. Rank} & -- & -- & -- & " + " & ".join(rank_row) + r" \\",
        r"\textbf{Wilcoxon $p$-val} & -- & -- & -- & " + " & ".join(pvals) + r" \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ADBENCH_DIR = r"D:\OutlierDetection\ADBench\adbench\datasets\Classical"
    OUT_DIR = "results"
    RAW_IN = os.path.join(OUT_DIR, "adbench_raw_results.csv")
    N_SEEDS = 3

    print(f"Using {'PyOD' if HAS_PYOD else 'NumPy/scikit-learn'} for new baselines.", flush=True)

    # 1. Load existing 5-method raw results
    existing_methods = ["DM-Forest-ADMM", "iForest", "ECOD", "LOF", "kNN"]
    new_methods = [
        ("COPOD", copod_score),
        ("HBOS", hbos_score),
        ("PCA", pca_score),
        ("OCSVM", ocsvm_score),
    ]
    all_methods = existing_methods + [m[0] for m in new_methods]

    # Map dataset_name -> (n_samples, n_features, ratio)
    ds_order = []
    ds_meta_map = {}
    existing_data = {}  # (dataset, method, seed) -> (auroc, auprc, time_s)

    with open(RAW_IN, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ds = row["dataset"]
            if ds not in ds_meta_map:
                ds_order.append(ds)
                ds_meta_map[ds] = (int(row["n_samples"]), int(row["n_features"]), float(row["anomaly_ratio"]))
            existing_data[(ds, row["method"], int(row["seed"]))] = (
                float(row["auroc"]), float(row["auprc"]), float(row["time_s"])
            )

    n_ds = len(ds_order)
    n_m = len(all_methods)
    auroc_mat = np.zeros((n_ds, n_m, N_SEEDS))
    auprc_mat = np.zeros((n_ds, n_m, N_SEEDS))
    time_mat = np.zeros((n_ds, n_m, N_SEEDS))

    # Populate existing 5 methods
    for i, ds in enumerate(ds_order):
        for j, m in enumerate(existing_methods):
            for s in range(N_SEEDS):
                auc, ap, t_s = existing_data[(ds, m, s)]
                auroc_mat[i, j, s] = auc
                auprc_mat[i, j, s] = ap
                time_mat[i, j, s] = t_s

    # 2. Run the 4 new baselines on each dataset
    for i, ds in enumerate(ds_order):
        base_name = ds.split(" (")[0]
        npz_path = os.path.join(ADBENCH_DIR, f"{base_name}.npz")
        data = np.load(npz_path, allow_pickle=True)
        X, y = data["X"].astype(np.float64), data["y"].astype(int).ravel()

        for offset, (mname, fn) in enumerate(new_methods):
            j = len(existing_methods) + offset
            # All 4 new baselines are deterministic; compute once and copy across seeds
            t0 = time.perf_counter()
            scores = fn(X, 0)
            elapsed = time.perf_counter() - t0
            auc = roc_auc_score(y, scores)
            ap = average_precision_score(y, scores)
            auroc_mat[i, j, :] = auc
            auprc_mat[i, j, :] = ap
            time_mat[i, j, :] = elapsed

        print(f"  ({i+1:2d}/{n_ds}) Done: {ds:<26} | COPOD={auroc_mat[i,5,0]:.4f}, HBOS={auroc_mat[i,6,0]:.4f}, PCA={auroc_mat[i,7,0]:.4f}, OCSVM={auroc_mat[i,8,0]:.4f}", flush=True)

    # 3. Print Summary Table
    mean_auroc = auroc_mat.mean(axis=2)
    mean_auprc = auprc_mat.mean(axis=2)
    ranks_auc = np.array([rankdata(-mean_auroc[i]) for i in range(n_ds)])
    ranks_ap = np.array([rankdata(-mean_auprc[i]) for i in range(n_ds)])

    print("\n=== 9-Method Summary across 33 ADBench Classical Datasets ===")
    print(f"{'Method':<16} | {'Mean AUROC':<10} | {'Rank (AUC)':<10} | {'Mean AUPRC':<10} | {'Rank (AP)':<10} | {'Wilcoxon p (AUC)'}")
    print("-" * 82)
    ours_flat = auroc_mat[:, 0, :].ravel()
    for j, m in enumerate(all_methods):
        if j == 0:
            p_str = "--"
        else:
            _, p = wilcoxon(ours_flat - auroc_mat[:, j, :].ravel(), alternative="greater")
            p_str = f"{p:.2e}"
        print(
            f"{m:<16} | {mean_auroc[:, j].mean():<10.4f} | {ranks_auc[:, j].mean():<10.2f} | "
            f"{mean_auprc[:, j].mean():<10.4f} | {ranks_ap[:, j].mean():<10.2f} | {p_str}"
        )

    # 4. Save merged CSVs & LaTeX tables
    ds_meta = [(ds, *ds_meta_map[ds]) for ds in ds_order]
    summary_csv = os.path.join(OUT_DIR, "adbench_summary_9methods.csv")
    fieldnames = ["dataset", "n_samples", "n_features", "anomaly_ratio"]
    for m in all_methods:
        fieldnames.extend([f"{m}_auroc_mean", f"{m}_auroc_std", f"{m}_auprc_mean", f"{m}_auprc_std", f"{m}_time_mean"])
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, (ds, n_s, n_f, ratio) in enumerate(ds_meta):
            row = {"dataset": ds, "n_samples": n_s, "n_features": n_f, "anomaly_ratio": f"{ratio:.4f}"}
            for j, m in enumerate(all_methods):
                row[f"{m}_auroc_mean"] = f"{auroc_mat[i, j].mean():.6f}"
                row[f"{m}_auroc_std"] = f"{auroc_mat[i, j].std():.6f}"
                row[f"{m}_auprc_mean"] = f"{auprc_mat[i, j].mean():.6f}"
                row[f"{m}_auprc_std"] = f"{auprc_mat[i, j].std():.6f}"
                row[f"{m}_time_mean"] = f"{time_mat[i, j].mean():.6f}"
            w.writerow(row)

    auroc_tex = os.path.join(OUT_DIR, "table_auroc_9methods.tex")
    auprc_tex = os.path.join(OUT_DIR, "table_auprc_9methods.tex")
    generate_latex_table(auroc_tex, "AUROC", ds_meta, all_methods, auroc_mat, N_SEEDS)
    generate_latex_table(auprc_tex, "AUPRC", ds_meta, all_methods, auprc_mat, N_SEEDS)
    print(f"\nSaved:\n  - {summary_csv}\n  - {auroc_tex}\n  - {auprc_tex}")