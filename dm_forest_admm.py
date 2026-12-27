import csv
import glob
import os
import time
import warnings

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
from scipy.stats import rankdata, skew, wilcoxon
from sklearn.datasets import load_breast_cancer, load_wine, load_digits, make_moons
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler


# ============================================================================
# 1. Benchmark Suite (Built-in + Official ADBench .npz Loader)
# ============================================================================
def make_synthetic_data(n_per_cluster=50, r=3, seed=0):
    rng = np.random.default_rng(seed)
    radius = 3.5
    angles_c = np.linspace(0, 2 * np.pi, r, endpoint=False)
    centers = np.column_stack([radius * np.cos(angles_c), radius * np.sin(angles_c)])
    inliers = np.vstack([rng.normal(c, 0.60, size=(n_per_cluster, 2)) for c in centers])

    bridge_pts = [[0.0, 0.0]]
    for i in range(r):
        mid = 0.5 * (centers[i] + centers[(i + 1) % r])
        bridge_pts.append(mid.tolist())
    bridge = np.array(bridge_pts)

    n_periph = max(4, r + 1)
    angles_p = np.linspace(0, 2 * np.pi, n_periph, endpoint=False) + 0.37
    peripheral = np.column_stack([9.5 * np.cos(angles_p), 9.5 * np.sin(angles_p)])

    X = np.vstack([inliers, bridge, peripheral])
    y = np.array([0] * len(inliers) + [1] * (len(bridge) + len(peripheral)))
    return X, y


def get_builtin_benchmarks(seed=42):
    rng = np.random.default_rng(seed)
    benchmarks = []

    X_syn, y_syn = make_synthetic_data(n_per_cluster=60, r=3, seed=999 + seed)
    benchmarks.append(("Synthetic (Bridge)", X_syn, y_syn))

    X_m, _ = make_moons(n_samples=200, noise=0.07, random_state=seed)
    m_bridge = np.array([[0.5, 0.25], [0.0, 0.1], [1.0, 0.4], [-0.5, -0.3], [1.5, 0.6]])
    m_periph = np.array([[-2.0, 1.5], [3.0, -1.2], [0.5, 2.2], [0.5, -1.8], [2.8, 1.8]])
    X_moons = np.vstack([X_m, m_bridge, m_periph])
    y_moons = np.array([0] * len(X_m) + [1] * (len(m_bridge) + len(m_periph)))
    benchmarks.append(("Two-Moons (Manifold)", X_moons, y_moons))

    bc = load_breast_cancer()
    X_norm = bc.data[bc.target == 1]
    X_out_all = bc.data[bc.target == 0]
    idx = rng.choice(len(X_out_all), size=max(10, int(0.10 * len(X_norm))), replace=False)
    benchmarks.append((
        "Breast Cancer (30D)",
        np.vstack([X_norm, X_out_all[idx]]),
        np.array([0] * len(X_norm) + [1] * len(idx)),
    ))

    wine = load_wine()
    X_norm = wine.data[wine.target != 2]
    X_out_all = wine.data[wine.target == 2]
    idx = rng.choice(len(X_out_all), size=max(8, int(0.10 * len(X_norm))), replace=False)
    benchmarks.append((
        "Wine (13D)",
        np.vstack([X_norm, X_out_all[idx]]),
        np.array([0] * len(X_norm) + [1] * len(idx)),
    ))

    dig = load_digits()
    X_norm = dig.data[np.isin(dig.target, [0, 1, 2])]
    X_out_all = dig.data[dig.target == 9]
    idx = rng.choice(len(X_out_all), size=max(15, int(0.05 * len(X_norm))), replace=False)
    benchmarks.append((
        "Digits (64D)",
        np.vstack([X_norm, X_out_all[idx]]),
        np.array([0] * len(X_norm) + [1] * len(idx)),
    ))

    return benchmarks


def load_adbench_npz_dir(adbench_dir, max_n=10000):
    """Load official ADBench Classical/*.npz files up to max_n samples."""
    benchmarks = []
    for path in sorted(glob.glob(os.path.join(adbench_dir, "*.npz"))):
        data = np.load(path, allow_pickle=True)
        X, y = data["X"].astype(np.float64), data["y"].astype(int).ravel()
        if max_n is not None and len(X) > max_n:
            continue
        if len(np.unique(y)) < 2:
            continue
        name = os.path.splitext(os.path.basename(path))[0]
        benchmarks.append((f"{name} ({X.shape[1]}D)", X, y))
    return benchmarks


# ============================================================================
# 2. Multi-Scale Dual-Metric Self-Loop MST & Depth-Grouped Tree Structure
# ============================================================================
def build_weighted_mst(X_scaled, reg_mult=0.5, k_core=25, self_beta=1.0,
                       metric="euclidean", rng=None, feat_frac=0.75, jitter=0.10):
    """Exact MST (or sparse 30-NN MST for N > 1500) + asymmetric IQR core damping & self-loops."""
    n, d = X_scaled.shape
    if rng is not None and d >= 6:
        k_feat = max(3, int(np.ceil(feat_frac * d)))
        cols = rng.choice(d, size=k_feat, replace=False)
        X_sub = X_scaled[:, cols]
    else:
        X_sub = X_scaled

    k_eff = min(k_core, max(2, n // 3))

    if n <= 1500:
        dist_mat = cdist(X_sub, X_sub, metric=metric)
        core_d = np.partition(dist_mat, k_eff, axis=1)[:, k_eff]
        mst_dist = dist_mat
        if rng is not None and jitter > 0.0:
            noise = 1.0 + jitter * rng.random(dist_mat.shape)
            noise = 0.5 * (noise + noise.T)
            mst_dist = dist_mat * noise
        mst = minimum_spanning_tree(mst_dist).tocoo()
    else:
        k_graph = min(max(30, k_eff + 1), n - 1)
        nn_model = NearestNeighbors(n_neighbors=k_graph + 1, metric=metric, n_jobs=1).fit(X_sub)
        dists, _ = nn_model.kneighbors(X_sub)
        core_d = dists[:, k_eff]
        # Keep MST graph sparse (30-NN) so MST extraction stays fast even when k_eff is large
        nn_mst = NearestNeighbors(n_neighbors=min(31, n), metric=metric, n_jobs=1).fit(X_sub)
        graph = nn_mst.kneighbors_graph(X_sub, mode="distance")
        if rng is not None and jitter > 0.0:
            graph.data = graph.data * (1.0 + jitter * rng.random(len(graph.data)))
        mst = minimum_spanning_tree(graph).tocoo()
        n_comp, _ = connected_components(mst, directed=False)
        if n_comp > 1:
            dist_mat = cdist(X_sub, X_sub, metric=metric)
            mst = minimum_spanning_tree(dist_mat).tocoo()

    sigma_mst = max(float(np.median(mst.data)), 1e-12)
    u_idx, v_idx = mst.row, mst.col
    w_edge = np.exp(-mst.data / sigma_mst)

    # Asymmetric IQR core damping: gentle boost for dense cores, strong damping for outliers
    med_c = float(np.median(core_d))
    iqr_c = float(np.percentile(core_d, 75) - np.percentile(core_d, 25))
    scale_c = iqr_c if iqr_c > 1e-12 else max(float(np.std(core_d)), 1e-12)
    z_raw = (core_d - med_c) / scale_c
    z_core = np.where(z_raw >= 0.0, np.clip(z_raw, 0.0, 6.0), 0.25 * np.clip(z_raw, -3.0, 0.0))

    w_node = np.exp(-z_core)
    w_core = np.exp(-0.5 * (z_core[u_idx] + z_core[v_idx]))
    weights = w_edge * w_core
    w_self = self_beta * w_node

    return build_regularized_tree(n, u_idx, v_idx, weights, w_self, reg_mult=reg_mult)


def build_regularized_tree(num_nodes, u_idx, v_idx, weights, w_self, reg_mult=0.5):
    adj = [[] for _ in range(num_nodes)]
    deg = w_self.copy()
    for u, v, w in zip(u_idx, v_idx, weights):
        u_i, v_i, w_f = int(u), int(v), float(w)
        adj[u_i].append((v_i, w_f))
        adj[v_i].append((u_i, w_f))
        deg[u_i] += w_f
        deg[v_i] += w_f

    tau_reg = reg_mult * float(deg.mean())
    denom = np.maximum(deg + tau_reg, 1e-12)
    inv_sqrt_deg = 1.0 / np.sqrt(denom)
    diag_L = 0.5 * (1.0 - w_self / denom)

    # BFS from root 0 to group nodes by depth for level-parallel elimination
    parent = np.full(num_nodes, -1, dtype=np.int64)
    parent_w = np.zeros(num_nodes, dtype=np.float64)
    levels_list = []
    curr = [0]
    visited = np.zeros(num_nodes, dtype=bool)
    visited[0] = True
    while curr:
        levels_list.append(np.array(curr, dtype=np.int64))
        nxt = []
        for u in curr:
            for v, w in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    parent[v] = u
                    parent_w[v] = 0.5 * w * inv_sqrt_deg[u] * inv_sqrt_deg[v]
                    nxt.append(v)
        curr = nxt

    levels = [(lvl, parent[lvl], parent_w[lvl]) for lvl in levels_list[1:]]

    return {
        "n": num_nodes,
        "deg_np": deg,
        "diag_L": diag_L,
        "levels": levels,
        "root": 0,
    }


# ============================================================================
# 3. Training-Free Pure-NumPy Level-Parallel 2-Block Tree-ADMM (Theorem 3)
# ============================================================================
def tree_solve_numpy_level_parallel(tree, rho_minus_lam, B):
    """Exact O(Nr) level-parallel tree elimination in pure NumPy."""
    d_hat = tree["diag_L"] + rho_minus_lam
    b_hat = B.copy()
    levels = tree["levels"]

    for u, p, w in reversed(levels):
        alpha = w / d_hat[u]
        np.add.at(d_hat, p, -alpha * w)
        np.add.at(b_hat, p, alpha[:, None] * b_hat[u])

    X = np.empty_like(B)
    root = tree["root"]
    X[root] = b_hat[root] / d_hat[root]
    for u, p, w in levels:
        X[u] = (b_hat[u] + w[:, None] * X[p]) / d_hat[u, None]
    return X


def project_C_np(U):
    U_pos = np.maximum(U, 0.0)
    row_norms = np.linalg.norm(U_pos, axis=1, keepdims=True)
    return U_pos / np.maximum(row_norms, 1.0)


def run_tree_admm_fixed(tree, r, K=20, lam=1.05, eta0=0.05,
                        eta_growth=1.10, eta_max=50.0, z_inner=8, seed=0):
    """Training-free Z -> H -> Lambda 2-block ADMM with degree-proportional warm start."""
    rng = np.random.default_rng(seed)
    n = tree["n"]
    base = np.sqrt(tree["deg_np"] + 1e-12)[None, :]
    Z = project_C_np(base * (0.85 + 0.30 * rng.random((r, n))))
    H = Z.copy()
    Lam = np.zeros((r, n), dtype=np.float64)
    eta = eta0

    for _ in range(K):
        eta = min(eta * eta_growth, eta_max)
        rho = max(2.0 * eta, 2.0 * lam + 0.1)

        B2_tilde = H - Lam / rho
        step = 1.0 / (rho + eta * (r - 1))
        for _ in range(z_inner):
            col_sum = Z.sum(axis=0, keepdims=True)
            grad_Z = rho * (Z - B2_tilde) + eta * (col_sum - Z)
            Z = project_C_np(Z - step * grad_Z)

        rhs = (rho * Z + Lam).T
        H = tree_solve_numpy_level_parallel(tree, rho - lam, rhs).T
        Lam += rho * (Z - H)

    return Z


# ============================================================================
# 4. Detectors: Training-Free DM-Forest-ADMM vs. iForest, ECOD, LOF, kNN
# ============================================================================
def dm_forest_admm_score(X, n_trees=12, ranks=(1, 2, 4),
                         reg_mult=0.5, self_beta=1.0, seed=0):
    X_scaled = StandardScaler().fit_transform(X)
    n = len(X_scaled)
    rng = np.random.default_rng(seed)
    # Multi-scale k: local (10), medium (~5% of N), global (~15% of N, capped at 300)
    k_scales = (
        min(10, max(3, n // 15)),
        min(100, max(25, n // 20)),
        min(300, max(50, n // 6)),
    )
    metrics = ("euclidean", "cityblock")
    agg_scores = np.zeros(n, dtype=np.float64)
    total_runs = 0

    for t in range(n_trees):
        k_c = k_scales[t % len(k_scales)]
        metric = metrics[(t // len(k_scales)) % len(metrics)]
        tree = build_weighted_mst(
            X_scaled, reg_mult=reg_mult, k_core=k_c, self_beta=self_beta,
            metric=metric, rng=None if t < 6 else rng,
            feat_frac=0.75, jitter=0.10
        )
        deg = tree["deg_np"]
        for idx, r in enumerate(ranks):
            Z = run_tree_admm_fixed(
                tree, r=r, K=20, z_inner=8, seed=seed + t * 10 + idx
            )
            Z_soft = Z / (Z.sum(axis=0, keepdims=True) + 1e-12)
            V = (Z_soft * deg[None, :]).sum(axis=1, keepdims=True)
            s = -np.linalg.norm(V * Z, axis=0)
            s = (s - s.mean()) / (s.std() + 1e-12)
            agg_scores += s
            total_runs += 1

    return agg_scores / total_runs


def iforest_score(X, seed=0):
    clf = IsolationForest(n_estimators=100, random_state=seed, n_jobs=1)
    clf.fit(X)
    return -clf.score_samples(X)


def ecod_score(X, seed=0):
    n, d = X.shape
    U_l = np.zeros((n, d))
    U_r = np.zeros((n, d))
    skews = np.zeros(d)
    for j in range(d):
        col = X[:, j]
        if np.std(col) < 1e-12:
            U_l[:, j] = 1.0
            U_r[:, j] = 1.0
            continue
        U_l[:, j] = rankdata(col, method="max") / n
        U_r[:, j] = rankdata(-col, method="max") / n
        skews[j] = skew(col)
    O_l = -np.log(np.clip(U_l, 1e-12, 1.0)).sum(axis=1)
    O_r = -np.log(np.clip(U_r, 1e-12, 1.0)).sum(axis=1)
    U_auto = np.where(skews < 0, U_l, U_r)
    O_auto = -np.log(np.clip(U_auto, 1e-12, 1.0)).sum(axis=1)
    return np.maximum.reduce([O_l, O_r, O_auto])


def lof_score(X, seed=0):
    X_s = StandardScaler().fit_transform(X)
    k = min(20, max(5, len(X) // 10))
    clf = LocalOutlierFactor(n_neighbors=k, n_jobs=1)
    clf.fit_predict(X_s)
    return -clf.negative_outlier_factor_


def knn_score(X, seed=0):
    X_s = StandardScaler().fit_transform(X)
    k = min(20, max(5, len(X) // 10))
    nn_model = NearestNeighbors(n_neighbors=k + 1, n_jobs=1).fit(X_s)
    dists, _ = nn_model.kneighbors(X_s)
    return dists[:, -1]


# ============================================================================
# 5. CSV Logging & Publication-Ready LaTeX Table Generator
# ============================================================================
def _tex_escape(s):
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def save_summary_csv(out_path, ds_meta, method_names, auroc_mat, auprc_mat, time_mat):
    fieldnames = ["dataset", "n_samples", "n_features", "anomaly_ratio"]
    for m in method_names:
        fieldnames.extend([
            f"{m}_auroc_mean", f"{m}_auroc_std",
            f"{m}_auprc_mean", f"{m}_auprc_std",
            f"{m}_time_mean",
        ])

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, (name, n_s, n_f, ratio) in enumerate(ds_meta):
            row = {
                "dataset": name,
                "n_samples": n_s,
                "n_features": n_f,
                "anomaly_ratio": f"{ratio:.4f}",
            }
            for j, m in enumerate(method_names):
                row[f"{m}_auroc_mean"] = f"{auroc_mat[i, j].mean():.6f}"
                row[f"{m}_auroc_std"] = f"{auroc_mat[i, j].std():.6f}"
                row[f"{m}_auprc_mean"] = f"{auprc_mat[i, j].mean():.6f}"
                row[f"{m}_auprc_std"] = f"{auprc_mat[i, j].std():.6f}"
                row[f"{m}_time_mean"] = f"{time_mat[i, j].mean():.6f}"
            writer.writerow(row)


def generate_latex_table(out_path, metric_name, ds_meta, method_names,
                         metric_mat, time_mat, n_seeds):
    """Write a booktabs LaTeX table with best (bold) and 2nd-best (underlined)."""
    n_ds, n_m, _ = metric_mat.shape
    means = metric_mat.mean(axis=2)
    stds = metric_mat.std(axis=2)
    ranks = np.array([rankdata(-means[i]) for i in range(n_ds)])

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
            if row_stds is not None:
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
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{metric_name} (mean $\\pm$ std over {n_seeds} seeds) across benchmark datasets. "
        r"Best results are in \textbf{bold}; second-best are \underline{underlined}.}",
        f"\\label{{tab:adbench_{metric_name.lower()}}}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        "Dataset & $N$ & $d$ & Out. (\\%) & "
        + " & ".join(f"\\textbf{{{_tex_escape(m)}}}" for m in method_names)
        + r" \\",
        r"\midrule",
    ]

    for i, (name, n_s, n_f, ratio) in enumerate(ds_meta):
        cells = fmt_row_vals(means[i], stds[i], higher_is_better=True)
        lines.append(
            f"{_tex_escape(name)} & {n_s} & {n_f} & {100.0 * ratio:.1f} & "
            + " & ".join(cells) + r" \\"
        )

    mean_row = fmt_row_vals(means.mean(axis=0), higher_is_better=True)
    rank_row = fmt_row_vals(ranks.mean(axis=0), higher_is_better=False)
    time_row = [f"{time_mat[:, j].mean():.3f}" for j in range(n_m)]

    lines.extend([
        r"\midrule",
        f"\\textbf{{Mean {metric_name}}} & -- & -- & -- & " + " & ".join(mean_row) + r" \\",
        r"\textbf{Avg. Rank} & -- & -- & -- & " + " & ".join(rank_row) + r" \\",
        r"\textbf{Avg. Time (s)} & -- & -- & -- & " + " & ".join(time_row) + r" \\",
        r"\textbf{Wilcoxon $p$-val} & -- & -- & -- & " + " & ".join(pvals) + r" \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ============================================================================
# 6. Multi-Seed Benchmark Runner with Auto-Logging
# ============================================================================
if __name__ == "__main__":
    ADBENCH_DIR = r"D:\OutlierDetection\ADBench\adbench\datasets\Classical"
    MAX_N = 10000
    OUT_DIR = "results"
    N_SEEDS = 3

    os.makedirs(OUT_DIR, exist_ok=True)
    raw_csv_path = os.path.join(OUT_DIR, "adbench_raw_results.csv")
    summary_csv_path = os.path.join(OUT_DIR, "adbench_summary.csv")
    auroc_tex_path = os.path.join(OUT_DIR, "table_auroc.tex")
    auprc_tex_path = os.path.join(OUT_DIR, "table_auprc.tex")

    methods = [
        ("DM-Forest-ADMM", lambda X, s: dm_forest_admm_score(X, seed=s)),
        ("iForest", iforest_score),
        ("ECOD", ecod_score),
        ("LOF", lof_score),
        ("kNN", knn_score),
    ]
    method_names = [m[0] for m in methods]

    if ADBENCH_DIR and os.path.isdir(ADBENCH_DIR):
        base_datasets = load_adbench_npz_dir(ADBENCH_DIR, max_n=MAX_N)
        print(f"Loaded {len(base_datasets)} ADBench Classical datasets (max_n={MAX_N}).", flush=True)
        seed_datasets = [base_datasets for _ in range(N_SEEDS)]
    else:
        print("ADBENCH_DIR not found; falling back to built-in benchmarks.", flush=True)
        seed_datasets = [get_builtin_benchmarks(seed=42 + s) for s in range(N_SEEDS)]

    ds_meta = [
        (name, X.shape[0], X.shape[1], float(y.mean()))
        for name, X, y in seed_datasets[0]
    ]
    n_ds = len(ds_meta)
    auroc_mat = np.zeros((n_ds, len(methods), N_SEEDS))
    auprc_mat = np.zeros((n_ds, len(methods), N_SEEDS))
    time_mat = np.zeros((n_ds, len(methods), N_SEEDS))

    with open(raw_csv_path, "w", newline="", encoding="utf-8") as raw_f:
        raw_writer = csv.writer(raw_f)
        raw_writer.writerow([
            "dataset", "n_samples", "n_features", "anomaly_ratio",
            "seed", "method", "auroc", "auprc", "time_s",
        ])

        for s in range(N_SEEDS):
            for i, (name, X, y) in enumerate(seed_datasets[s]):
                n_s, n_f, ratio = X.shape[0], X.shape[1], float(y.mean())
                for j, (mname, fn) in enumerate(methods):
                    t0 = time.perf_counter()
                    scores = fn(X, s)
                    elapsed = time.perf_counter() - t0
                    auc = roc_auc_score(y, scores)
                    ap = average_precision_score(y, scores)

                    time_mat[i, j, s] = elapsed
                    auroc_mat[i, j, s] = auc
                    auprc_mat[i, j, s] = ap
                    raw_writer.writerow([
                        name, n_s, n_f, f"{ratio:.4f}", s, mname,
                        f"{auc:.6f}", f"{ap:.6f}", f"{elapsed:.6f}",
                    ])
                raw_f.flush()
                print(
                    f"  [Seed {s + 1}/{N_SEEDS}] ({i + 1}/{n_ds}) Done: {name} "
                    f"(DM-Forest={auroc_mat[i, 0, s]:.4f}, {time_mat[i, 0, s]:.2f}s)",
                    flush=True,
                )

    # Console Summary
    print("\n=== AUROC (mean +- std over {} seeds) ===".format(N_SEEDS))
    header = f"{'Dataset':<26} | " + " | ".join(f"{m:<15}" for m in method_names)
    print(header)
    print("-" * len(header))
    for i, (name, _, _, _) in enumerate(ds_meta):
        row = [f"{auroc_mat[i, j].mean():.4f}+-{auroc_mat[i, j].std():.3f}" for j in range(len(methods))]
        print(f"{name:<26} | " + " | ".join(f"{c:<15}" for c in row))

    mean_auroc = auroc_mat.mean(axis=2)
    mean_auprc = auprc_mat.mean(axis=2)
    ranks = np.array([rankdata(-mean_auroc[i]) for i in range(n_ds)])

    print("-" * len(header))
    print(f"{'Mean AUROC':<26} | " + " | ".join(f"{mean_auroc[:, j].mean():<15.4f}" for j in range(len(methods))))
    print(f"{'Mean AUPRC':<26} | " + " | ".join(f"{mean_auprc[:, j].mean():<15.4f}" for j in range(len(methods))))
    print(f"{'Avg Rank (AUROC)':<26} | " + " | ".join(f"{ranks[:, j].mean():<15.2f}" for j in range(len(methods))))
    print(f"{'Avg Time (s)':<26} | " + " | ".join(f"{time_mat[:, j].mean():<15.3f}" for j in range(len(methods))))

    print("\n=== Wilcoxon Signed-Rank Test (DM-Forest-ADMM vs Baselines, AUROC) ===")
    ours_flat = auroc_mat[:, 0, :].ravel()
    for j in range(1, len(methods)):
        diff = ours_flat - auroc_mat[:, j, :].ravel()
        try:
            _, pval = wilcoxon(diff, alternative="greater")
            print(f"  vs {method_names[j]:<10}: mean_diff = {diff.mean():+.4f}, p-value (one-sided) = {pval:.4e}")
        except ValueError:
            print(f"  vs {method_names[j]:<10}: mean_diff = {diff.mean():+.4f} (identical scores)")

    # Export CSV & LaTeX
    save_summary_csv(summary_csv_path, ds_meta, method_names, auroc_mat, auprc_mat, time_mat)
    generate_latex_table(auroc_tex_path, "AUROC", ds_meta, method_names, auroc_mat, time_mat, N_SEEDS)
    generate_latex_table(auprc_tex_path, "AUPRC", ds_meta, method_names, auprc_mat, time_mat, N_SEEDS)

    print(f"\nSaved:\n  - {raw_csv_path}\n  - {summary_csv_path}\n  - {auroc_tex_path}\n  - {auprc_tex_path}")