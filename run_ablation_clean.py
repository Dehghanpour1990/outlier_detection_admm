import os
import time
import warnings

os.environ["LOKY_MAX_CPU_COUNT"] = "1"
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.datasets import load_breast_cancer, load_wine, load_digits, make_moons
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler


# ============================================================================
# 1. Diagnostic Benchmarks (5 Datasets, 3 Seeds)
# ============================================================================
def make_synthetic_data(n_per_cluster=60, r=3, seed=0):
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


# ============================================================================
# 2. Configurable DM-Forest-ADMM for Leave-One-Out Ablation
# ============================================================================
def build_weighted_mst(X_scaled, reg_mult=0.5, k_core=25, self_beta=1.0,
                       use_density_mod=True, metric="euclidean",
                       rng=None, feat_frac=0.75, jitter=0.10):
    n, d = X_scaled.shape
    if rng is not None and d >= 6:
        k_feat = max(3, int(np.ceil(feat_frac * d)))
        cols = rng.choice(d, size=k_feat, replace=False)
        X_sub = X_scaled[:, cols]
    else:
        X_sub = X_scaled

    k_eff = min(k_core, max(2, n // 3))
    dist_mat = cdist(X_sub, X_sub, metric=metric)
    core_d = np.partition(dist_mat, k_eff, axis=1)[:, k_eff]
    mst_dist = dist_mat
    if rng is not None and jitter > 0.0:
        noise = 1.0 + jitter * rng.random(dist_mat.shape)
        noise = 0.5 * (noise + noise.T)
        mst_dist = dist_mat * noise
    mst = minimum_spanning_tree(mst_dist).tocoo()

    sigma_mst = max(float(np.median(mst.data)), 1e-12)
    u_idx, v_idx = mst.row, mst.col
    w_edge = np.exp(-mst.data / sigma_mst)

    if use_density_mod:
        med_c = float(np.median(core_d))
        iqr_c = float(np.percentile(core_d, 75) - np.percentile(core_d, 25))
        scale_c = iqr_c if iqr_c > 1e-12 else max(float(np.std(core_d)), 1e-12)
        z_raw = (core_d - med_c) / scale_c
        z_core = np.where(z_raw >= 0.0, np.clip(z_raw, 0.0, 6.0), 0.25 * np.clip(z_raw, -3.0, 0.0))
        w_node = np.exp(-z_core)
        w_core = np.exp(-0.5 * (z_core[u_idx] + z_core[v_idx]))
        weights = w_edge * w_core
        w_self = self_beta * w_node
    else:
        weights = w_edge
        w_self = np.zeros(n, dtype=np.float64)

    adj = [[] for _ in range(n)]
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

    parent = np.full(n, -1, dtype=np.int64)
    parent_w = np.zeros(n, dtype=np.float64)
    levels_list = []
    curr = [0]
    visited = np.zeros(n, dtype=bool)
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
    return {"n": n, "deg_np": deg, "diag_L": diag_L, "levels": levels, "root": 0}


def tree_solve_numpy_level_parallel(tree, rho_minus_lam, B):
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


def dm_forest_ablation(X, n_trees=12, ranks=(1, 2, 4), reg_mult=0.5,
                       self_beta=1.0, use_density_mod=True,
                       metrics=("euclidean", "cityblock"), z_inner=8, seed=0):
    X_scaled = StandardScaler().fit_transform(X)
    n = len(X_scaled)
    rng = np.random.default_rng(seed)
    k_scales = (
        min(10, max(3, n // 15)),
        min(100, max(25, n // 20)),
        min(300, max(50, n // 6)),
    )
    det_trees = len(k_scales) * len(metrics)
    agg_scores = np.zeros(n, dtype=np.float64)
    total_runs = 0

    for t in range(n_trees):
        k_c = k_scales[t % len(k_scales)]
        metric = metrics[(t // len(k_scales)) % len(metrics)]
        tree = build_weighted_mst(
            X_scaled, reg_mult=reg_mult, k_core=k_c, self_beta=self_beta,
            use_density_mod=use_density_mod, metric=metric,
            rng=None if t < det_trees else rng, feat_frac=0.75, jitter=0.10
        )
        deg = tree["deg_np"]
        for idx, r in enumerate(ranks):
            Z = run_tree_admm_fixed(tree, r=r, K=20, z_inner=z_inner, seed=seed + t * 10 + idx)
            Z_soft = Z / (Z.sum(axis=0, keepdims=True) + 1e-12)
            V = (Z_soft * deg[None, :]).sum(axis=1, keepdims=True)
            s = -np.linalg.norm(V * Z, axis=0)
            s = (s - s.mean()) / (s.std() + 1e-12)
            agg_scores += s
            total_runs += 1
    return agg_scores / total_runs


# ============================================================================
# 3. Run Clean Ablation & Export LaTeX Table
# ============================================================================
if __name__ == "__main__":
    N_SEEDS = 3
    OUT_DIR = "results"
    os.makedirs(OUT_DIR, exist_ok=True)

    variants = [
        ("Full DM-Forest-ADMM", {}),
        (r"(1) Unregularized Laplacian ($\tau_{\mathrm{reg}}=0$)", {"reg_mult": 0.0}),
        ("(2) Raw MST (no density mod.)", {"use_density_mod": False}),
        (r"(3) No Self-Loops ($\beta=0$)", {"self_beta": 0.0}),
        (r"(4) Single Metric ($\ell_2$ only)", {"metrics": ("euclidean",)}),
        (r"(5) Single MST ($M=1$)", {"n_trees": 1}),
        (r"(6) Inner PGD Steps ($J=32$)", {"z_inner": 32}),
    ]

    seed_datasets = [get_builtin_benchmarks(seed=42 + s) for s in range(N_SEEDS)]
    n_ds = len(seed_datasets[0])
    n_v = len(variants)

    auroc_mat = np.zeros((n_v, n_ds, N_SEEDS))
    auprc_mat = np.zeros((n_v, n_ds, N_SEEDS))
    time_mat = np.zeros((n_v, n_ds, N_SEEDS))

    for v_idx, (v_name, kwargs) in enumerate(variants):
        for s in range(N_SEEDS):
            for d_idx, (_, X, y) in enumerate(seed_datasets[s]):
                t0 = time.perf_counter()
                scores = dm_forest_ablation(X, seed=s, **kwargs)
                time_mat[v_idx, d_idx, s] = time.perf_counter() - t0
                auroc_mat[v_idx, d_idx, s] = roc_auc_score(y, scores)
                auprc_mat[v_idx, d_idx, s] = average_precision_score(y, scores)

    base_auc = auroc_mat[0].mean()
    base_ap = auprc_mat[0].mean()

    print(f"{'Variant':<48} | {'AUROC':<7} | {'dAUROC':<8} | {'AUPRC':<7} | {'dAUPRC':<8} | {'Time(s)'}")
    print("-" * 100)
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Leave-one-out ablation study of training-free DM-Forest-ADMM (averaged across the five diagnostic benchmarks and three seeds).}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Variant} & \textbf{AUROC} & $\Delta$\textbf{AUROC} & \textbf{AUPRC} & $\Delta$\textbf{AUPRC} & \textbf{Time (s)} \\",
        r"\midrule",
    ]

    for v_idx, (v_name, _) in enumerate(variants):
        auc = auroc_mat[v_idx].mean()
        ap = auprc_mat[v_idx].mean()
        t_s = time_mat[v_idx].mean()
        d_auc = auc - base_auc
        d_ap = ap - base_ap
        if v_idx == 0:
            print(f"{v_name:<48} | {auc:.4f}  | {'--':<8} | {ap:.4f}  | {'--':<8} | {t_s:.3f}")
            tex_lines.append(f"\\textbf{{{v_name}}} & \\textbf{{{auc:.4f}}} & -- & \\textbf{{{ap:.4f}}} & -- & {t_s:.3f} \\\\")
        else:
            print(f"{v_name:<48} | {auc:.4f}  | {d_auc:+.4f}  | {ap:.4f}  | {d_ap:+.4f}  | {t_s:.3f}")
            tex_lines.append(f"{v_name} & {auc:.4f} & {d_auc:+.4f} & {ap:.4f} & {d_ap:+.4f} & {t_s:.3f} \\\\")

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_tex = os.path.join(OUT_DIR, "table_ablation.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")
    print(f"\nSaved: {out_tex}")