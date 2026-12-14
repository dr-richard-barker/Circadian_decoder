"""
Explainable AI (XAI) module for the Spaceflight Circadian Decoder.

Opens ChronoGauge's 100-model neural network ensemble to:
1. Extract and rank all 347 SFS-selected circadian reporter genes by ensemble
   inclusion frequency, MetaCycle circadian rhythmicity, permutation phase
   sensitivity (delta MAE), and analytic MLP input Jacobian norm.
2. Quantify counterfactual Flight-to-Ground gene-swap phase attribution across
   key spaceflight studies (OSD-321, OSD-193, OSD-281, OSD-38, OSD-522).
3. Fit 24-hour reference circadian oscillation curves (harmonic cosinor +
   empirical constant-light time-course points) and align per-sample
   Ground Control vs. Spaceflight expression box plots.

Outputs:
  - tables/tableS4_xai_reporter_genes.csv
  - data/xai_reporter_genes.csv
  - data/xai_counterfactual_attribution.csv
  - data/xai_reporter_oscillations.csv
  - data/xai_reporter_training_points.csv
  - data/xai_flight_reporter_expression.csv
"""
import json
import math
import os
import warnings
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
CG_ROOT = "/workspace/ChronoGauge" if os.path.exists("/workspace/ChronoGauge") else os.path.join(ROOT_DIR, "ChronoGauge")
CG_DATA = os.path.join(CG_ROOT, "data")
CG_MODELS_RNA = os.path.join(CG_ROOT, "models", "hf_rna")

DATA_DIR = "/workspace/genelab_data" if os.path.exists("/workspace/genelab_data") else os.path.join(ROOT_DIR, "genelab_data")
RESULTS_DIR = "/mnt/results" if os.path.exists("/mnt/results") else ("/results" if os.path.exists("/results") else ROOT_DIR)
DATA_OUT_DIR = os.path.join(RESULTS_DIR, "data")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")

KEY_STUDIES = ["OSD-321", "OSD-193", "OSD-281", "OSD-38", "OSD-522"]

# Flagship 6 phase-bin reporters for Figure 7 (one per 4-hour circadian phase bin)
FIG7_PANEL_GENES = [
    "AT4G38960",  # Dawn (0-4h bin): BBX19
    "AT1G06040",  # Morning (4-8h bin): STO / BBX24 (#1 ChronoGauge reporter)
    "AT4G26130",  # Midday (8-12h bin): AT4G26130 (#2 ChronoGauge reporter)
    "AT5G06690",  # Afternoon (12-16h bin): WCRKC1
    "AT2G18230",  # Dusk (16-20h bin): PPa2
    "AT1G37130",  # Night / Pre-dawn (20-24h bin): NIA2
]

# Additional curated reporters included in oscillation & sample-expression caches
EXTRA_PANEL_GENES = [
    "AT5G02810",  # PRR7 (morning clock oscillator, 17 models)
    "AT2G46830",  # CCA1 (dawn clock oscillator, 7 models)
    "AT3G09600",  # RVE8 (dawn/night clock oscillator, 15 models)
    "AT2G47490",  # NDT1 (18 models)
    "AT5G43440",  # 2OG oxygenase (18 models)
    "AT5G15850",  # COL1 (14 models)
    "AT2G37180",  # PIP2;3 / RD28 (14 models)
    "AT2G21320",  # BBX18 (12 models)
    "AT2G30570",  # PSBW (15 models)
    "AT2G32080",  # PUR7 (16 models)
    "AT4G12060",  # AT4G12060 (13 models)
    "AT5G37310",  # AT5G37310 (13 models)
    "AT4G17090",  # CT-BMY / BAM3 (12 models)
    "AT2G19650",  # AT2G19650 (16 models)
    "AT1G59830",  # PP2A-1 (14 models)
    "AT1G21500",  # AT1G21500 (14 models)
    "AT1G71030",  # MYBL2 (14 models)
    "AT4G12800",  # PSAL (12 models)
]


def cyclic_time(times):
    """Convert 24h times to ChronoGauge circular (cos, sin) coordinates."""
    times = np.asarray(times, dtype=np.float64) % 24.0
    t_cos = -np.cos((2.0 * np.pi * times / 24.0) + (np.pi / 2.0))
    t_sin = np.sin((2.0 * np.pi * times / 24.0) + (np.pi / 2.0))
    return t_cos, t_sin


def time24_from_vec(coords):
    """Convert (N, 2) circular vectors to 24-hour CT predictions."""
    angles = np.arctan2(coords[:, 0], coords[:, 1]) / math.pi * 12.0
    return np.mod(angles, 24.0)


def circular_mean_hours(angles):
    """Compute circular mean in [0, 24) hours matching statistical_analysis.py."""
    angles = np.asarray(angles, dtype=np.float64) % 24.0
    c = np.mean(np.cos(2.0 * np.pi * angles / 24.0))
    s = np.mean(np.sin(2.0 * np.pi * angles / 24.0))
    return float((np.arctan2(s, c) * 12.0 / np.pi) % 24.0)


def circular_shift_hours(flight_angles, ground_angles):
    """Compute signed circular difference (flight - ground) in [-12, 12] hours."""
    f_mean = circular_mean_hours(flight_angles)
    g_mean = circular_mean_hours(ground_angles)
    shift = (f_mean - g_mean) % 24.0
    if shift > 12.0:
        shift -= 24.0
    return float(shift)


def circular_error_minutes(pred, true):
    """Compute signed circular error in minutes."""
    err = (np.asarray(pred, dtype=np.float64) % 24.0) - (np.asarray(true, dtype=np.float64) % 24.0)
    err = np.where(err > 12.0, err - 24.0, err)
    err = np.where(err < -12.0, err + 24.0, err)
    return err * 60.0


def load_h5_ensemble(n_models=100):
    """Load ChronoGauge RNA-seq MLP weights and truncated feature sets via h5py."""
    features_df = pd.read_csv(
        os.path.join(CG_DATA, "model_parameters", "gene_features_unadjusted.csv"),
        index_col=0,
    )
    ensemble = {}
    for mid in range(n_models):
        model_path = os.path.join(CG_MODELS_RNA, f"model_{mid}.h5")
        if not os.path.exists(model_path):
            continue
        with h5py.File(model_path, "r") as f:
            mc = json.loads(f.attrs["model_config"])
            layers = [l["config"]["name"] for l in mc["config"]["layers"] if l["class_name"] == "Dense"]
            in_dim = mc["config"]["layers"][0]["config"]["batch_input_shape"][-1]
            feats = features_df.iloc[mid].dropna().astype(str).tolist()[:in_dim]
            mw = f["model_weights"]
            weights = []
            for lname in layers:
                grp = mw[lname][lname] if lname in mw[lname] else mw[lname]
                weights.append((grp["kernel:0"][:].astype(np.float64), grp["bias:0"][:].astype(np.float64)))
        ensemble[mid] = (feats, weights)
    return ensemble


def forward_mlp_and_grad(x_in, weights, compute_grad=False):
    """Run forward pass (and optional input Jacobian norm) for one ReLU MLP."""
    h = np.asarray(x_in, dtype=np.float64)
    masks = []
    for idx_l, (k, b) in enumerate(weights):
        h = np.einsum("ij,jk->ik", h, k) + b
        if idx_l < len(weights) - 1:
            mask = (h > 0.0).astype(np.float64)
            masks.append((k, mask))
            h = h * mask
        else:
            last_k = k
    if not compute_grad:
        return h, None

    # Backpropagate Jacobian d(out_0, out_1)/d(x_in): shape (N, 2, D_in)
    jac = np.broadcast_to(last_k.T[None, :, :], (h.shape[0], last_k.shape[1], last_k.shape[0])).copy()
    for k, mask in reversed(masks):
        jac = jac * mask[:, None, :]
        jac = np.einsum("noj,ij->noi", jac, k)
    grad_l2 = np.linalg.norm(jac, axis=1)  # (N, D_in)
    return h, grad_l2


def predict_from_scaled(X_scaled, ensemble, return_grads=False):
    """Run all eligible sub-models on a scaled (genes x samples) DataFrame."""
    all_preds = {}
    gene_grads = {}
    sample_names = list(X_scaled.columns)
    X_index_set = set(X_scaled.index)

    for mid, (feats, weights) in ensemble.items():
        avail = [g for g in feats if g in X_index_set]
        if len(avail) < len(feats) * 0.8:
            continue
        x_sub = X_scaled.reindex(feats).fillna(0.0).T.values
        out, grad_l2 = forward_mlp_and_grad(x_sub, weights, compute_grad=return_grads)
        all_preds[mid] = time24_from_vec(out)
        if return_grads and grad_l2 is not None:
            mean_g = np.mean(grad_l2, axis=0)
            for g_idx, gene in enumerate(feats):
                gene_grads.setdefault(gene, []).append(float(mean_g[g_idx]))

    preds_df = pd.DataFrame(all_preds, index=sample_names)
    cos_vals = []
    sin_vals = []
    for col in preds_df.columns:
        c, s = cyclic_time(preds_df[col].values)
        cos_vals.append(c)
        sin_vals.append(s)
    cos_mean = np.mean(cos_vals, axis=0)
    sin_mean = np.mean(sin_vals, axis=0)
    R = np.sqrt(cos_mean ** 2 + sin_mean ** 2)
    ct_pred = time24_from_vec(np.column_stack([cos_mean, sin_mean]))
    ct_var = 1.0 - R
    res_df = pd.DataFrame(
        {"predicted_CT": ct_pred, "circular_variance": ct_var, "n_models_used": preds_df.shape[1]},
        index=sample_names,
    )
    if return_grads:
        mean_grad_map = {g: float(np.mean(vals)) for g, vals in gene_grads.items()}
        return res_df, preds_df, mean_grad_map
    return res_df, preds_df


def load_study_expression(osd_id, train_genes):
    """Load raw/normalized expression matrix matching run_analysis.py preprocessing."""
    study_dir = os.path.join(DATA_DIR, osd_id)
    if not os.path.isdir(study_dir):
        raise FileNotFoundError(f"Study directory missing: {study_dir}")

    if osd_id == "OSD-522":
        counts_path = os.path.join(
            study_dir, "GLDS-522_rna_seq_RSEM_Unnormalized_Counts_rRNArm_GLbulkRNAseq.csv"
        )
        raw = pd.read_csv(counts_path, index_col=0)
        expr = raw.div(raw.sum(), axis=1) * 1e6
    else:
        csvs = [f for f in os.listdir(study_dir) if "Normalized_Counts" in f and f.endswith(".csv")]
        rnarm = [f for f in csvs if "rRNArm" in f]
        chosen = rnarm[0] if rnarm else csvs[0]
        expr = pd.read_csv(os.path.join(study_dir, chosen), index_col=0)

    expr.index = expr.index.astype(str).str.replace(r"\.\d+$", "", regex=True)
    expr = expr[expr.index.str.match(r"^AT[1-5]G\d{5}$", na=False)]
    expr = expr[~expr.index.duplicated(keep="first")]
    return expr


def compute_permutation_importance(X_test_raw, true_ct, scaler, train_genes, ensemble, gene_list, n_repeats=10):
    """Compute circular MAE increase (minutes) upon permuting each reporter gene across test samples."""
    X_aligned = X_test_raw.reindex(train_genes).fillna(0.0)
    X_scaled = pd.DataFrame(scaler.transform(X_aligned.T).T, index=train_genes, columns=X_aligned.columns)
    base_res, _, grad_map = predict_from_scaled(X_scaled, ensemble, return_grads=True)
    base_mae = float(np.mean(np.abs(circular_error_minutes(base_res["predicted_CT"].values, true_ct))))
    print(f"  Held-out RNA-seq test baseline MAE: {base_mae:.2f} min (N={len(true_ct)} samples)")

    # Index which models actually use each gene for fast targeted re-evaluation
    gene_to_models = {}
    for mid, (feats, _) in ensemble.items():
        for g in set(feats):
            gene_to_models.setdefault(g, []).append(mid)

    # Precompute baseline per-model circular components
    base_cos = {}
    base_sin = {}
    for mid, (feats, weights) in ensemble.items():
        x_sub = X_scaled.reindex(feats).fillna(0.0).T.values
        out, _ = forward_mlp_and_grad(x_sub, weights, compute_grad=False)
        preds = time24_from_vec(out)
        c, s = cyclic_time(preds)
        base_cos[mid] = c
        base_sin[mid] = s

    sum_cos = np.sum(list(base_cos.values()), axis=0)
    sum_sin = np.sum(list(base_sin.values()), axis=0)
    n_models = len(ensemble)

    rng = np.random.default_rng(42)
    delta_mae = {}
    for g in gene_list:
        mids = gene_to_models.get(g, [])
        if not mids or g not in X_scaled.index:
            delta_mae[g] = 0.0
            continue
        orig_row = X_scaled.loc[g].values.copy()
        maes = []
        for _ in range(n_repeats):
            perm_row = rng.permutation(orig_row)
            c_tot = sum_cos.copy()
            s_tot = sum_sin.copy()
            for mid in mids:
                feats, weights = ensemble[mid]
                x_sub = X_scaled.reindex(feats).fillna(0.0).T.values
                for pos, fg in enumerate(feats):
                    if fg == g:
                        x_sub[:, pos] = perm_row
                out, _ = forward_mlp_and_grad(x_sub, weights, compute_grad=False)
                c_new, s_new = cyclic_time(time24_from_vec(out))
                c_tot = c_tot - base_cos[mid] + c_new
                s_tot = s_tot - base_sin[mid] + s_new
            ct_perm = time24_from_vec(np.column_stack([c_tot / n_models, s_tot / n_models]))
            maes.append(float(np.mean(np.abs(circular_error_minutes(ct_perm, true_ct)))))
        delta_mae[g] = float(np.mean(maes) - base_mae)
    return base_mae, delta_mae, grad_map


def fit_cosinor_curve(ct_samples, z_values, grid_step=0.25):
    """Fit a 24-hour harmonic cosinor model and evaluate on a dense [0, 24] grid."""
    theta = 2.0 * np.pi * np.asarray(ct_samples, dtype=np.float64) / 24.0
    X_design = np.column_stack([np.ones_like(theta), np.cos(theta), np.sin(theta)])
    beta, _, _, _ = np.linalg.lstsq(X_design, np.asarray(z_values, dtype=np.float64), rcond=None)
    b0, bc, bs = beta
    resid = np.asarray(z_values, dtype=np.float64) - X_design @ beta
    resid_sd = float(np.std(resid, ddof=3)) if len(z_values) > 3 else float(np.std(resid))
    amp = float(np.sqrt(bc ** 2 + bs ** 2))
    acrophase_h = float((np.arctan2(bs, bc) * 12.0 / np.pi) % 24.0)

    ct_grid = np.arange(0.0, 24.0 + 1e-9, grid_step)
    theta_g = 2.0 * np.pi * ct_grid / 24.0
    z_grid = b0 + bc * np.cos(theta_g) + bs * np.sin(theta_g)
    return ct_grid, z_grid, resid_sd, amp, acrophase_h


def load_deg_stats(osd_id, study_expr_df, sample_cond_map):
    """Load limma-voom DEG stats or compute Welch t-test + BH FDR fallback for OSD-522."""
    deg_path = os.path.join(DATA_OUT_DIR, "deg_results", f"{osd_id}_deg.csv")
    if os.path.exists(deg_path):
        # Note: TAIR is the last column while logFC is the first column.
        deg = pd.read_csv(deg_path)
        deg = deg.drop_duplicates(subset=["TAIR"]).set_index("TAIR")
        return deg[["logFC", "adj.P.Val"]]

    # Fallback for OSD-522 (no limma-voom file): compute log2FC and BH-adjusted p-value
    cpm = study_expr_df.div(study_expr_df.sum(axis=0), axis=1) * 1e6
    log2_cpm = np.log2(cpm + 1.0)
    f_cols = [c for c in log2_cpm.columns if sample_cond_map.get(c) == "flight"]
    g_cols = [c for c in log2_cpm.columns if sample_cond_map.get(c) == "ground_control"]
    rows = []
    pvals = []
    for g in log2_cpm.index:
        f_v = log2_cpm.loc[g, f_cols].values
        g_v = log2_cpm.loc[g, g_cols].values
        logfc = float(np.mean(f_v) - np.mean(g_v))
        _, p = stats.ttest_ind(f_v, g_v, equal_var=False)
        p = 1.0 if np.isnan(p) else float(p)
        rows.append((g, logfc, p))
        pvals.append(p)
    pvals = np.asarray(pvals)
    # Benjamini-Hochberg FDR
    order = np.argsort(pvals)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(pvals) + 1)
    fdr = np.minimum.accumulate((pvals[order] * len(pvals) / np.arange(1, len(pvals) + 1))[::-1])[::-1]
    adj_p = np.empty_like(fdr)
    adj_p[order] = np.clip(fdr, 0.0, 1.0)
    return pd.DataFrame({"logFC": [r[1] for r in rows], "adj.P.Val": adj_p}, index=[r[0] for r in rows])


def main():
    print("=" * 70)
    print("EXPLAINABLE AI (XAI): CHRONOGAUGE REPORTER GENE ATTRIBUTION & OSCILLATIONS")
    print("=" * 70)

    os.makedirs(DATA_OUT_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    # 1. Load ChronoGauge ensemble & training data
    print("\n1. Loading ChronoGauge 100-model ensemble and training reference...")
    ensemble = load_h5_ensemble(100)
    print(f"  Loaded {len(ensemble)} RNA-seq MLP sub-models")

    slot_genes = []
    for mid, (feats, _) in ensemble.items():
        slot_genes.extend(feats)
    gene_counts = pd.Series(slot_genes).value_counts()
    unique_genes = list(gene_counts.index)
    print(f"  Total input slots: {len(slot_genes)} | Unique SFS reporter genes: {len(unique_genes)}")

    m2d = pd.read_csv(os.path.join(CG_DATA, "sfs_input", "meta2d_romanowski.csv")).set_index("CycID")
    sfs_info = pd.read_csv(os.path.join(CG_DATA, "sfs_input", "sfs_gene_info.csv")).set_index("CycID")

    ann_path = os.path.join(DATA_OUT_DIR, "xai_gene_annotations.json")
    annotations = json.load(open(ann_path)) if os.path.exists(ann_path) else {}

    X_train = pd.read_csv(os.path.join(CG_DATA, "expression_matrices", "x_training.csv"), index_col=0)
    y_train = pd.read_csv(os.path.join(CG_DATA, "targets", "target_training.csv"))
    train_ct = y_train["Sampling time (CT/ZT)"].values % 24.0
    train_genes = X_train.index

    scaler = StandardScaler()
    scaler.fit(X_train.T)

    # 2. Permutation sensitivity & gradient norm on held-out RNA-seq test set
    print("\n2. Computing neural permutation phase sensitivity & input Jacobian norms...")
    X_test = pd.read_csv(os.path.join(CG_DATA, "expression_matrices", "x_test_rna.csv"), index_col=0)
    y_test = pd.read_csv(os.path.join(CG_DATA, "targets", "target_test_rna.csv"), index_col=0)
    true_test_ct = y_test.iloc[:, 0].values % 24.0
    base_mae, delta_mae_map, grad_map = compute_permutation_importance(
        X_test, true_test_ct, scaler, train_genes, ensemble, unique_genes, n_repeats=10
    )

    # 3. Counterfactual Flight -> Ground gene-swap attribution across 5 key studies
    print("\n3. Computing counterfactual Flight->Ground gene-swap phase attribution...")
    metadata = pd.read_csv(os.path.join(TABLES_DIR, "tableS1_sample_metadata.csv"))
    cached_preds = pd.read_csv(os.path.join(DATA_OUT_DIR, "all_predictions.csv"))
    per_study = pd.read_csv(os.path.join(DATA_OUT_DIR, "per_study_results.csv"))

    # Evaluate counterfactual swaps for top 30 SFS genes + curated panel
    cf_target_genes = list(dict.fromkeys(list(gene_counts.head(30).index) + FIG7_PANEL_GENES + EXTRA_PANEL_GENES))
    panel_genes = list(dict.fromkeys(FIG7_PANEL_GENES + EXTRA_PANEL_GENES))

    cf_rows = []
    flight_expr_rows = []

    # Precompute log2(CPM+1) training oscillation stats for panel genes
    L_train = np.log2(X_train + 1.0)
    train_l_mean = L_train.mean(axis=1)
    train_l_std = L_train.std(axis=1).replace(0.0, 1.0)

    osc_rows = []
    pts_rows = []
    cosinor_params = {}
    for g in panel_genes:
        if g not in L_train.index:
            continue
        z_train_vec = ((L_train.loc[g] - train_l_mean[g]) / train_l_std[g]).values
        ct_grid, z_grid, resid_sd, amp, acro_h = fit_cosinor_curve(train_ct, z_train_vec, grid_step=0.25)
        cosinor_params[g] = (ct_grid, z_grid, resid_sd, amp, acro_h)
        sym = annotations.get(g, {}).get("symbol", g)
        pb = float(sfs_info.loc[g, "phase_bin"]) if g in sfs_info.index else np.nan
        m2d_phi = float(m2d.loc[g, "meta2d_phase"]) if g in m2d.index else acro_h
        for cg, zg in zip(ct_grid, z_grid):
            osc_rows.append({
                "gene": g,
                "symbol": sym,
                "phase_bin": pb,
                "meta2d_phase": m2d_phi,
                "cosinor_acrophase_h": acro_h,
                "cosinor_amplitude_z": amp,
                "ct_grid": float(cg),
                "z_cosinor": float(zg),
                "z_upper": float(zg + resid_sd),
                "z_lower": float(zg - resid_sd),
                "resid_sd": resid_sd,
            })
        for s_name, t_val, z_val in zip(L_train.columns, train_ct, z_train_vec):
            pts_rows.append({
                "gene": g,
                "symbol": sym,
                "sample_name": s_name,
                "ct_mod24": float(t_val),
                "z_train": float(z_val),
            })

    osc_df = pd.DataFrame(osc_rows)
    pts_df = pd.DataFrame(pts_rows)
    osc_df.to_csv(os.path.join(DATA_OUT_DIR, "xai_reporter_oscillations.csv"), index=False)
    pts_df.to_csv(os.path.join(DATA_OUT_DIR, "xai_reporter_training_points.csv"), index=False)
    print(f"  Saved 24h oscillation curves for {osc_df['gene'].nunique()} panel genes")

    for osd_id in KEY_STUDIES:
        expr = load_study_expression(osd_id, train_genes)
        study_meta = metadata[metadata["osd_id"] == osd_id].drop_duplicates(subset=["sample_name"])
        study_preds = cached_preds[cached_preds["osd_id"] == osd_id].drop_duplicates(subset=["sample_name"])
        merged_s = study_preds.merge(study_meta[["sample_name", "condition", "tissue", "light_regime"]], on="sample_name", how="inner")
        merged_s = merged_s[merged_s["condition"].isin(["flight", "ground_control"])]
        valid_samples = [s for s in merged_s["sample_name"] if s in expr.columns]
        merged_s = merged_s.set_index("sample_name").loc[valid_samples]
        expr = expr[valid_samples]

        # Scale expression exactly as ChronoGauge pipeline
        X_aln = expr.reindex(train_genes).fillna(0.0)
        X_scaled = pd.DataFrame(scaler.transform(X_aln.T).T, index=train_genes, columns=valid_samples)

        base_res, _ = predict_from_scaled(X_scaled, ensemble, return_grads=False)
        f_mask = merged_s["condition"] == "flight"
        g_mask = merged_s["condition"] == "ground_control"
        f_cols = list(merged_s.index[f_mask])
        g_cols = list(merged_s.index[g_mask])

        max_ct_diff = np.max(np.abs(circular_error_minutes(base_res.loc[valid_samples, "predicted_CT"].values,
                                                           merged_s.loc[valid_samples, "predicted_CT"].values))) / 60.0
        base_shift_h = circular_shift_hours(base_res.loc[f_cols, "predicted_CT"].values,
                                            base_res.loc[g_cols, "predicted_CT"].values)
        base_f_var = float(base_res.loc[f_cols, "circular_variance"].mean())
        print(f"  {osd_id}: {len(f_cols)}F/{len(g_cols)}G | parity={max_ct_diff:.5f}h | shift={base_shift_h:+.3f}h")

        # Counterfactual Flight -> Ground swap per gene
        for g in cf_target_genes:
            if g not in X_scaled.index:
                continue
            X_swap = X_scaled.copy()
            g_mean_scaled = float(X_scaled.loc[g, g_cols].mean())
            X_swap.loc[g, f_cols] = g_mean_scaled
            swap_res, _ = predict_from_scaled(X_swap, ensemble, return_grads=False)
            swap_shift_h = circular_shift_hours(swap_res.loc[f_cols, "predicted_CT"].values,
                                                swap_res.loc[g_cols, "predicted_CT"].values)
            swap_f_var = float(swap_res.loc[f_cols, "circular_variance"].mean())
            cf_rows.append({
                "osd_id": osd_id,
                "gene": g,
                "symbol": annotations.get(g, {}).get("symbol", g),
                "n_models": int(gene_counts.get(g, 0)),
                "baseline_shift_hours": base_shift_h,
                "swapped_shift_hours": swap_shift_h,
                "delta_shift_minutes": (swap_shift_h - base_shift_h) * 60.0,
                "abs_delta_shift_minutes": abs(swap_shift_h - base_shift_h) * 60.0,
                "delta_flight_variance": swap_f_var - base_f_var,
            })

        # Extract per-sample Flight vs Ground reporter expression
        cond_map = merged_s["condition"].to_dict()
        deg_df = load_deg_stats(osd_id, expr, cond_map)
        cpm = expr.div(expr.sum(axis=0), axis=1) * 1e6
        log2_cpm = np.log2(cpm + 1.0)
        ground_mean_ct = circular_mean_hours(merged_s.loc[g_cols, "predicted_CT"].values)

        for g in panel_genes:
            if g not in log2_cpm.index or g not in cosinor_params:
                continue
            ct_grid, z_grid, _, _, acro_h = cosinor_params[g]
            # Cosinor expected z at ground mean CT
            theta_gc = 2.0 * np.pi * ground_mean_ct / 24.0
            # Interpolate z_cos at ground_mean_ct cleanly
            z_anchor_gc = float(np.interp(ground_mean_ct, ct_grid, z_grid))
            gc_med_l = float(log2_cpm.loc[g, g_cols].median())
            l_sd_train = float(train_l_std[g])
            logfc = float(deg_df.loc[g, "logFC"]) if g in deg_df.index else float(log2_cpm.loc[g, f_cols].mean() - log2_cpm.loc[g, g_cols].mean())
            adj_p = float(deg_df.loc[g, "adj.P.Val"]) if g in deg_df.index else 1.0
            sym = annotations.get(g, {}).get("symbol", g)
            pb = float(sfs_info.loc[g, "phase_bin"]) if g in sfs_info.index else np.nan
            m2d_phi = float(m2d.loc[g, "meta2d_phase"]) if g in m2d.index else acro_h

            for s_name in valid_samples:
                l_val = float(log2_cpm.loc[g, s_name])
                z_anch = z_anchor_gc + (l_val - gc_med_l) / l_sd_train
                flight_expr_rows.append({
                    "osd_id": osd_id,
                    "sample_name": s_name,
                    "condition": cond_map[s_name],
                    "tissue": str(merged_s.loc[s_name, "tissue"]),
                    "light_regime": str(merged_s.loc[s_name, "light_regime"]),
                    "predicted_CT": float(merged_s.loc[s_name, "predicted_CT"]),
                    "circular_variance": float(merged_s.loc[s_name, "circular_variance"]),
                    "gene": g,
                    "symbol": sym,
                    "phase_bin": pb,
                    "meta2d_phase": m2d_phi,
                    "n_models": int(gene_counts.get(g, 0)),
                    "cpm": float(cpm.loc[g, s_name]),
                    "log2_cpm": l_val,
                    "cg_zscore": float(X_scaled.loc[g, s_name]),
                    "z_anchored": float(z_anch),
                    "ground_mean_CT": ground_mean_ct,
                    "z_anchor_gc": z_anchor_gc,
                    "logFC": logfc,
                    "adj_p_val": adj_p,
                })

    cf_df = pd.DataFrame(cf_rows)
    cf_df.to_csv(os.path.join(DATA_OUT_DIR, "xai_counterfactual_attribution.csv"), index=False)

    flight_expr_df = pd.DataFrame(flight_expr_rows)
    flight_expr_df.to_csv(os.path.join(DATA_OUT_DIR, "xai_flight_reporter_expression.csv"), index=False)

    # 4. Assemble complete 347-gene Table S4
    cf_summary = cf_df.groupby("gene").agg(
        mean_abs_cf_shift_min=("abs_delta_shift_minutes", "mean"),
        max_abs_cf_shift_min=("abs_delta_shift_minutes", "max"),
    )

    gene_rows = []
    for g in unique_genes:
        ann = annotations.get(g, {})
        sym = ann.get("symbol", g)
        desc = ann.get("name", "")
        phase = float(m2d.loc[g, "meta2d_phase"]) if g in m2d.index else np.nan
        ramp = float(m2d.loc[g, "meta2d_rAMP"]) if g in m2d.index else np.nan
        qval = float(m2d.loc[g, "meta2d_BH.Q"]) if g in m2d.index else np.nan
        pbin = float(sfs_info.loc[g, "phase_bin"]) if g in sfs_info.index else np.nan
        gene_rows.append({
            "gene": g,
            "symbol": sym,
            "description": desc,
            "n_models": int(gene_counts[g]),
            "phase_bin": pbin,
            "meta2d_phase": phase,
            "meta2d_rAMP": ramp,
            "meta2d_BH_Q": qval,
            "delta_mae_min": float(delta_mae_map.get(g, 0.0)),
            "mean_grad_norm": float(grad_map.get(g, 0.0)),
            "mean_abs_cf_shift_min": float(cf_summary.loc[g, "mean_abs_cf_shift_min"]) if g in cf_summary.index else np.nan,
            "max_abs_cf_shift_min": float(cf_summary.loc[g, "max_abs_cf_shift_min"]) if g in cf_summary.index else np.nan,
        })

    genes_df = pd.DataFrame(gene_rows).sort_values(
        ["n_models", "delta_mae_min"], ascending=[False, False]
    ).reset_index(drop=True)
    genes_df.to_csv(os.path.join(TABLES_DIR, "tableS4_xai_reporter_genes.csv"), index=False)
    genes_df.to_csv(os.path.join(DATA_OUT_DIR, "xai_reporter_genes.csv"), index=False)

    print("\nTop 15 ChronoGauge Reporter Genes (Explainable AI Ranking):")
    print(genes_df[["gene", "symbol", "n_models", "phase_bin", "meta2d_phase", "delta_mae_min", "max_abs_cf_shift_min"]].head(15).to_string(index=False))
    print("\nSaved:")
    print(f"  - tables/tableS4_xai_reporter_genes.csv ({len(genes_df)} genes)")
    print(f"  - data/xai_counterfactual_attribution.csv ({len(cf_df)} rows)")
    print(f"  - data/xai_reporter_oscillations.csv ({len(osc_df)} rows)")
    print(f"  - data/xai_flight_reporter_expression.csv ({len(flight_expr_df)} rows)")


if __name__ == "__main__":
    main()
