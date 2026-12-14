"""
Build a static genome-wide Arabidopsis gene search index and sharded JS chunks
for the Spaceflight Circadian Decoder interactive web portal.

Covers all 26,052 Arabidopsis genes in ChronoGauge's circadian time-course
training dataset (x_training.csv) paired with sample-level expression across
five key spaceflight cohorts (OSD-321, OSD-193, OSD-281, OSD-38, OSD-522).

Outputs:
  - dashboard/gene_index.js       (compact 26,052-gene search index + demo preload)
  - dashboard/gene_chunks/*.js    (sharded Base64-compressed Int16 expression chunks)
"""
import base64
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
sys.path.insert(0, SRC_DIR)

from xai_analysis import (
    CG_DATA,
    DATA_OUT_DIR,
    KEY_STUDIES,
    TABLES_DIR,
    load_study_expression,
)

DASHBOARD_DIR = os.path.join(ROOT_DIR, "dashboard")
CHUNKS_DIR = os.path.join(DASHBOARD_DIR, "gene_chunks")

# Curated symbol/alias overrides for canonical circadian & XAI demo genes
CURATED_ALIASES = {
    "AT1G06040": ("STO", ["BBX24", "SALT TOLERANCE"]),
    "AT4G26130": ("AT4G26130", []),
    "AT2G47490": ("NDT1", ["NAD+ TRANSPORTER 1"]),
    "AT4G38960": ("BBX19", ["B-BOX DOMAIN PROTEIN 19"]),
    "AT5G06690": ("WCRKC1", ["THIOREDOXIN WCRKC1"]),
    "AT1G37130": ("NIA2", ["NR2", "NITRATE REDUCTASE 2"]),
    "AT2G18230": ("PPa2", ["PPA2", "PYROPHOSPHORYLASE 2"]),
    "AT5G15850": ("COL1", ["CONSTANS-LIKE 1"]),
    "AT4G17090": ("BAM3", ["CT-BMY", "BMY8", "BETA-AMYLASE 3"]),
    "AT2G37180": ("PIP2;3", ["RD28", "PIP2B", "AQUAPORIN PIP2;3"]),
    "AT2G46830": ("CCA1", ["CIRCADIAN CLOCK ASSOCIATED 1"]),
    "AT1G01060": ("LHY", ["LATE ELONGATED HYPOCOTYL"]),
    "AT2G46790": ("PRR9", ["TL1", "PSEUDO-RESPONSE REGULATOR 9"]),
    "AT5G02810": ("PRR7", ["PSEUDO-RESPONSE REGULATOR 7"]),
    "AT5G24470": ("PRR5", ["PSEUDO-RESPONSE REGULATOR 5"]),
    "AT5G60100": ("PRR3", ["PSEUDO-RESPONSE REGULATOR 3"]),
    "AT5G61380": ("TOC1", ["PRR1", "TIMING OF CAB EXPRESSION 1"]),
    "AT1G22770": ("GI", ["GIGANTEA", "FB"]),
    "AT3G46640": ("LUX", ["PCL1", "LUX ARRHYTHMO", "PHYTOCLOCK 1"]),
    "AT2G25930": ("ELF3", ["EARLY FLOWERING 3"]),
    "AT2G40080": ("ELF4", ["EARLY FLOWERING 4"]),
    "AT3G22380": ("TIC", ["TIME FOR COFFEE"]),
    "AT3G09600": ("RVE8", ["LCL5", "REVEILLE 8"]),
    "AT5G02840": ("RVE4", ["LCL1", "REVEILLE 4"]),
    "AT5G08330": ("CHE", ["TCP21", "CCA1 HIKING EXPEDITION"]),
    "AT5G57360": ("ZTL", ["ADO1", "ZEITLUPE"]),
    "AT1G68050": ("FKF1", ["ADO3", "FLAVIN-BINDING KELCH REPEAT F BOX 1"]),
    "AT5G64170": ("LNK1", ["NIGHT LIGHT-INDUCIBLE AND CLOCK-REGULATED 1"]),
    "AT3G54500": ("LNK2", ["NIGHT LIGHT-INDUCIBLE AND CLOCK-REGULATED 2"]),
    "AT1G29920": ("CAB2", ["LHCB1.1", "CHLOROPHYLL A/B-BINDING PROTEIN 2"]),
    "AT2G21660": ("CCR2", ["GRP7", "ATGRP7", "COLD CIRCADIAN RHYTHM RNA BINDING 2"]),
    "AT1G20620": ("CAT3", ["SEN2", "CATALASE 3"]),
}

# Curated Demo Genes grouped into 3 biological categories
DEMO_GENES = [
    # ChronoGauge AI Reporters (SFS-selected)
    ("AT1G06040", "STO / BBX24", "ai_reporter"),
    ("AT4G26130", "AT4G26130", "ai_reporter"),
    ("AT2G47490", "NDT1", "ai_reporter"),
    ("AT4G38960", "BBX19", "ai_reporter"),
    ("AT5G06690", "WCRKC1", "ai_reporter"),
    ("AT1G37130", "NIA2", "ai_reporter"),
    ("AT2G18230", "PPa2", "ai_reporter"),
    ("AT5G15850", "COL1", "ai_reporter"),
    ("AT4G17090", "BAM3", "ai_reporter"),
    ("AT2G37180", "PIP2;3 / RD28", "ai_reporter"),
    # Core Circadian Oscillator
    ("AT2G46830", "CCA1", "core_clock"),
    ("AT1G01060", "LHY", "core_clock"),
    ("AT2G46790", "PRR9", "core_clock"),
    ("AT5G02810", "PRR7", "core_clock"),
    ("AT5G24470", "PRR5", "core_clock"),
    ("AT5G61380", "TOC1", "core_clock"),
    ("AT1G22770", "GI", "core_clock"),
    ("AT3G46640", "LUX", "core_clock"),
    ("AT2G25930", "ELF3", "core_clock"),
    ("AT2G40080", "ELF4", "core_clock"),
    ("AT3G09600", "RVE8", "core_clock"),
    ("AT5G08330", "CHE", "core_clock"),
    ("AT3G22380", "TIC", "core_clock"),
    # Classic Clock Outputs & Photoreceptors
    ("AT1G29920", "CAB2 / LHCB1.1", "clock_output"),
    ("AT2G21660", "CCR2 / GRP7", "clock_output"),
    ("AT1G20620", "CAT3", "clock_output"),
    ("AT1G68050", "FKF1", "clock_output"),
    ("AT5G57360", "ZTL", "clock_output"),
    ("AT5G64170", "LNK1", "clock_output"),
]


def get_chunk_id(agi):
    """Deterministic shard key matching JS implementation."""
    if len(agi) >= 6:
        half = "a" if agi[5] < "5" else "b"
        return f"{agi[:5]}{half}"
    return "other"


def encode_int16_b64(arr):
    """Quantize float array x100 into little-endian Int16 Base64 string."""
    q = np.clip(np.round(arr * 100.0), -32767.0, 32767.0).astype("<i2")
    return base64.b64encode(q.tobytes()).decode("ascii")


def load_annotations():
    """Load genome-wide TAIR annotations with fallback to XAI cache and curated aliases."""
    ann = {}
    xai_ann_path = os.path.join(DATA_OUT_DIR, "xai_gene_annotations.json")
    all_ann_path = os.path.join(DATA_OUT_DIR, "all_arabidopsis_gene_annotations.json")

    if os.path.exists(xai_ann_path):
        with open(xai_ann_path) as f:
            for k, v in json.load(f).items():
                ann[k] = {"symbol": v.get("symbol", k), "name": v.get("name", ""), "alias": []}

    if os.path.exists(all_ann_path):
        with open(all_ann_path) as f:
            for k, v in json.load(f).items():
                alias = v.get("alias", [])
                if isinstance(alias, str):
                    alias = [alias]
                ann[k] = {"symbol": v.get("symbol", k), "name": v.get("name", ""), "alias": alias}

    for agi, (sym, extra_aliases) in CURATED_ALIASES.items():
        cur = ann.get(agi, {"symbol": sym, "name": "", "alias": []})
        merged_aliases = []
        for a in list(extra_aliases) + ([cur["symbol"]] if cur["symbol"] and cur["symbol"] != sym else []) + list(cur.get("alias", [])):
            a_str = str(a).strip()
            if a_str and a_str != sym and a_str != agi and a_str not in merged_aliases:
                merged_aliases.append(a_str)
        ann[agi] = {"symbol": sym, "name": cur.get("name", ""), "alias": merged_aliases[:6]}
    return ann


def compute_welch_bh_deg(expr_df, cond_map):
    """Compute log2FC and Benjamini-Hochberg FDR for studies without limma-voom table."""
    cpm = expr_df.div(expr_df.sum(axis=0), axis=1) * 1e6
    log2_cpm = np.log2(cpm + 1.0)
    f_cols = [c for c in log2_cpm.columns if cond_map.get(c) == "flight"]
    g_cols = [c for c in log2_cpm.columns if cond_map.get(c) == "ground_control"]
    f_mat = log2_cpm[f_cols].values
    g_mat = log2_cpm[g_cols].values
    logfc = np.mean(f_mat, axis=1) - np.mean(g_mat, axis=1)
    _, pvals = stats.ttest_ind(f_mat, g_mat, axis=1, equal_var=False, nan_policy="omit")
    pvals = np.where(np.isnan(pvals), 1.0, pvals)
    order = np.argsort(pvals)
    m = len(pvals)
    fdr = np.minimum.accumulate((pvals[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    adj_p = np.empty_like(fdr)
    adj_p[order] = np.clip(fdr, 0.0, 1.0)
    return pd.DataFrame({"logFC": logfc, "adj.P.Val": adj_p}, index=log2_cpm.index)


def main():
    print("=" * 70)
    print("BUILDING GENOME-WIDE ARABIDOPSIS GENE SEARCH INDEX & SHARDED CHUNKS")
    print("=" * 70)

    os.makedirs(DASHBOARD_DIR, exist_ok=True)
    os.makedirs(CHUNKS_DIR, exist_ok=True)
    # Remove any stale chunk files
    for fname in os.listdir(CHUNKS_DIR):
        if fname.endswith(".js"):
            os.remove(os.path.join(CHUNKS_DIR, fname))

    # 1. Load ChronoGauge training time-course matrix (26,052 genes x 56 samples)
    X_train = pd.read_csv(os.path.join(CG_DATA, "expression_matrices", "x_training.csv"), index_col=0)
    y_train = pd.read_csv(os.path.join(CG_DATA, "targets", "target_training.csv"))
    train_ct = (y_train["Sampling time (CT/ZT)"].values % 24.0).astype(np.float64)
    train_genes = X_train.index.astype(str)
    n_genes = len(train_genes)
    print(f"Loaded training matrix: {n_genes} genes x {X_train.shape[1]} samples")

    # StandardScaler stats for raw CG z-score reconstruction
    scaler = StandardScaler().fit(X_train.T)
    train_raw_mean = scaler.mean_
    train_raw_std = scaler.scale_

    # Log2(CPM+1) circadian oscillation standardization + vectorized 24h cosinor fit
    L_train = np.log2(X_train.values.astype(np.float64) + 1.0)
    train_l_mean = np.mean(L_train, axis=1)
    train_l_std = np.std(L_train, axis=1, ddof=1)
    train_l_std = np.where(train_l_std < 1e-6, 1.0, train_l_std)
    Z_train = (L_train - train_l_mean[:, None]) / train_l_std[:, None]

    theta = 2.0 * np.pi * train_ct / 24.0
    X_design = np.column_stack([np.ones_like(theta), np.cos(theta), np.sin(theta)])
    betas, _, _, _ = np.linalg.lstsq(X_design, Z_train.T, rcond=None)  # (3, n_genes)
    b0 = betas[0]
    bc = betas[1]
    bs = betas[2]
    pred_Z = X_design @ betas  # (56, n_genes)
    resid = Z_train.T - pred_Z
    resid_sd = np.std(resid, axis=0, ddof=3)
    cosinor_acrophase = (np.arctan2(bs, bc) * 12.0 / np.pi) % 24.0

    # 2. Load annotations, MetaCycle stats, SFS reporter weights, and counterfactual shifts
    ann = load_annotations()
    m2d = pd.read_csv(os.path.join(CG_DATA, "sfs_input", "meta2d_romanowski.csv")).set_index("CycID")
    t4 = pd.read_csv(os.path.join(TABLES_DIR, "tableS4_xai_reporter_genes.csv")).set_index("gene")
    cf_df = pd.read_csv(os.path.join(DATA_OUT_DIR, "xai_counterfactual_attribution.csv"))
    cf_lookup = {
        (str(r["gene"]), str(r["osd_id"])): round(float(r["delta_shift_minutes"]), 2)
        for _, r in cf_df.iterrows()
    }

    # 3. Load 5 spaceflight cohorts aligned to train_genes
    metadata = pd.read_csv(os.path.join(TABLES_DIR, "tableS1_sample_metadata.csv"))
    cached_preds = pd.read_csv(os.path.join(DATA_OUT_DIR, "all_predictions.csv"))

    sample_meta_list = []
    study_log2_blocks = []
    study_present_masks = []
    study_deg_tables = {}

    for osd_id in KEY_STUDIES:
        expr = load_study_expression(osd_id, train_genes)
        s_meta = metadata[metadata["osd_id"] == osd_id].drop_duplicates(subset=["sample_name"])
        s_preds = cached_preds[cached_preds["osd_id"] == osd_id].drop_duplicates(subset=["sample_name"])
        merged_s = s_preds.merge(
            s_meta[["sample_name", "condition", "tissue", "light_regime"]],
            on="sample_name",
            how="inner",
        )
        merged_s = merged_s[merged_s["condition"].isin(["flight", "ground_control"])]
        valid_samples = [s for s in merged_s["sample_name"] if s in expr.columns]
        merged_s = merged_s.set_index("sample_name").loc[valid_samples]
        expr = expr[valid_samples]

        # Library sums for CPM <-> raw_scale conversion
        col_sums = expr.sum(axis=0).values.astype(np.float64)
        cpm = expr.div(col_sums, axis=1) * 1e6
        raw_scales = np.ones_like(col_sums) if osd_id == "OSD-522" else (col_sums / 1e6)

        present = train_genes.isin(cpm.index)
        cpm_aln = cpm.reindex(train_genes).fillna(0.0).values.astype(np.float64)
        log2_aln = np.log2(cpm_aln + 1.0)
        study_log2_blocks.append(log2_aln)
        study_present_masks.append(present)

        cond_map = merged_s["condition"].to_dict()
        deg_path = os.path.join(DATA_OUT_DIR, "deg_results", f"{osd_id}_deg.csv")
        if os.path.exists(deg_path):
            deg = pd.read_csv(deg_path).drop_duplicates(subset=["TAIR"]).set_index("TAIR")[["logFC", "adj.P.Val"]]
        else:
            deg = compute_welch_bh_deg(expr, cond_map)
        study_deg_tables[osd_id] = deg

        for s_idx, s_name in enumerate(valid_samples):
            sample_meta_list.append({
                "osd_id": osd_id,
                "sample_name": str(s_name),
                "condition": str(merged_s.loc[s_name, "condition"]),
                "tissue": str(merged_s.loc[s_name, "tissue"]),
                "light_regime": str(merged_s.loc[s_name, "light_regime"]),
                "predicted_CT": round(float(merged_s.loc[s_name, "predicted_CT"]), 3),
                "circular_variance": round(float(merged_s.loc[s_name, "circular_variance"]), 4),
                "raw_scale": round(float(raw_scales[s_idx]), 6),
            })
        print(f"  Aligned {osd_id}: {len(valid_samples)} samples ({int(present.sum())}/{n_genes} genes present)")

    all_log2_mat = np.hstack(study_log2_blocks)  # (26052, 132)
    study_col_slices = []
    offset = 0
    for blk in study_log2_blocks:
        study_col_slices.append((offset, offset + blk.shape[1]))
        offset += blk.shape[1]

    # Pre-quantize Z_train (26052, 56) and log2_cpm (26052, 132) using vectorized Int16
    z_q = np.clip(np.round(Z_train * 100.0), -32767.0, 32767.0).astype("<i2")
    l_q = np.clip(np.round(all_log2_mat * 100.0), -32767.0, 32767.0).astype("<i2")
    for s_idx, (c_start, c_end) in enumerate(study_col_slices):
        missing_mask = ~study_present_masks[s_idx]
        l_q[missing_mask, c_start:c_end] = np.int16(-32768)

    # Pre-align DEG stats across all 26,052 genes for fast O(1) dictionary assembly
    deg_aligned = {}
    for osd_id in KEY_STUDIES:
        d_sub = study_deg_tables[osd_id].reindex(train_genes)
        deg_aligned[osd_id] = (
            d_sub["logFC"].values.astype(np.float64),
            d_sub["adj.P.Val"].values.astype(np.float64),
        )

    demo_cat_map = {g: cat for g, _, cat in DEMO_GENES}
    demo_label_map = {g: lbl for g, lbl, _ in DEMO_GENES}

    # 4. Build search index entries and group gene records into sharded chunks
    search_index = []
    chunk_records = {}
    demo_preload = {}

    m2d_phase_s = m2d["meta2d_phase"].reindex(train_genes).values
    m2d_q_s = m2d["meta2d_BH.Q"].reindex(train_genes).values
    n_mod_s = t4["n_models"].reindex(train_genes).fillna(0).astype(int).values

    for idx, agi in enumerate(train_genes):
        info = ann.get(agi, {})
        sym = str(info.get("symbol", agi) or agi)
        if sym == agi:
            sym_field = ""
        else:
            sym_field = sym
        aliases = [a for a in info.get("alias", []) if a and a != sym and a != agi]
        alias_field = ",".join(aliases[:5])
        desc = str(info.get("name", "") or "").strip()
        if len(desc) > 75:
            desc = desc[:72] + "..."

        n_mod = int(n_mod_s[idx])
        phi = m2d_phase_s[idx]
        qval = m2d_q_s[idx]
        phase_val = round(float(phi), 2) if np.isfinite(phi) else round(float(cosinor_acrophase[idx]), 2)
        q_val = float(f"{qval:.2e}") if np.isfinite(qval) else None
        dcat = demo_cat_map.get(agi, "")

        search_index.append([agi, sym_field, alias_field, desc, n_mod, phase_val, q_val, dcat])

        d_list = []
        for osd_id in KEY_STUDIES:
            lfc_arr, fdr_arr = deg_aligned[osd_id]
            lfc = lfc_arr[idx]
            fdr = fdr_arr[idx]
            cf = cf_lookup.get((agi, osd_id))
            d_list.append([
                round(float(lfc), 3) if np.isfinite(lfc) else None,
                float(f"{fdr:.2e}") if np.isfinite(fdr) else None,
                cf,
            ])

        rec = {
            "c": [
                round(float(b0[idx]), 4),
                round(float(bc[idx]), 4),
                round(float(bs[idx]), 4),
                round(float(resid_sd[idx]), 4),
                round(float(train_l_std[idx]), 4),
                round(float(train_raw_mean[idx]), 3),
                round(float(train_raw_std[idx]), 3),
            ],
            "z": base64.b64encode(z_q[idx].tobytes()).decode("ascii"),
            "l": base64.b64encode(l_q[idx].tobytes()).decode("ascii"),
            "d": d_list,
        }

        cid = get_chunk_id(agi)
        chunk_records.setdefault(cid, {})[agi] = rec
        if agi in demo_cat_map:
            demo_preload.setdefault(cid, {})[agi] = rec

    # 5. Write chunk files
    total_chunk_bytes = 0
    for cid, records in sorted(chunk_records.items()):
        cpath = os.path.join(CHUNKS_DIR, f"{cid}.js")
        js = f'window.__registerGeneChunk("{cid}",' + json.dumps(records, separators=(",", ":")) + ");\n"
        with open(cpath, "w") as f:
            f.write(js)
        total_chunk_bytes += os.path.getsize(cpath)

    # 6. Write compact gene_index.js with metadata, 26,052-gene search index, and demo preloads
    demos_meta = []
    for agi, label, cat in DEMO_GENES:
        idx = train_genes.get_loc(agi)
        qval = m2d_q_s[idx]
        phi = m2d_phase_s[idx]
        demos_meta.append({
            "gene": agi,
            "label": label,
            "category": cat,
            "n_models": int(n_mod_s[idx]),
            "acrophase_h": round(float(phi), 2) if np.isfinite(phi) else round(float(cosinor_acrophase[idx]), 2),
            "meta2d_q": float(f"{qval:.2e}") if np.isfinite(qval) else None,
        })

    meta_obj = {
        "train_ct": [round(float(t), 2) for t in train_ct],
        "study_order": KEY_STUDIES,
        "samples": sample_meta_list,
        "demos": demos_meta,
    }

    index_lines = [
        "// Auto-generated genome-wide Arabidopsis gene search index & demo preload",
        "window.__GENE_CHUNKS = window.__GENE_CHUNKS || {};",
        "window.__registerGeneChunk = function(cid, obj) {",
        "  window.__GENE_CHUNKS[cid] = Object.assign(window.__GENE_CHUNKS[cid] || {}, obj);",
        "};",
        "window.GENE_DB_META = " + json.dumps(meta_obj, separators=(",", ":")) + ";",
        "window.GENE_SEARCH_INDEX = " + json.dumps(search_index, separators=(",", ":")) + ";",
    ]
    for cid, records in sorted(demo_preload.items()):
        index_lines.append(
            f'window.__registerGeneChunk("{cid}",' + json.dumps(records, separators=(",", ":")) + ");"
        )

    index_path = os.path.join(DASHBOARD_DIR, "gene_index.js")
    with open(index_path, "w") as f:
        f.write("\n".join(index_lines) + "\n")

    index_bytes = os.path.getsize(index_path)
    print(f"\nGenerated genome-wide search DB:")
    print(f"  - dashboard/gene_index.js: {index_bytes:,} bytes ({len(search_index)} genes, {len(demos_meta)} preloaded demo genes)")
    print(f"  - dashboard/gene_chunks/: {len(chunk_records)} shards, total {total_chunk_bytes:,} bytes ({total_chunk_bytes/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
