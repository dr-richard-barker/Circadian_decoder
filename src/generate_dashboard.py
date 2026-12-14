"""
Generate a self-contained interactive Plotly dashboard for GitHub Pages.
Produces static HTML + data.js + local plotly.min.js that can be deployed
to GitHub Pages (docs/ folder convention) with no server-side processing.

Dashboard views:
  1. Circadian phase overview (predicted CT vs circular variance, colored by condition)
  2. Phase shift forest plot (per-study with CIs and pooled estimate)
  3. Circadian fingerprint (circular variance by condition + study)
  4. Clock gene expression heatmap (11 core clock genes)
  5. t-SNE trajectory (from trajectory analysis)
"""
import os
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import requests

src_dir = os.path.dirname(os.path.abspath(__file__))

if os.path.exists("/mnt/results"):
    RESULTS_DIR = "/mnt/results"
elif os.path.exists("/results"):
    RESULTS_DIR = "/results"
else:
    RESULTS_DIR = os.path.abspath(os.path.join(src_dir, ".."))

DATA_OUT_DIR = os.path.join(RESULTS_DIR, "data")

if os.path.exists("/workspace/spaceflight-circadian-decoder/docs"):
    DOCS_DIR = "/workspace/spaceflight-circadian-decoder/docs"
else:
    DOCS_DIR = os.path.abspath(os.path.join(src_dir, "..", "dashboard"))

if os.path.exists("/workspace/genelab_data"):
    DATA_DIR = "/workspace/genelab_data"
else:
    DATA_DIR = os.path.abspath(os.path.join(src_dir, "..", "genelab_data"))

os.makedirs(DOCS_DIR, exist_ok=True)

# Phylo color palette
PHYLO_COLORS = {
    'blue': '#0279EE', 'orange': '#FF9400', 'green': '#75A025',
    'pink': '#FD9BED', 'yellow': '#E9ED4C', 'black': '#000000',
    'cream': '#ECE9E2', 'white': '#FAF9F3',
}


def download_plotly_js():
    """Download plotly.min.js for local hosting (no CDN dependency)."""
    js_path = os.path.join(DOCS_DIR, 'plotly.min.js')
    if os.path.exists(js_path) and os.path.getsize(js_path) > 1000000:
        print("  plotly.min.js already exists")
        return
    print("  Downloading plotly.min.js...")
    try:
        r = requests.get('https://cdn.plot.ly/plotly-2.35.2.min.js', timeout=60)
        if r.status_code == 200:
            with open(js_path, 'w') as f:
                f.write(r.text)
            print(f"  Downloaded plotly.min.js ({len(r.text):,} chars)")
        else:
            print(f"  HTTP {r.status_code}, will use CDN fallback")
    except Exception as e:
        print(f"  Download failed: {e}, will use CDN fallback")


def prepare_data():
    """Load and prepare all data for the dashboard."""
    print("Loading data...")

    # Predictions
    predictions = pd.read_csv(os.path.join(DATA_OUT_DIR, 'all_predictions.csv'))
    metadata_path = os.path.join(DATA_DIR, 'harmonized_metadata.csv')
    if not os.path.exists(metadata_path):
        metadata_path = os.path.join(RESULTS_DIR, 'tables', 'tableS1_sample_metadata.csv')
    metadata = pd.read_csv(metadata_path)

    # Merge predictions with metadata
    merged = predictions.merge(
        metadata[['sample_name', 'osd_id', 'condition', 'tissue', 'light_regime',
                  'ecotype', 'hardware']],
        on=['sample_name', 'osd_id'], how='left'
    )

    # Per-study results
    per_study = pd.read_csv(os.path.join(DATA_OUT_DIR, 'per_study_results.csv'))

    # Meta-analysis results
    with open(os.path.join(DATA_OUT_DIR, 'meta_analysis_results.json')) as f:
        meta_results = json.load(f)

    # Clock gene expression
    clock_expr = pd.read_csv(os.path.join(DATA_OUT_DIR, 'clock_gene_expression.csv'))

    # Trajectory analysis
    trajectory = None
    traj_path = os.path.join(DATA_OUT_DIR, 'trajectory_analysis.csv')
    if os.path.exists(traj_path):
        trajectory = pd.read_csv(traj_path)

    # t-SNE results (recompute from model predictions for the dashboard)
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    model_preds = pd.read_csv(os.path.join(DATA_OUT_DIR, 'all_model_predictions.csv'))
    feature_cols = [c for c in model_preds.columns if c not in ['sample_name', 'osd_id']]
    X = model_preds[feature_cols].fillna(12).values
    X_scaled = StandardScaler().fit_transform(X)
    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)
    tsne_results = tsne.fit_transform(X_scaled)

    tsne_df = model_preds[['sample_name', 'osd_id']].copy()
    tsne_df['tSNE1'] = tsne_results[:, 0]
    tsne_df['tSNE2'] = tsne_results[:, 1]
    tsne_df = tsne_df.merge(
        metadata[['sample_name', 'osd_id', 'condition', 'tissue']],
        on=['sample_name', 'osd_id'], how='left'
    )
    tsne_df = tsne_df.merge(predictions[['sample_name', 'osd_id', 'predicted_CT']],
                            on=['sample_name', 'osd_id'], how='left')

    return merged, per_study, meta_results, clock_expr, trajectory, tsne_df, prepare_xai_data()


def prepare_xai_data():
    """Load Explainable AI reporter oscillations, attributions, and sample expression."""
    t4_path = os.path.join(RESULTS_DIR, 'tables', 'tableS4_xai_reporter_genes.csv')
    osc_path = os.path.join(DATA_OUT_DIR, 'xai_reporter_oscillations.csv')
    pts_path = os.path.join(DATA_OUT_DIR, 'xai_reporter_training_points.csv')
    fe_path = os.path.join(DATA_OUT_DIR, 'xai_flight_reporter_expression.csv')
    cf_path = os.path.join(DATA_OUT_DIR, 'xai_counterfactual_attribution.csv')

    if not all(os.path.exists(p) for p in [t4_path, osc_path, pts_path, fe_path, cf_path]):
        return {'reporters': [], 'curves': {}, 'samples': []}

    t4 = pd.read_csv(t4_path)
    osc = pd.read_csv(osc_path)
    pts = pd.read_csv(pts_path)
    fe = pd.read_csv(fe_path)
    cf = pd.read_csv(cf_path)

    fig7_priority = ['AT4G38960', 'AT1G06040', 'AT4G26130', 'AT5G06690', 'AT2G18230', 'AT1G37130']
    panel_genes = list(osc['gene'].unique())
    t4_panel = t4[t4['gene'].isin(panel_genes)].copy()
    t4_panel['priority'] = t4_panel['gene'].apply(lambda g: fig7_priority.index(g) if g in fig7_priority else 999)
    t4_panel = t4_panel.sort_values(['priority', 'n_models', 'delta_mae_min'], ascending=[True, False, False])

    reporters = []
    for _, r in t4_panel.iterrows():
        reporters.append({
            'gene': str(r['gene']),
            'symbol': str(r['symbol']),
            'description': str(r['description']) if pd.notna(r['description']) else '',
            'n_models': int(r['n_models']),
            'phase_bin': float(r['phase_bin']) if pd.notna(r['phase_bin']) else None,
            'acrophase_h': round(float(r['meta2d_phase']), 2) if pd.notna(r['meta2d_phase']) else None,
            'delta_mae_min': round(float(r['delta_mae_min']), 2) if pd.notna(r['delta_mae_min']) else 0.0,
        })

    curves = {}
    for g in panel_genes:
        go_df = osc[osc['gene'] == g].sort_values('ct_grid')
        gp_df = pts[pts['gene'] == g]
        curves[g] = {
            'ct': [round(float(v), 2) for v in go_df['ct_grid']],
            'z_cos': [round(float(v), 3) for v in go_df['z_cosinor']],
            'z_upper': [round(float(v), 3) for v in go_df['z_upper']],
            'z_lower': [round(float(v), 3) for v in go_df['z_lower']],
            'pts_ct': [round(float(v), 2) for v in gp_df['ct_mod24']],
            'pts_z': [round(float(v), 3) for v in gp_df['z_train']],
        }

    fe_merged = fe.merge(
        cf[['osd_id', 'gene', 'delta_shift_minutes']],
        on=['osd_id', 'gene'],
        how='left'
    )
    samples = []
    for _, r in fe_merged.iterrows():
        samples.append({
            'osd_id': str(r['osd_id']),
            'sample_name': str(r['sample_name']),
            'condition': str(r['condition']),
            'tissue': str(r['tissue']),
            'light_regime': str(r['light_regime']),
            'predicted_CT': round(float(r['predicted_CT']), 3),
            'circular_variance': round(float(r['circular_variance']), 4),
            'gene': str(r['gene']),
            'z_anchored': round(float(r['z_anchored']), 3),
            'cg_zscore': round(float(r['cg_zscore']), 3),
            'log2_cpm': round(float(r['log2_cpm']), 3),
            'logFC': round(float(r['logFC']), 3) if pd.notna(r['logFC']) else 0.0,
            'adj_p_val': float(r['adj_p_val']) if pd.notna(r['adj_p_val']) else 1.0,
            'delta_shift_min': round(float(r['delta_shift_minutes']), 2) if pd.notna(r['delta_shift_minutes']) else 0.0,
        })

    return {'reporters': reporters, 'curves': curves, 'samples': samples}


def create_dashboard_data_js(merged, per_study, meta_results, clock_expr, trajectory, tsne_df, xai_data):
    """Create data.js with all data embedded as JSON."""
    print("Creating data.js...")

    # Prepare scatter data for phase overview
    scatter_data = []
    for _, row in merged.iterrows():
        scatter_data.append({
            'sample_name': str(row['sample_name']),
            'osd_id': str(row['osd_id']),
            'condition': str(row.get('condition', '')),
            'tissue': str(row.get('tissue', '')),
            'light_regime': str(row.get('light_regime', '')),
            'ecotype': str(row.get('ecotype', '')),
            'predicted_CT': float(row['predicted_CT']) if pd.notna(row['predicted_CT']) else None,
            'circular_variance': float(row['circular_variance']) if pd.notna(row['circular_variance']) else None,
        })

    # Prepare forest plot data
    forest_data = []
    for _, row in per_study.iterrows():
        forest_data.append({
            'osd_id': str(row['osd_id']),
            'n_flight': int(row['n_flight']) if pd.notna(row['n_flight']) else 0,
            'n_ground': int(row['n_ground']) if pd.notna(row['n_ground']) else 0,
            'phase_shift': float(row['phase_shift_hours']) if pd.notna(row['phase_shift_hours']) else None,
            'ci_lower': float(row['phase_shift_ci_lower']) if pd.notna(row['phase_shift_ci_lower']) else None,
            'ci_upper': float(row['phase_shift_ci_upper']) if pd.notna(row['phase_shift_ci_upper']) else None,
            'p_value': float(row['p_value']) if pd.notna(row['p_value']) else None,
            'tissue': str(row.get('tissue', '')),
            'light_regime': str(row.get('light_regime', '')),
            'included': bool(row.get('included_in_meta', False)),
        })

    # Pooled effect
    pooled = meta_results.get('overall', {}).get('overall', {})

    # Prepare clock gene heatmap data (subset for performance)
    # Get unique genes and a subset of samples
    clock_genes = sorted(clock_expr['gene_name'].dropna().unique())
    # Sample subset: take up to 200 samples, balanced flight/ground
    clock_samples = clock_expr[['sample_name', 'osd_id']].drop_duplicates()
    # Merge with condition
    meta_cond = merged[['sample_name', 'osd_id', 'condition']].drop_duplicates()
    clock_samples = clock_samples.merge(meta_cond, on=['sample_name', 'osd_id'], how='left')
    flight_samples = clock_samples[clock_samples['condition'] == 'flight']['sample_name'].tolist()
    ground_samples = clock_samples[clock_samples['condition'] == 'ground_control']['sample_name'].tolist()
    # Take up to 100 each
    selected_samples = flight_samples[:100] + ground_samples[:100]

    clock_pivot = clock_expr[clock_expr['sample_name'].isin(selected_samples)].pivot_table(
        index='gene_name', columns='sample_name', values='expression'
    )
    # Sort: ground first, then flight
    sample_conditions = clock_samples.set_index('sample_name')['condition'].to_dict()
    sorted_samples = sorted(selected_samples, key=lambda s: (sample_conditions.get(s, ''), s))
    clock_pivot = clock_pivot[sorted_samples]

    heatmap_z = clock_pivot.values.tolist()
    heatmap_x = sorted_samples
    heatmap_y = list(clock_pivot.index)

    # Prepare t-SNE data
    tsne_data = []
    for _, row in tsne_df.iterrows():
        tsne_data.append({
            'sample_name': str(row['sample_name']),
            'osd_id': str(row['osd_id']),
            'condition': str(row.get('condition', '')),
            'tissue': str(row.get('tissue', '')),
            'tSNE1': float(row['tSNE1']),
            'tSNE2': float(row['tSNE2']),
            'predicted_CT': float(row['predicted_CT']) if pd.notna(row['predicted_CT']) else None,
        })

    # Trajectory analysis data
    traj_data = []
    if trajectory is not None:
        for _, row in trajectory.iterrows():
            traj_data.append({
                'osd_id': str(row['osd_id']),
                'tsne_centroid_distance': float(row['tsne_centroid_distance']),
                'phase_shift': float(row['phase_shift_hours']) if pd.notna(row['phase_shift_hours']) else None,
                'p_value': float(row['p_value']) if pd.notna(row['p_value']) else None,
            })

    # Studies list for dropdowns
    studies = sorted(merged['osd_id'].unique().tolist())
    tissues = sorted([t for t in merged['tissue'].dropna().unique().tolist() if t])
    light_regimes = sorted([l for l in merged['light_regime'].dropna().unique().tolist() if l])

    # Load ABAI QC report if available
    abai_qc_path = os.path.join(RESULTS_DIR, 'data', 'abai_qc_report.json')
    abai_qc_data = {}
    if os.path.exists(abai_qc_path):
        try:
            with open(abai_qc_path) as f:
                abai_qc_data = json.load(f)
        except Exception as e:
            print(f"  Warning loading ABAI QC report: {e}")

    data_obj = {
        'scatter': scatter_data,
        'forest': forest_data,
        'pooled': {
            'effect': float(pooled.get('POOLED_EFFECT', 0)),
            'ci_lower': float(pooled.get('CI_LOWER', 0)),
            'ci_upper': float(pooled.get('CI_UPPER', 0)),
            'p_value': float(pooled.get('P_VALUE', 1)),
            'i2': float(pooled.get('I2', 0)),
            'n_studies': int(pooled.get('N_STUDIES', 0)),
        },
        'heatmap': {
            'z': heatmap_z,
            'x': heatmap_x,
            'y': heatmap_y,
            'sample_conditions': {s: sample_conditions.get(s, '') for s in heatmap_x},
        },
        'tsne': tsne_data,
        'trajectory': traj_data,
        'studies': studies,
        'tissues': tissues,
        'light_regimes': light_regimes,
        'abai_qc': abai_qc_data,
        'xai': xai_data,
    }

    # Write data.js
    js_content = "// Auto-generated dashboard data for Spaceflight Circadian Decoder\n"
    js_content += "// Generated from NASA GeneLab Arabidopsis transcriptomics analysis\n\n"
    js_content += "const DASHBOARD_DATA = " + json.dumps(data_obj, separators=(',', ':')) + ";\n"

    data_path = os.path.join(DOCS_DIR, 'data.js')
    with open(data_path, 'w') as f:
        f.write(js_content)
    print(f"  Saved data.js ({len(js_content):,} chars)")


def create_index_html():
    """Create the main dashboard HTML file."""
    print("Creating index.html...")

    html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Spaceflight Circadian Decoder - Interactive Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
    <script>window.Plotly || document.write('<script src="plotly.min.js"><\/script>')</script>
    <script src="data.js"></script>
    <script src="gene_index.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: #FAF9F3;
            color: #000000;
            padding: 20px;
        }
        h1 {
            color: #0279EE;
            font-size: 24px;
            margin-bottom: 5px;
        }
        .subtitle {
            color: #666;
            font-size: 14px;
            margin-bottom: 20px;
        }
        .controls {
            background: #ECE9E2;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
            display: flex;
            gap: 15px;
            flex-wrap: wrap;
            align-items: center;
        }
        .controls label {
            font-size: 13px;
            font-weight: 600;
            color: #333;
        }
        .controls select {
            padding: 6px 12px;
            border: 1px solid #ccc;
            border-radius: 4px;
            font-size: 13px;
            background: white;
        }
        .tab-bar {
            display: flex;
            gap: 5px;
            margin-bottom: 15px;
            flex-wrap: wrap;
        }
        .tab {
            padding: 10px 20px;
            background: #ECE9E2;
            border: none;
            border-radius: 8px 8px 0 0;
            cursor: pointer;
            font-size: 14px;
            font-weight: 600;
            color: #666;
            transition: all 0.2s;
        }
        .tab.active {
            background: #0279EE;
            color: white;
        }
        .tab:hover:not(.active) {
            background: #ddd;
        }
        .panel {
            display: none;
            background: white;
            border-radius: 0 8px 8px 8px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        .panel.active { display: block; }
        .plot-container { width: 100%; }
        .stats-box {
            background: #ECE9E2;
            padding: 15px;
            border-radius: 8px;
            margin-top: 15px;
            font-size: 13px;
        }
        .stats-box strong { color: #0279EE; }
        .footer {
            margin-top: 30px;
            padding-top: 15px;
            border-top: 1px solid #ddd;
            font-size: 12px;
            color: #999;
        }
        #plot-phase, #plot-forest, #plot-fingerprint, #plot-clock, #plot-tsne, #plot-xai {
            width: 100%;
        }
        .search-wrap { position: relative; min-width: 310px; flex: 1; max-width: 520px; }
        .search-input {
            width: 100%; padding: 8px 12px; border: 1px solid #bbb; border-radius: 6px;
            font-size: 13px; background: white; color: #111;
        }
        .search-dropdown {
            position: absolute; top: 100%; left: 0; right: 0; z-index: 999;
            background: white; border: 1px solid #bbb; border-top: none; border-radius: 0 0 6px 6px;
            max-height: 300px; overflow-y: auto; box-shadow: 0 6px 18px rgba(0,0,0,0.15); display: none;
        }
        .search-item { padding: 8px 12px; cursor: pointer; border-bottom: 1px solid #eee; font-size: 12.5px; }
        .search-item:hover, .search-item.active { background: #EBF4FF; }
        .search-badge {
            display: inline-block; padding: 1px 6px; border-radius: 10px; font-size: 10.5px;
            font-weight: 600; margin-left: 6px; background: #ECE9E2; color: #333;
        }
        .demo-bar { margin-bottom: 14px; padding: 12px; background: #F5F3EE; border-radius: 8px; }
        .demo-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 6px; }
        .demo-row:last-child { margin-bottom: 0; }
        .demo-cat { font-size: 11px; font-weight: 700; color: #555; text-transform: uppercase; min-width: 135px; }
        .demo-pill {
            padding: 4px 10px; border: 1px solid #ccc; border-radius: 14px; background: white;
            font-size: 12px; font-weight: 600; color: #333; cursor: pointer; transition: all 0.15s;
        }
        .demo-pill:hover { border-color: #0279EE; color: #0279EE; }
        .demo-pill.active { background: #0279EE; color: white; border-color: #0279EE; }
    </style>
</head>
<body>
    <h1>Spaceflight Circadian Decoder</h1>
    <p class="subtitle">Interactive exploration of circadian clock phase disruption in spaceflight-grown <em>Arabidopsis thaliana</em></p>

    <div class="tab-bar">
        <button class="tab active" onclick="showTab('phase', this)">Phase Overview</button>
        <button class="tab" onclick="showTab('forest', this)">Forest Plot</button>
        <button class="tab" onclick="showTab('fingerprint', this)">Circadian Fingerprint</button>
        <button class="tab" onclick="showTab('clock', this)">Clock Genes</button>
        <button class="tab" onclick="showTab('tsne', this)">t-SNE Trajectory</button>
        <button class="tab" onclick="showTab('xai', this)">Gene Search &amp; XAI</button>
    </div>

    <!-- Phase Overview Panel -->
    <div id="panel-phase" class="panel active">
        <div class="controls">
            <label>Study:</label>
            <select id="filter-study" onchange="updatePhasePlot()">
                <option value="">All studies</option>
            </select>
            <label>Tissue:</label>
            <select id="filter-tissue" onchange="updatePhasePlot()">
                <option value="">All tissues</option>
            </select>
            <label>Light regime:</label>
            <select id="filter-light" onchange="updatePhasePlot()">
                <option value="">All regimes</option>
            </select>
        </div>
        <div id="plot-phase" class="plot-container"></div>
        <div class="stats-box" id="phase-stats"></div>
    </div>

    <!-- Forest Plot Panel -->
    <div id="panel-forest" class="panel">
        <div id="plot-forest" class="plot-container"></div>
        <div class="stats-box" id="forest-stats"></div>
    </div>

    <!-- Fingerprint Panel -->
    <div id="panel-fingerprint" class="panel">
        <div id="plot-fingerprint" class="plot-container"></div>
    </div>

    <!-- Clock Genes Panel -->
    <div id="panel-clock" class="panel">
        <div id="plot-clock" class="plot-container"></div>
    </div>

    <!-- t-SNE Panel -->
    <div id="panel-tsne" class="panel">
        <div class="controls">
            <label>Color by:</label>
            <select id="tsne-colorby" onchange="updateTsnePlot()">
                <option value="condition">Condition</option>
                <option value="study">Study</option>
                <option value="ct">Predicted CT</option>
            </select>
        </div>
        <div id="plot-tsne" class="plot-container"></div>
    </div>

    <!-- Explainable AI & Genome-Wide Gene Search Panel -->
    <div id="panel-xai" class="panel">
        <div class="controls">
            <label>Search 26,052 Genes:</label>
            <div class="search-wrap">
                <input type="text" id="xai-search-input" class="search-input" placeholder="Search symbol, alias, AGI ID, or keyword (e.g. CCA1, CAB2, STO, AT2G46830)..." autocomplete="off">
                <div id="xai-search-results" class="search-dropdown"></div>
            </div>
            <label>Flight cohort:</label>
            <select id="xai-study" onchange="updateXaiPlot()">
                <option value="OSD-321">OSD-321 (Seedling, Dark)</option>
                <option value="OSD-193">OSD-193 (Root, Veggie)</option>
                <option value="OSD-281">OSD-281 (Root, Veggie)</option>
                <option value="OSD-38">OSD-38 (Seedling, Dark)</option>
                <option value="OSD-522">OSD-522 (Shoot, LD 4:2)</option>
                <option value="ALL">All 5 Key Spaceflight Cohorts</option>
            </select>
            <label>Y-axis scale:</label>
            <select id="xai-scale" onchange="updateXaiPlot()">
                <option value="z_anchored">Ground-Anchored Oscillation Z-score</option>
                <option value="cg_zscore">ChronoGauge Training Z-score</option>
                <option value="log2_cpm">log2(CPM + 1)</option>
            </select>
        </div>
        <div id="xai-demo-pills" class="demo-bar"></div>
        <div id="plot-xai" class="plot-container"></div>
        <div class="stats-box" id="xai-stats"></div>
    </div>

    <div class="footer">
        Data: NASA GeneLab (23 studies, 603 samples) | Model: ChronoGauge (100-model ensemble) |
        Analysis: Watson-Williams test + random-effects meta-analysis (metafor)
    </div>

    <script>
    // ============================================================
    // Tab switching
    // ============================================================
    function showTab(tabName, btnEl) {
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
        btnEl.classList.add('active');
        document.getElementById('panel-' + tabName).classList.add('active');

        // Trigger plot resize
        setTimeout(() => {
            if (tabName === 'phase') updatePhasePlot();
            if (tabName === 'forest') drawForestPlot();
            if (tabName === 'fingerprint') drawFingerprint();
            if (tabName === 'clock') drawClockHeatmap();
            if (tabName === 'tsne') updateTsnePlot();
            if (tabName === 'xai') updateXaiPlot();
        }, 50);
    }

    // ============================================================
    // Populate dropdowns
    // ============================================================
    (function initDropdowns() {
        const studySel = document.getElementById('filter-study');
        DASHBOARD_DATA.studies.forEach(s => {
            const opt = document.createElement('option');
            opt.value = s; opt.textContent = s;
            studySel.appendChild(opt);
        });
        const tissueSel = document.getElementById('filter-tissue');
        DASHBOARD_DATA.tissues.forEach(t => {
            const opt = document.createElement('option');
            opt.value = t; opt.textContent = t;
            tissueSel.appendChild(opt);
        });
        const lightSel = document.getElementById('filter-light');
        DASHBOARD_DATA.light_regimes.forEach(l => {
            const opt = document.createElement('option');
            opt.value = l; opt.textContent = l;
            lightSel.appendChild(opt);
        });
        initXaiGeneExplorer();
    })();

    // ============================================================
    // Panel 1: Phase Overview
    // ============================================================
    function updatePhasePlot() {
        const studyFilter = document.getElementById('filter-study').value;
        const tissueFilter = document.getElementById('filter-tissue').value;
        const lightFilter = document.getElementById('filter-light').value;

        let data = DASHBOARD_DATA.scatter.filter(d => {
            if (studyFilter && d.osd_id !== studyFilter) return false;
            if (tissueFilter && d.tissue !== tissueFilter) return false;
            if (lightFilter && d.light_regime !== lightFilter) return false;
            return d.predicted_CT !== null && d.circular_variance !== null;
        });

        const flight = data.filter(d => d.condition === 'flight');
        const ground = data.filter(d => d.condition === 'ground_control');

        const traces = [
            {
                x: ground.map(d => d.predicted_CT),
                y: ground.map(d => d.circular_variance),
                mode: 'markers', type: 'scatter',
                name: 'Ground control',
                marker: { color: '#0279EE', size: 8, opacity: 0.6,
                          line: { width: 0.5, color: 'white' } },
                text: ground.map(d => `${d.sample_name}<br>${d.osd_id}<br>${d.tissue}`),
                hoverinfo: 'text+x+y',
            },
            {
                x: flight.map(d => d.predicted_CT),
                y: flight.map(d => d.circular_variance),
                mode: 'markers', type: 'scatter',
                name: 'Spaceflight',
                marker: { color: '#FF9400', size: 8, opacity: 0.6,
                          line: { width: 0.5, color: 'white' } },
                text: flight.map(d => `${d.sample_name}<br>${d.osd_id}<br>${d.tissue}`),
                hoverinfo: 'text+x+y',
            }
        ];

        const layout = {
            xaxis: { title: 'Predicted circadian time (h)', range: [0, 24], dtick: 4 },
            yaxis: { title: 'Circular variance (1 - R)' },
            margin: { l: 60, r: 20, t: 30, b: 50 },
            legend: { x: 0.02, y: 0.98 },
            plot_bgcolor: '#FAF9F3',
            paper_bgcolor: 'white',
            height: 500,
        };

        Plotly.newPlot('plot-phase', traces, layout, { responsive: true });

        // Stats
        const nFlight = flight.length, nGround = ground.length;
        const meanVarF = nFlight > 0 ? (flight.reduce((s, d) => s + d.circular_variance, 0) / nFlight).toFixed(3) : 'N/A';
        const meanVarG = nGround > 0 ? (ground.reduce((s, d) => s + d.circular_variance, 0) / nGround).toFixed(3) : 'N/A';
        document.getElementById('phase-stats').innerHTML =
            `<strong>Samples:</strong> ${nGround} ground, ${nFlight} flight | ` +
            `<strong>Mean circular variance:</strong> Ground = ${meanVarG}, Flight = ${meanVarF}`;
    }

    // ============================================================
    // Panel 2: Forest Plot
    // ============================================================
    function drawForestPlot() {
        const included = DASHBOARD_DATA.forest.filter(d => d.included && d.phase_shift !== null);
        included.sort((a, b) => a.phase_shift - b.phase_shift);

        const pooled = DASHBOARD_DATA.pooled;
        const nStudies = included.length;

        const traces = [{
            x: included.map(d => d.phase_shift),
            y: included.map((d, i) => i),
            mode: 'markers', type: 'scatter',
            name: 'Phase shift',
            marker: {
                color: included.map(d => d.p_value < 0.05 ? '#FF9400' : '#0279EE'),
                size: 10, line: { width: 1, color: 'white' }
            },
            error_x: {
                type: 'data',
                symmetric: false,
                array: included.map(d => d.ci_upper - d.phase_shift),
                arrayminus: included.map(d => d.phase_shift - d.ci_lower),
                thickness: 1.5, width: 3,
            },
            text: included.map(d => `${d.osd_id}<br>n=${d.n_flight}F / ${d.n_ground}G<br>p=${d.p_value.toExponential(2)}<br>${d.tissue}, ${d.light_regime}`),
            hoverinfo: 'text',
        }];

        // Pooled estimate
        traces.push({
            x: [pooled.effect],
            y: [nStudies + 0.5],
            mode: 'markers', type: 'scatter',
            name: 'Pooled (REML)',
            marker: { color: '#75A025', size: 14, symbol: 'diamond' },
            error_x: {
                type: 'data', symmetric: false,
                array: [pooled.ci_upper - pooled.effect],
                arrayminus: [pooled.effect - pooled.ci_lower],
                thickness: 2, width: 5,
            },
            text: [`Pooled: ${pooled.effect.toFixed(3)}h (p=${pooled.p_value.toFixed(3)}, I2=${pooled.i2.toFixed(1)}%)`],
            hoverinfo: 'text',
        });

        // Zero line
        traces.push({
            x: [0, 0], y: [-0.5, nStudies + 1.5],
            mode: 'lines', type: 'scatter',
            name: 'No effect',
            line: { color: 'gray', dash: 'dash', width: 1 },
            showlegend: false,
        });

        const layout = {
            xaxis: { title: 'Phase shift (hours, flight - ground)' },
            yaxis: {
                tickvals: included.map((d, i) => i).concat([nStudies + 0.5]),
                ticktext: included.map(d => `${d.osd_id}`).concat(['Pooled']),
                autorange: 'reversed',
            },
            margin: { l: 120, r: 20, t: 30, b: 50 },
            legend: { x: 0.02, y: 0.98 },
            plot_bgcolor: '#FAF9F3',
            paper_bgcolor: 'white',
            height: 600,
        };

        Plotly.newPlot('plot-forest', traces, layout, { responsive: true });

        document.getElementById('forest-stats').innerHTML =
            `<strong>Pooled phase shift:</strong> ${pooled.effect.toFixed(3)}h ` +
            `(95% CI: ${pooled.ci_lower.toFixed(3)} to ${pooled.ci_upper.toFixed(3)}, ` +
            `p = ${pooled.p_value.toFixed(3)}, I2 = ${pooled.i2.toFixed(1)}%, k = ${pooled.n_studies} studies)`;
    }

    // ============================================================
    // Panel 3: Circadian Fingerprint
    // ============================================================
    function drawFingerprint() {
        const data = DASHBOARD_DATA.scatter.filter(d => d.circular_variance !== null);

        // Box plot: circular variance by condition
        const flight = data.filter(d => d.condition === 'flight').map(d => d.circular_variance);
        const ground = data.filter(d => d.condition === 'ground_control').map(d => d.circular_variance);

        const traces = [
            { y: ground, name: 'Ground control', type: 'box',
              marker: { color: '#0279EE' }, boxpoints: 'all', jitter: 0.3, pointpos: 0 },
            { y: flight, name: 'Spaceflight', type: 'box',
              marker: { color: '#FF9400' }, boxpoints: 'all', jitter: 0.3, pointpos: 0 },
        ];

        const layout = {
            yaxis: { title: 'Circular variance (1 - R)' },
            margin: { l: 60, r: 20, t: 30, b: 50 },
            plot_bgcolor: '#FAF9F3',
            paper_bgcolor: 'white',
            height: 500,
        };

        Plotly.newPlot('plot-fingerprint', traces, layout, { responsive: true });
    }

    // ============================================================
    // Panel 4: Clock Gene Heatmap
    // ============================================================
    function drawClockHeatmap() {
        const hm = DASHBOARD_DATA.heatmap;

        const traces = [{
            z: hm.z,
            x: hm.x.map(s => s.substring(0, 20)),
            y: hm.y,
            type: 'heatmap',
            colorscale: 'RdBu_r',
            zmin: -2, zmax: 2,
            colorbar: { title: 'Z-score' },
        }];

        const layout = {
            xaxis: { title: 'Samples', showticklabels: false },
            yaxis: { title: 'Clock gene', autorange: 'reversed' },
            margin: { l: 80, r: 60, t: 30, b: 50 },
            plot_bgcolor: '#FAF9F3',
            paper_bgcolor: 'white',
            height: 400,
        };

        Plotly.newPlot('plot-clock', traces, layout, { responsive: true });
    }

    // ============================================================
    // Panel 5: t-SNE Trajectory
    // ============================================================
    function updateTsnePlot() {
        const colorBy = document.getElementById('tsne-colorby').value;
        const data = DASHBOARD_DATA.tsne;

        let traces = [];

        if (colorBy === 'condition') {
            const flight = data.filter(d => d.condition === 'flight');
            const ground = data.filter(d => d.condition === 'ground_control');
            traces = [
                { x: ground.map(d => d.tSNE1), y: ground.map(d => d.tSNE2),
                  mode: 'markers', type: 'scatter', name: 'Ground control',
                  marker: { color: '#0279EE', size: 7, opacity: 0.6 },
                  text: ground.map(d => `${d.sample_name}<br>${d.osd_id}`),
                  hoverinfo: 'text' },
                { x: flight.map(d => d.tSNE1), y: flight.map(d => d.tSNE2),
                  mode: 'markers', type: 'scatter', name: 'Spaceflight',
                  marker: { color: '#FF9400', size: 7, opacity: 0.6 },
                  text: flight.map(d => `${d.sample_name}<br>${d.osd_id}`),
                  hoverinfo: 'text' },
            ];
        } else if (colorBy === 'study') {
            const studyColors = ['#0279EE','#FF9400','#75A025','#FD9BED','#E9ED4C','#000000',
                '#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f',
                '#bcbd22','#17becf','#aec7e8','#ffbb78','#98df8a','#ff9896','#c5b0d5','#c49c94',
                '#f7b6d2','#dbdb8d','#9edae5','#393b79','#637939','#8c6d31','#843c39','#7b4173'];
            const studies = [...new Set(data.map(d => d.osd_id))].sort();
            studies.forEach((s, i) => {
                const subset = data.filter(d => d.osd_id === s);
                traces.push({
                    x: subset.map(d => d.tSNE1), y: subset.map(d => d.tSNE2),
                    mode: 'markers', type: 'scatter', name: s,
                    marker: { size: 7, opacity: 0.6,
                              color: studyColors[i % studyColors.length] },
                    text: subset.map(d => `${d.sample_name}<br>${d.osd_id}<br>${d.condition}`),
                    hoverinfo: 'text',
                });
            });
        } else { // ct
            traces = [{
                x: data.map(d => d.tSNE1), y: data.map(d => d.tSNE2),
                mode: 'markers', type: 'scatter', name: 'Predicted CT',
                marker: {
                    color: data.map(d => d.predicted_CT),
                    colorscale: 'Twilight', cmin: 0, cmax: 24,
                    size: 7, opacity: 0.6,
                    colorbar: { title: 'CT (h)' },
                },
                text: data.map(d => `${d.sample_name}<br>${d.osd_id}<br>CT=${d.predicted_CT ? d.predicted_CT.toFixed(2) : 'N/A'}h`),
                hoverinfo: 'text',
            }];
        }

        const layout = {
            xaxis: { title: 't-SNE 1' },
            yaxis: { title: 't-SNE 2' },
            margin: { l: 60, r: 20, t: 30, b: 50 },
            legend: { x: 1.02, y: 0.98, font: { size: 8 } },
            plot_bgcolor: '#FAF9F3',
            paper_bgcolor: 'white',
            height: 550,
        };

        Plotly.newPlot('plot-tsne', traces, layout, { responsive: true });
    }

    // ============================================================
    // Panel 6: Genome-Wide Gene Search & XAI Oscillation + Box Plot
    // ============================================================
    let currentXaiGene = 'AT1G06040';
    let xaiSearchActiveIdx = -1;
    let xaiSearchMatches = [];

    function getChunkId(agi) {
        return agi.length >= 6 ? agi.slice(0, 5) + (agi[5] < '5' ? 'a' : 'b') : 'other';
    }

    function decodeInt16B64(b64) {
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const view = new Int16Array(bytes.buffer);
        const out = new Array(view.length);
        for (let i = 0; i < view.length; i++) out[i] = view[i] === -32768 ? NaN : view[i] / 100.0;
        return out;
    }

    function loadGeneRecord(agi) {
        const cid = getChunkId(agi);
        if (window.__GENE_CHUNKS && window.__GENE_CHUNKS[cid] && window.__GENE_CHUNKS[cid][agi]) {
            return Promise.resolve(window.__GENE_CHUNKS[cid][agi]);
        }
        return new Promise((resolve, reject) => {
            const script = document.createElement('script');
            script.src = 'gene_chunks/' + cid + '.js';
            script.onload = () => {
                if (window.__GENE_CHUNKS && window.__GENE_CHUNKS[cid] && window.__GENE_CHUNKS[cid][agi]) {
                    resolve(window.__GENE_CHUNKS[cid][agi]);
                } else {
                    reject(new Error('Gene not found in shard: ' + agi));
                }
            };
            script.onerror = () => reject(new Error('Failed to load gene shard: ' + cid));
            document.head.appendChild(script);
        });
    }

    function selectXaiGene(agi) {
        currentXaiGene = agi;
        document.querySelectorAll('.demo-pill').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.gene === agi);
        });
        const idxEntry = (window.GENE_SEARCH_INDEX || []).find(e => e[0] === agi);
        if (idxEntry) {
            const sym = idxEntry[1] || idxEntry[0];
            document.getElementById('xai-search-input').value = sym !== idxEntry[0] ? `${sym} (${idxEntry[0]})` : idxEntry[0];
        }
        document.getElementById('xai-search-results').style.display = 'none';
        updateXaiPlot();
    }

    function searchGenes(query) {
        const q = query.trim().toUpperCase();
        const index = window.GENE_SEARCH_INDEX || [];
        if (!q) return [];
        const scored = [];
        for (let i = 0; i < index.length; i++) {
            const e = index[i];
            const agi = e[0];
            const sym = (e[1] || '').toUpperCase();
            const aliases = (e[2] || '').toUpperCase();
            const desc = (e[3] || '').toUpperCase();
            let score = 0;
            if (agi === q) score = 1000;
            else if (sym === q) score = 950;
            else if (aliases && aliases.split(',').includes(q)) score = 900;
            else if (sym.startsWith(q)) score = 800;
            else if (agi.startsWith(q)) score = 750;
            else if (aliases && aliases.includes(q)) score = 650;
            else if (sym.includes(q)) score = 600;
            else if (desc.includes(q)) score = 400;
            if (score > 0) {
                const nMod = e[4] || 0;
                const qv = e[6] !== null ? e[6] : 1.0;
                scored.push({ e, rank: score + Math.min(nMod, 30) * 0.5 + (qv < 0.05 ? 20 : 0) });
            }
        }
        scored.sort((a, b) => b.rank - a.rank);
        return scored.slice(0, 12).map(s => s.e);
    }

    function renderSearchDropdown(matches) {
        const box = document.getElementById('xai-search-results');
        xaiSearchMatches = matches;
        xaiSearchActiveIdx = -1;
        if (!matches.length) {
            box.style.display = 'none';
            return;
        }
        box.innerHTML = matches.map((e, idx) => {
            const [agi, sym, aliases, desc, nMod, phaseH, qv, dcat] = e;
            const title = sym ? `<strong>${sym}</strong> (${agi})` : `<strong>${agi}</strong>`;
            const badgeAI = nMod > 0 ? `<span class="search-badge">AI ${nMod}/100</span>` : '';
            const badgeClk = dcat === 'core_clock' ? `<span class="search-badge">Core Clock</span>` : '';
            const badgeRhy = qv !== null && qv < 0.05 ? `<span class="search-badge">Peak ${phaseH}h</span>` : `<span class="search-badge">Non-rhythmic</span>`;
            const aliasTxt = aliases ? ` [${aliases.split(',').slice(0, 2).join(', ')}]` : '';
            return `<div class="search-item" data-idx="${idx}" onmousedown="selectXaiGene('${agi}')">${title}${aliasTxt}${badgeAI}${badgeClk}${badgeRhy}<br><span style="color:#666;font-size:11px;">${desc || 'Arabidopsis thaliana locus'}</span></div>`;
        }).join('');
        box.style.display = 'block';
    }

    function initXaiGeneExplorer() {
        const meta = window.GENE_DB_META;
        const bar = document.getElementById('xai-demo-pills');
        if (meta && meta.demos && bar) {
            const cats = [
                ['ai_reporter', 'AI Reporters (SFS)'],
                ['core_clock', 'Core Clock Loop'],
                ['clock_output', 'Clock Outputs'],
            ];
            bar.innerHTML = cats.map(([catKey, catTitle]) => {
                const pills = meta.demos.filter(d => d.category === catKey).map(d =>
                    `<button type="button" class="demo-pill ${d.gene === currentXaiGene ? 'active' : ''}" data-gene="${d.gene}" onclick="selectXaiGene('${d.gene}')">${d.label}</button>`
                ).join('');
                return `<div class="demo-row"><span class="demo-cat">${catTitle}:</span>${pills}</div>`;
            }).join('');
        }

        const inp = document.getElementById('xai-search-input');
        if (inp) {
            inp.addEventListener('input', () => renderSearchDropdown(searchGenes(inp.value)));
            inp.addEventListener('focus', () => {
                if (inp.value && !inp.value.includes('(AT')) renderSearchDropdown(searchGenes(inp.value));
            });
            inp.addEventListener('keydown', (ev) => {
                const items = document.querySelectorAll('#xai-search-results .search-item');
                if (ev.key === 'ArrowDown' && items.length) {
                    ev.preventDefault();
                    xaiSearchActiveIdx = (xaiSearchActiveIdx + 1) % items.length;
                    items.forEach((el, i) => el.classList.toggle('active', i === xaiSearchActiveIdx));
                } else if (ev.key === 'ArrowUp' && items.length) {
                    ev.preventDefault();
                    xaiSearchActiveIdx = (xaiSearchActiveIdx - 1 + items.length) % items.length;
                    items.forEach((el, i) => el.classList.toggle('active', i === xaiSearchActiveIdx));
                } else if (ev.key === 'Enter' && xaiSearchMatches.length) {
                    ev.preventDefault();
                    const pick = xaiSearchMatches[Math.max(0, xaiSearchActiveIdx)];
                    if (pick) selectXaiGene(pick[0]);
                } else if (ev.key === 'Escape') {
                    document.getElementById('xai-search-results').style.display = 'none';
                }
            });
            document.addEventListener('click', (ev) => {
                if (!ev.target.closest('.search-wrap')) {
                    document.getElementById('xai-search-results').style.display = 'none';
                }
            });
        }
        selectXaiGene(currentXaiGene);
    }

    function updateXaiPlot() {
        const metaDB = window.GENE_DB_META;
        if (!metaDB) return;
        const geneId = currentXaiGene || 'AT1G06040';
        const studyId = document.getElementById('xai-study').value || 'OSD-321';
        const scaleKey = document.getElementById('xai-scale').value || 'z_anchored';
        const idxEntry = (window.GENE_SEARCH_INDEX || []).find(e => e[0] === geneId) || [geneId, '', '', '', 0, 0, null, ''];
        const [agi, symField, aliases, desc, nModels, phaseH, meta2dQ] = idxEntry;

        document.getElementById('xai-stats').innerHTML = `Loading circadian oscillation &amp; spaceflight data for <strong>${agi}</strong>...`;

        loadGeneRecord(geneId).then(rec => {
            const [b0, bc, bs, residSd, trainLStd, trainRawMean, trainRawStd] = rec.c;
            const zTrain = decodeInt16B64(rec.z);
            const log2CpmAll = decodeInt16B64(rec.l);

            const ctGrid = [];
            const zCos = [];
            const zUpper = [];
            const zLower = [];
            for (let t = 0; t <= 24.001; t += 0.25) {
                const th = 2.0 * Math.PI * t / 24.0;
                const v = b0 + bc * Math.cos(th) + bs * Math.sin(th);
                ctGrid.push(t);
                zCos.push(v);
                zUpper.push(v + residSd);
                zLower.push(v - residSd);
            }

            const studyOrder = metaDB.study_order;
            const perSampleVal = new Array(metaDB.samples.length).fill(NaN);
            const gcAnchorByStudy = {};

            studyOrder.forEach(sid => {
                const gcVals = [];
                const gcCts = [];
                metaDB.samples.forEach((s, i) => {
                    if (s.osd_id === sid && s.condition === 'ground_control' && !Number.isNaN(log2CpmAll[i])) {
                        gcVals.push(log2CpmAll[i]);
                        gcCts.push(s.predicted_CT);
                    }
                });
                if (gcVals.length > 0) {
                    const sortedGc = [...gcVals].sort((a, b) => a - b);
                    const medGc = sortedGc[Math.floor(sortedGc.length / 2)];
                    let sumC = 0, sumS = 0;
                    gcCts.forEach(ct => { sumC += Math.cos(2 * Math.PI * ct / 24); sumS += Math.sin(2 * Math.PI * ct / 24); });
                    const gcMeanCt = ((Math.atan2(sumS, sumC) * 12 / Math.PI) % 24 + 24) % 24;
                    const thGc = 2 * Math.PI * gcMeanCt / 24;
                    const zAnchorGc = b0 + bc * Math.cos(thGc) + bs * Math.sin(thGc);
                    gcAnchorByStudy[sid] = { medGc, zAnchorGc };
                }
            });

            metaDB.samples.forEach((s, i) => {
                const lval = log2CpmAll[i];
                if (Number.isNaN(lval)) return;
                if (scaleKey === 'log2_cpm') {
                    perSampleVal[i] = lval;
                } else if (scaleKey === 'cg_zscore') {
                    const rawVal = (Math.pow(2.0, lval) - 1.0) * s.raw_scale;
                    perSampleVal[i] = (rawVal - trainRawMean) / (trainRawStd || 1.0);
                } else {
                    const anc = gcAnchorByStudy[s.osd_id];
                    perSampleVal[i] = anc ? anc.zAnchorGc + (lval - anc.medGc) / (trainLStd || 1.0) : NaN;
                }
            });

            const traces = [
                {
                    x: ctGrid.concat([...ctGrid].reverse()),
                    y: zUpper.concat([...zLower].reverse()),
                    fill: 'toself', fillcolor: 'rgba(117, 160, 37, 0.18)',
                    line: { color: 'transparent' }, type: 'scatter',
                    name: '±1 SD training envelope', hoverinfo: 'skip',
                    xaxis: 'x', yaxis: 'y',
                },
                {
                    x: ctGrid, y: zCos, mode: 'lines', type: 'scatter',
                    name: '24h Reference Cosinor', line: { color: '#75A025', width: 2.5 },
                    xaxis: 'x', yaxis: 'y',
                },
                {
                    x: metaDB.train_ct, y: zTrain, mode: 'markers', type: 'scatter',
                    name: 'Training CT samples', marker: { color: '#6B7280', size: 6, opacity: 0.45 },
                    xaxis: 'x', yaxis: 'y',
                },
            ];

            const activeStudies = studyId === 'ALL' ? studyOrder : [studyId];
            const gcIndices = [];
            const fltIndices = [];
            metaDB.samples.forEach((s, i) => {
                if (!activeStudies.includes(s.osd_id) || Number.isNaN(perSampleVal[i])) return;
                if (s.condition === 'ground_control') gcIndices.push(i);
                else if (s.condition === 'flight') fltIndices.push(i);
            });

            if (studyId !== 'ALL') {
                traces.push({
                    x: gcIndices.map(i => metaDB.samples[i].predicted_CT),
                    y: gcIndices.map(i => perSampleVal[i]),
                    mode: 'markers', type: 'scatter',
                    name: `${studyId} Ground (osc)`,
                    marker: { color: '#0279EE', size: 8, opacity: 0.8, line: { width: 0.6, color: 'black' } },
                    text: gcIndices.map(i => `${metaDB.samples[i].sample_name}<br>GC | CT=${metaDB.samples[i].predicted_CT.toFixed(2)}h<br>val=${perSampleVal[i].toFixed(2)}`),
                    hoverinfo: 'text', xaxis: 'x', yaxis: 'y',
                    visible: scaleKey === 'z_anchored' ? true : 'legendonly',
                });
                traces.push({
                    x: fltIndices.map(i => metaDB.samples[i].predicted_CT),
                    y: fltIndices.map(i => perSampleVal[i]),
                    mode: 'markers', type: 'scatter',
                    name: `${studyId} Flight (osc)`,
                    marker: { color: '#FF9400', size: 8, opacity: 0.8, line: { width: 0.6, color: 'black' } },
                    text: fltIndices.map(i => `${metaDB.samples[i].sample_name}<br>FLT | CT=${metaDB.samples[i].predicted_CT.toFixed(2)}h<br>val=${perSampleVal[i].toFixed(2)}`),
                    hoverinfo: 'text', xaxis: 'x', yaxis: 'y',
                    visible: scaleKey === 'z_anchored' ? true : 'legendonly',
                });
            }

            traces.push({
                x: studyId === 'ALL' ? gcIndices.map(i => metaDB.samples[i].osd_id) : undefined,
                y: gcIndices.map(i => perSampleVal[i]),
                name: 'Ground Control', type: 'box',
                marker: { color: '#0279EE' }, boxpoints: 'all', jitter: 0.35, pointpos: 0,
                text: gcIndices.map(i => `${metaDB.samples[i].sample_name}<br>${metaDB.samples[i].osd_id} | CT=${metaDB.samples[i].predicted_CT.toFixed(2)}h`),
                xaxis: 'x2', yaxis: 'y2',
            });
            traces.push({
                x: studyId === 'ALL' ? fltIndices.map(i => metaDB.samples[i].osd_id) : undefined,
                y: fltIndices.map(i => perSampleVal[i]),
                name: 'Spaceflight', type: 'box',
                marker: { color: '#FF9400' }, boxpoints: 'all', jitter: 0.35, pointpos: 0,
                text: fltIndices.map(i => `${metaDB.samples[i].sample_name}<br>${metaDB.samples[i].osd_id} | CT=${metaDB.samples[i].predicted_CT.toFixed(2)}h`),
                xaxis: 'x2', yaxis: 'y2',
            });

            const yTitles = {
                z_anchored: 'Ground-Anchored Oscillation Z-score (SD)',
                cg_zscore: 'ChronoGauge Training Z-score',
                log2_cpm: 'Expression log2(CPM + 1)',
            };
            const layout = {
                xaxis: { domain: [0, 0.54], title: 'Circadian Time (CT, h)', range: [0, 24], dtick: 4 },
                yaxis: { title: 'Reference Oscillation Z-score (SD)' },
                xaxis2: { domain: [0.62, 1.0], anchor: 'y2', title: studyId === 'ALL' ? 'Spaceflight Cohorts' : `${studyId} Condition` },
                yaxis2: { anchor: 'x2', title: yTitles[scaleKey], matches: scaleKey === 'z_anchored' ? 'y' : undefined },
                boxmode: studyId === 'ALL' ? 'group' : undefined,
                margin: { l: 65, r: 25, t: 40, b: 55 },
                legend: { orientation: 'h', y: 1.12, x: 0 },
                plot_bgcolor: '#FAF9F3',
                paper_bgcolor: 'white',
                height: 510,
            };
            Plotly.newPlot('plot-xai', traces, layout, { responsive: true });

            const labelSym = symField ? `${symField} (${agi})` : agi;
            const rhyStr = meta2dQ !== null ? `Peak ${phaseH}h (MetaCycle BH.Q = ${meta2dQ.toExponential(2)})` : `Cosinor Peak ${phaseH}h (No Meta2D Q)`;
            const aiStr = nModels > 0 ? `${nModels}/100 ChronoGauge sub-models` : '0/100 ChronoGauge sub-models (not in SFS ensemble)';
            let studyStatHtml = '';
            if (studyId === 'ALL') {
                studyStatHtml = studyOrder.map((sid, sIdx) => {
                    const [lfc, fdr] = rec.d[sIdx] || [null, null];
                    return lfc !== null ? `${sid}: log2FC=${lfc >= 0 ? '+' : ''}${lfc.toFixed(2)} (FDR=${fdr.toExponential(1)})` : `${sid}: N/A`;
                }).join(' | ');
            } else {
                const sIdx = studyOrder.indexOf(studyId);
                const [lfc, fdr, cf] = rec.d[sIdx] || [null, null, null];
                studyStatHtml = lfc !== null
                    ? `<strong>${studyId}:</strong> log2FC = ${lfc >= 0 ? '+' : ''}${lfc.toFixed(2)}, FDR = ${fdr.toExponential(2)}` +
                      (cf !== null ? `, Counterfactual GC-swap Δshift = ${cf >= 0 ? '+' : ''}${cf.toFixed(2)} min` : '')
                    : `<strong>${studyId}:</strong> Not detected in study matrix`;
            }
            document.getElementById('xai-stats').innerHTML =
                `<strong>Gene:</strong> ${labelSym}${desc ? ' — ' + desc : ''} | ` +
                `<strong>Rhythmicity:</strong> ${rhyStr} | <strong>AI Weight:</strong> ${aiStr}<br>${studyStatHtml}`;
        }).catch(err => {
            document.getElementById('xai-stats').innerHTML = `<span style="color:#b91c1c;">Error loading ${agi}: ${err.message}</span>`;
        });
    }

    // ============================================================
    // Initialize all plots on load
    // ============================================================
    updatePhasePlot();
    </script>
</body>
</html>'''

    html_path = os.path.join(DOCS_DIR, 'index.html')
    with open(html_path, 'w') as f:
        f.write(html)
    print(f"  Saved index.html ({len(html):,} chars)")


def create_docs_readme():
    """Create deployment instructions for GitHub Pages."""
    readme = '''# Interactive Dashboard - GitHub Pages Deployment

## Overview

This folder contains a self-contained interactive dashboard for exploring the
spaceflight circadian decoder results. It requires no server-side processing —
just static HTML, JavaScript, and data files.

## Files

- `index.html` — Main dashboard with 5 interactive views
- `data.js` — All analysis data embedded as JSON
- `plotly.min.js` — Plotly.js library (local copy, no CDN dependency)

## Dashboard views

1. **Phase Overview** — Predicted circadian time vs circular variance, with
   dropdown filters for study, tissue, and light regime
2. **Forest Plot** — Per-study phase shifts with confidence intervals and
   pooled meta-analysis estimate
3. **Circadian Fingerprint** — Box plot of circular variance by condition
4. **Clock Genes** — Heatmap of 11 core clock genes across samples
5. **t-SNE Trajectory** — Non-linear embedding of circadian fingerprints,
   colorable by condition, study, or predicted CT
6. **Gene Search & Explainable AI (XAI)** — Search any of 26,052 *Arabidopsis* genes (with curated ChronoGauge AI reporter, core clock loop, and clock output demo presets) to inspect 24-hour circadian oscillation curves paired with Ground Control vs. Spaceflight expression box plots across key dysregulated studies

## Deploy to GitHub Pages

### Option 1: Using the dashboard/ folder

1. Push this repository to GitHub
2. Go to **Settings** > **Pages**
3. Under **Source**, select **Deploy from a branch**
4. Select **main** branch and **/dashboard** folder (or root and access via `/dashboard/index.html`)
5. Click **Save**
6. Your dashboard will be available at:
   `https://<username>.github.io/Circadian_decoder/dashboard/`

### Option 2: Using GitHub Actions (automatic deployment)

Add this workflow to `.github/workflows/deploy-dashboard.yml`:

```yaml
name: Deploy Dashboard
on:
  push:
    branches: [main]
    paths: ['dashboard/**']
jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: peaceiris/actions-gh-pages@v3
        with:
          github_token: ${{ secrets.GITHUB_TOKEN }}
          publish_dir: ./dashboard
```

## Local preview

```bash
cd dashboard
python3 -m http.server 8000
# Open http://localhost:8000 in your browser
```

## Data sources

- NASA GeneLab (23 Arabidopsis spaceflight transcriptomics studies)
- ChronoGauge (100-model ensemble circadian time predictor)
- Watson-Williams test + random-effects meta-analysis (metafor)
'''

    readme_path = os.path.join(DOCS_DIR, 'README.md')
    with open(readme_path, 'w') as f:
        f.write(readme)
    print(f"  Saved dashboard/README.md")


def main():
    print("=" * 60)
    print("INTERACTIVE DASHBOARD GENERATION")
    print("=" * 60)

    # Download plotly.js
    download_plotly_js()

    # Prepare data
    merged, per_study, meta_results, clock_expr, trajectory, tsne_df, xai_data = prepare_data()

    # Create data.js
    create_dashboard_data_js(merged, per_study, meta_results, clock_expr, trajectory, tsne_df, xai_data)

    # Create index.html
    create_index_html()

    # Create deployment README
    create_docs_readme()

    print("\n" + "=" * 60)
    print("DASHBOARD GENERATION COMPLETE")
    print("=" * 60)
    print(f"Output: {DOCS_DIR}")
    for f in sorted(os.listdir(DOCS_DIR)):
        size = os.path.getsize(os.path.join(DOCS_DIR, f))
        print(f"  {f}: {size:,} bytes")


if __name__ == "__main__":
    main()
