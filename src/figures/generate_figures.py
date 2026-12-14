"""
Figure generation module for the spaceflight circadian analysis.
Generates all main and supplementary figures as SVG + PNG.

v2: Fixed readability issues — legends outside plots, labels not clipped,
    figS6 panel A uses actual circular variance data.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Wedge, Patch
import matplotlib.colors
from matplotlib.lines import Line2D
from pathlib import Path

# Phylo color palette
PHYLO_COLORS = {
    'black': '#000000',
    'cream': '#ECE9E2',
    'white': '#FAF9F3',
    'yellow': '#E9ED4C',
    'orange': '#FF9400',
    'green': '#75A025',
    'pink': '#FD9BED',
    'blue': '#0279EE',
}

# Colorblind-friendly palette
CB_PALETTE = ['#0279EE', '#E66726', '#2CA02C', '#D62728', '#9467BD',
              '#8C564B', '#E377C2', '#7F7F7F', '#BCBD22', '#17BECF']

# Set global style
rcParams['font.family'] = ['Liberation Sans', 'Arimo', 'DejaVu Sans']
rcParams['svg.fonttype'] = 'none'  # Keep SVG text editable
rcParams['pdf.fonttype'] = 42
rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False


def save_figure(fig, output_dir, name, dpi=300):
    """Save figure as both SVG and PNG."""
    os.makedirs(output_dir, exist_ok=True)
    svg_path = os.path.join(output_dir, f'{name}.svg')
    png_path = os.path.join(output_dir, f'{name}.png')
    fig.savefig(svg_path, format='svg', bbox_inches='tight', dpi=dpi)
    fig.savefig(png_path, format='png', bbox_inches='tight', dpi=dpi)
    plt.close(fig)
    print(f"  Saved {name}.svg and {name}.png")
    return svg_path, png_path


# ============================================================
# MAIN FIGURES
# ============================================================

def fig1_study_overview(metadata_df, per_study_df, output_dir):
    """Figure 1: Study overview - dataset characteristics and design."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Panel A: Studies by platform and tissue
    ax = axes[0]
    platform_tissue = metadata_df.groupby(['assay_technology', 'tissue']).size().unstack(fill_value=0)
    platform_tissue.plot(kind='bar', stacked=True, ax=ax, color=CB_PALETTE[:len(platform_tissue.columns)])
    ax.set_title('A', loc='left', fontweight='bold', fontsize=14)
    ax.set_xlabel('Platform')
    ax.set_ylabel('Number of samples')
    ax.legend(title='Tissue', fontsize=7, bbox_to_anchor=(1.02, 1), loc='upper left', framealpha=0.9)

    # Panel B: Samples by condition and hardware
    ax = axes[1]
    cond_hw = metadata_df.groupby(['condition', 'hardware']).size().unstack(fill_value=0)
    cond_hw.plot(kind='bar', stacked=True, ax=ax, color=CB_PALETTE[:len(cond_hw.columns)])
    ax.set_title('B', loc='left', fontweight='bold', fontsize=14)
    ax.set_xlabel('Condition')
    ax.set_ylabel('Number of samples')
    ax.legend(title='Hardware', fontsize=6, bbox_to_anchor=(1.02, 1), loc='upper left', framealpha=0.9)

    # Panel C: Ecotype distribution
    ax = axes[2]
    ecotype_counts = metadata_df['ecotype'].value_counts().head(10)
    ecotype_counts.plot(kind='barh', ax=ax, color=PHYLO_COLORS['blue'])
    ax.set_title('C', loc='left', fontweight='bold', fontsize=14)
    ax.set_xlabel('Number of samples')
    ax.set_ylabel('Ecotype')

    plt.tight_layout()
    return save_figure(fig, output_dir, 'fig1_study_overview')


def fig2_chronogauge_validation(validation_df, output_dir):
    """Figure 2: ChronoGauge validation - predicted vs known ZT."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: Predicted vs true CT scatter
    ax = axes[0]
    ax.scatter(validation_df['true_CT'], validation_df['predicted_CT'],
               alpha=0.5, s=30, c=PHYLO_COLORS['blue'], edgecolors='white', linewidth=0.3)
    # Diagonal
    ax.plot([0, 24], [0, 24], 'k--', alpha=0.3, linewidth=1)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 24)
    ax.set_xticks(range(0, 25, 4))
    ax.set_yticks(range(0, 25, 4))
    ax.set_xlabel('Known circadian time (h)')
    ax.set_ylabel('Predicted circadian time (h)')
    ax.set_title('A', loc='left', fontweight='bold', fontsize=14)

    # Panel B: Error distribution
    ax = axes[1]
    errors = validation_df['error_minutes'].values
    ax.hist(errors, bins=30, color=PHYLO_COLORS['green'], alpha=0.7, edgecolor='white')
    ax.axvline(0, color='k', linestyle='--', linewidth=1)
    ax.axvline(np.median(errors), color=PHYLO_COLORS['orange'], linestyle='-', linewidth=2,
               label=f'Median = {np.median(errors):.0f} min')
    ax.set_xlabel('Circular error (min)')
    ax.set_ylabel('Count')
    ax.legend(framealpha=0.9)
    ax.set_title('B', loc='left', fontweight='bold', fontsize=14)

    plt.tight_layout()
    return save_figure(fig, output_dir, 'fig2_chronogauge_validation')


def fig3_phase_shift_polar(per_study_df, output_dir):
    """Figure 3: Per-study phase shifts on polar plot."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 8), subplot_kw={'projection': 'polar'})

    included = per_study_df[per_study_df['included_in_meta']].copy()

    # Convert phase shifts to radians
    angles = included['phase_shift_hours'].values * 2 * np.pi / 24
    pvals = included['p_value'].values

    # Color by significance
    colors = [PHYLO_COLORS['orange'] if p < 0.05 else PHYLO_COLORS['blue'] for p in pvals]

    # Plot as points on polar
    for i, (angle, color, p) in enumerate(zip(angles, colors, pvals)):
        r = 1 - included.iloc[i].get('p_value', 0.5)  # radius by significance
        ax.scatter(angle, r, c=color, s=80, zorder=5, edgecolors='white', linewidth=0.5)

    # Reference line at 0 (no shift)
    ax.plot([0, 0], [0, 1], 'k--', alpha=0.3, linewidth=1)

    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    ax.set_xticks(np.linspace(0, 2*np.pi, 8, endpoint=False))
    ax.set_xticklabels(['0h', '3h', '6h', '9h', '12h', '15h', '18h', '21h'])
    ax.set_title('Per-study circadian phase shifts (flight vs ground)', pad=20)

    # Legend — positioned to avoid clipping
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=PHYLO_COLORS['orange'],
               markersize=8, label='p < 0.05'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=PHYLO_COLORS['blue'],
               markersize=8, label='p >= 0.05'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1.05),
              framealpha=0.9)

    plt.tight_layout()
    return save_figure(fig, output_dir, 'fig3_phase_shift_polar')


def fig4_forest_plot(per_study_df, meta_results, output_dir):
    """Figure 4: Forest plot of phase shifts with meta-analysis summary.
    Uses a two-column layout: text labels on left, plot on right.
    """
    included = per_study_df[per_study_df['included_in_meta']].copy().sort_values('phase_shift_hours')

    n_studies = len(included)

    # Use gridspec for text column + plot column
    fig = plt.figure(figsize=(12, max(6, n_studies * 0.4 + 2)))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 2], wspace=0.05)
    ax_text = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])

    y_positions = range(n_studies)

    for i, (_, row) in enumerate(included.iterrows()):
        color = PHYLO_COLORS['orange'] if row['p_value'] < 0.05 else PHYLO_COLORS['blue']
        ax.errorbar(row['phase_shift_hours'], i,
                    xerr=[[row['phase_shift_hours'] - row['phase_shift_ci_lower']],
                          [row['phase_shift_ci_upper'] - row['phase_shift_hours']]],
                    fmt='o', color=color, capsize=3, markersize=6, linewidth=1.5)

    # Meta-analysis summary
    if 'overall' in meta_results and 'POOLED_EFFECT' in meta_results['overall']:
        m = meta_results['overall']
        ax.errorbar(m['POOLED_EFFECT'], n_studies + 0.5,
                    xerr=[[m['POOLED_EFFECT'] - m['CI_LOWER']], [m['CI_UPPER'] - m['POOLED_EFFECT']]],
                    fmt='D', color=PHYLO_COLORS['green'], capsize=5, markersize=10, linewidth=2)

    ax.axvline(0, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Phase shift (hours, flight - ground)')
    ax.set_yticks([])
    ax.set_ylim(-0.5, n_studies + 1.5)
    ax.set_title('Circadian phase shift: spaceflight vs ground control', pad=10)

    # Text column — labels aligned with plot rows
    ax_text.set_xlim(0, 1)
    ax_text.set_ylim(-0.5, n_studies + 1.5)
    ax_text.axis('off')

    for i, (_, row) in enumerate(included.iterrows()):
        ax_text.text(0.98, i, f"{row['osd_id']}  (n={int(row['n_flight'])}F/{int(row['n_ground'])}G)",
                     ha='right', va='center', fontsize=8, family='monospace')

    if 'overall' in meta_results and 'POOLED_EFFECT' in meta_results['overall']:
        m = meta_results['overall']
        ax_text.text(0.98, n_studies + 0.5,
                     f"Pooled  (p={m['P_VALUE']:.3f}, I2={m['I2']:.0f}%)",
                     ha='right', va='center', fontsize=9, fontweight='bold', family='monospace')

    return save_figure(fig, output_dir, 'fig4_forest_plot')


def fig5_stratified_analysis(per_study_df, meta_results, output_dir, stratify_by='tissue'):
    """Figure 5: Stratified meta-analysis by tissue/genotype/hardware."""
    included = per_study_df[per_study_df['included_in_meta']].copy()

    strata = included[stratify_by].unique()
    strata = [s for s in strata if s and s != '']

    n_strata = len(strata)
    n_cols = 3
    n_rows = (n_strata + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4.5 * n_rows), squeeze=False)

    for idx, stratum in enumerate(strata):
        r_idx = idx // n_cols
        c_idx = idx % n_cols
        ax = axes[r_idx, c_idx]
        stratum_data = included[included[stratify_by] == stratum]

        for i, (_, row) in enumerate(stratum_data.iterrows()):
            color = PHYLO_COLORS['orange'] if row['p_value'] < 0.05 else PHYLO_COLORS['blue']
            ax.errorbar(row['phase_shift_hours'], i,
                        xerr=[[row['phase_shift_hours'] - row['phase_shift_ci_lower']],
                              [row['phase_shift_ci_upper'] - row['phase_shift_hours']]],
                        fmt='o', color=color, capsize=3, markersize=6)

        # Meta-analysis for this stratum
        key = str(stratum)
        yticks = list(range(len(stratum_data)))
        yticklabels = list(stratum_data['osd_id'])

        if key in meta_results and 'POOLED_EFFECT' in meta_results[key]:
            m = meta_results[key]
            ax.errorbar(m['POOLED_EFFECT'], len(stratum_data) + 0.5,
                        xerr=[[m['POOLED_EFFECT'] - m['CI_LOWER']], [m['CI_UPPER'] - m['POOLED_EFFECT']]],
                        fmt='D', color=PHYLO_COLORS['green'], capsize=5, markersize=8)
            yticks.append(len(stratum_data) + 0.5)
            yticklabels.append('Pooled')

        ax.axvline(0, color='k', linestyle='--', alpha=0.3)
        ax.set_xlabel('Phase shift (h)')
        ax.set_title(stratum.replace('_', ' ').capitalize(), fontweight='bold')
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels, fontsize=8)
        ax.set_ylim(-0.5, len(stratum_data) + 1.0)

    # Hide any unused subplots
    for empty_idx in range(n_strata, n_rows * n_cols):
        r_idx = empty_idx // n_cols
        c_idx = empty_idx % n_cols
        axes[r_idx, c_idx].axis('off')

    fig.suptitle(f'Phase shift stratified by {stratify_by}', fontsize=14, y=0.98)
    fig.subplots_adjust(top=0.90, hspace=0.3, wspace=0.3)
    return save_figure(fig, output_dir, f'fig5_stratified_{stratify_by}')


def fig6_circadian_fingerprint(predictions_df, metadata_df, output_dir):
    """Figure 6: Circadian fingerprint - circular variance comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    merged = predictions_df.merge(metadata_df[['sample_name', 'condition', 'osd_id']], on=['sample_name', 'osd_id'])

    # Panel A: Circular variance by condition
    ax = axes[0]
    flight = merged[merged['condition'] == 'flight']['circular_variance'].dropna()
    ground = merged[merged['condition'] == 'ground_control']['circular_variance'].dropna()

    bp = ax.boxplot([ground, flight], tick_labels=['Ground', 'Flight'],
                    patch_artist=True, widths=0.5)
    bp['boxes'][0].set_facecolor(PHYLO_COLORS['blue'])
    bp['boxes'][1].set_facecolor(PHYLO_COLORS['orange'])
    for box in bp['boxes']:
        box.set_alpha(0.7)
    ax.set_ylabel('Circular variance (1 - R)')
    ax.set_title('A', loc='left', fontweight='bold', fontsize=14)

    # Add individual points
    for i, data in enumerate([ground, flight]):
        x = np.random.normal(i + 1, 0.04, size=len(data))
        ax.scatter(x, data, alpha=0.3, s=10, c='black')

    # Panel B: Circular variance by study
    ax = axes[1]
    study_var = merged.groupby(['osd_id', 'condition'])['circular_variance'].mean().unstack()
    study_var = study_var.dropna()
    if len(study_var) > 0:
        x = np.arange(len(study_var))
        width = 0.35
        ax.bar(x - width/2, study_var['ground_control'], width, label='Ground',
               color=PHYLO_COLORS['blue'], alpha=0.7)
        ax.bar(x + width/2, study_var['flight'], width, label='Flight',
               color=PHYLO_COLORS['orange'], alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(study_var.index, rotation=45, ha='right', fontsize=7)
        ax.legend(framealpha=0.9)
    ax.set_ylabel('Mean circular variance')
    ax.set_title('B', loc='left', fontweight='bold', fontsize=14)

    plt.tight_layout()
    return save_figure(fig, output_dir, 'fig6_circadian_fingerprint')


# ============================================================
# SUPPLEMENTARY FIGURES
# ============================================================

def figS1_pca_umap(expression_df, metadata_df, output_dir):
    """Supplementary Figure S1: PCA of circadian predictions.
    Panel B uses a colorbar instead of a 23-entry legend to avoid overlap.
    """
    from sklearn.decomposition import PCA

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # PCA on predicted CT values
    merged = expression_df.merge(metadata_df[['sample_name', 'condition', 'osd_id']], on=['sample_name', 'osd_id'])

    # Panel A: PCA colored by condition
    ax = axes[0]
    features = merged.select_dtypes(include=[np.number]).drop(columns=['sample_name'], errors='ignore')
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(features.fillna(0))
    for cond, color in [('ground_control', PHYLO_COLORS['blue']), ('flight', PHYLO_COLORS['orange'])]:
        mask = merged['condition'] == cond
        ax.scatter(pcs[mask, 0], pcs[mask, 1], c=color, label=cond, alpha=0.5, s=20)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.legend(framealpha=0.9)
    ax.set_title('A', loc='left', fontweight='bold', fontsize=14)

    # Panel B: PCA colored by study — use colorbar instead of legend
    ax = axes[1]
    studies = sorted(merged['osd_id'].unique())
    study_to_idx = {s: i for i, s in enumerate(studies)}
    study_indices = merged['osd_id'].map(study_to_idx).values
    scatter = ax.scatter(pcs[:, 0], pcs[:, 1], c=study_indices, cmap='tab20',
                         alpha=0.5, s=20, edgecolors='none')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_title('B', loc='left', fontweight='bold', fontsize=14)

    # Add colorbar with study labels
    cbar = plt.colorbar(scatter, ax=ax, ticks=range(len(studies)), pad=0.02)
    cbar.ax.set_yticklabels(studies, fontsize=6)
    cbar.ax.set_title('Study', fontsize=8)

    plt.tight_layout()
    return save_figure(fig, output_dir, 'figS1_pca')


def figS2_core_clock_genes(clock_gene_df, metadata_df, output_dir):
    """Supplementary Figure S2: Core clock gene expression."""
    fig, ax = plt.subplots(figsize=(14, 8))

    # Heatmap of clock gene expression, flight vs ground
    merged = clock_gene_df.merge(metadata_df[['sample_name', 'condition', 'osd_id']], on=['sample_name', 'osd_id'])

    # Pivot: genes x samples
    pivot = merged.pivot_table(index='gene', columns='sample_name', values='expression')
    # Sort columns by condition then study
    col_meta = merged[['sample_name', 'condition', 'osd_id']].drop_duplicates().set_index('sample_name')
    pivot = pivot[col_meta.sort_values(['condition', 'osd_id']).index]

    im = ax.imshow(pivot.values, aspect='auto', cmap='RdBu_r', vmin=-2, vmax=2)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xticks([])
    ax.set_xlabel('Samples (sorted by condition, then study)')
    ax.set_title('Core clock gene expression (z-scored)')

    plt.colorbar(im, ax=ax, label='Z-score')
    plt.tight_layout()
    return save_figure(fig, output_dir, 'figS2_clock_genes')


def figS3_phase_by_hardware(per_study_df, output_dir):
    """Supplementary Figure S3: Phase shift by hardware type."""
    included = per_study_df[per_study_df['included_in_meta']].copy()
    hardware_groups = included.groupby('hardware')

    fig, ax = plt.subplots(figsize=(12, 7))

    positions = []
    labels = []
    data_list = []
    colors_list = []

    for i, (hw, group) in enumerate(hardware_groups):
        if len(group) == 0:
            continue
        positions.append(i)
        # Shorten long hardware names
        short_label = hw
        if len(hw) > 30:
            short_label = hw[:28] + '...'
        labels.append(short_label)
        data_list.append(group['phase_shift_hours'].values)
        colors_list.append(CB_PALETTE[i % len(CB_PALETTE)])

    if data_list:
        bp = ax.boxplot(data_list, positions=positions, patch_artist=True, widths=0.5)
        for box, color in zip(bp['boxes'], colors_list):
            box.set_facecolor(color)
            box.set_alpha(0.7)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax.set_ylabel('Phase shift (hours)')
    ax.set_title('Circadian phase shift by hardware type')

    fig.subplots_adjust(bottom=0.35, left=0.15, right=0.95, top=0.90)
    return save_figure(fig, output_dir, 'figS3_phase_by_hardware')


def figS4_phase_by_light_regime(per_study_df, output_dir):
    """Supplementary Figure S4: Phase shift by light regime."""
    included = per_study_df[per_study_df['included_in_meta']].copy()

    fig, ax = plt.subplots(figsize=(10, 7))
    light_groups = included.groupby('light_regime')

    positions = []
    labels = []
    data_list = []

    for i, (lr, group) in enumerate(light_groups):
        if len(group) == 0:
            continue
        positions.append(i)
        labels.append(lr)
        data_list.append(group['phase_shift_hours'].values)

    if data_list:
        bp = ax.boxplot(data_list, positions=positions, patch_artist=True, widths=0.5)
        for j, box in enumerate(bp['boxes']):
            box.set_facecolor(CB_PALETTE[j % len(CB_PALETTE)])
            box.set_alpha(0.7)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax.set_ylabel('Phase shift (hours)')
    ax.set_title('Circadian phase shift by light regime')

    fig.subplots_adjust(bottom=0.25, left=0.15, right=0.95, top=0.90)
    return save_figure(fig, output_dir, 'figS4_phase_by_light_regime')


def figS5_fork_comparison(fork_a_results, fork_b_results, output_dir):
    """Supplementary Figure S5: Fork A vs Fork B comparison.
    Uses two-column layout (text + plot) like fig4.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for idx, (fork_name, results) in enumerate([('Fork A (Barker 2023)', fork_a_results),
                                                  ('Fork B (All Arabidopsis)', fork_b_results)]):
        ax = axes[idx]
        included = results[results['included_in_meta']].sort_values('phase_shift_hours')
        n = len(included)

        # Use gridspec within each subplot for text + plot
        gs = ax.get_subplotspec().subgridspec(1, 2, width_ratios=[1, 1.5], wspace=0.02)
        ax.remove()
        ax_text = fig.add_subplot(gs[0])
        ax_plot = fig.add_subplot(gs[1])

        for i, (_, row) in enumerate(included.iterrows()):
            color = PHYLO_COLORS['orange'] if row['p_value'] < 0.05 else PHYLO_COLORS['blue']
            ax_plot.errorbar(row['phase_shift_hours'], i,
                        xerr=[[row['phase_shift_hours'] - row['phase_shift_ci_lower']],
                              [row['phase_shift_ci_upper'] - row['phase_shift_hours']]],
                        fmt='o', color=color, capsize=3, markersize=5)

        ax_plot.axvline(0, color='k', linestyle='--', alpha=0.3)
        ax_plot.set_xlabel('Phase shift (h)')
        ax_plot.set_title(fork_name, fontweight='bold')
        ax_plot.set_yticks([])
        ax_plot.set_ylim(-0.5, n - 0.5)

        ax_text.set_xlim(0, 1)
        ax_text.set_ylim(-0.5, n - 0.5)
        ax_text.axis('off')
        for i, (_, row) in enumerate(included.iterrows()):
            ax_text.text(0.98, i, row['osd_id'], ha='right', va='center', fontsize=7, family='monospace')

    fig.suptitle('Fork A vs Fork B: per-study phase shifts', fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    return save_figure(fig, output_dir, 'figS5_fork_comparison')


def figS6_model_uncertainty(per_study_df, predictions_df, output_dir):
    """Supplementary Figure S6: Model uncertainty analysis.
    Panel A now computes mean circular variance per study from predictions_df.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel A: Circular variance vs phase shift magnitude
    ax = axes[0]
    included = per_study_df[per_study_df['included_in_meta']].copy()

    # Compute mean circular variance per study from predictions_df
    study_var = predictions_df.groupby('osd_id')['circular_variance'].mean()
    included['mean_circular_variance'] = included['osd_id'].map(study_var)

    ax.scatter(included['phase_shift_hours'].abs(), included['mean_circular_variance'],
               c=PHYLO_COLORS['blue'], alpha=0.6, s=50, edgecolors='white', linewidth=0.3)
    ax.set_xlabel('|Phase shift| (h)')
    ax.set_ylabel('Mean circular variance')
    ax.set_title('A', loc='left', fontweight='bold', fontsize=14)

    # Panel B: Number of models used per study
    ax = axes[1]
    if 'n_models_used' in predictions_df.columns:
        model_counts = predictions_df.groupby('osd_id')['n_models_used'].first()
        ax.bar(range(len(model_counts)), model_counts.values, color=PHYLO_COLORS['green'], alpha=0.7)
        ax.set_xticks(range(len(model_counts)))
        ax.set_xticklabels(model_counts.index, rotation=45, ha='right', fontsize=7)
        ax.set_ylabel('Models used (of 100)')
        ax.set_title('B', loc='left', fontweight='bold', fontsize=14)

    plt.tight_layout()
    return save_figure(fig, output_dir, 'figS6_model_uncertainty')


def _fdr_stars(p):
    """Format FDR significance threshold into compact stars."""
    if pd.isna(p):
        return 'ns'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def fig7_xai_reporter_oscillations(osc_df, pts_df, flight_expr_df, output_dir):
    """Figure 7: Explainable AI (XAI) reporter gene circadian oscillations paired with
    Ground Control vs. Spaceflight expression box plots for OSD-321 and OSD-193.
    Covers six flagship SFS reporter genes across all six 4-hour circadian phase bins.
    """
    panel_specs = [
        ('AT4G38960', 'A', 'Dawn (0-4 h bin)'),
        ('AT1G06040', 'B', 'Morning (4-8 h bin)'),
        ('AT4G26130', 'C', 'Midday (8-12 h bin)'),
        ('AT5G06690', 'D', 'Afternoon (12-16 h bin)'),
        ('AT2G18230', 'E', 'Dusk (16-20 h bin)'),
        ('AT1G37130', 'F', 'Night (20-24 h bin)'),
    ]

    fig = plt.figure(figsize=(18, 13.5))
    outer_gs = fig.add_gridspec(3, 2, hspace=0.40, wspace=0.18, top=0.91, bottom=0.06, left=0.06, right=0.98)

    rng = np.random.default_rng(42)

    for idx, (gene_id, panel_letter, bin_label) in enumerate(panel_specs):
        r_idx = idx // 2
        c_idx = idx % 2
        inner_gs = outer_gs[r_idx, c_idx].subgridspec(1, 2, width_ratios=[2.05, 1.45], wspace=0.08)
        ax_osc = fig.add_subplot(inner_gs[0])
        ax_box = fig.add_subplot(inner_gs[1], sharey=ax_osc)

        g_osc = osc_df[osc_df['gene'] == gene_id].sort_values('ct_grid')
        g_pts = pts_df[pts_df['gene'] == gene_id]
        g_fe = flight_expr_df[flight_expr_df['gene'] == gene_id]

        sym = g_osc['symbol'].iloc[0] if len(g_osc) > 0 else gene_id
        disp_name = f"{sym} ({gene_id})" if sym != gene_id else gene_id
        n_mod = int(g_fe['n_models'].iloc[0]) if len(g_fe) > 0 else 0
        phi_h = float(g_osc['meta2d_phase'].iloc[0]) if len(g_osc) > 0 else 0.0

        # --- Left panel: 24h circadian oscillation ---
        ax_osc.axvspan(22.0, 23.5, color='#FFE8C2', alpha=0.45, zorder=0)
        if len(g_pts) > 0:
            ax_osc.scatter(g_pts['ct_mod24'], g_pts['z_train'], color='#6B7280',
                           alpha=0.35, s=14, edgecolors='none', zorder=1)
        if len(g_osc) > 0:
            ax_osc.fill_between(g_osc['ct_grid'], g_osc['z_lower'], g_osc['z_upper'],
                                color=PHYLO_COLORS['green'], alpha=0.18, zorder=2)
            ax_osc.plot(g_osc['ct_grid'], g_osc['z_cosinor'], color='#2F6B1E',
                        linewidth=2.2, zorder=3)
            peak_ct = float(g_osc.loc[g_osc['z_cosinor'].idxmax(), 'ct_grid'])
            peak_z = float(g_osc['z_cosinor'].max())
            ax_osc.axvline(peak_ct, color='#2F6B1E', linestyle=':', linewidth=1.1, alpha=0.75)
            ax_osc.scatter([peak_ct], [peak_z], color='#2F6B1E', marker='*', s=75, zorder=5)

        # Plot OSD-321 & OSD-193 group medians at their predicted CTs on the wave
        for study_id, marker_shape in [('OSD-321', 'o'), ('OSD-193', 's')]:
            s_sub = g_fe[g_fe['osd_id'] == study_id]
            for cond, col in [('ground_control', PHYLO_COLORS['blue']), ('flight', PHYLO_COLORS['orange'])]:
                c_sub = s_sub[s_sub['condition'] == cond]
                if len(c_sub) > 0:
                    ct_med = float(c_sub['predicted_CT'].median())
                    z_med = float(c_sub['z_anchored'].median())
                    ax_osc.scatter([ct_med], [z_med], color=col, marker=marker_shape,
                                   s=42, edgecolors='black', linewidths=0.6, zorder=6)

        ax_osc.axhline(0, color='#9CA3AF', linestyle='--', linewidth=0.8, alpha=0.5)
        ax_osc.set_xlim(0, 24)
        ax_osc.set_xticks([0, 4, 8, 12, 16, 20, 24])
        ax_osc.set_xlabel('Circadian Time (CT, h)', fontsize=9)
        if c_idx == 0:
            ax_osc.set_ylabel('Oscillation Z-score (SD)', fontsize=9)
        ax_osc.set_title(
            f"{panel_letter}  {bin_label}: {disp_name} [{n_mod}/100 models, peak {phi_h:.1f} h]",
            loc='left', fontweight='bold', fontsize=10, pad=8
        )

        # --- Right panel: Coupled Ground vs Flight box plots (OSD-321 & OSD-193) ---
        box_positions = [0.85, 1.40, 2.40, 2.95]
        box_groups = [
            ('OSD-321', 'ground_control', PHYLO_COLORS['blue'], 0.85),
            ('OSD-321', 'flight', PHYLO_COLORS['orange'], 1.40),
            ('OSD-193', 'ground_control', PHYLO_COLORS['blue'], 2.40),
            ('OSD-193', 'flight', PHYLO_COLORS['orange'], 2.95),
        ]

        all_vals = []
        for study_id, cond, col, pos in box_groups:
            vals = g_fe[(g_fe['osd_id'] == study_id) & (g_fe['condition'] == cond)]['z_anchored'].dropna().values
            all_vals.extend(vals.tolist())
            if len(vals) == 0:
                continue
            bp = ax_box.boxplot(
                [vals], positions=[pos], widths=0.40, patch_artist=True, showfliers=False,
                medianprops={'color': 'black', 'linewidth': 1.5},
                whiskerprops={'color': '#4B5563', 'linewidth': 1.0},
                capprops={'color': '#4B5563', 'linewidth': 1.0},
            )
            bp['boxes'][0].set_facecolor(col)
            bp['boxes'][0].set_alpha(0.68)
            bp['boxes'][0].set_edgecolor('#1F2937')
            x_jit = rng.normal(pos, 0.055, size=len(vals))
            ax_box.scatter(x_jit, vals, color=col, edgecolors='black', linewidths=0.35,
                           alpha=0.85, s=16, zorder=4)

        ax_box.axhline(0, color='#9CA3AF', linestyle='--', linewidth=0.8, alpha=0.5)
        ax_box.axvline(1.90, color='#D1D5DB', linestyle='-', linewidth=0.8)
        ax_box.set_xlim(0.45, 3.35)
        ax_box.set_xticks([1.125, 2.675])
        ax_box.set_xticklabels(['OSD-321\n(Seedling)', 'OSD-193\n(Root)'], fontsize=8.5)
        ax_box.tick_params(axis='y', labelleft=False)
        ax_box.spines['left'].set_alpha(0.35)
        ax_box.set_xlabel('Flight Cohorts', fontsize=9)

        # Compute shared y-limits with top headroom for significance annotations
        y_cand = list(all_vals)
        if len(g_pts) > 0:
            y_cand.extend(g_pts['z_train'].tolist())
        if len(g_osc) > 0:
            y_cand.extend(g_osc['z_upper'].tolist())
            y_cand.extend(g_osc['z_lower'].tolist())
        y_min = min(y_cand) if y_cand else -2.5
        y_max = max(y_cand) if y_cand else 2.5
        yrange = max(y_max - y_min, 1.5)
        ax_osc.set_ylim(y_min - 0.12 * yrange, y_max + 0.34 * yrange)

        # Annotate FDR stars and log2FC above each study pair
        for study_id, p_left, p_right in [('OSD-321', 0.85, 1.40), ('OSD-193', 2.40, 2.95)]:
            s_sub = g_fe[g_fe['osd_id'] == study_id]
            if len(s_sub) == 0:
                continue
            pair_max = float(s_sub['z_anchored'].max())
            fdr = float(s_sub['adj_p_val'].iloc[0])
            lfc = float(s_sub['logFC'].iloc[0])
            stars = _fdr_stars(fdr)
            y_bar = pair_max + 0.08 * yrange
            h_tick = 0.035 * yrange
            ax_box.plot([p_left, p_left, p_right, p_right],
                        [y_bar, y_bar + h_tick, y_bar + h_tick, y_bar],
                        color='#111827', linewidth=0.9)
            label_txt = f"{stars}\n({lfc:+.2f})" if stars != 'ns' else "ns"
            ax_box.text((p_left + p_right) / 2.0, y_bar + h_tick + 0.015 * yrange,
                        label_txt, ha='center', va='bottom', fontsize=7.5,
                        fontweight='bold' if stars != 'ns' else 'normal',
                        color='#B91C1C' if stars != 'ns' else '#4B5563')

    # Shared top figure title & legend
    legend_handles = [
        Line2D([0], [0], color='#2F6B1E', lw=2.2, label='24 h Reference Cosinor Oscillation (±1 SD)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#6B7280', alpha=0.5, markersize=6, label='Training Time-Course Samples'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=PHYLO_COLORS['blue'], markeredgecolor='k', markersize=7, label='Ground Control (● OSD-321, ■ OSD-193)'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=PHYLO_COLORS['orange'], markeredgecolor='k', markersize=7, label='Spaceflight (● OSD-321, ■ OSD-193)'),
        Patch(facecolor='#FFE8C2', edgecolor='none', alpha=0.6, label='Harvest CT Window (22.0-23.5 h)'),
    ]
    fig.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 0.965),
               ncol=5, fontsize=9, frameon=True, framealpha=0.95)
    fig.suptitle(
        'Explainable AI (XAI): ChronoGauge Reporter Oscillations & Spaceflight Dysregulation',
        fontsize=14, fontweight='bold', y=0.992
    )
    return save_figure(fig, output_dir, 'fig7_xai_reporter_oscillations')


def figS9_xai_feature_attribution(genes_df, cf_df, flight_expr_df, output_dir):
    """Supplementary Figure S9: Neural XAI attribution ranking, counterfactual
    Flight-to-Ground phase swap drivers, and 5-study reporter box plots.
    """
    fig = plt.figure(figsize=(17, 12.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.28,
                          top=0.92, bottom=0.07, left=0.09, right=0.96)

    # --- Panel A: Top 20 ChronoGauge SFS reporters by ensemble frequency & delta MAE ---
    ax_a = fig.add_subplot(gs[0, 0])
    top20 = genes_df.head(20).iloc[::-1].copy()
    labels_a = [
        f"{r['symbol']} ({r['gene']})" if str(r['symbol']) != str(r['gene']) else str(r['gene'])
        for _, r in top20.iterrows()
    ]
    y_pos = np.arange(len(top20))
    cmap = plt.get_cmap('twilight_shifted')
    norm = matplotlib.colors.Normalize(vmin=0, vmax=24)
    colors_a = [cmap(norm(float(p))) if pd.notna(p) else '#6B7280' for p in top20['meta2d_phase']]

    ax_a.barh(y_pos, top20['n_models'], color=colors_a, edgecolor='#1F2937', linewidth=0.5, alpha=0.88)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels_a, fontsize=8)
    ax_a.set_xlabel('Ensemble Inclusion Frequency (sub-models of 100)', fontsize=9.5)
    ax_a.set_title('A  Top 20 ChronoGauge SFS Reporter Genes (colored by peak CT)', loc='left', fontweight='bold', fontsize=11)

    for i, (_, r) in enumerate(top20.iterrows()):
        dmae = r['delta_mae_min']
        ax_a.text(r['n_models'] + 0.4, i, f"+{dmae:.1f}m" if dmae >= 0 else f"{dmae:.1f}m",
                  va='center', fontsize=7.5, color='#374151')
    ax_a.set_xlim(0, top20['n_models'].max() + 5.5)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar_a = fig.colorbar(sm, ax=ax_a, pad=0.02, fraction=0.035)
    cbar_a.set_label('Peak CT (h)', fontsize=8.5)
    cbar_a.set_ticks([0, 6, 12, 18, 24])

    # --- Panel B: Counterfactual Flight -> Ground Gene-Swap Attribution Heatmap ---
    ax_b = fig.add_subplot(gs[0, 1])
    studies_order = ['OSD-321', 'OSD-193', 'OSD-281', 'OSD-38', 'OSD-522']
    top_cf_genes = (
        cf_df.groupby('gene')['abs_delta_shift_minutes'].max()
        .sort_values(ascending=False).head(12).index.tolist()
    )
    piv_cf = cf_df[cf_df['gene'].isin(top_cf_genes)].pivot(
        index='gene', columns='osd_id', values='delta_shift_minutes'
    )
    piv_cf = piv_cf.reindex(index=top_cf_genes, columns=[s for s in studies_order if s in piv_cf.columns])

    sym_map = genes_df.set_index('gene')['symbol'].to_dict()
    row_labels_b = [
        f"{sym_map.get(g, g)} ({g})" if sym_map.get(g, g) != g else g
        for g in piv_cf.index
    ]

    vmax_b = max(4.0, float(np.nanmax(np.abs(piv_cf.values))))
    im = ax_b.imshow(piv_cf.values, aspect='auto', cmap='RdBu_r', vmin=-vmax_b, vmax=vmax_b)
    ax_b.set_xticks(range(len(piv_cf.columns)))
    ax_b.set_xticklabels(piv_cf.columns, rotation=30, ha='right', fontsize=8.5)
    ax_b.set_yticks(range(len(piv_cf.index)))
    ax_b.set_yticklabels(row_labels_b, fontsize=8)
    ax_b.set_title('B  Counterfactual Flight-to-Ground Swap (ΔPhase Shift, min)', loc='left', fontweight='bold', fontsize=11)

    for r_i in range(piv_cf.shape[0]):
        for c_i in range(piv_cf.shape[1]):
            val = piv_cf.iloc[r_i, c_i]
            if pd.notna(val):
                txt_col = 'white' if abs(val) > vmax_b * 0.55 else '#111827'
                ax_b.text(c_i, r_i, f"{val:+.1f}", ha='center', va='center', fontsize=7.5, color=txt_col)

    cbar_b = fig.colorbar(im, ax=ax_b, pad=0.02, fraction=0.035)
    cbar_b.set_label('Δ Shift when swapped to GC (min)', fontsize=8.5)

    # --- Panel C: 5-Study Ground vs Flight Box Plots for 4 Key Dysregulated Reporters ---
    panel_c_genes = [
        ('AT1G06040', 'STO / BBX24 (Morning)'),
        ('AT4G26130', 'AT4G26130 (Midday)'),
        ('AT5G02810', 'PRR7 (Morning Clock)'),
        ('AT1G37130', 'NIA2 (Night Output)'),
    ]
    sub_gs = gs[1, :].subgridspec(1, 4, wspace=0.22)
    rng = np.random.default_rng(7)

    for g_idx, (gene_id, title_txt) in enumerate(panel_c_genes):
        ax_c = fig.add_subplot(sub_gs[0, g_idx])
        g_sub = flight_expr_df[flight_expr_df['gene'] == gene_id]
        present_studies = [s for s in studies_order if s in g_sub['osd_id'].unique()]
        all_c_vals = []

        for s_i, osd_id in enumerate(present_studies):
            base_x = s_i * 2.2
            for cond, offset, col in [('ground_control', -0.32, PHYLO_COLORS['blue']),
                                      ('flight', 0.32, PHYLO_COLORS['orange'])]:
                vals = g_sub[(g_sub['osd_id'] == osd_id) & (g_sub['condition'] == cond)]['z_anchored'].dropna().values
                all_c_vals.extend(vals.tolist())
                if len(vals) == 0:
                    continue
                bp = ax_c.boxplot(
                    [vals], positions=[base_x + offset], widths=0.48, patch_artist=True, showfliers=False,
                    medianprops={'color': 'black', 'linewidth': 1.3},
                    whiskerprops={'color': '#4B5563', 'linewidth': 0.9},
                    capprops={'color': '#4B5563', 'linewidth': 0.9},
                )
                bp['boxes'][0].set_facecolor(col)
                bp['boxes'][0].set_alpha(0.68)
                ax_c.scatter(rng.normal(base_x + offset, 0.05, size=len(vals)), vals,
                             color=col, edgecolors='black', linewidths=0.3, s=11, alpha=0.8, zorder=4)

            s_rows = g_sub[g_sub['osd_id'] == osd_id]
            fdr = float(s_rows['adj_p_val'].iloc[0]) if len(s_rows) > 0 else 1.0
            stars = _fdr_stars(fdr)
            if stars != 'ns' and len(s_rows) > 0:
                ax_c.text(base_x, float(s_rows['z_anchored'].max()) + 0.15, stars,
                          ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#B91C1C')

        ax_c.axhline(0, color='#9CA3AF', linestyle='--', linewidth=0.8, alpha=0.5)
        ax_c.set_xticks([i * 2.2 for i in range(len(present_studies))])
        ax_c.set_xticklabels(present_studies, rotation=32, ha='right', fontsize=8)
        ax_c.set_title(title_txt, fontweight='bold', fontsize=9.5)
        if g_idx == 0:
            ax_c.set_ylabel('Oscillation-anchored Z-score', fontsize=9)
        if all_c_vals:
            ymin_c, ymax_c = min(all_c_vals), max(all_c_vals)
            yr_c = max(ymax_c - ymin_c, 1.5)
            ax_c.set_ylim(ymin_c - 0.12 * yr_c, ymax_c + 0.25 * yr_c)

    fig.text(0.09, 0.445, 'C  Multi-Cohort Ground Control (Blue) vs. Spaceflight (Orange) Expression Across Key Studies',
             fontsize=11, fontweight='bold')
    fig.suptitle('Explainable AI: ChronoGauge Feature Importance, Counterfactual Drivers, and 5-Cohort Box Plots',
                 fontsize=13.5, fontweight='bold', y=0.97)
    return save_figure(fig, output_dir, 'figS9_xai_feature_attribution')


if __name__ == "__main__":
    print("Figure generation module loaded successfully.")
    print("This module is called by the main analysis pipeline.")
    print("Available functions:")
    for name in dir():
        if name.startswith('fig'):
            print(f"  - {name}")
