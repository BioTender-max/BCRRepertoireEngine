import numpy as np; np.random.seed(42)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import shutil, os

# ── Parameters ──────────────────────────────────────────────────────────────
N_DONORS = 30
N_CLONO  = 5000

# ── Gene definitions ─────────────────────────────────────────────────────────
IGHV_genes = [f'IGHV{i}-{j}' for i in range(1, 8) for j in range(1, 5)][:25]
IGHJ_genes = [f'IGHJ{i}' for i in range(1, 7)]
N_V = len(IGHV_genes)
N_J = len(IGHJ_genes)

# ── Simulate BCR repertoire ───────────────────────────────────────────────────
v_freq_base = np.random.dirichlet(np.ones(N_V) * 0.8)
j_freq_base = np.random.dirichlet(np.ones(N_J) * 1.5)

v_usage = np.zeros((N_DONORS, N_V))
j_usage = np.zeros((N_DONORS, N_J))
shm_rates = np.zeros((N_DONORS, N_CLONO))
cdr3_lengths = np.zeros((N_DONORS, N_CLONO), dtype=int)
clone_freqs  = np.zeros((N_DONORS, N_CLONO))

for d in range(N_DONORS):
    v_usage[d] = np.random.dirichlet(v_freq_base * 10)
    j_usage[d] = np.random.dirichlet(j_freq_base * 10)
    # SHM rate: mutations per bp in V region (0-0.3)
    shm_rates[d] = np.random.beta(2, 10, N_CLONO) * 0.3
    cdr3_lengths[d] = np.random.normal(16, 3, N_CLONO).astype(int).clip(8, 30)
    raw = np.random.exponential(1, N_CLONO)
    clone_freqs[d] = np.sort(raw / raw.sum())[::-1]

# ── Affinity maturation trajectory ───────────────────────────────────────────
# SHM vs binding affinity (Kd): higher SHM → lower Kd (better binding)
shm_flat = shm_rates.flatten()
# Affinity: log(Kd) decreases with SHM (affinity maturation)
log_kd = -2 * shm_flat + np.random.normal(0, 0.5, len(shm_flat))
log_kd = log_kd - log_kd.min()   # shift to positive

# ── Clonal lineage tree ───────────────────────────────────────────────────────
# Simulate a simple lineage tree for one clone family
n_lineage = 20
lineage_shm = np.sort(np.random.exponential(0.05, n_lineage))
lineage_kd  = -2 * lineage_shm + np.random.normal(0, 0.1, n_lineage)

# ── Isotype distribution ──────────────────────────────────────────────────────
isotypes = ['IgM', 'IgG', 'IgA', 'IgE']
isotype_freq_base = np.array([0.25, 0.45, 0.25, 0.05])
isotype_freq = np.zeros((N_DONORS, len(isotypes)))
for d in range(N_DONORS):
    isotype_freq[d] = np.random.dirichlet(isotype_freq_base * 20)

# ── Memory vs naive B cell ratio ─────────────────────────────────────────────
memory_frac = np.random.beta(3, 5, N_DONORS)   # ~37% memory on average
naive_frac  = 1 - memory_frac

# ── Class switching ───────────────────────────────────────────────────────────
# Switching probability matrix (from → to)
switch_mat = np.array([
    [0.0, 0.5, 0.3, 0.2],   # IgM → IgG, IgA, IgE
    [0.0, 0.7, 0.2, 0.1],   # IgG → IgG, IgA, IgE
    [0.0, 0.3, 0.6, 0.1],   # IgA → IgG, IgA, IgE
    [0.0, 0.4, 0.3, 0.3],   # IgE → IgG, IgA, IgE
])
switch_mat = switch_mat / switch_mat.sum(axis=1, keepdims=True)

# ── Dashboard ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(20, 15))
fig.patch.set_facecolor('#0d1117')
fig.suptitle('BCR Repertoire Engine — Dashboard', color='white', fontsize=16, fontweight='bold', y=0.98)

def style_ax(ax, title, xlabel='', ylabel=''):
    ax.set_facecolor('#161b22')
    ax.set_title(title, color='white', fontsize=11, fontweight='bold')
    ax.set_xlabel(xlabel, color='#8b949e')
    ax.set_ylabel(ylabel, color='#8b949e')
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')

# Panel 1 — SHM rate distribution
ax = axes[0,0]
ax.hist(shm_rates.flatten(), bins=50, color='#58a6ff', edgecolor='#0d1117', alpha=0.85)
ax.axvline(shm_rates.mean(), color='#f78166', lw=2, ls='--',
           label=f'Mean={shm_rates.mean():.3f}')
style_ax(ax, 'Somatic Hypermutation Rate', 'SHM Rate (mut/bp)', 'Count')
ax.legend(fontsize=9, labelcolor='white', facecolor='#21262d', edgecolor='#30363d')

# Panel 2 — Affinity maturation curve
ax = axes[0,1]
# Bin SHM and show mean Kd
shm_bins = np.linspace(0, 0.3, 20)
shm_bin_idx = np.digitize(shm_flat, shm_bins)
kd_mean = [log_kd[shm_bin_idx==i].mean() if (shm_bin_idx==i).any() else np.nan
           for i in range(1, len(shm_bins))]
ax.plot(shm_bins[:-1], kd_mean, color='#3fb950', lw=2.5, marker='o', markersize=4)
ax.fill_between(shm_bins[:-1], kd_mean, alpha=0.3, color='#3fb950')
style_ax(ax, 'Affinity Maturation Trajectory', 'SHM Rate', 'Relative Affinity (−log Kd)')

# Panel 3 — IGHV gene usage
ax = axes[0,2]
v_mean = v_usage.mean(axis=0)
v_se   = v_usage.std(axis=0) / np.sqrt(N_DONORS)
ax.bar(range(N_V), v_mean, yerr=v_se, color='#d2a8ff', capsize=2,
       edgecolor='#0d1117', alpha=0.85)
ax.set_xticks(range(N_V))
ax.set_xticklabels(IGHV_genes, rotation=45, ha='right', color='white', fontsize=6)
style_ax(ax, 'IGHV Gene Usage', 'IGHV Gene', 'Mean Usage Frequency')

# Panel 4 — Clonal lineage tree (simplified)
ax = axes[1,0]
# Draw a simple tree: root at center, branches radiating
n_nodes = n_lineage
angles = np.linspace(0, 2*np.pi, n_nodes, endpoint=False)
radii  = lineage_shm / lineage_shm.max()
x_nodes = radii * np.cos(angles)
y_nodes = radii * np.sin(angles)
# Connect to root
for i in range(n_nodes):
    ax.plot([0, x_nodes[i]], [0, y_nodes[i]], color='#58a6ff', lw=1, alpha=0.6)
sc = ax.scatter(x_nodes, y_nodes, c=lineage_kd, cmap='RdYlGn_r', s=80, zorder=5)
ax.scatter([0], [0], c='white', s=150, zorder=6, marker='*')
plt.colorbar(sc, ax=ax, label='Relative Affinity')
style_ax(ax, 'Clonal Lineage Tree', '', '')
ax.axis('off')

# Panel 5 — Isotype distribution
ax = axes[1,1]
isotype_mean = isotype_freq.mean(axis=0)
isotype_se   = isotype_freq.std(axis=0) / np.sqrt(N_DONORS)
colors_iso = ['#58a6ff','#3fb950','#ffa657','#f78166']
bars = ax.bar(isotypes, isotype_mean*100, yerr=isotype_se*100, color=colors_iso,
              capsize=5, edgecolor='#0d1117', alpha=0.85)
for bar, val in zip(bars, isotype_mean*100):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f'{val:.1f}%', ha='center', va='bottom', color='white', fontsize=9)
style_ax(ax, 'Isotype Distribution', 'Isotype', 'Frequency (%)')

# Panel 6 — Memory vs naive ratio
ax = axes[1,2]
ax.scatter(range(N_DONORS), memory_frac*100, c='#3fb950', s=60, alpha=0.8, label='Memory')
ax.scatter(range(N_DONORS), naive_frac*100, c='#58a6ff', s=60, alpha=0.8, label='Naive')
ax.axhline(memory_frac.mean()*100, color='#3fb950', lw=2, ls='--', alpha=0.7)
ax.axhline(naive_frac.mean()*100, color='#58a6ff', lw=2, ls='--', alpha=0.7)
style_ax(ax, 'Memory vs Naive B Cell Ratio', 'Donor', 'Fraction (%)')
ax.legend(fontsize=8, labelcolor='white', facecolor='#21262d', edgecolor='#30363d')

# Panel 7 — CDR3 length distribution
ax = axes[2,0]
all_cdr3 = cdr3_lengths.flatten()
ax.hist(all_cdr3, bins=np.arange(7.5, 31.5), color='#ffa657', edgecolor='#0d1117',
        alpha=0.85, density=True)
ax.axvline(all_cdr3.mean(), color='white', lw=2, ls='--',
           label=f'Mean={all_cdr3.mean():.1f} aa')
style_ax(ax, 'CDR3 Length Distribution (BCR)', 'CDR3 Length (aa)', 'Density')
ax.legend(fontsize=9, labelcolor='white', facecolor='#21262d', edgecolor='#30363d')

# Panel 8 — Class switching matrix
ax = axes[2,1]
im = ax.imshow(switch_mat, cmap='Blues', vmin=0, vmax=1, interpolation='nearest')
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels(isotypes, color='white')
ax.set_yticklabels(isotypes, color='white')
for i in range(4):
    for j in range(4):
        ax.text(j, i, f'{switch_mat[i,j]:.2f}', ha='center', va='center',
                color='black' if switch_mat[i,j] > 0.5 else 'white', fontsize=10)
plt.colorbar(im, ax=ax, label='Switch Probability')
style_ax(ax, 'Class Switching Matrix', 'To Isotype', 'From Isotype')

# Panel 9 — Summary
ax = axes[2,2]
ax.axis('off')
style_ax(ax, 'Summary Statistics')
summary = [
    f'Donors: {N_DONORS}',
    f'Clonotypes/donor: {N_CLONO:,}',
    f'IGHV genes: {N_V}',
    f'IGHJ genes: {N_J}',
    f'Mean SHM rate: {shm_rates.mean():.4f} mut/bp',
    f'Mean CDR3 length: {all_cdr3.mean():.1f} aa',
    f'Mean memory fraction: {memory_frac.mean():.3f}',
    f'Mean IgG fraction: {isotype_mean[1]:.3f}',
    f'Mean IgM fraction: {isotype_mean[0]:.3f}',
    f'Lineage nodes: {n_lineage}',
]
for k, line in enumerate(summary):
    ax.text(0.05, 0.92 - k*0.09, line, transform=ax.transAxes,
            color='#e6edf3', fontsize=10, va='top')

plt.tight_layout(rect=[0, 0, 1, 0.97])
out_png = '/mnt/shared-workspace/shared/bcr_repertoire_engine_dashboard.png'
plt.savefig(out_png, dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f'Dashboard saved: {out_png}')

shutil.copy('/workspace/subagents/a29c645f/bcr_repertoire_engine.py',
            '/mnt/shared-workspace/shared/bcr_repertoire_engine.py')

print('\n=== KEY RESULTS: BCRRepertoireEngine ===')
print(f'Donors: {N_DONORS}, Clonotypes/donor: {N_CLONO:,}')
print(f'Mean SHM rate: {shm_rates.mean():.4f} mut/bp')
print(f'Mean CDR3 length: {all_cdr3.mean():.1f} aa')
print(f'Mean memory fraction: {memory_frac.mean():.3f}')
print(f'Isotype distribution: IgM={isotype_mean[0]:.3f}, IgG={isotype_mean[1]:.3f}, IgA={isotype_mean[2]:.3f}, IgE={isotype_mean[3]:.3f}')
