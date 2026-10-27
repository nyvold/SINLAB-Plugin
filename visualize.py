"""Visualise the pool with PCA: raw embeddings vs differences, and where prompts point.
Usage: python visualize.py ["underwater" "sharp as a knife" ...]   ->  demo/pool_pca.png"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from text2fx.constants import EQ_freq_bands
from common import load_clap, load_pool, deltas, unit, text_directions, channel, eq_curve

prompts = sys.argv[1:] or ['underwater', 'sharp as a knife', 'gloomy', 'warm', 'cold']
settings, clips, dry, emb, text_mean = load_pool()
C, N, _ = emb.shape


def pca(X, k=2):
    """Project rows of X onto its k main directions; also return those directions and the mean."""
    mu = X.mean(0)
    _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return (X - mu) @ Vt[:k].T, Vt[:k], (s[:k] ** 2 / (s ** 2).sum())


raw = emb.reshape(C * N, -1).numpy()
dif = unit(deltas(dry, emb)).reshape(C * N, -1).numpy()
P_raw, _, v_raw = pca(raw)
P_dif, V_dif, v_dif = pca(dif)
clip_id = np.repeat(np.arange(C), N)

# what each setting does: treble-vs-bass slope of its EQ curve (dB per decade)
tilt = np.polyfit(np.log10(EQ_freq_bands), eq_curve(channel(), settings).T, 1)[0]
tilt = np.tile(tilt, C)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
colors = plt.cm.tab10.colors
for ax, P, v, title in [(axes[0], P_raw, v_raw, 'Idea 1: raw embeddings, coloured by clip'),
                        (axes[1], P_dif, v_dif, 'Idea 2: differences (processed - original), coloured by clip')]:
    for c in range(C):
        m = clip_id == c
        ax.scatter(P[m, 0], P[m, 1], s=6, alpha=0.5, color=colors[c], label=clips[c])
    ax.set(title=title, xlabel=f'PC1 ({v[0]:.0%} of variation)', ylabel=f'PC2 ({v[1]:.0%})')
    ax.legend(frameon=False, markerscale=3)

ax = axes[2]
lim = np.abs(tilt).max()
sc = ax.scatter(P_dif[:, 0], P_dif[:, 1], s=6, alpha=0.6, c=tilt, cmap='coolwarm', vmin=-lim, vmax=lim)
fig.colorbar(sc, ax=ax, label='EQ tilt: bass boost (blue) ... treble boost (red), dB/decade')
# prompt directions live in the same space; project them onto the same two axes, scaled for visibility
Q = text_directions(load_clap(), prompts, text_mean).numpy() @ V_dif.T
Q = Q / np.abs(Q).max() * np.abs(P_dif).max() * 0.8
for q, p in zip(Q, prompts):
    ax.annotate('', xy=q, xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=2, color='black'))
    ax.text(*q * 1.08, p, fontsize=10, ha='center', fontweight='bold')
ax.set(title='Differences coloured by what the EQ does, with prompt directions',
       xlabel=f'PC1 ({v_dif[0]:.0%})', ylabel=f'PC2 ({v_dif[1]:.0%})')

fig.tight_layout()
fig.savefig('demo/pool_pca.png', dpi=130)
print('written to demo/pool_pca.png')
for q, p in zip(Q, prompts):
    print(f'{p:>18}: arrow ({q[0]:+.2f}, {q[1]:+.2f})')
