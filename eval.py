"""Is the delta idea (idea 2) going in the right direction? Runs every check on pool.npz.
Usage: python eval.py"""
import time
import numpy as np
import torch
from text2fx.constants import EQ_freq_bands
from common import (load_clap, load_pool, deltas, unit, text_emb, prompt, text_directions,
                    channel, eq_curve, socialeq, corr)

rng = np.random.default_rng(0)
settings, clips, dry, emb, text_mean = load_pool()
C, N, _ = emb.shape
ch = channel()
curves = eq_curve(ch, settings)        # (N, 40) what each setting does, independent of any recording
E = emb                                # idea 1: processed clip embeddings
D = unit(deltas(dry, emb))             # idea 2: processed minus original


def ci(x, n=5000):
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def rank(x):
    return np.argsort(np.argsort(x))


print(f'pool: {C} clips x {N} settings ({", ".join(clips)})\n')

# 1. Does subtracting the original remove what the clip is? -----------------------------------
print('1. Same EQ setting on two different clips: do their vectors match?')
print(f'   {"":>8}  {"cos same setting":>17}  {"cos diff setting":>17}  {"top-1 match":>11}  {"rank corr w/ EQ curve":>21}')
i, j = rng.integers(0, N, 20000), rng.integers(0, N, 20000)
a = rng.integers(0, C, 20000)
b = (a + rng.integers(1, C, 20000)) % C            # always a different clip
curve_r = corr(curves[i], curves[j])
for name, X in [('idea 1', E), ('idea 2', D)]:
    same, other, top1 = [], [], []
    for p in range(C):
        for q in range(C):
            if p != q:
                S = (X[p] @ X[q].T).numpy()
                same.append(np.diag(S).mean())
                other.append((S.sum() - np.trace(S)) / (N * N - N))
                top1.append((S.argmax(1) == np.arange(N)).mean())
    ta, tb, ti, tj = (torch.as_tensor(v) for v in (a, b, i, j))
    rc = np.corrcoef(rank((X[ta, ti] * X[tb, tj]).sum(-1).numpy()), rank(curve_r))[0, 1]
    print(f'   {name:>8}  {np.mean(same):17.3f}  {np.mean(other):17.3f}  {np.mean(top1):10.1%}  {rc:21.2f}')
print(f'   (top-1 match: the nearest entry on the other clip is the same setting; chance = {1/N:.1%})\n')

# 2. Do the picks agree with what people chose in SocialEQ? -----------------------------------
vocab = socialeq()
evalset = socialeq(min_num=5)
OPPOSITES = [('warm', 'cold'), ('bright', 'dark'), ('sharp', 'dull'), ('heavy', 'light'),
             ('soft', 'harsh'), ('clear', 'muddy')]
# hand-picked: SocialEQ words (>=5 raters) that describe timbre, leaving out moods ('happy'), level ('loud'),
# and noise ('hello', 'rock')
TIMBRE = ['warm', 'cold', 'bright', 'dark', 'sharp', 'dull', 'crisp', 'tinny', 'heavy', 'light', 'deep', 'clear',
          'harsh', 'soft', 'smooth', 'shrill', 'hollow', 'mellow', 'raspy', 'crunchy', 'airy', 'hard', 'rich',
          'muffled', 'clean']
words = list(evalset) + sorted({w for p in OPPOSITES for w in p} - set(evalset))
G = np.stack([vocab[w][0] for w in words])
num = np.array([vocab[w][1] for w in words])
timbre = np.isin(words, TIMBRE) & (num >= 5)

clap = load_clap()
Q1 = text_emb(clap, [prompt(w) for w in words])
Qn = text_directions(clap, words, 'not')
Qm = text_directions(clap, words, text_mean)

same = [[c] for c in range(C)]
others = [[o for o in range(C) if o != c] for c in range(C)]


def picks(P, Q, search):
    """Setting index picked for each (target clip, word)."""
    return np.stack([(torch.einsum('cnd,wd->wcn', P[s], Q).flatten(1).argmax(1) % N).numpy() for s in search])


methods = {'idea 1, same clip': (E, Q1, same),
           'idea 2 (not), same clip': (D, Qn, same),
           'idea 2 (mean), same clip': (D, Qm, same),
           'idea 2 (not), other clips': (D, Qn, others),
           'idea 2 (mean), other clips': (D, Qm, others)}
K = {m: picks(*v) for m, v in methods.items()}

R = corr(curves[:, None, :], G[None])               # (N, W) every setting vs every word's crowd curve
PCT = (R[None] < R[:, None]).mean(1) * 100          # (N, W) percentile of each setting within the pool

print('2. Agreement with SocialEQ (people\'s EQ curves for the same word)')
print('   r = correlation of curve shapes; pct = how the pick ranks among all pool settings (random = 50)')
sets = {'reliable words (>=16 raters)': num >= 16, 'timbre words (hand-picked, >=5 raters)': timbre,
        'all words (>=5 raters)': num >= 5}
for label, mask in sets.items():
    print(f'\n   {label}: {mask.sum()} words')
    print(f'   {"":>28}  {"mean r":>7}  {"pct":>5}  {"95% CI":>13}  {"r > 0":>6}')
    rows = {'random setting': (R.mean(0), np.full(len(words), 50.0), (R > 0).mean(0))}
    for m, k in K.items():
        r = np.take_along_axis(R.T[None], k[..., None], -1)[..., 0]            # (C, W)
        pc = np.take_along_axis(PCT.T[None], k[..., None], -1)[..., 0]
        rows[m] = (r.mean(0), pc.mean(0), (r > 0).mean(0))
    rows['best setting in pool (ceiling)'] = (R.max(0), np.full(len(words), 100.0), (R.max(0) > 0) * 1.0)
    for m, (r, pc, pos) in rows.items():
        lo, hi = ci(pc[mask]) if m not in ('random setting', 'best setting in pool (ceiling)') else (np.nan, np.nan)
        cis = f'[{lo:4.0f}, {hi:4.0f}]' if not np.isnan(lo) else ''
        print(f'   {m:>30}  {r[mask].mean():+7.2f}  {pc[mask].mean():5.0f}  {cis:>13}  {pos[mask].mean():6.0%}')
    if label.startswith('all'):
        pcs = {m: np.take_along_axis(PCT.T[None], k[..., None], -1)[..., 0].mean(0)[mask] for m, k in K.items()}
        best2 = max([m for m in K if 'same' in m and 'idea 2' in m], key=lambda m: pcs[m].mean())
        for x, y in [(best2, 'idea 1, same clip'), (best2.replace('same clip', 'other clips'), best2)]:
            d = pcs[x] - pcs[y]
            lo, hi = ci(d)
            print(f'   {x} minus {y}: {d.mean():+.0f} pct points [{lo:+.0f}, {hi:+.0f}]')

print('\n   per word, r with SocialEQ (mean over the 4 clips):')
head = ['warm', 'cold', 'bright', 'dark', 'sharp', 'dull', 'soft', 'harsh', 'heavy', 'clear', 'tinny', 'crisp']
print(f'   {"":>28}' + ''.join(f'{w:>7}' for w in head))
for m, k in K.items():
    r = np.take_along_axis(R.T[None], k[..., None], -1)[..., 0].mean(0)
    print(f'   {m:>28}' + ''.join(f'{r[words.index(w)]:+7.2f}' for w in head))
print(f'   {"best setting in pool":>28}' + ''.join(f'{R.max(0)[words.index(w)]:+7.2f}' for w in head))

# 3. Do opposite words get opposite curves? ---------------------------------------------------
print('\n3. Opposite words: correlation between the two picked curves (opposite = negative)')
short = ['1 same', '2 not same', '2 mean same', '2 not other', '2 mean other']
print(f'   {"":>14}  {"SocialEQ":>8}' + ''.join(f'  {m:>12}' for m in short))
for w1, w2 in OPPOSITES + [('warm', 'bright')]:
    x, y = words.index(w1), words.index(w2)
    cells = ''.join(f'  {np.mean([corr(curves[k[c, x]], curves[k[c, y]]) for c in range(C)]):+12.2f}' for k in K.values())
    print(f'   {w1 + "/" + w2:>14}  {corr(G[x], G[y]):+8.2f}' + cells)

# 4. Does one pool entry win for most words? -------------------------------------------------
print('\n4. Dominant entries (over all words >=5 raters, per clip, averaged)')
mask = num >= 5
for m, k in K.items():
    distinct = np.mean([len(set(k[c, mask])) / mask.sum() for c in range(C)])
    top = np.mean([np.bincount(k[c, mask]).max() / mask.sum() for c in range(C)])
    print(f'   {m:>28}: {distinct:4.0%} of words get a distinct setting; most common pick wins {top:4.0%}')

# 5. Does a pick from the other clips work on the target clip (by CLAP's own measure)? ---------
print('\n5. Using a setting found on other clips: how much of the same-clip score is kept (CLAP\'s own measure)')
for anchor, Q in [('not', Qn), ('mean', Qm)]:
    S = torch.einsum('cnd,wd->cwn', D, Q).numpy()      # (C, W, N) score of every setting on every clip
    ks, ko = K[f'idea 2 ({anchor}), same clip'], K[f'idea 2 ({anchor}), other clips']
    s_same = np.take_along_axis(S, ks[..., None], -1)[..., 0]
    s_other = np.take_along_axis(S, ko[..., None], -1)[..., 0]
    s_rand = S.mean(-1)
    kept = ((s_other - s_rand) / (s_same - s_rand))[:, mask].mean()
    print(f'   anchor {anchor:>4}: same clip {s_same[:, mask].mean():.3f}, other clips {s_other[:, mask].mean():.3f}, '
          f'random {s_rand[:, mask].mean():.3f}  ->  keeps {kept:.0%} of the gain over random')

# 6. Speed --------------------------------------------------------------------------------------
print('\n6. Speed (CPU)')
for anchor in ['not', text_mean]:
    t = []
    for w in ['warm', 'bright', 'dark', 'sharp', 'soft']:
        t0 = time.time()
        q = text_directions(clap, [w], anchor)
        int(torch.einsum('cnd,d->cn', D, q[0]).argmax())
        t.append(time.time() - t0)
    name = 'not' if isinstance(anchor, str) else 'mean'
    print(f'   one query, anchor {name} (text embedding + search over {C * N} entries): {np.median(t)*1000:.0f} ms median')
t0 = time.time()
again = unit(clap.get_audio_embeddings(['pool/guitar/dry.wav']))
print(f'   one audio embedding: {(time.time()-t0)*1000:.0f} ms;  re-embedding guitar dry gives cos {(again[0] @ dry[0]).item():.4f} with the stored one')

# 7. Where does it break: CLAP's text side or its audio side? -----------------------------------
print('\n7. Where it breaks: text side or audio side?')
f = np.log10(np.array(EQ_freq_bands))
tilt_people = np.polyfit(f, G.T, 1)[0]          # treble-vs-bass slope of each word's crowd curve
tilt_pool = np.polyfit(f, curves.T, 1)[0]       # the same slope for each pool setting


def spearman(x, y):
    return np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]


print('   rank agreement = Spearman between CLAP\'s scores and people\'s agreement over all pool settings')
print('   tilt agrees    = CLAP and people agree whether the word means more treble or more bass')
print(f'   {"":>14}  {"rank agreement":>14}  {"|rank agreement|":>16}  {"tilt agrees":>11}   (timbre words / all)')
for name, P, Q in [('idea 1', E, Q1), ('idea 2 (not)', D, Qn), ('idea 2 (mean)', D, Qm)]:
    S = torch.einsum('cnd,wd->cwn', P, Q).numpy()
    rho = np.array([np.mean([spearman(S[c, w], R[:, w]) for c in range(C)]) for w in range(len(words))])
    tilt = np.array([np.mean([spearman(S[c, w], tilt_pool) for c in range(C)]) for w in range(len(words))])
    agree = np.sign(tilt) == np.sign(tilt_people)
    m = num >= 5
    print(f'   {name:>14}  {rho[timbre].mean():+6.2f} / {rho[m].mean():+5.2f}  '
          f'{np.abs(rho[timbre]).mean():8.2f} / {np.abs(rho[m]).mean():4.2f}  '
          f'{agree[timbre].mean():4.0%} / {agree[m].mean():4.0%}')
    if name == 'idea 2 (mean)':
        wrong = [words[w] for w in np.flatnonzero(timbre & ~agree)]
        print(f'   {"":>14}  timbre words where CLAP has the direction backwards: {", ".join(wrong)}')

# audio direction of what people mean: the settings that best match the crowd curve, per clip
top = np.argsort(-R, axis=0)[:25]
A = unit(torch.stack([D[:, top[:, w]].mean(1) - D.mean(1) for w in range(len(words))], 1))   # (C, W, dim)
print('\n   Opposite words: cos between the two words\' directions (opposite = negative)')
print(f'   {"":>14}  {"people":>6}  {"text (not)":>10}  {"text (mean)":>11}  {"audio":>6}')
for w1, w2 in OPPOSITES + [('warm', 'bright')]:
    x, y = words.index(w1), words.index(w2)
    print(f'   {w1 + "/" + w2:>14}  {corr(G[x], G[y]):+6.2f}  {(Qn[x] @ Qn[y]).item():+10.2f}  '
          f'{(Qm[x] @ Qm[y]).item():+11.2f}  {(A[:, x] * A[:, y]).sum(-1).mean().item():+6.2f}')
print('   people = SocialEQ curve correlation; text = CLAP text directions; '
      'audio = CLAP audio directions of the settings people would pick')
for name, Q in [('not', Qn), ('mean', Qm)]:
    al = (A * Q[None]).sum(-1).mean(0).numpy()
    print(f'   text ({name}) vs audio direction people would pick, cos: timbre {al[timbre].mean():+.3f}, '
          f'all {al[num >= 5].mean():+.3f}')
