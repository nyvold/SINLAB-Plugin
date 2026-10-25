"""Side-by-side demo: retrieval (idea 2) vs Text2FX on one clip and one prompt.
Usage: python demo.py "underwater" [--clip guitar] [--restarts 3] [--iters 600]
Writes demo/<prompt>/: original/retrieval/text2fx .wav, editable .json (see render.py), curves.png"""
import argparse, functools, json, time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import text2fx.core as core
import text2fx.msclap as t2f_msclap
import text2fx.__main__ as t2f
from msclap import CLAP
from common import (LUFS, load_clip, channel, load_pool, deltas, unit, text_emb, prompt, text_directions,
                    eq_curve, band_table, knobs, socialeq, corr)

ap = argparse.ArgumentParser()
ap.add_argument('prompt')
ap.add_argument('--clip', default='guitar')
ap.add_argument('--restarts', type=int, default=3)
ap.add_argument('--iters', type=int, default=600)
a = ap.parse_args()
out = f'demo/{a.prompt}'

ch = channel()
settings, clips, dry, emb, text_mean = load_pool()
c = clips.index(a.clip)

# Text2FX's wrapper hardcodes CUDA; patch it and load it once so model loading is not timed
t2f_msclap.CLAP = functools.partial(CLAP, use_cuda=False)
wrapper = t2f_msclap.MSCLAPWrapper()
t2f.get_model = lambda name: wrapper
clap = wrapper.clap_model

# --- retrieval: one text direction, one search over the clip's pool entries ---
t0 = time.time()
q = text_directions(clap, [a.prompt], text_mean)[0]
k = int((unit(deltas(dry, emb))[c] @ q).argmax())
t_ret = time.time() - t0
s_ret = settings[k:k+1]

# --- Text2FX: per-instance optimisation, keep the restart its own objective likes best ---
sig = load_clip(a.clip)
t_not = unit(text_emb(clap, [prompt(a.prompt)]) - text_emb(clap, [f'this sound is not {a.prompt}']))[0]
core.export_sig(sig.clone().normalize(LUFS), f'{out}/original.wav')
e_in = unit(clap.get_audio_embeddings([f'{out}/original.wav']))[0]


def directional(setting, path):
    """Text2FX's objective: cos(audio change, text change with the 'not' anchor)."""
    core.export_sig(ch(sig, setting).normalize(LUFS), path)
    return float(unit(unit(clap.get_audio_embeddings([path]))[0] - e_in) @ t_not)


t_t2f, runs = [], []
for r in range(a.restarts):
    t0 = time.time()
    _, raw, _ = t2f.text2fx('ms_clap', f'text2fx/assets/{a.clip}.wav', a.prompt, ch, device='cpu',
                            n_iters=a.iters, criterion='directional_loss')
    t_t2f.append(time.time() - t0)
    s = torch.sigmoid(raw.detach().reshape(1, -1))
    runs.append((directional(s, f'{out}/text2fx_restart{r + 1}.wav'), s))
best = max(range(len(runs)), key=lambda i: runs[i][0])
s_t2f = runs[best][1]

# --- outputs ---
seq = socialeq()
rows = {'retrieval': (s_ret, t_ret), 'text2fx': (s_t2f, sum(t_t2f))}
for name, (s, _) in rows.items():
    core.export_sig(ch(sig, s).normalize(LUFS), f'{out}/{name}.wav')
    json.dump({'clip': a.clip, 'word': a.prompt, 'method': name, 'knobs': knobs(ch, s[0])},
              open(f'{out}/{name}.json', 'w'), indent=2)

print(f'\n"{a.prompt}" on {a.clip}  (Text2FX: {a.restarts} x {a.iters} iterations, kept restart {best + 1})')
print(f'{"":>10}  {"time":>9}   20-250  250-1k   1k-4k   4k-8k  8k-20k   r(SocialEQ)  Text2FX objective')
for name, (s, t) in rows.items():
    cv = eq_curve(ch, s)[0]
    r = f'{corr(cv, seq[a.prompt][0]):+.2f}' if a.prompt in seq else '-'
    print(f'{name:>10}  {t:8.2f}s  ' + '  '.join(f'{v:+6.1f}' for v in band_table(cv))
          + f'   {r:>11}  {directional(s, f"{out}/{name}.wav"):+17.3f}')
print(f'(retrieval time excludes building the pool for {a.clip}, about 37 s once per clip)')

f = np.geomspace(20, 20000, 300)
fig, ax = plt.subplots(figsize=(8, 4))
for name, (s, _) in rows.items():
    ax.plot(f, eq_curve(ch, s, freqs=f)[0], label=name, lw=2)
ax.axhline(0, color='grey', lw=0.8)
ax.set(xscale='log', xlabel='frequency (Hz)', ylabel='gain (dB)', title=f'"{a.prompt}" on {a.clip}')
if a.prompt in seq:
    from text2fx.constants import EQ_freq_bands
    ax2 = ax.twinx()
    ax2.plot(EQ_freq_bands, seq[a.prompt][0], 'k--', lw=1, label='SocialEQ (people, relative)')
    ax2.set_ylabel('SocialEQ (relative units)')
    ax2.legend(loc='lower right', frameon=False)
ax.legend(loc='lower left', frameon=False)
fig.tight_layout()
fig.savefig(f'{out}/curves.png', dpi=150)
print(f'written to {out}/ — listen: afplay "{out}/original.wav"; afplay "{out}/retrieval.wav"; afplay "{out}/text2fx.wav"')
