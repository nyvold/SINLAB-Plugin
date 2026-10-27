"""Query the pool with any words.
Usage: python try.py warm bright dark --clip guitar --idea 2 --search same --anchor mean
  --idea 1      match the text against the processed clip's embedding (the original pool)
  --idea 2      match the text direction against processed-minus-original
  --search      same: only entries made from --clip | others: only entries from the other clips
"""
import argparse, json, time
import torch
import text2fx.core as core
from common import (LUFS, load_clip, channel, load_clap, load_pool, deltas, unit, text_emb, prompt,
                    text_directions, eq_curve, band_table, knobs, socialeq, corr)

ap = argparse.ArgumentParser()
ap.add_argument('words', nargs='*', default=['warm', 'cold', 'bright', 'dark', 'sharp', 'dull'])
ap.add_argument('--clip', default='guitar')
ap.add_argument('--idea', type=int, choices=[1, 2], default=2)
ap.add_argument('--search', choices=['same', 'others'], default='same')
ap.add_argument('--anchor', choices=['not', 'mean'], default='mean')
a = ap.parse_args()

settings, clips, dry, emb, text_mean = load_pool()
ch = channel()
seq = socialeq()
clap = load_clap()

t0 = time.time()
if a.idea == 1:
    Q, P = text_emb(clap, [prompt(w) for w in a.words]), emb
else:
    Q, P = text_directions(clap, a.words, 'not' if a.anchor == 'not' else text_mean), unit(deltas(dry, emb))
c = clips.index(a.clip)
search = [c] if a.search == 'same' else [i for i in range(len(clips)) if i != c]
scores = torch.einsum('cnd,wd->wcn', P[search], Q)        # (words, searched clips, settings)
best = scores.flatten(1).argmax(1)
src, k = best // len(settings), best % len(settings)
print(f'query: {(time.time()-t0)*1000:.0f} ms for {len(a.words)} words (text embedding + search)\n')

sig = load_clip(a.clip)
curves = eq_curve(ch, settings[k])
print(f'{"word":>10}  {"pick":>17}   20-250  250-1k   1k-4k   4k-8k  8k-20k   r(SocialEQ)')
for j, w in enumerate(a.words):
    s = settings[k[j]]
    core.export_sig(sig.clone().normalize(LUFS), f'demo/{w}/original.wav')
    core.export_sig(ch(sig, s[None]).normalize(LUFS), f'demo/{w}/retrieval.wav')
    json.dump({'clip': a.clip, 'word': w, 'knobs': knobs(ch, s)}, open(f'demo/{w}/retrieval.json', 'w'), indent=2)
    r = f'{corr(curves[j], seq[w][0]):+.2f}' if w in seq else '   -'
    pick = f'{clips[search[src[j]]]}:{int(k[j])}'
    print(f'{w:>10}  {pick:>17}  ' + '  '.join(f'{v:+6.1f}' for v in band_table(curves[j])) + f'   {r:>6}')
print(f'\nwritten to demo/<word>/ (retrieval.wav + editable retrieval.json) — e.g.  afplay "demo/{a.words[0]}/retrieval.wav"')
