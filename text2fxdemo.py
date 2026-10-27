"""Prompt Text2FX on its own (unmodified Text2FX, run on CPU).
Usage: python text2fxdemo.py "underwater" text2fx/assets/guitar.wav [--restarts 3] [--iters 600]
The paper uses 3 restarts x 600 iterations (about 6 min on CPU); the default here is 1 restart (about 2 min).
Writes demo/<description>/: original.wav, text2fx.wav, text2fx.json (editable knobs, see render.py)"""
import argparse, functools, json, time
from pathlib import Path
import torch
import text2fx.core as core
import text2fx.msclap as t2f_msclap
import text2fx.__main__ as t2f
from msclap import CLAP
from common import LUFS, channel, unit, text_emb, prompt, eq_curve, band_table, knobs

ap = argparse.ArgumentParser()
ap.add_argument('description')
ap.add_argument('soundfile')
ap.add_argument('--restarts', type=int, default=1)
ap.add_argument('--iters', type=int, default=600)
a = ap.parse_args()
out = f'demo/{a.description}'

# Text2FX's CLAP wrapper hardcodes CUDA, which fails on a Mac: swap in a CPU version at runtime
t2f_msclap.CLAP = functools.partial(CLAP, use_cuda=False)
wrapper = t2f_msclap.MSCLAPWrapper()
t2f.get_model = lambda name: wrapper
clap = wrapper.clap_model

ch = channel()
sig = core.preprocess_audio(a.soundfile)
core.export_sig(sig.clone().normalize(LUFS), f'{out}/original.wav')
e_in = unit(clap.get_audio_embeddings([f'{out}/original.wav']))[0]
target = unit(text_emb(clap, [prompt(a.description)]) - text_emb(clap, [f'this sound is not {a.description}']))[0]


def score(setting, path):
    """Text2FX's own objective, used to keep the best restart: cos(audio change, text change)."""
    core.export_sig(ch(sig, setting).normalize(LUFS), path)
    return float(unit(unit(clap.get_audio_embeddings([path]))[0] - e_in) @ target)


t0 = time.time()
runs = []
for r in range(a.restarts):
    _, raw, _ = t2f.text2fx('ms_clap', a.soundfile, a.description, ch, device='cpu',
                            n_iters=a.iters, criterion='directional_loss')
    s = torch.sigmoid(raw.detach().reshape(1, -1))
    runs.append((score(s, f'{out}/text2fx_restart{r + 1}.wav'), s))
dt = time.time() - t0
best = max(runs, key=lambda x: x[0])[1]

core.export_sig(ch(sig, best).normalize(LUFS), f'{out}/text2fx.wav')
json.dump({'clip': Path(a.soundfile).stem, 'word': a.description, 'method': 'text2fx', 'knobs': knobs(ch, best[0])},
          open(f'{out}/text2fx.json', 'w'), indent=2)

print(f'\nText2FX "{a.description}" on {a.soundfile}: {a.restarts} x {a.iters} iterations in {dt:.0f} s')
print('   20-250  250-1k   1k-4k   4k-8k  8k-20k   (dB)')
print('  ' + '  '.join(f'{v:+6.1f}' for v in band_table(eq_curve(ch, best)[0])))
print(f'listen:  afplay "{out}/original.wav"; afplay "{out}/text2fx.wav"')
