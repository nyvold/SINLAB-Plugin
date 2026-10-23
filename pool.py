"""Build the pool: the same N EQ settings applied to every clip, CLAP-embedded, plus each clip's dry embedding.
Usage: python pool.py [N]"""
import sys, time
import numpy as np
import torch
import text2fx.core as core
from common import CLIPS, LUFS, load_clip, channel, load_clap, unit, vocab_mean

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
SEED = 0

ch = channel()
# Sobol covers the 18-dim parameter space better than uniform random
settings = torch.quasirandom.SobolEngine(dimension=ch.num_params, scramble=True, seed=SEED).draw(N)
clap = load_clap()


def embed(paths):
    return unit(torch.cat([clap.get_audio_embeddings(paths[i:i+32]) for i in range(0, len(paths), 32)]))


dry, emb = [], []
for c in CLIPS:
    t0 = time.time()
    sig = load_clip(c)
    core.export_sig(sig.clone().normalize(LUFS), f'pool/{c}/dry.wav')
    paths, clipped = [], 0
    for i in range(N):
        out = ch(sig, settings[i:i+1]).normalize(LUFS)
        clipped += int(out.audio_data.abs().max() > 1)
        p = f'pool/{c}/{i:05d}.wav'
        core.export_sig(out, p)
        paths.append(p)
    dry.append(embed([f'pool/{c}/dry.wav'])[0])
    emb.append(embed(paths))
    print(f'{c:>12}: {N} settings in {time.time()-t0:.0f}s  ({clipped} clipped on export)')

np.savez('pool.npz', params=settings.numpy(), clips=CLIPS, seed=SEED,
         dry=torch.stack(dry).numpy(), emb=torch.stack(emb).numpy(), text_mean=vocab_mean(clap).numpy())
print(f'saved pool.npz: {len(CLIPS)} clips x {N} settings')
