"""Build the pool: the same N EQ settings applied to every clip, CLAP-embedded, plus each clip's dry embedding.
Usage: python pool.py [N]"""
import sys, time
import numpy as np
import torch
import text2fx.core as core
from common import CLIPS, LUFS, load_clip, channel, load_clap, unit, vocab_mean

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
SEED = 0

def make_rand_eq_settings(n, seed=0) -> torch.Tensor:
    # n EQ settings where
    # dimension=18 are 
    # EQs 6 bands (low_shelf, band0, band1, band2, band3, high_shelf) 
    # times 
    # 3 knobs (gain_db, cutoff_freq, q_factor)
    # seed for repeatable settings. seed=0 n=500 will always make the same settings
    # scramble=true: random but still evenly spread, without it seed is ignored and first settings are all 0 / 0.5
    # Sobol covers the 18-dim parameter space better than uniform random
    sobol = torch.quasirandom.SobolEngine(dimension=18, scramble=True, seed=seed)
    return sobol.draw(n)

settings = make_rand_eq_settings(N)
clap = load_clap()
ch = channel()

def batch_embed(audio_files): # for bigger pool sizes
    batches = []
    for i in range(0, len(audio_files), 32):
        batch = audio_files[i:i+32]
        batches.append(clap.get_audio_embeddings(batch))        
    all_embeddings = torch.cat(batches)
    return unit(all_embeddings)

def embed(audio_files): # fine for 500 x n_audio_files to test
    return unit(clap.get_audio_embeddings(audio_files))

def in_memory_embed(audio): 
    # an embedding function that just uses audio in memory instead of writing
    # entire pool onto disk before encoding it. 
    # a big pool could mean many useless GBs written to disk
    pass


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
