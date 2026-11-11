"""Build the pool: the same N EQ settings applied to every clip, CLAP-embedded, plus each clip's dry embedding.
Usage: python pool.py [N]"""
import sys, time
import numpy as np
import torch
import text2fx.core as core
from common import CLIPS, LUFS, RENDERS, POOL, load_clip, channel, load_clap, unit, vocab_mean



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


def batch_embed(clap, audio_files): # for bigger pool sizes
    batches = []
    for i in range(0, len(audio_files), 32):
        batch = audio_files[i:i+32]
        batches.append(clap.get_audio_embeddings(batch))        
    all_embeddings = torch.cat(batches)
    return unit(all_embeddings)

def in_memory_embed(audio): 
    # an embedding function that just uses audio in memory instead of writing
    # entire pool onto disk before encoding it. 
    # a big pool could mean many useless GBs written to disk
    pass

def build(eq, clap, settings):
    dry, emb = [], []
    for c in CLIPS:
        t0 = time.time()
        sig = load_clip(c)
        core.export_sig(sig.clone().normalize(LUFS), f'{RENDERS}/{c}/dry.wav')
        paths, clipped = [], 0
        for i in range(len(settings)):
            out = eq(sig, settings[i:i+1]).normalize(LUFS) # LUFS = loudness units relative to full scale
            clipped += int(out.audio_data.abs().max() > 1)
            p = f'{RENDERS}/{c}/{i:05d}.wav' # temporary before in-memory embedding
            core.export_sig(out, p)
            paths.append(p)
        dry.append(batch_embed(clap, [f'{RENDERS}/{c}/dry.wav'])[0])
        emb.append(batch_embed(clap, paths))
        print(f'{c:>12}: {len(settings)} settings in {time.time()-t0:.0f}s  ({clipped} clipped on export)')
    return dry, emb

def save_pool(settings, seed, dry, emb, text_mean, path=POOL):
    np.savez(
        path, 
        params=settings.numpy(), 
        clips=CLIPS, 
        seed=seed, 
        dry=torch.stack(dry).numpy(), 
        emb=torch.stack(emb).numpy(), 
        text_mean=text_mean.numpy())
    
if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    SEED = 0

    settings = make_rand_eq_settings(N, SEED)
    clap = load_clap()
    eq = channel()

    dry, emb = build(eq, clap, settings)
    save_pool(settings, SEED, dry, emb, vocab_mean(clap))
    print(f'saved pool.npz: {len(CLIPS)} clips x {N} settings')
