"""Build a small pool of (EQ setting, CLAP embedding) pairs and query it with words."""
import sys, time
import numpy as np
import torch
import text2fx.core as core
from msclap import CLAP

CLIP = 'text2fx/assets/guitar.wav'
WORDS = ['sharp', 'dull']
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
SEED = 0

sig = core.preprocess_audio(CLIP)
ch = core.create_channel(['eq'])

# Sobol covers the 18-dim parameter space better than uniform random
settings = torch.quasirandom.SobolEngine(dimension=ch.num_params, scramble=True, seed=SEED).draw(N)

paths = []
for i in range(N):
    out = ch(sig, settings[i:i+1]).normalize(-24)
    p = f'pool/{i:05d}.wav'
    core.export_sig(out, p)
    paths.append(p)

clap = CLAP(version='2023', use_cuda=False)

t0 = time.time()
embs = []
for i in range(0, N, 32):
    embs.append(clap.get_audio_embeddings(paths[i:i+32]))
E = torch.cat(embs)
E = E / E.norm(dim=-1, keepdim=True)
print(f'embedded {N} clips in {time.time()-t0:.1f}s  ({(time.time()-t0)/N*1000:.0f} ms each)')

T = clap.get_text_embeddings([f'this sound is {w}' for w in WORDS])
T = T / T.norm(dim=-1, keepdim=True)

sims = E @ T.T                      # (N, n_words)
np.savez('pool.npz', params=settings.numpy(), emb=E.detach().numpy(), clip=CLIP, words=WORDS, seed=SEED)

# spectral report: energy change per band vs the unprocessed clip
def bands(x, sr=44100):
    X = np.abs(np.fft.rfft(x)); f = np.fft.rfftfreq(len(x), 1/sr)
    return [X[(f >= lo) & (f < hi)].sum() for lo, hi in [(20,250),(250,1000),(1000,4000),(4000,8000),(8000,20000)]]

ref = bands(sig.samples.detach().numpy().ravel())
for j, w in enumerate(WORDS):
    k = int(sims[:, j].argmax())
    out = ch(sig, settings[k:k+1]).normalize(-24)
    core.export_sig(out, f'picks/{w}.wav')
    b = bands(out.samples.detach().numpy().ravel())
    delta = [20*np.log10((x+1e-9)/(r+1e-9)) for x, r in zip(b, ref)]
    print(f'{w:>6}: idx {k:4d}  cos {sims[k,j]:.4f}  '
          f'bands dB [20-250 {delta[0]:+5.1f}] [250-1k {delta[1]:+5.1f}] [1k-4k {delta[2]:+5.1f}] '
          f'[4k-8k {delta[3]:+5.1f}] [8k-20k {delta[4]:+5.1f}]')
