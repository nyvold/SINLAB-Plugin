"""Query the pool with any words: python try.py sharp dull warm muddy"""
import sys
import numpy as np, torch
import text2fx.core as core
from msclap import CLAP

CLIP = 'text2fx/assets/guitar.wav'
words = sys.argv[1:] or ['sharp', 'dull']

d = np.load('pool.npz', allow_pickle=True)
settings = torch.tensor(d['params'])
E = torch.tensor(d['emb'])

sig = core.preprocess_audio(CLIP)
ch = core.create_channel(['eq'])
core.export_sig(sig.clone().normalize(-24), 'picks/original.wav')

clap = CLAP(version='2023', use_cuda=False)
T = clap.get_text_embeddings([f'this sound is {w}' for w in words])
T = T / T.norm(dim=-1, keepdim=True)

def bands(x, sr=44100):
    X = np.abs(np.fft.rfft(x)); f = np.fft.rfftfreq(len(x), 1/sr)
    return np.array([X[(f >= lo) & (f < hi)].sum() for lo, hi in
                     [(20,250),(250,1000),(1000,4000),(4000,8000),(8000,20000)]])

ref = bands(sig.samples.detach().numpy().ravel())
print(f'{"word":>10}  {"idx":>5}   20-250  250-1k   1k-4k   4k-8k  8k-20k')
for j, w in enumerate(words):
    k = int((E @ T[j]).argmax())
    out = ch(sig, settings[k:k+1]).normalize(-24)
    core.export_sig(out, f'picks/{w}.wav')
    dB = 20*np.log10((bands(out.samples.detach().numpy().ravel())+1e-9)/(ref+1e-9))
    print(f'{w:>10}  {k:5d}  ' + '  '.join(f'{v:+6.1f}' for v in dB))
print('\nwritten to picks/ — listen with:  afplay picks/original.wav')
