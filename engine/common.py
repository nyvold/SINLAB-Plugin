"""Shared helpers for the retrieval MVP: clips, CLAP, text directions, EQ curves, knobs."""
import contextlib, io, json
from pathlib import Path
import numpy as np
import torch
from audiotools import AudioSignal
import text2fx.core as core
import text2fx.constants as t2f_constants
from text2fx.constants import EQ_freq_bands


def _download(url, folder):
    path = Path(folder) / url.split('/')[-1]
    torch.hub.download_url_to_file(url, str(path))
    return path


# Text2FX's LAION wrapper imports three names that its core.py no longer has (its LAION path went stale
# upstream). Hand them over at runtime instead of editing Text2FX.
core.PRETRAINED_DIR, core.DEVICE, core.download_file = t2f_constants.PRETRAINED_DIR, t2f_constants.DEVICE, _download
from text2fx.laionclap import LAIONCLAPWrapper  # noqa: E402  (must come after the lines above)

# paths are anchored to this file, so the scripts run from any folder
ENGINE = Path(__file__).resolve().parent         # SINLAB-Plugin/engine
ROOT = ENGINE.parent                              # SINLAB-Plugin
ASSETS = ROOT / 'assets'
SOCIALEQ = ROOT / 'data/socialeq/eqdescriptors.json'
POOL = ENGINE / 'pool.npz'                        # the pool, the only file a query needs
RENDERS = ROOT / 'pool'                           # wavs pool.py renders before embedding them
DEMO = ROOT / 'demo'                              # try.py and text2fxdemo.py write results here

CLIPS = sorted(p.stem for p in ASSETS.glob('*.wav'))  # every .wav in assets/ goes into the pool, by file name
LUFS = -24  # every clip, dry or processed, is normalised to this before embedding
BANDS = [(20, 250), (250, 1000), (1000, 4000), (4000, 8000), (8000, 20000)]


def load_clip(name):
    return core.preprocess_audio(ASSETS / f'{name}.wav')


def channel():
    return core.create_channel(['eq'])


class LaionClap:
    """LAION-CLAP, loaded and used exactly as Text2FX does (its LAIONCLAPWrapper):
    checkpoint 630k-audioset-best.pt, HTSAT-tiny audio encoder, RoBERTa text encoder, no fusion,
    audio resampled to 48 kHz and looped to 10 s. Embeddings have 512 dimensions.
    Same two methods msclap had, so pool.py and try.py don't care which CLAP this is."""

    def __init__(self):
        with contextlib.redirect_stdout(io.StringIO()):   # loading prints every parameter name
            self.text2fx = LAIONCLAPWrapper()             # downloads the checkpoint to text2fx/pretrained/ once

    def get_text_embeddings(self, texts):
        with torch.no_grad():
            return self.text2fx.get_text_embeddings(texts)

    def get_audio_embeddings(self, paths):
        """Wav files in, one embedding per file. Files in one call must have the same length."""
        signals = AudioSignal.batch([AudioSignal(p) for p in paths])
        with torch.no_grad():
            return self.text2fx.get_audio_embeddings(signals)


def load_clap():
    return LaionClap()


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def prompt(w):
    return f'this sound is {w}'


def text_emb(clap, texts):
    return unit(clap.get_text_embeddings(texts))


def vocab_mean(clap):
    """Average text embedding over SocialEQ's English vocabulary, the 'mean' anchor. Computed once, stored in the pool."""
    return text_emb(clap, [prompt(w) for w in socialeq()]).mean(0, keepdim=True)


def text_directions(clap, words, anchor):
    """Direction in CLAP's text space that 'applying the word' should move a sound.
    anchor='not':     "this sound is w" - "this sound is not w"  (Text2FX's directional loss)
    anchor=<tensor>:  "this sound is w" - a fixed anchor, e.g. vocab_mean()
    """
    T = text_emb(clap, [prompt(w) for w in words])
    A = text_emb(clap, [f'this sound is not {w}' for w in words]) if isinstance(anchor, str) and anchor == 'not' else anchor
    return unit(T - A)


def load_pool(path=POOL):
    d = np.load(path)
    return (torch.tensor(d['params']), [str(c) for c in d['clips']],
            torch.tensor(d['dry']), torch.tensor(d['emb']), torch.tensor(d['text_mean']))


def deltas(dry, emb):
    """Idea 2: what each setting changed, processed minus original, per clip. (C, N, D)"""
    return emb - dry[:, None, :]


def eq_curve(ch, settings, n=2**15, freqs=EQ_freq_bands):
    """Magnitude response (dB) of each normalised setting, by default at SocialEQ's 40 band frequencies.
    Measured on an impulse, so it describes the setting itself, not a particular recording."""
    x = torch.zeros(len(settings), 1, n)
    x[..., 0] = 1
    with torch.no_grad():
        y = ch.modules[0].process_normalized(x, settings)
    H = torch.fft.rfft(y, dim=-1).abs()[:, 0]
    f = torch.fft.rfftfreq(n, 1 / ch.sample_rate)
    idx = [int((f - b).abs().argmin()) for b in freqs]
    return (20 * torch.log10(H[:, idx] + 1e-9)).numpy()


def band_table(curve):
    """Average dB of a 40-point curve within each of the 5 report bands."""
    f = np.array(EQ_freq_bands)
    return [curve[(f >= lo) & (f < hi)].mean() for lo, hi in BANDS]


def knobs(ch, setting):
    """Readable values for one normalised setting, e.g. {'low_shelf_gain_db': 4.2, ...}."""
    ranges = ch.modules[0].param_ranges
    return {k: round(float(lo + v * (hi - lo)), 2) for (k, (lo, hi)), v in zip(ranges.items(), setting)}


def from_knobs(ch, values):
    ranges = ch.modules[0].param_ranges
    return torch.tensor([[min(max((values[k] - lo) / (hi - lo), 0.0), 1.0) for k, (lo, hi) in ranges.items()]])


def socialeq(min_num=1):
    """English SocialEQ words with at least min_num raters -> (40-band curve, number of raters)."""
    d = json.load(open(SOCIALEQ))
    return {x['word']: (np.array(x['settings']), x['num'])
            for x in d if x['lang'] == 'English' and x['num'] >= min_num}


def corr(a, b):
    """Pearson correlation of curve shapes (ignores overall level and scale), row-wise."""
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
