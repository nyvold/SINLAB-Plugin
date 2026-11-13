"""Check an exported bundle by using it the way the C++ plugin will.

Only the bundle's files and its manifest are used: no torch or laion-clap, just numpy, ONNX Runtime
and the `tokenizers` library. Every result is compared with Python's answers in the bundle's parity/ folder.

This file is also the reference for the C++ rewrite. The plugin has four jobs, one function each:
    query()          prompt -> the best setting in the pool
    knob_values()    setting -> real knob values (dB, Hz, Q)
    eq_filter()      knob values -> biquad filter coefficients
    log_mel()        audio -> log-mel spectrogram, the audio model's input (for user-built pools later)

Usage: python engine/export/check_bundle.py [exports/eq-500-laion]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]                    # the repo root


# ---------------------------------------------------------------- small helpers

def read_json(path):
    with open(path) as f:
        return json.load(f)


def read_f32(path, shape):
    """Read a raw little-endian float32 file into an array of the given shape."""
    return np.fromfile(path, dtype='<f4').reshape(shape)


def unit(v):
    """Scale a vector to length 1."""
    return v / np.linalg.norm(v)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- loading

class Bundle:
    """Everything the plugin loads at startup."""

    def __init__(self, folder):
        folder = Path(folder)
        self.parity = folder / 'parity'
        self.manifest = read_json(folder / 'manifest.json')
        self.encoder = folder / self.manifest['encoder']['folder']

        # refuse an encoder the pool was not built with
        for model in ('text_model', 'audio_model'):
            if sha256(self.encoder / f'{model}.onnx') != self.manifest['encoder'][f'{model}_sha256']:
                raise ValueError(f'{model}.onnx is not the encoder this pool was built with')

        files = self.manifest['files']
        self.settings = read_f32(folder / files['settings']['file'], files['settings']['shape'])      # (500, 18)
        self.changes = read_f32(folder / files['changes']['file'], files['changes']['shape'])         # (4, 500, 512)
        self.text_mean = read_f32(folder / files['text_mean']['file'], files['text_mean']['shape'])   # (512,)
        self.clips = self.manifest['pool']['clips']
        self.prompt_template = self.manifest['query']['prompt_template']                              # "this sound is {}"
        self.eq = self.manifest['effects']['chain'][0]

        self.tokenizer = Tokenizer.from_file(str(self.encoder / 'tokenizer.json'))
        self.text_model = ort.InferenceSession(str(self.encoder / 'text_model.onnx'))
        self.audio_model = ort.InferenceSession(str(self.encoder / 'audio_model.onnx'))
        self.mel_filters = read_f32(self.encoder / 'mel_filters.f32', (513, 64))


# ---------------------------------------------------------------- the plugin's jobs

def query(bundle, user_prompt, clip):
    """Prompt -> index of the pool setting whose change best matches the prompt's direction."""
    text = bundle.prompt_template.format(user_prompt)
    token_ids = np.array([bundle.tokenizer.encode(text).ids], dtype=np.int64)
    text_embedding = bundle.text_model.run(None, {'input_ids': token_ids,
                                                  'attention_mask': np.ones_like(token_ids)})[0][0]
    direction = unit(unit(text_embedding) - bundle.text_mean)
    scores = bundle.changes[bundle.clips.index(clip)] @ direction
    return int(np.argmax(scores))


def knob_values(bundle, setting):
    """Normalised 0-1 setting -> real knob values, e.g. {'band0_gain_db': 3.2, ...}. Use these unrounded."""
    return {p['name']: p['min'] + value * (p['max'] - p['min'])
            for p, value in zip(bundle.eq['params'], setting)}


def eq_filter(kind, gain_db, freq, q, sample_rate):
    """One EQ band -> biquad coefficients [b0, b1, b2, a0, a1, a2], normalised so a0 = 1.
    Formulas from the RBJ Audio EQ Cookbook, the same ones the pool was rendered with."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sample_rate
    alpha = np.sin(w0) / (2 * q)
    cos_w0 = np.cos(w0)
    sqrt_A = np.sqrt(A)

    if kind == 'peaking':
        b = [1 + alpha * A, -2 * cos_w0, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cos_w0, 1 - alpha / A]
    elif kind == 'low_shelf':
        b = [A * ((A + 1) - (A - 1) * cos_w0 + 2 * sqrt_A * alpha),
             2 * A * ((A - 1) - (A + 1) * cos_w0),
             A * ((A + 1) - (A - 1) * cos_w0 - 2 * sqrt_A * alpha)]
        a = [(A + 1) + (A - 1) * cos_w0 + 2 * sqrt_A * alpha,
             -2 * ((A - 1) + (A + 1) * cos_w0),
             (A + 1) + (A - 1) * cos_w0 - 2 * sqrt_A * alpha]
    elif kind == 'high_shelf':
        b = [A * ((A + 1) + (A - 1) * cos_w0 + 2 * sqrt_A * alpha),
             -2 * A * ((A - 1) + (A + 1) * cos_w0),
             A * ((A + 1) + (A - 1) * cos_w0 - 2 * sqrt_A * alpha)]
        a = [(A + 1) - (A - 1) * cos_w0 + 2 * sqrt_A * alpha,
             2 * ((A - 1) - (A + 1) * cos_w0),
             (A + 1) - (A - 1) * cos_w0 - 2 * sqrt_A * alpha]
    else:
        raise ValueError(f'unknown filter {kind}')
    return np.array(b + a) / a[0]


def eq_filters(bundle, setting, sample_rate):
    """A whole setting -> one biquad per EQ band (6 bands)."""
    knobs = knob_values(bundle, setting)
    return [eq_filter(band['filter'], *(knobs[name] for name in band['params']), sample_rate)
            for band in bundle.eq['sections']]


def log_mel(waveform_48k, mel_filters):
    """Mono 48 kHz audio -> log-mel spectrogram (1001 frames x 64 bands), the audio model's input."""
    length = 480000                                                   # 10 s at 48 kHz
    if len(waveform_48k) < length:                                    # short clip: repeat it, then pad with zeros
        repeats = length // len(waveform_48k)
        waveform_48k = np.tile(waveform_48k, repeats)
        waveform_48k = np.pad(waveform_48k, (0, length - len(waveform_48k)))
    waveform_48k = waveform_48k[:length]

    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1024) / 1024)  # periodic Hann
    padded = np.pad(waveform_48k, (512, 512), mode='reflect')         # so frames are centred
    frames = np.stack([padded[i * 480: i * 480 + 1024] * window for i in range(1001)])
    power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2                 # (1001, 513)
    return 10 * np.log10(np.maximum(power @ mel_filters, 1e-10))      # (1001, 64)


def embed_audio(bundle, waveform_48k):
    """Mono 48 kHz audio -> audio embedding (length 1)."""
    mel = log_mel(waveform_48k, bundle.mel_filters)
    return unit(bundle.audio_model.run(None, {'input_features': mel[None, None].astype(np.float32)})[0][0])


# ---------------------------------------------------------------- checks against Python's answers

def check_tokens(bundle):
    cases = read_json(bundle.parity / 'tokens.json')['cases']
    exact = sum(bundle.tokenizer.encode(case['text']).ids == case['input_ids'] for case in cases)
    print(f'tokens:  {exact}/{len(cases)} exact')


def check_query(bundle):
    cases = read_json(bundle.parity / 'query.json')['cases']
    prefix = bundle.prompt_template.format('')
    same = 0
    for case in cases:
        user_prompt = case['text'][len(prefix):]
        accepted = [case['best']]
        if case['margin_to_second'] < 1e-4:                           # a near tie: either of the top two is fine
            accepted.append(case['top5'][1][0])
        same += query(bundle, user_prompt, case['clip']) in accepted
    print(f'query:   {same}/{len(cases)} picks match Python')


def check_eq(bundle):
    parity = read_json(bundle.parity / 'eq.json')
    frequencies = np.array(parity['frequencies_hz'])
    worst_coefficient = worst_db = 0.0
    for case in parity['cases']:
        for sample_rate in (44100, 48000):
            filters = eq_filters(bundle, case['normalised'], sample_rate)
            for mine, python in zip(filters, case[f'sections_at_{sample_rate}']):
                python = np.array(python['coefficients'])
                error = np.abs(mine - python) / np.maximum(np.abs(python), 1)
                worst_coefficient = max(worst_coefficient, error.max())
        curve = response_db(eq_filters(bundle, case['normalised'], 44100), frequencies, 44100)
        worst_db = max(worst_db, np.abs(curve - case['db_iir_at_44100']).max())
    print(f'eq:      coefficients max error {worst_coefficient:.1e}, curve max error {worst_db:.4f} dB')


def response_db(filters, frequencies, sample_rate):
    """The combined frequency response of a chain of biquads, in dB."""
    z = np.exp(-2j * np.pi * frequencies / sample_rate)
    response = np.ones_like(z)
    for b0, b1, b2, a0, a1, a2 in filters:
        response *= (b0 + b1 * z + b2 * z ** 2) / (a0 + a1 * z + a2 * z ** 2)
    return 20 * np.log10(np.abs(response))


def check_audio(bundle):
    parity = read_json(bundle.parity / 'audio.json')
    audio = bundle.parity / 'audio'
    waveform = read_f32(audio / parity['waveform_48k']['file'], parity['waveform_48k']['shape']).astype(np.float64)
    python_mel = read_f32(audio / parity['mel']['file'], parity['mel']['shape'])[0, 0]
    mel_error = np.abs(log_mel(waveform, bundle.mel_filters) - python_mel).max()
    cos = embed_audio(bundle, waveform) @ np.array(parity['embedding'])
    print(f'mel:     max error {mel_error:.1e} dB')
    print(f'audio:   cos {cos:.6f} with Python\'s embedding')


if __name__ == '__main__':
    bundle = Bundle(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'exports/eq-500-laion')
    print(f'bundle {bundle.manifest["name"]}: {len(bundle.clips)} clips x {len(bundle.settings)} settings, '
          f'encoder {bundle.manifest["encoder"]["name"]}')
    check_tokens(bundle)
    check_query(bundle)
    check_eq(bundle)
    check_audio(bundle)
