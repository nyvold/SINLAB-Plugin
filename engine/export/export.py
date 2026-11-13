"""Export the pool as a bundle the C++ plugin loads: a manifest, raw float32 arrays and parity test cases.

Usage:   python engine/export/export.py [--name eq-500-laion] [--encoder laion-clap-630k-audioset-best]
Needs:   pool.npz (from pool.py) and the encoder folder (from export_encoder.py)
Writes:  exports/<name>/
           manifest.json   what every file is, how to query, the effect chain, which encoder
           settings.f32    (settings, knobs)        normalised 0-1 knob values
           changes.f32     (clips, settings, 512)   unit(processed - dry): what each setting did to each clip
           dry.f32         (clips, 512)             each dry clip's embedding (for future similar-clip search)
           text_mean.f32   (512,)                   the mean anchor
           parity/         Python's answers the C++ code must reproduce, one file per step
All .f32 files are raw little-endian float32 in C order (last index changes fastest); shapes are in the manifest.
"""
import argparse, hashlib, json, math, shutil, time
import numpy as np
import onnxruntime as ort
import torch
from audiotools import AudioSignal
import text2fx.core as core
from text2fx.constants import EQ_freq_bands
from dasp_pytorch.signal import biquad
from transformers import ClapFeatureExtractor, RobertaTokenizerFast
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # common.py lives in engine/
from common import (ROOT, LUFS, load_pool, load_clap, load_clip, channel, unit, prompt, eq_curve, knobs)

# prompts for the parity tests: demo prompts, EQ words, and some tokenizer edge cases (case, punctuation, accents)
PARITY_PROMPTS = ['underwater', 'old timey telephone', 'cheap laptop speaker', 'sharp as a knife', 'warm', 'bright',
                  'muffled', 'tinny', 'In Your Face!', 'café lo-fi, 80s radio']
SHORT_NAMES = {'ParametricEQ': 'eq'}   # used for the default bundle name, e.g. eq-500-laion


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_f32(folder, name, array, what):
    """Write an array as raw little-endian float32 and return its manifest entry."""
    array = np.ascontiguousarray(np.asarray(array, dtype='<f4'))
    array.tofile(folder / name)
    return {'file': name, 'dtype': 'float32 little-endian', 'shape': list(array.shape), 'what': what}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(data, open(path, 'w'), indent=1, ensure_ascii=False)


# ---- effect chain description -------------------------------------------------------------------------------
# Every module type the pool can contain gets a describer here. Adding reverb or compression later means
# adding its describer (and the matching C++ module), not changing the bundle format.
UNITS = {'gain_db': 'dB', 'cutoff_freq': 'Hz', 'q_factor': 'Q'}
RBJ = ('RBJ Audio EQ Cookbook biquads, as dasp_pytorch.signal.biquad: A = 10^(gain_db/40), w0 = 2*pi*f/fs, '
       'alpha = sin(w0)/(2*Q); shelves use the Q form of alpha; b and a divided by a0. Sections run in series.')


def describe_parametric_eq(m):
    sections = [('low_shelf', 'low_shelf'), ('band0', 'peaking'), ('band1', 'peaking'), ('band2', 'peaking'),
                ('band3', 'peaking'), ('high_shelf', 'high_shelf')]
    return {'sections': [{'name': n, 'filter': f, 'params': [f'{n}_gain_db', f'{n}_cutoff_freq', f'{n}_q_factor']}
                         for n, f in sections],
            'filter_design': RBJ,
            'how_dasp_applies_it': 'an FFT (frequency sampling) approximation of the biquad cascade; a normal '
                                   'IIR biquad cascade has the same magnitude response'}


DESCRIBERS = {'ParametricEQ': describe_parametric_eq}


def describe_chain(ch):
    chain = []
    for m in ch.modules:
        kind = type(m).__name__
        assert kind in DESCRIBERS, f'no describer for {kind}: add one before exporting a pool that uses it'
        chain.append({'type': kind, 'library': type(m).__module__.split('.')[0], 'num_params': m.num_params,
                      'params': [{'name': k, 'min': float(lo), 'max': float(hi),
                                  'unit': next((u for s, u in UNITS.items() if k.endswith(s)), '')}
                                 for k, (lo, hi) in m.param_ranges.items()],
                      **DESCRIBERS[kind](m)})
    return chain


# ---- parity cases -------------------------------------------------------------------------------------------
def biquad_sections(ch, setting, sample_rate):
    """Each EQ section's real-unit knobs and normalised coefficients [b0, b1, b2, a0=1, a1, a2] at a sample rate.
    Knob values come from the pool's ranges (fixed at the render rate); only the coefficients use sample_rate.
    Unrounded values, as dasp uses them (knobs() rounds to 2 decimals for display)."""
    k = {name: lo + float(v) * (hi - lo) for (name, (lo, hi)), v in zip(ch.modules[0].param_ranges.items(), setting)}
    out = []
    for s in describe_parametric_eq(ch.modules[0])['sections']:
        g, f, q = (torch.tensor([float(k[p])], dtype=torch.float64) for p in s['params'])
        b, a = biquad(g, f, q, sample_rate, s['filter'])
        out.append({'name': s['name'], 'filter': s['filter'], 'gain_db': float(g), 'freq_hz': float(f), 'q': float(q),
                    'coefficients': [float(v) for v in torch.cat([b, a], -1)[0]]})
    return out


def cascade_db(sections, freqs, sample_rate):
    """Magnitude response of the biquad cascade in dB: what a C++ IIR implementation produces."""
    z = np.exp(-1j * 2 * np.pi * np.asarray(freqs) / sample_rate)
    H = np.ones_like(z)
    for s in sections:
        b0, b1, b2, a0, a1, a2 = s['coefficients']
        H *= (b0 + b1 * z + b2 * z ** 2) / (a0 + a1 * z + a2 * z ** 2)
    return 20 * np.log10(np.abs(H))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name')
    ap.add_argument('--encoder', default='laion-clap-630k-audioset-best')
    a = ap.parse_args()

    settings, clips, dry, emb, text_mean = load_pool()
    clap = load_clap()
    ch = channel()
    enc_dir = ROOT / 'exports' / 'encoders' / a.encoder
    enc = json.load(open(enc_dir / 'encoder.json'))
    name = a.name or f"{'+'.join(SHORT_NAMES.get(type(m).__name__, type(m).__name__) for m in ch.modules)}" \
                     f"-{len(settings)}-{a.encoder.split('-')[0]}"
    out = ROOT / 'exports' / name
    if out.exists():
        shutil.rmtree(out)
    (out / 'parity').mkdir(parents=True)

    # ---- safety checks: the pool, the effect chain and the encoder must belong together
    assert settings.shape[1] == ch.num_params, f'pool has {settings.shape[1]} knobs, the chain {ch.num_params}'
    assert sha256(ROOT / 'text2fx/pretrained/clap' / enc['checkpoint']['file']) == enc['checkpoint']['sha256'], \
        'the encoder folder was exported from a different checkpoint than the one loaded now'
    sig = load_clip(clips[0]).normalize(LUFS)
    again = unit(clap.text2fx.get_audio_embeddings(sig.clone()))[0]
    dry_cos = float(again @ dry[0])
    assert dry_cos > 0.999, f'pool.npz was not built with this encoder (dry re-embedding cos {dry_cos:.4f})'

    # ---- the arrays (float32, exactly what the plugin reads; parity below is computed from these too)
    S = settings.numpy().astype('<f4')
    C = unit(emb - dry[:, None, :]).numpy().astype('<f4')
    D = dry.numpy().astype('<f4')
    T = text_mean[0].numpy().astype('<f4')
    files = {'settings': write_f32(out, 'settings.f32', S, 'normalised 0-1 knob values, one row per setting'),
             'changes': write_f32(out, 'changes.f32', C, 'unit(processed - dry) per clip and setting'),
             'dry': write_f32(out, 'dry.f32', D, 'unit dry-clip embeddings'),
             'text_mean': write_f32(out, 'text_mean.f32', T, 'the mean anchor (not normalised)')}

    # ---- parity 1: tokens (laion-clap's tokenizer vs the tokenizer.json the plugin uses)
    texts = [prompt(w) for w in PARITY_PROMPTS]
    laion_tok = clap.text2fx.model.tokenizer(texts)           # padded to 77, as laion-clap feeds its model
    fast_tok = RobertaTokenizerFast.from_pretrained(enc_dir)
    tokens = []
    for t, ids, mask in zip(texts, laion_tok['input_ids'], laion_tok['attention_mask']):
        ids = [int(i) for i, m in zip(ids, mask) if m]
        assert ids == fast_tok(t)['input_ids'], f'tokenizer.json disagrees with laion-clap on {t!r}'
        tokens.append({'text': t, 'input_ids': ids})
    write_json(out / 'parity/tokens.json', {'what': 'prompt -> RoBERTa token ids (no padding)', 'tolerance': 'exact',
                                            'cases': tokens})

    # ---- parity 2: text embedding and direction (Python = ground truth; ONNX checked against it)
    text_onnx = ort.InferenceSession(str(enc_dir / 'text_model.onnx'))
    E = unit(clap.get_text_embeddings(texts)).numpy().astype('<f4')
    O = np.concatenate([text_onnx.run(None, {'input_ids': np.array([c['input_ids']], dtype=np.int64),
                                             'attention_mask': np.ones((1, len(c['input_ids'])), dtype=np.int64)})[0]
                        for c in tokens])
    O = O / np.linalg.norm(O, axis=-1, keepdims=True)
    onnx_text_cos = float((E * O).sum(-1).min())
    assert onnx_text_cos > 0.9999, onnx_text_cos
    Q = E - T
    Q = (Q / np.linalg.norm(Q, axis=-1, keepdims=True)).astype('<f4')
    write_json(out / 'parity/text.json', {
        'what': 'prompt -> text embedding (L2-normalised) -> direction = unit(embedding - text_mean)',
        'tolerance': 'cosine > 0.9999 per vector', 'onnx_cos_min': round(onnx_text_cos, 6),
        'cases': [{'text': t, 'embedding': E[i].tolist(), 'direction': Q[i].tolist()} for i, t in enumerate(texts)]})

    # ---- parity 3: the query (direction -> best setting per clip)
    query = []
    for c, clip in enumerate(clips):
        scores = Q @ C[c].T                                     # (prompts, settings)
        for i, t in enumerate(texts):
            top = np.argsort(-scores[i])[:5]
            query.append({'text': t, 'clip': clip, 'best': int(top[0]), 'score': float(scores[i, top[0]]),
                          'margin_to_second': float(scores[i, top[0]] - scores[i, top[1]]),
                          'top5': [[int(j), float(scores[i, j])] for j in top]})
    write_json(out / 'parity/query.json', {
        'what': 'score = dot(direction, changes[clip, setting]); best = argmax over settings',
        'tolerance': 'same best setting; if margin_to_second < 1e-4 either of the top two is acceptable',
        'cases': query})

    # ---- parity 4: EQ (setting -> knobs -> biquad coefficients -> magnitude response)
    picks = sorted({q['best'] for q in query if q['clip'] == clips[0]})
    chosen = [0, 1, 2] + [p for p in picks if p > 2][:7]
    dasp_db = eq_curve(ch, settings[chosen])                    # what dasp actually does (impulse through it)
    eq_cases = []
    for row, i in enumerate(chosen):
        at_render = biquad_sections(ch, settings[i], ch.sample_rate)
        eq_cases.append({'setting': i, 'normalised': [float(v) for v in S[i]],
                         'knobs_rounded_for_display': knobs(ch, settings[i]),
                         'sections_at_44100': at_render,
                         'sections_at_48000': biquad_sections(ch, settings[i], 48000),
                         'db_iir_at_44100': np.round(cascade_db(at_render, EQ_freq_bands, ch.sample_rate), 3).tolist(),
                         'db_dasp_at_44100': np.round(dasp_db[row], 3).tolist()})
    worst = max(float(np.abs(np.array(e['db_iir_at_44100']) - np.array(e['db_dasp_at_44100'])).max()) for e in eq_cases)
    write_json(out / 'parity/eq.json', {
        'what': 'setting -> knobs (pool ranges) -> biquad coefficients [b0,b1,b2,a0,a1,a2] -> magnitude in dB at '
                'SocialEQ\'s 40 frequencies. db_iir = the coefficient cascade (what C++ should produce); '
                'db_dasp = dasp\'s FFT approximation, measured on an impulse (what the pool was rendered with).',
        'frequencies_hz': [float(f) for f in EQ_freq_bands],
        'tolerance': 'coefficients: |error| / max(|c|, 1) < 1e-5 (double precision gets ~1e-12); '
                     'dB: 0.01 against db_iir',
        'iir_vs_dasp_max_db': round(worst, 3), 'cases': eq_cases})

    # ---- parity 5: audio (dry clip -> 48 kHz waveform -> log-mel -> audio embedding), for user-built pools later
    features = ClapFeatureExtractor.from_pretrained(enc_dir)
    audio_onnx = ort.InferenceSession(str(enc_dir / 'audio_model.onnx'))
    (out / 'parity/audio').mkdir()
    wav = out / 'parity/audio' / f'{clips[0]}_dry.wav'
    core.export_sig(load_clip(clips[0]).normalize(LUFS), wav)        # exactly how pool.py writes a dry clip
    wave48 = clap.text2fx.preprocess_audio(AudioSignal(wav)).samples[0, 0].numpy()
    mel = features(wave48, sampling_rate=48000, return_tensors='np')['input_features'].astype('<f4')
    expected = unit(clap.get_audio_embeddings([wav]))[0].numpy()
    got = audio_onnx.run(None, {'input_features': mel})[0][0]
    onnx_audio_cos = float(expected @ (got / np.linalg.norm(got)))
    assert onnx_audio_cos > 0.9999, onnx_audio_cos
    write_json(out / 'parity/audio.json', {
        'what': 'dry clip wav (44.1 kHz) -> mono 48 kHz waveform -> log-mel [1,1,1001,64] -> embedding. '
                'The waveform and mel are given separately so the resampler and the mel can be tested apart.',
        'wav': wav.name,
        'waveform_48k': write_f32(out / 'parity/audio', 'waveform_48k.f32', wave48, 'mono 48 kHz input to the mel'),
        'mel': write_f32(out / 'parity/audio', 'mel.f32', mel, 'audio_model.onnx input_features'),
        'embedding': expected.tolist(),
        'tolerance': 'mel: 1e-3 dB; embedding: cosine > 0.9999',
        'onnx_cos': round(onnx_audio_cos, 6),
        'pool_dry_cos': round(float(expected @ D[0]), 6)})

    # ---- the manifest
    manifest = {
        'format': 'sinlab-pool-bundle', 'format_version': 1, 'name': name,
        'created': time.strftime('%Y-%m-%d %H:%M'),
        'encoder': {'name': enc['name'], 'folder': f'../encoders/{enc["name"]}',
                    'checkpoint_sha256': enc['checkpoint']['sha256'],
                    'text_model_sha256': enc['text_model']['sha256'],
                    'audio_model_sha256': enc['audio_model']['sha256'],
                    'embedding_dim': enc['embedding_dim'],
                    'rule': 'refuse to load this pool with an encoder whose checksums differ'},
        'files': files,
        'pool': {'clips': clips, 'num_settings': len(settings), 'num_knobs': ch.num_params,
                 'settings_generator': {'method': 'scrambled Sobol, torch.quasirandom.SobolEngine(dimension=num_knobs, '
                                                  'scramble=True, seed=seed).draw(num_settings)',
                                        'seed': int(np.load(ROOT / 'engine/pool.npz')['seed'])},
                 'smaller_pools': 'the first n settings are themselves an evenly spread pool (powers of 2 best): '
                                  'use settings[:n] and changes[:, :n]',
                 'adding_a_clip': 'render every setting on the new clip, embed processed and dry, append one '
                                  'changes block (unit(processed - dry)) and one dry row',
                 'dry_reembedding_cos': round(dry_cos, 6)},
        'query': {'prompt_template': 'this sound is {}',
                  'steps': ['text = "this sound is " + user prompt',
                            'e = L2-normalise(text_model(tokenize(text)))',
                            'direction = L2-normalise(e - text_mean)',
                            'score[i] = dot(direction, changes[clip, i]) for every setting i',
                            'best = argmax(score); apply settings[best] to the audio'],
                  'anchor': 'mean: text_mean is the average of the L2-normalised embeddings of '
                            '"this sound is {w}" over SocialEQ\'s English words; it is not itself normalised',
                  'clip': 'for now the user picks one of pool.clips (the "source type")'},
        'effects': {'render_sample_rate': ch.sample_rate, 'chain': describe_chain(ch),
                    'knob_mapping': 'value = min + v * (max - min) for each normalised v in a settings row, with '
                                    'the min/max in this file. The ranges were fixed at the render sample rate; at '
                                    'another host rate keep these Hz values and compute coefficients at the host '
                                    'rate (clamp frequencies below Nyquist).',
                    'clip_preprocessing': 'mono, resampled to the render sample rate, scaled down if the peak > 1',
                    'after_each_module': 'scaled down if the peak > 1 (audiotools ensure_max_of_audio)',
                    'after_chain': f'loudness-normalised to {LUFS} LUFS before embedding; the plugin needs its own '
                                   'output gain policy'},
        'parity': {'folder': 'parity', 'files': ['tokens.json', 'text.json', 'query.json', 'eq.json', 'audio.json'],
                   'note': 'Python is the ground truth; each file states its tolerance'},
    }
    write_json(out / 'manifest.json', manifest)
    print(f'wrote {out}')
    print(f'  {len(clips)} clips x {len(settings)} settings x {ch.num_params} knobs; '
          f'dry re-embedding cos {dry_cos:.4f}')
    print(f'  ONNX vs Python: text cos {onnx_text_cos:.6f}, audio cos {onnx_audio_cos:.6f}; '
          f'EQ: IIR cascade vs dasp max {worst:.3f} dB')


if __name__ == '__main__':
    main()
