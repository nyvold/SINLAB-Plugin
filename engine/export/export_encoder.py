"""Export the CLAP encoder to ONNX for the plugin, exactly the model the pool is built with.

The model is LAION-CLAP 630k-audioset-best.pt as Text2FX loads it (see common.LaionClap). It is converted
to a Hugging Face ClapModel, exported to ONNX, and checked against the original (cosine must be ~1.0).
Run once per encoder; every pool bundle built with this encoder points at the folder it writes.

Usage:   python engine/export/export_encoder.py
Needs:   pip install --no-deps onnx ml-dtypes
         (a plain `pip install onnx` upgrades numpy to 2.x, which laion-clap does not allow)
Writes:  exports/encoders/laion-clap-630k-audioset-best/
           text_model.onnx      input_ids, attention_mask (int64, [batch, tokens])  -> text_embeds  [batch, 512]
           audio_model.onnx     input_features (float32, [batch, 1, 1001, 64])       -> audio_embeds [batch, 512]
           tokenizer.json       RoBERTa BPE tokenizer (+ vocab.json, merges.txt)
           preprocessor_config.json   the mel spectrogram settings (Hugging Face ClapFeatureExtractor)
           mel_filters.f32      the mel filterbank, (513, 64) float32, so C++ need not rebuild it
           encoder.json         what all of the above is, checksums, and how well it matches the original
"""
import hashlib, json, re
import numpy as np
import onnxruntime as ort
import torch
from transformers import ClapConfig, ClapFeatureExtractor, ClapModel, RobertaTokenizerFast
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # common.py lives in engine/
from common import ROOT, LUFS, LaionClap, load_clip, unit

NAME = 'laion-clap-630k-audioset-best'
OUT = ROOT / 'exports' / 'encoders' / NAME
CHECKPOINT = ROOT / 'text2fx/pretrained/clap/630k-audioset-best.pt'
CHECK_TEXTS = ['this sound is warm', 'this sound is underwater', 'this sound is old timey telephone', 'a dog barking']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


# ---- LAION checkpoint -> Hugging Face ClapModel ------------------------------------------------------------
# The key renaming is copied from transformers' convert_clap_original_pytorch_to_hf.py (Apache-2.0),
# which is in the transformers repo but not in the pip package.
KEYS_TO_MODIFY_MAPPING = {
    'text_branch': 'text_model',
    'audio_branch': 'audio_model.audio_encoder',
    'attn': 'attention.self',
    'self.proj': 'output.dense',
    'attention.self_mask': 'attn_mask',
    'mlp.fc1': 'intermediate.dense',
    'mlp.fc2': 'output.dense',
    'norm1': 'layernorm_before',
    'norm2': 'layernorm_after',
    'bn0': 'batch_norm',
}


def rename_state_dict(state_dict):
    out = {}
    for key, value in state_dict.items():
        for old, new in KEYS_TO_MODIFY_MAPPING.items():
            if old in key:
                key = key.replace(old, new)
        if m := re.match(r'.*sequential.(\d+).*', key):
            layer = m.group(1)
            key = key.replace(f'sequential.{layer}.', f'layers.{int(layer) // 3}.linear.')
        elif m := re.match(r'.*_projection.(\d+).*', key):
            layer = int(m.group(1))
            key = key.replace(f'_projection.{layer}.', f'_projection.linear{1 if layer == 0 else 2}.')
        if 'qkv' in key:  # LAION stores query, key and value as one matrix; Hugging Face as three
            n = value.size(0) // 3
            out[key.replace('qkv', 'query')], out[key.replace('qkv', 'key')], out[key.replace('qkv', 'value')] = \
                value[:n], value[n:2 * n], value[2 * n:]
        else:
            out[key] = value
    return out


def to_huggingface(laion_model):
    """laion_model: the CLAP model inside laion_clap.CLAP_Module (its .model)."""
    config = ClapConfig(audio_config={'patch_embeds_hidden_size': laion_model.audio_branch.embed_dim,
                                      'depths': laion_model.audio_branch.depths,
                                      'hidden_size': laion_model.audio_projection[0].in_features},
                        text_config={'hidden_size': laion_model.text_branch.pooler.dense.in_features})
    config.audio_config.enable_fusion = False
    hf = ClapModel(config).eval()
    result = hf.load_state_dict(rename_state_dict(laion_model.state_dict()), strict=False)
    # Expected leftovers: id buffers Hugging Face creates itself (missing), and LAION parts the HF model
    # doesn't use: its spectrogram layers (HF computes the mel outside the model), HTSAT's classification
    # head (tscam_conv, head), attention masks HF rebuilds, and training-only parts (*_transform, logit
    # scales). Anything else means the conversion went wrong. The cosine check after export is the real test.
    unused = ('position_ids', 'token_type_ids')
    lost = ('_transform.', 'spectrogram_extractor', 'logmel_extractor', 'logit_scale', 'tscam_conv',
            'audio_encoder.head.', 'attn_mask')
    assert all(k.endswith(unused) for k in result.missing_keys), result.missing_keys
    assert all(any(p in k for p in lost) for k in result.unexpected_keys), result.unexpected_keys
    return hf


# ---- ONNX export ------------------------------------------------------------------------------------------
class TextModel(torch.nn.Module):
    def __init__(self, hf):
        super().__init__()
        self.hf = hf

    def forward(self, input_ids, attention_mask):
        return self.hf.get_text_features(input_ids=input_ids, attention_mask=attention_mask)


class AudioModel(torch.nn.Module):
    def __init__(self, hf):
        super().__init__()
        self.hf = hf

    def forward(self, input_features):
        return self.hf.get_audio_features(input_features=input_features)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clap = LaionClap()                                   # the original, as the pool uses it
    hf = to_huggingface(clap.text2fx.model.model)
    tokenizer = RobertaTokenizerFast.from_pretrained('roberta-base')         # what laion-clap tokenizes with
    features = ClapFeatureExtractor.from_pretrained('laion/clap-htsat-unfused', truncation='rand_trunc')
    assert (features.sampling_rate, features.feature_size, features.hop_length, features.fft_window_size,
            features.frequency_min, features.frequency_max) == (48000, 64, 480, 1024, 50, 14000), 'mel settings changed'

    tokens = tokenizer(CHECK_TEXTS[:1], return_tensors='pt')
    sig = load_clip('guitar').normalize(LUFS)
    wave48 = clap.text2fx.preprocess_audio(sig.clone()).samples[0, 0]   # 48 kHz mono, as Text2FX feeds LAION
    mel = features(wave48.numpy(), sampling_rate=48000, return_tensors='pt')['input_features']
    opts = dict(opset_version=17, dynamo=False)
    torch.onnx.export(TextModel(hf), (tokens['input_ids'], tokens['attention_mask']), OUT / 'text_model.onnx',
                      input_names=['input_ids', 'attention_mask'], output_names=['text_embeds'],
                      dynamic_axes={'input_ids': {0: 'batch', 1: 'tokens'}, 'attention_mask': {0: 'batch', 1: 'tokens'},
                                    'text_embeds': {0: 'batch'}}, **opts)
    torch.onnx.export(AudioModel(hf), (mel,), OUT / 'audio_model.onnx',
                      input_names=['input_features'], output_names=['audio_embeds'],
                      dynamic_axes={'input_features': {0: 'batch'}, 'audio_embeds': {0: 'batch'}}, **opts)
    tokenizer.save_pretrained(OUT)
    features.save_pretrained(OUT)
    features.mel_filters_slaney.astype('<f4').tofile(OUT / 'mel_filters.f32')   # the bank rand_trunc uses

    # ---- check: ONNX against the original laion-clap model
    text_onnx = ort.InferenceSession(str(OUT / 'text_model.onnx'))
    audio_onnx = ort.InferenceSession(str(OUT / 'audio_model.onnx'))
    original_text = unit(clap.get_text_embeddings(CHECK_TEXTS))
    onnx_text = unit(torch.tensor(np.concatenate(
        [text_onnx.run(None, {k: v.numpy() for k, v in tokenizer([t], return_tensors='pt').items()})[0]
         for t in CHECK_TEXTS])))
    with torch.no_grad():
        original_audio = unit(clap.text2fx.get_audio_embeddings(sig.clone()))
    onnx_audio = unit(torch.tensor(audio_onnx.run(None, {'input_features': mel.numpy()})[0]))
    text_cos = float((original_text * onnx_text).sum(-1).min())
    audio_cos = float((original_audio * onnx_audio).sum(-1).min())
    print(f'ONNX vs original: text cos {text_cos:.6f} (worst of {len(CHECK_TEXTS)}), audio cos {audio_cos:.6f}')
    assert text_cos > 0.9999 and audio_cos > 0.9999, 'ONNX export does not match the original model'

    info = {
        'name': NAME,
        'description': 'LAION-CLAP, loaded as Text2FX does: checkpoint 630k-audioset-best.pt, HTSAT-tiny audio '
                       'encoder, RoBERTa text encoder, no fusion. Converted to Hugging Face ClapModel, then ONNX.',
        'checkpoint': {'file': CHECKPOINT.name, 'sha256': sha256(CHECKPOINT),
                       'source': 'https://huggingface.co/lukewys/laion_clap/resolve/main/630k-audioset-best.pt'},
        'embedding_dim': 512,
        'text_model': {
            'file': 'text_model.onnx', 'sha256': sha256(OUT / 'text_model.onnx'),
            'inputs': {'input_ids': 'int64 [batch, tokens]', 'attention_mask': 'int64 [batch, tokens], 1 = real token'},
            'output': 'text_embeds float32 [batch, 512]; L2-normalise it',
            'tokenizer': 'tokenizer.json (roberta-base BPE). Ids start with <s>=0 and end with </s>=2. '
                         'At most 77 tokens (laion-clap truncates there). Padding is not needed when '
                         'attention_mask is given; one prompt at a time works.',
        },
        'audio_model': {
            'file': 'audio_model.onnx', 'sha256': sha256(OUT / 'audio_model.onnx'),
            'inputs': {'input_features': 'float32 [batch, 1, 1001, 64], log-mel spectrogram (below)'},
            'output': 'audio_embeds float32 [batch, 512]; L2-normalise it',
            'mel': {
                'input': 'mono float audio at 48000 Hz',
                'length': '480000 samples (10 s). Shorter: repeat the whole clip floor(480000 / n) times, then '
                          'zero-pad to 480000 ("repeatpad"). Longer: random 480000-sample crop ("rand_trunc").',
                'stft': 'periodic Hann window 1024, hop 480, centred frames (reflect-pad 512 both ends), '
                        'power spectrum |X|^2 -> 513 bins x 1001 frames',
                'mel': 'mel = max(1e-10, power @ mel_filters), mel_filters.f32 is (513, 64): Slaney mel scale '
                       'and normalisation, 50 to 14000 Hz',
                'log': 'dB = 10 * log10(max(mel, 1e-10)); no top_db clipping',
                'layout': 'transpose to [frames=1001, mels=64], add [batch, 1] in front',
                'settings_file': 'preprocessor_config.json',
            },
        },
        'verified': {'text_cos_min': round(text_cos, 6), 'audio_cos_min': round(audio_cos, 6),
                     'against': 'laion-clap 1.1.7 with the same checkpoint (common.LaionClap)'},
    }
    json.dump(info, open(OUT / 'encoder.json', 'w'), indent=2)
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
