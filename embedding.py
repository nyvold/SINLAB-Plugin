import os, torch
from pathlib import Path
import text2fx.core as core
from audiotools import AudioSignal
from msclap import CLAP


audio_path = Path(os.path.abspath('')) / 'text2fx' / 'assets' / 'guitar.wav'
out_path = 'out/out.wav'
effect_description = 'sharp'
fx_chain = ['eq']


# 1. apply a random EQ setting to the audio
preproc_audio: AudioSignal = core.preprocess_audio(audio_path)
fx_channel = core.create_channel(fx_chain)

params = torch.rand(preproc_audio.batch_size, fx_channel.num_params)  # already in [0, 1]
out = fx_channel(preproc_audio, params)
out = out.normalize(-24)  # match loudness so the embedding is about spectrum, not volume
core.export_sig(out, out_path)

# 2. run the processed audio through CLAP
clap_model = CLAP(version='2023', use_cuda=False)
emb = clap_model.get_audio_embeddings([out_path])
emb = emb / emb.norm(dim=-1, keepdim=True)  # msclap returns these unnormalised

print(f'params: {tuple(params.shape)}')
print(f'embedding: {tuple(emb.shape)}, norm {emb.norm(dim=-1).item():.3f}')
