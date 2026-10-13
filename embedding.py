import os, torch
from pathlib import Path
import text2fx.core as core
from audiotools import AudioSignal


audio_path = Path(os.path.abspath('')) / 'text2fx' / 'assets' / 'guitar.wav'
effect_description = 'sharp'
fx_chain = ['eq']


preproc_audio: AudioSignal = core.preprocess_audio(audio_path)
fx_channel = core.create_channel(fx_chain)

print(fx_channel.num_params)

params = torch.rand(preproc_audio.batch_size, fx_channel.num_params)

out = fx_channel(preproc_audio, params)
# core.export_sig(out, 'out/out6.wav')

