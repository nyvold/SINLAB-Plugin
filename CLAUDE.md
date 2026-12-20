# CLAUDE.md

Project context for Claude Code. Read this at the start of every session.
This file is the source of truth for *decisions and reasoning*; the code is the
source of truth for *what currently exists*.

---

## What this project is

A master's thesis at **RITMO, University of Oslo**, in collaboration with
**SINLAB**.

The system maps **a word plus an audio clip to EQ settings** ("make this
guitar sound underwater" → parametric EQ parameters) by **retrieval**: a pool
of (EQ setting, CLAP embedding change) pairs is searched with a CLAP text
direction. **Retrieval is the thesis system** (decided 2026-10-25; it was
earlier only a baseline for a trained model). The ladder is **pool size**: the
system is built at three or four pool sizes, and a **listening test** finds the
size at which smaller pools stop being perceptibly worse. Short interviews
follow the test. Simplicity is a deliberate priority, so the project can be
finished with results.

Framing: less data and compute, sustainability, privacy, and explainability.
The output is a set of adjustable knob settings, not processed audio, so the
user can inspect and fine-tune the result.

### Two parts: engine and plugin (2026-11-11)

- **Engine** (Python, this repo, `engine/`): everything offline. Builds the
  pool, evaluates it, compares with Text2FX, and exports a bundle for the
  plugin.
- **Plugin** (C++, JUCE, this repo, `interface/`, started from the Pamplejuce template):
  everything per query, inside a DAW. The pool is imported as files; the query
  (`try.py`) is rewritten in C++ with the Python code as the reference. No
  Python runs inside the plugin.

Big picture: DAW → unedited audio + effect description → plugin → processed
audio + editable effect settings → back into the DAW, or exported as .wav or a
settings file. The pool is a resource the plugin ships with (like a preset
library), not a step in the per-query pipeline. Details and the expandability
rules: see "Plugin and the engine–plugin contract" below.

### History of the direction

The scope narrowed several times. Earlier plans (an audio + text → MIDI DAW
plugin with session memory, then compressing large pretrained models such as
MIDI-GPT) are abandoned. The supervisor steered towards "simpler but more
explainable and manageable": train a small model from scratch for one narrow
task. Do not reintroduce MIDI, session memory, or a frozen generator.

---

## The gap

Nobody trains a model that outputs adjustable EQ parameters from a word and
audio.

- **Balasubramaniam and Timoney (AES 155, 2023)** output processed audio (a
  black box). They name a listening test as future work and note that users
  cannot fine-tune the result.
- **Text2FX (Chu et al., ICASSP 2025)** outputs parameters, but by slow
  per-instance optimisation (600 iterations × 3 restarts), and trains nothing.
- **Audealize (Seetharaman and Pardo, 2016)** is a lookup over a closed
  vocabulary.

The project executes the stated future work of the first two.

---

## Design decisions (settled)

- **EQ only (for the thesis).** Reverb is excluded: in Text2FX's study, random
  reverb settings scored as well as the methods. The plugin is still built so
  delay, reverb or compression can be added later (see the expandability
  rules).
- **Input is audio plus word.** Word alone reduces to a lookup table.
- **"Size" means pool size** (number of EQ settings, possibly number of
  clips). Replaces the earlier plan of model capacity. Early evidence: on
  timbre words, agreement with people rises only slowly with pool size
  (r +0.19 at 25 settings, +0.27 at 500), which suggests small pools may be
  nearly as good, the kind of result the listening test should confirm or
  refute.
- **CLAP is frozen and shared by every pool size**, so its cost is constant;
  report it separately from the pool-dependent costs (build time, memory,
  search time).
- **Loudness-normalise before embedding**, or embeddings partly encode volume.
- **Evaluation** reuses Text2FX's −2 to +2 directional scale with noFX
  (attention check) and random baselines; B&T's MAE, multi-resolution STFT
  loss and CPU real-time factor; and Audealize's match-word and match-effect
  tasks.
- **Report change relative to each model's own uncompressed baseline.**

---

## Current stage: retrieval MVP

The retrieval system (the thesis system since 2026-10-25). The same N random EQ settings
are applied to several clips and embedded with CLAP, along with each clip's
unprocessed (dry) version. A word is matched against the pool and the best
setting is applied. Two ideas are compared:

- **Idea 1:** match the text embedding against the processed clip's embedding.
- **Idea 2 (delta):** match a text direction against processed minus dry, so
  the embedding describes what the EQ changed rather than what the clip is.
  Text direction: "this sound is w" minus either "this sound is not w"
  (Text2FX's anchor) or the mean over SocialEQ's vocabulary (the default).

Layout (2026-11-11): the Python engine lives in `engine/`, the JUCE plugin in
`interface/` (decided 2026-11-13: one repo, so the bundle format and the C++
loader change together; the plugin reads `../exports/` while developing).
`assets/`, `data/`, `pool/` (renders), `demo/`, `text2fx/` and `.venv/` stay at
the repo root; `common.py` anchors all paths to its own location, so the
scripts run from any folder.

Files in `engine/` (the retrieval system is `pool.py` + `try.py` + `common.py`):

- `pool.py` — builds the embedding space: 4 clips × N scrambled Sobol
  settings (default 500, seed 0), saves `engine/pool.npz` (the only file the
  query needs; wavs also go to git-ignored `pool/`, about 350 MB).
  `engine/pool_msclap.npz` is the previous MS CLAP pool, kept for comparison.
- `try.py` — the query: prompt → text direction (mean anchor) → best setting
  for a pool clip (`--clip`, same-clip search). Writes
  `demo/<prompt>/original.wav`, `retrieval.wav` and an editable
  `retrieval.json`.
- `common.py` — shared helpers: paths, clips, CLAP (`LaionClap`), text
  directions, EQ curve of a setting (measured on an impulse), readable knobs,
  SocialEQ loading.
- `text2fxdemo.py` — runs unmodified Text2FX with its LAION model on CPU
  (`"<prompt>" <soundfile>`, default `--restarts 1`, paper uses 3), writes
  `demo/<prompt>/text2fx.wav` + `.json`, so both methods' results sit in the
  same folder.
- `export/` — the scripts that package the engine for the plugin:
  - `export_encoder.py` — converts the LAION checkpoint to ONNX (via a Hugging
    Face `ClapModel`) and checks it against laion-clap. Run once per encoder.
  - `export.py` — turns `pool.npz` into the plugin bundle + parity files.
  - `check_bundle.py` — uses a bundle the way the plugin will (numpy, ONNX
    Runtime, `tokenizers`; no torch) and compares every step with the parity
    files. Doubles as the reference for the C++ rewrite: one function per
    plugin job (`query`, `knob_values`, `eq_filter`, `log_mel`).
- Deleted 2026-10-29 but in git history (restore from `ce0b205`): `eval.py`
  (all SocialEQ checks behind the results below), `visualize.py` (PCA picture
  of the pool), `demo.py` (both methods in one run), `embedding.py`,
  `render.py` (re-render a pick after editing its `.json` knobs).

Clips: every `.wav` in `assets/` goes into the pool (sorted by file name;
sources and licenses in `assets/_sources.txt`). Add a clip by dropping a file
there and rebuilding.

Dependencies outside the code: `text2fx/` (EQ, audio loading),
`data/socialeq/eqdescriptors.json` (needed by `pool.py`
for the mean anchor; git-ignored, download from the audealize_api repo,
`static/data/`), and `.venv/`.

### CLAP model: LAION-CLAP since 2026-11-11 (was MS CLAP 2023)

Switched so the JUCE plugin can run the same model via ONNX. Loaded exactly as
Text2FX's `laionclap.py` does: `630k-audioset-best.pt`, HTSAT-tiny, no
fusion. The results sections below (2026-10-20 to 10-29) are **MS CLAP**
numbers. Same eval (`eval.py` from `ce0b205`), 4 clips × 500, idea 2 mean
anchor, same clip, MS → LAION:

- Timbre words (25): percentile 68 → 62 (CIs overlap), r +0.27 → +0.19.
  All 62 words: 55 → 60, r +0.08 → +0.15. Reliable words (19): 60 → 59.
- Treble-vs-bass direction agrees with people: 50% → 68% of all words
  (timbre 60% → 68%).
- LAION's text side does not separate opposites either (warm/cold +0.66,
  bright/dark +0.01); the audio side still does (−0.71, −0.79). The text side
  remains the bottleneck.
- The delta still removes the clip (rank corr with EQ curve 0.44 → 0.40), but
  settings transfer between clips less (keeps 37% → 23% of the gain).
- Demo prompts (mean over clips): device/medium prompts similar (underwater:
  bass up, treble down; telephone and laptop speaker: bass cut); MS was better
  on warm, dark and muffled.
- Speed: query 46 ms, audio embedding ~40 ms per clip at batch 8, pool build
  ~35 s per clip at 500 settings. Text2FX with LAION: ~1.7 min per restart.
- **ONNX:** Hugging Face `laion/clap-htsat-unfused` (and its Xenova ONNX
  export) is **not** Text2FX's checkpoint (cos 0.34–0.51; nearest is
  `630k-best.pt`, 0.90–0.96, still not identical). Converting
  `630k-audioset-best.pt` with transformers' `convert_clap_original_pytorch_to_hf.py`
  mapping and exporting with `torch.onnx.export` is exact: cos 1.0000 for text
  and audio (text 501 MB, audio 117 MB). The audio ONNX takes a 64-bin mel
  (HF `ClapFeatureExtractor`, `truncation="rand_trunc"`, 48 kHz), the text ONNX
  takes RoBERTa token ids + attention mask.

### Results so far (2026-10-20, 4 clips × 500 settings, MS CLAP)

- **The delta removes the clip.** The same setting on two different clips
  matches far better as a delta than as raw embeddings (cos 0.32 vs 0.10 for
  different settings; idea 1: 0.42 vs 0.38). Delta similarity tracks EQ curve
  similarity (rank correlation 0.44 vs 0.16).
- **Picks agree with people only modestly.** On 25 hand-picked timbre words,
  idea 2 (mean anchor) picks rank at about the 68th–70th percentile of the
  pool for agreement with the SocialEQ curve (random = 50, 95% CI roughly
  60–80). The best setting in the pool correlates 0.89 with people, so pool
  size is not the bottleneck. On all 62 words (many are moods or noise) it is
  barely above random.
- **Text2FX's "not" anchor does worse than the mean anchor** (58th vs 68th
  percentile on timbre words).
- **Settings found on other clips work as well as same-clip ones** by the
  SocialEQ measure (−2 percentile points, CI −5 to +1).
- **The bottleneck is CLAP's text side.** CLAP's audio directions for opposite
  words are opposite (warm/cold −0.71, bright/dark −0.78), but its text
  directions are not (warm/cold +0.33 with the mean anchor, +0.29 with "not").
  For 10 of 25 timbre words (including cold, heavy, clear, harsh, soft) CLAP
  has the treble-vs-bass direction backwards. Averaging the top-k matches
  instead of taking the best one does not help.
- **Idea 1 suffers from a single pool entry winning for many words** (37% of
  words), which explains warm = bright in the 200-setting pool. Idea 2 fixes
  it (8%).
- Query: about 60 ms on CPU. Pool: about 75 ms per setting per clip.

### Findings, 2026-10-25 to 2026-10-29

- **Text2FX vs retrieval, 6 prompts on guitar:** Text2FX 5.3–6.1 min per
  prompt on CPU (3 × 600 iterations), retrieval about 0.1 s. Mixed quality:
  each wins some. Text2FX boosts treble on almost every prompt, including
  "underwater" (+13 to +29 dB at 8–20 kHz).
- **Prompt type matters more than the method.** Device or medium prompts with
  a filtering signature work well ("old timey telephone", "airplane pilot",
  "cheap laptop speaker", "underwater", "sharp as a knife"). EQ adjectives
  (warm, gloomy, muddy) are inconsistent, objects or feelings ("thin ice",
  "sweaty") near arbitrary, and non-EQ prompts ("beefy", "in your face",
  "whispering") weak. Hypothesis, untested: CLAP's training captions describe
  devices and media, rarely EQ adjectives. Use device/medium prompts in demos.
- **Batch size barely matters on CPU:** 58 ms per clip one by one, 50 ms at
  batch 8, 55 ms at 32, slower and memory-hungry above (93 ms and 3.9 GB at
  64, 5.8 GB at 128). Don't send all files in one call.
- **Embedding without writing wavs is possible and exact** (cosine 1.000000):
  encode each clip as a 16-bit WAV in memory (io.BytesIO + soundfile), loop it
  to 7 s, call `clap._get_audio_embeddings`. The 16-bit step is required:
  without it cosines drop to 0.93–0.999, because CLAP's log spectrogram
  amplifies tiny differences in near-silent samples (exact zeros vs 1e-8).

### Next steps

1. Fix the text side, the actual bottleneck. LAION-CLAP's text encoder does
   not separate opposite words either (checked 2026-11-11). Remaining option:
   ground words in people's data by using SocialEQ to define
   each word's direction in CLAP's audio space, with CLAP text used only to
   reach words outside SocialEQ. The latter needs a non-circular evaluation.
2. Narrow the pool's gain range. Picks are drastic (warm: about +30 dB low
   end) while SocialEQ curves are gentle; extreme settings will hurt in a
   listening test.
3. Text2FX comparison over more prompts and clips (`text2fxdemo.py` +
   `try.py`), preferably device/medium prompts. Test the prompt-type
   hypothesis: e.g. 20 device/medium prompts vs 20 adjectives.
4. Search for new clips: embed the new clip, find similar pool clips, pick
   among their entries. Needs a larger, varied set of clips (e.g. MUSDB18-HQ
   stems).
5. Pool-size ladder. Build the largest pool once and take smaller pools as its
   first N Sobol settings (each prefix is itself evenly spread, so smaller
   pools are nested in larger ones; Sobol is most even at powers of 2, e.g.
   32 / 512 / 8,192). Report build time, memory and search time per size.
   Optionally repeat with a few seeds to show how much is luck. Then the
   listening test.
6. For big pools (10k+): in-memory embedding (see findings), resumable
   chunked builds, float16 storage, GPU on UiO HPC (where batching pays off).
   About 75 ms per setting per clip on CPU, so 100k × 4 clips ≈ 8 h.
7. ~~Engine side of the plugin~~: done 2026-11-11 (issue #11, branch
   `11-export-pool-to-juce`): `export_encoder.py`, `export.py`,
   `check_bundle.py`. Rerun `export.py` whenever the pool is rebuilt.

---

## Plugin and the engine–plugin contract (2026-11-11)

The user develops the plugin; the engine supplies it with an encoder folder
and a pool bundle. The plugin's query code is a C++ rewrite of `try.py`;
`engine/export/check_bundle.py` shows every step in plain numpy.

### The files (all in git-ignored `exports/`)

Encoder and pool are separate folders, so several pools can share one
encoder and swapping the encoder is a new folder, not a new format.

`exports/encoders/laion-clap-630k-audioset-best/` (`export_encoder.py`, once):

- `text_model.onnx` (501 MB): `input_ids`, `attention_mask` (int64) →
  `text_embeds` (512). `audio_model.onnx` (117 MB): `input_features`
  (float32 [1, 1, 1001, 64] log-mel) → `audio_embeds` (512). Both outputs
  must be L2-normalised by the caller. **Our own export of
  `630k-audioset-best.pt`**, not Xenova's (a different checkpoint). Matches
  laion-clap at cos 1.000000.
- `tokenizer.json` (roberta-base BPE, what laion-clap tokenizes with) +
  vocab/merges; `preprocessor_config.json` and `mel_filters.f32` (513 × 64,
  Slaney) for the mel; `encoder.json`: checksums, input/output shapes, the
  mel recipe in words.
- Ship the ONNX files via a GitHub release or a download script, not git.

`exports/eq-500-laion/` (`export.py`, after every pool rebuild):

- `manifest.json`: format version; encoder name + checkpoint/ONNX checksums
  (refuse a mismatched encoder); query steps and prompt template; the mean
  anchor; **effect chain description** (module types in order, knob names,
  ranges and units, filter sections and formulas, read from `channel()`);
  render details (44.1 kHz, peak limiting after each module, −24 LUFS after
  the chain); clips; number of settings; Sobol seed; how to take a smaller
  pool or add a clip.
- `settings.f32` (500 × 18, normalised 0–1), `changes.f32` (4 × 500 × 512,
  already `unit(processed − dry)`), `dry.f32` (4 × 512), `text_mean.f32`
  (512). Raw little-endian float32, C order; shapes in the manifest.
- `parity/`: Python's answers, one file per step, each with its tolerance:
  `tokens.json` (10 prompts incl. case/punctuation/accents → ids), `text.json`
  (embedding + direction), `query.json` (40 prompt × clip picks, top 5 and
  margin), `eq.json` (10 settings → knobs → coefficients at 44.1 and 48 kHz →
  dB at SocialEQ's 40 frequencies, IIR and dasp), `audio.json` + `audio/`
  (dry wav → 48 kHz waveform → mel → embedding). Each can become a Catch2 test.

Verified 2026-11-11 with `check_bundle.py` (no torch): tokens 10/10 exact,
query 40/40 picks, EQ coefficients to 1e-15 and curves to 0.0005 dB, mel to
4e-6 dB, audio embedding cos 1.000000.

### Rules for the C++ side

- **The EQ must match dasp's `ParametricEQ`**, since the pool was scored with
  it. Verified: dasp uses RBJ Audio EQ Cookbook biquads (low shelf, 4 peaking,
  high shelf, Q form for the shelves) and applies the cascade through an FFT
  (frequency sampling) approximation; an ordinary IIR biquad cascade matches
  its magnitude response within 0.16 dB. Map 0–1 to knob values with the
  manifest's ranges (fixed at 44.1 kHz; `band3` and `high_shelf` maxima are
  `sr/2 − 1000` = 21050 Hz), then compute coefficients at the host's sample
  rate and clamp frequencies below Nyquist. Use unrounded values:
  `common.knobs()` rounds to 2 decimals for display only.
- Run ONNX inference on a background thread, never in `processBlock()`. Link
  ONNX Runtime statically (JUCE forum advice for plugins).
- **Real-time rules for the audio thread** (`processBlock()` and anything it
  calls; JUCE course lesson 3.03). It must finish well inside the block's
  length on *every* call (worst case, not average), so it must not:
  1. allocate or free memory (incl. hidden: copying/`push_back` on
     `std::vector`, `juce::String`, new `AudioBuffer`s). Allocate in the
     constructor or `prepareToPlay()`, sized for the max block; hosts may still
     send bigger blocks, so check `buffer.getNumSamples()`;
  2. take locks. Share small values via `std::atomic<T>` plus
     `static_assert(std::atomic<T>::is_always_lock_free)`; knobs are JUCE
     parameters (already atomic);
  3. start a thread or wait for one (`join`, `future.get`);
  4. do I/O: files, `DBG`/logging, network;
  5. run algorithms with unpredictable worst-case time;
  6. call third-party code not documented as real-time safe (ONNX Runtime and
     the tokenizer are not).
- **How ANEQ meets them:** bundle + models load once at startup on a background
  thread (one shared copy across plugin instances: the text model is 478 MB;
  load 0.45 s, one prompt ~9 ms on CPU). A query runs on a background thread
  started once, then sets the 18 knob parameters; the audio thread never waits
  and only reads parameters and runs the biquads. **Trap:** do not update EQ
  coefficients with `juce::dsp::IIR::Coefficients::make*Filter` in
  `processBlock()`, since it allocates a new ref-counted object each call.
  Compute the 6 RBJ numbers into a preallocated array instead (same formulas as
  `eq_filter()` in `engine/export/check_bundle.py`, checked by `parity/eq.json`).
- Keep audio state (knob values, chosen setting) in the processor, never the
  editor: the host can create and destroy the editor at any time (lesson 3.02).
  Compute coefficients in `prepareToPlay()` (sample rate) and when knobs change.
- The pool's renders are loudness-normalised to −24 LUFS; the plugin needs an
  output gain policy (none, or compensation).
- For now the user picks a pool clip as the "source type"; the user's own
  audio is not embedded yet.
- MVP order: (1) EQ + bundle loading, setting chosen by hand; (2) text encoder
  + search, checked by the parity tests; (3) later, audio encoder + C++ mel
  for user pools.

### Keep it expandable

Decisions made now so later features don't need a redesign:

- **Effects are data.** A pool entry is a vector of normalised knobs for an
  effect chain, and the manifest says which chain. The C++ side mirrors
  Text2FX's `Channel`: a chain of modules, each with its knob list, ranges and
  a process function, built from the manifest. Adding delay, reverb or
  compression = a new module on both sides + a new pool. In `pool.py`, the
  Sobol dimension (hard-coded 18) should come from the chain's knob count
  (issue #5).
- **The pool doesn't need dasp.** Retrieval needs no gradients, so any DSP can
  render the pool (e.g. Spotify's pedalboard, which has a delay; dasp has
  none). Long term, render the pool with the plugin's own C++ effects, so what
  was scored is exactly what plays.
- **User-built pools.** All clips share the same settings, so adding the
  user's own material = render the shared settings on it, embed, append one
  clip block. That is why the bundle carries the settings, the dry embeddings,
  the audio encoder and its mel parameters from day one. Dry embeddings also
  enable similar-clip search (find pool clips like the user's audio, search
  their entries).
- **The encoder is swappable.** Any joint audio–text model that exports to
  ONNX can replace LAION-CLAP. Changing it = re-export the ONNX files + rebuild
  the pool. The manifest's encoder name and checksums let the plugin refuse a
  pool built with another encoder (a mismatch silently gives wrong picks).
  Prompt template and anchor live in the manifest, not hard-coded in C++.
- **Pool sizes.** Settings are a Sobol sequence, so the first N settings of
  any bundle are a valid smaller pool; the ladder needs no extra files.

### Plugin tooling

- **VS Code + CMake** (extensions: CMake Tools, clangd, CodeLLDB). Xcode is the
  toolchain and is used for Instruments when needed (`cmake -G Xcode`).
- **Pamplejuce** template, copied into `interface/` (not "Use this template",
  which makes a new repo). Its submodules (JUCE, cmake-includes,
  melatonin_inspector, clap-juce-extensions) are re-added under
  `interface/` with `git submodule add`; clone with
  `--recurse-submodules`. Its `.github/` CI expects to be at the repo root:
  move and adjust it, or leave it out. Catch2 tests,
  C++23, CMake ≥ 3.25. Edit the "Change me!" values at the top of
  `CMakeLists.txt` (names, bundle ID, 4-character manufacturer and plugin
  codes; also a hard-coded "Pamplejuce" in `target_compile_definitions`).
  Formats: AU, VST3, Standalone (drop AUv3). Its CI goes red until code
  signing is set up.
- **Naming clash:** "CLAP" in Pamplejuce (`clap-juce-extensions`) is the CLAP
  *plugin format* (CLever Audio Plugin), unrelated to the CLAP model.

---

## Environment and technical facts

- Use **`.venv/bin/python`** (Python 3.14, torch 2.13). The `py` alias points
  at Homebrew Python with no torch.
- Installed: torchaudio, dasp-pytorch, descript-audiotools, auraloss, msclap,
  torchcodec (torchaudio delegates file loading to it; ffmpeg via Homebrew),
  laion-clap 1.1.7 (`--no-deps`, plus ftfy, braceexpand, webdataset, wget,
  h5py), onnxruntime.
- **Keep numpy at 1.26.4.** laion-clap and msclap cap numpy below 2 (a
  precaution; laion-clap's code runs on numpy 2). A plain `pip install onnx`
  upgrades numpy via ml-dtypes, so install it as
  `pip install --no-deps onnx ml-dtypes` (works on numpy 1.26.4; `pip check`
  complains, harmless). Needed only for `export_encoder.py`.
- Text2FX is cloned into `text2fx/`, installed editable with `--no-deps`,
  imported as `text2fx.core`. Its files are tracked in git and the upstream
  repo has no LICENSE, so untracking it is advisable.
- **Text2FX's `laionclap.py` is broken upstream:** it imports
  `PRETRAINED_DIR`, `DEVICE` and `download_file` from `text2fx.core`, which no
  longer has them. `common.py` sets them on `core` before importing it (Text2FX
  itself unedited). Checkpoint: `text2fx/pretrained/clap/630k-audioset-best.pt`
  (1.9 GB, git-ignored).
- **LAION-CLAP (current):** 48 kHz input, clips shorter than 10 s are looped
  to 10 s (longer: random crop), 64 mel bins. Embedding dimension **512**.
  Text2FX embeds in memory; `LaionClap.get_audio_embeddings` takes wav paths
  (16-bit), cos 0.9995 with the in-memory route, deterministic.
- **MS CLAP 2023 (previous):** HTSAT, 44.1 kHz input, 7 s, 64 mel bins, n_fft
  1024, hop 320. Embedding dimension **1024**. The facts below about MS CLAP
  apply to `pool_msclap.npz`.
- **CLAP hears roughly 86 Hz to 19.3 kHz, not 50 Hz to 8 kHz.** The
  fmin 50 / fmax 8000 in the 2023 config is ignored: `HTSATWrapper` builds its
  mel filterbank from `msclap/models/config.py` (sample_rate 32000, fmax 14000),
  but audio arrives at 44.1 kHz, so the real edges scale by 44.1/32. Checked on
  the loaded model (nonzero mel bins 2..447) and empirically: a +20 dB boost
  at 12–21 kHz moves the embedding about 3x more than a 6 dB level change.
- `msclap.get_audio_embeddings` takes file paths, runs under no_grad, returns
  unnormalised embeddings, and **randomly crops clips longer than 7 s**. Keep
  clips at or under 7 s for reproducibility.
- Text2FX's `MSCLAPWrapper` hardcodes `use_cuda=True`, which fails on a Mac.
  Construct `CLAP(version='2023', use_cuda=False)` directly.
- Prompts are templated `"this sound is {t}"`; the directional loss
  (`clip_directional_loss`, Text2FX `__main__.py:45`) compares L2-normalised
  difference vectors against `"this sound is not {t}"`.
- Cross-modal cosines are low and nearly identical across words. Only the
  ranking is meaningful, never the absolute similarity.
- Embedding speed: ~56 ms per clip (10k ≈ 9 min, 50k ≈ 47 min).
- **JUCE toolchain (checked 2026-11-11):** macOS 26.6.2 arm64, Xcode 16.4,
  Apple clang 17, CMake 4.2.1, all above JUCE's minimums (Xcode 12.4, C++17,
  CMake 3.22). The active developer directory is the Command Line Tools, so
  `xcodebuild` fails until `sudo xcode-select -s
  /Applications/Xcode.app/Contents/Developer`.

---

## Open questions (NOT yet decided — do not assume)

- **Supervisor sign-off on retrieval as the system.** The supervisor
  suggested training a small model from scratch; retrieval with a frozen CLAP
  trains nothing. Raise it in the next meeting with the demo.
- **What exactly the pool-size ladder varies:** number of settings only, or
  also number of clips.
- **Role of the JUCE plugin in the thesis:** deliverable, demonstrator (e.g.
  for the listening test or interviews), or a side project beyond the thesis.
- **Which DSP renders the pool long term:** dasp (now), another Python
  library, or the plugin's own C++ effects.
- **Ethics (Sikt) and participant recruitment:** not started as of October
  2026. Both are long-lead and gate the spring study.
- **Compute:** local Mac so far; RITMO/UiO HPC access not confirmed.
- **Deadline:** assumed around 1 June 2027, with writing running in parallel
  from October.

---

## Key references

- **Chu, O'Reilly, Barnett, Pardo (ICASSP 2025)** — Text2FX, arXiv 2409.18847.
  CLAP + differentiable FX (dasp-pytorch), 6-band parametric EQ (18 params).
  Listener study: 167 participants, −2 to +2 scale; each variant ~50% positive,
  best-of-two 67–74%, random 22% on EQ, 49% on reverb.
- **Balasubramaniam and Timoney (AES 155, 2023)** — word-conditioned TCN EQ,
  audio to audio, SocialEQ words over 40 ERB bands, MUSDB18-HQ. Larger
  receptive fields not better (TCN-300 won, 1.9× real time on CPU).
- **Seetharaman and Pardo (JAES 2016)** — Audealize / SocialEQ crowdsourced
  word-to-EQ data; data at github.com/interactiveaudiolab/audealize_api under
  `static/data`.
- **Novack et al. (ICLR 2025)** — Presto!, distillation for text-to-music
  diffusion; closest compression work, metrics only.
- **Duan, Yu, Briot (AI Review 2026)** — survey; §5.4 calls for "stable, light,
  and fast" generation.

---

## Writing conventions (for the thesis side)

- Plain, clean academic prose for a computer science audience. No ornate
  vocabulary ("nascent" was explicitly rejected). No em dashes.
- Present tense as default for describing the system and intentions.
- "multimodal" — one word, no hyphen.
- **Flag informal phrasing rather than silently fixing it.**
- Discuss and spar; do not monologue. Do not assert claims not established in
  context — this author fact-checks and pushes back on overclaiming.
- Citations: APA via **biblatex** with **biber** backend. Key format:
  `authorYEARkeyword`.
- LaTeX numbered subsections: `\noindent\textbf{}\\` (avoids unwanted
  indentation) or `\paragraph{}` for inline headers.

---

## How to continue context across surfaces

This file is the primary continuity mechanism. Chat sessions on claude.ai and
Claude Code do not share history automatically. Keep durable decisions here in
git instead of relying on past conversations.
