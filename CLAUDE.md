# CLAUDE.md

Project context for Claude Code. Read this at the start of every session.
This file is the source of truth for *decisions and reasoning*; the code is the
source of truth for *what currently exists*.

---

## What this project is

A master's thesis at **RITMO, University of Oslo**, in collaboration with
**SINLAB**.

The project trains **small models that map a word plus an audio clip to EQ
settings** ("make this guitar warmer" → parametric EQ parameters). The model is
built at **three or four sizes**, and a **listening test** finds the size at
which smaller models stop being perceptibly worse. Short interviews follow the
test.

Framing: less data and compute, sustainability, privacy, and explainability.
The output is a set of adjustable knob settings, not processed audio, so the
user can inspect and fine-tune the result.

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

- **EQ only.** Reverb is excluded: in Text2FX's study, random reverb settings
  scored as well as the methods.
- **Input is audio plus word.** Word alone reduces to a lookup table.
- **"Size" means capacity** (width, depth, parameter count). Not receptive
  field (B&T already studied that) and not training data (a separate lever that
  does not change inference cost).
- **Encoder cost.** A frozen CLAP encoder would dwarf the size ladder, so
  either train a small encoder or report head-only and total numbers
  separately.
- **Loudness-normalise before embedding**, or embeddings partly encode volume.
- **Evaluation** reuses Text2FX's −2 to +2 directional scale with noFX
  (attention check) and random baselines; B&T's MAE, multi-resolution STFT
  loss and CPU real-time factor; and Audealize's match-word and match-effect
  tasks.
- **Report change relative to each model's own uncompressed baseline.**

---

## Current stage: retrieval MVP

A retrieval baseline, not yet the trained model. Build a pool of (random EQ
setting, CLAP embedding of the processed clip) pairs, embed a word with CLAP's
text encoder, take the nearest neighbour, apply its setting. One CLAP pass
instead of 1,800, it tests the premise cheaply, and the pool later becomes
training data.

- `embedding.py` — produces one (setting, embedding) pair.
- `pool.py` — builds an N-setting Sobol pool, writes wavs to `pool/`, embeds
  in batches of 32, saves `pool.npz`, prints per-band dB deltas per word.
- `try.py` — queries the saved pool with arbitrary words, writes
  `picks/<word>.wav`, prints a band table.

### Next steps

1. Rebuild the pool at 2k and 10k; check whether "warm" and "bright" separate
   (they returned the identical setting at 200). Also check for hub items that
   win for most queries.
2. Compare retrieved curves against SocialEQ's ground-truth curves.
3. Test the delta query: audio difference vector against the
   text-minus-anchor direction.
4. Repeat on other clips (`salsa_piano.wav`, `speech.wav`) to see whether
   picks are clip-dependent.
5. Supervised small model trained on the pool, at three or four sizes, with
   latency, memory and energy per size. Then the listening test.

---

## Environment and technical facts

- Use **`.venv/bin/python`** (Python 3.14, torch 2.13). The `py` alias points
  at Homebrew Python with no torch.
- Installed: torchaudio, dasp-pytorch, descript-audiotools, auraloss, msclap,
  torchcodec (torchaudio delegates file loading to it; ffmpeg via Homebrew).
- Text2FX is cloned into `text2fx/`, installed editable with `--no-deps`,
  imported as `text2fx.core`. Its files are tracked in git and the upstream
  repo has no LICENSE, so untracking it is advisable.
- **MS CLAP 2023:** HTSAT, 44.1 kHz, 7 s, 64 mel bins, n_fft 1024, hop 320,
  fmin 50, **fmax 8000** (CLAP is blind above 8 kHz, which matters for "air"
  and "bright"). Embedding dimension **1024** (512 is LAION's).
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

---

## Open questions (NOT yet decided — do not assume)

- **Thesis spine:** the model-size ladder, or the method ladder (presets,
  retrieval, delta retrieval, trained model, Text2FX).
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
