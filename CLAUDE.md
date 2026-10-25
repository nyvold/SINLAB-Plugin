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

A retrieval baseline, not yet the trained model. The same N random EQ settings
are applied to several clips and embedded with CLAP, along with each clip's
unprocessed (dry) version. A word is matched against the pool and the best
setting is applied. Two ideas are compared:

- **Idea 1:** match the text embedding against the processed clip's embedding.
- **Idea 2 (delta):** match a text direction against processed minus dry, so
  the embedding describes what the EQ changed rather than what the clip is.
  Text direction: "this sound is w" minus either "this sound is not w"
  (Text2FX's anchor) or the mean over SocialEQ's vocabulary (the default).

Files:

- `common.py` — shared helpers: clips, CLAP, text directions, EQ curve of a
  setting (measured on an impulse), readable knobs, SocialEQ loading.
- `pool.py` — builds the pool (default 4 clips × 500 Sobol settings, about
  2.5 min), saves `pool.npz` (wavs in git-ignored `pool/`, about 350 MB).
- `try.py` — queries the pool (`--idea`, `--clip`, `--search same|others`,
  `--anchor`), writes `picks/<clip>/<word>.wav` plus an editable `.json`.
- `render.py` — re-renders a pick after editing its `.json` knobs.
- `eval.py` — all checks against SocialEQ (`data/socialeq/eqdescriptors.json`,
  from the audealize_api repo, git-ignored).
- `embedding.py` — the original one-pair prototype.

### Results so far (2026-10-20, 4 clips × 500 settings)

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

### Next steps

1. Fix the text side, the actual bottleneck. Options: check whether
   LAION-CLAP's text encoder separates opposite words (text-only check, no
   pool needed); or ground words in people's data by using SocialEQ to define
   each word's direction in CLAP's audio space, with CLAP text used only to
   reach words outside SocialEQ. The latter needs a non-circular evaluation.
2. Narrow the pool's gain range. Picks are drastic (warm: about +30 dB low
   end) while SocialEQ curves are gentle; extreme settings will hurt in a
   listening test.
3. Text2FX comparison: `demo.py` runs both side by side on one prompt
   (Text2FX ≈ 5–6 min per prompt on CPU vs ≈ 0.1 s). Six prompts done on
   guitar (2026-10-25), mixed results, comparable at a fraction of the cost.
4. Search for new clips: embed the new clip, find similar pool clips, pick
   among their entries. Needs a larger, varied set of clips (e.g. MUSDB18-HQ
   stems).
5. Choose the pool-size ladder (e.g. 25 / 100 / 500 / 2,000 settings), with
   build time, memory and search time per size. Then the listening test.

---

## Environment and technical facts

- Use **`.venv/bin/python`** (Python 3.14, torch 2.13). The `py` alias points
  at Homebrew Python with no torch.
- Installed: torchaudio, dasp-pytorch, descript-audiotools, auraloss, msclap,
  torchcodec (torchaudio delegates file loading to it; ffmpeg via Homebrew).
- Text2FX is cloned into `text2fx/`, installed editable with `--no-deps`,
  imported as `text2fx.core`. Its files are tracked in git and the upstream
  repo has no LICENSE, so untracking it is advisable.
- **MS CLAP 2023:** HTSAT, 44.1 kHz input, 7 s, 64 mel bins, n_fft 1024,
  hop 320. Embedding dimension **1024** (512 is LAION's).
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

---

## Open questions (NOT yet decided — do not assume)

- **Supervisor sign-off on retrieval as the system.** The supervisor
  suggested training a small model from scratch; retrieval with a frozen CLAP
  trains nothing. Raise it in the next meeting with the demo.
- **What exactly the pool-size ladder varies:** number of settings only, or
  also number of clips.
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
