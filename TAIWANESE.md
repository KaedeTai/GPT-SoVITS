# GPT-SoVITS Taiwanese (Hokkien / 台語) Voice Cloning

A fork of [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) adapted
for **Taiwanese Hokkien (Pe̍h-ōe-jī / POJ)** few-shot TTS, with a trilingual
S1 that also handles Mandarin (and weakly, English) via embedding
transplant.

> 🇹🇼 [繁體中文版本 → TAIWANESE.zh-tw.md](./TAIWANESE.zh-tw.md)

---

## What this is

A two-stage neural TTS that takes **POJ-with-diacritics** (e.g.
`Lí hó, lí kin-á-ji̍t kòe liáu hó--bô?`) and synthesizes natural
Taiwanese speech in the cloned voice of a single reference speaker.

- **S1 (GPT)** — autoregressive token model: POJ phoneme tokens → SoVITS
  semantic codes. Trained from `s1v3` Mandarin base, vocabulary expanded
  from 732 → 1033 to add 301 Taiwanese `tw_*` tokens (initials × nuclei
  × codas × tones).
- **S2 (SoVITS v2Pro)** — non-autoregressive vocoder: semantic codes +
  speaker embedding → 32 kHz waveform. Finetuned on the same TW corpus.
- **Sandhi preprocessor** — applies Taiwanese tone-sandhi rules to the
  citation-tone POJ input before tokenization, so the model sees the
  tone sequence that speakers actually produce.

## Who this is for

- Researchers / hobbyists who want a baseline TW voice-cloning system
  without rebuilding the data pipeline from scratch.
- People with a small Taiwanese recording corpus (~15-25 h) who want to
  fine-tune their own voice.

## Quality expectations

This is a **research preview**, not a production-grade product.

| Language | Fluency | Pronunciation | Notes |
|----------|---------|---------------|-------|
| Taiwanese (POJ) | ~80/100 | ~75/100 | Single trained speaker; long sentences (>60 syllables) occasionally drift. |
| Mandarin (中文) | usable | usable | Preserved via embedding transplant from the `s1v3` base; speaker tone may not match the TW reference. |
| English | weak | weak | Base never had real English; included only because the trilingual S1 keeps the token slots. Don't expect publishable quality. |

Code-switching within one utterance is **not supported** — use
`{tw:...}` / `{zh:...}` markup to switch language per segment.

Evaluation: human ear (the most reliable metric). ASR-based CER (e.g.
BreezeASR-26, linshoufan/whisper-small-nan-tw-pinyin) was helpful for
ablations but did not correlate with perceived quality at the top end.

---

## Quick start

### Install

```bash
git clone git@github.com:KaedeTai/GPT-SoVITS.git
cd GPT-SoVITS
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
./download_pretrained.sh   # base GPT-SoVITS pretraineds (BERT, hubert, etc.)
```

### Download trained Taiwanese weights

From HuggingFace [`KaedeTai/gpt-sovits-tw`](https://huggingface.co/KaedeTai/gpt-sovits-tw):

```bash
hf download KaedeTai/gpt-sovits-tw s1_trilingual.ckpt --local-dir ./models
hf download KaedeTai/gpt-sovits-tw s2_r4_e15.pth      --local-dir ./models
```

### One-line synthesis

```bash
python -m tw_inference.tts_cli "Lí hó, sè-kài!" -o hello.mp3
```

This applies the v1 sandhi preprocessor, runs S1 + S2, and writes
`hello.mp3` (32 kHz). On a Mac M1 Max, ~10-30 s per sentence depending
on length (no model caching).

For the local web UI:

```bash
python -m tw_inference.webui
# → http://127.0.0.1:5557/
```

---

## Architecture

```
       ┌────────────────┐    ┌────────────────────┐    ┌─────────────┐
POJ ──▶│ Sandhi v1      │──▶ │ TW tokenizer       │──▶ │ S1 (GPT)    │
text   │ preprocessor   │    │ (732 + 301 tw_*)   │    │ trilingual  │
       └────────────────┘    └────────────────────┘    └──────┬──────┘
                                                              │
                          ┌──── reference wav (3-10 s) ───────┤
                          ▼                                   ▼
                  ┌─────────────────┐               ┌──────────────────┐
                  │ speaker emb     │──────────────▶│ S2 (SoVITS v2Pro)│
                  │ (cnhubert + sv) │               │ vocoder          │
                  └─────────────────┘               └────────┬─────────┘
                                                             ▼
                                                       32 kHz wav
```

### TW-specific design choices

**1. Vocabulary expansion (732 → 1033 tokens)**

The base `s1v3` model has 732 phoneme symbols (Mandarin pinyin + a few
ARPA leftovers). We physically separated the TW vocabulary into
`text/symbols2_tw.py` (1033 tokens) — `text/symbols2.py` is untouched
at 732 to preserve the Mandarin pipeline. Each Taiwanese syllable
becomes a single `tw_<initial>_<nucleus>_<coda>_<tone>` token (301
total). Routing happens via `version="v2ProTw"` in inference and
training.

**2. Sandhi preprocessor**

POJ writing convention is to write each syllable in its **citation
tone**, but Taiwanese speakers apply tone sandhi: a sentence-internal
syllable's tone is determined by its position, not its written form.
For example, "T7 (mid-level)" is written even when the syllable is
pronounced "T3 (low-falling)" mid-phrase.

Our preprocessor (`sandhi_preprocessor.py`) walks the input,
identifies word and phrase boundaries (whitespace, `--` enclitics,
punctuation), and rewrites each non-final syllable's tone according to
the standard Taiwanese sandhi cycle. The model sees a tone sequence
much closer to the spoken realization.

**3. Trilingual S1 by embedding transplant**

Naively finetuning the base `s1v3` on TW data **destroys Mandarin**
(catastrophic forgetting). Our trilingual S1 (`arm_A_e15_trilingual.ckpt`)
was built as:

1. Start from a TW-finetuned S1 checkpoint (rows 0..731 corrupted, rows
   732..1032 trained).
2. **Transplant rows 0..731** from a clean Mandarin S1 back in.
3. The transplanted Mandarin embeddings get a working set of tw_* row
   weights "for free", and Mandarin is preserved.

This is documented in detail in `tw_train/README.md` under
"Embedding transplant".

---

## Current models

| File | Source | Size | Description |
|------|--------|------|-------------|
| `s1_trilingual.ckpt` | `_s1_trilingual/arm_A_e15_trilingual.ckpt` | 156 MB | S1 GPT — TW (sandhi-trained, e15) + transplanted base ZH/EN embeddings |
| `s2_r4_e15.pth` | `tw_finetune_synthetic/s2_logs_r4/s2_full_15.pth` | 952 MB | S2 SoVITS v2ProTw — full-state ckpt at epoch 15 of finetune run r4 |

Both are hosted at <https://huggingface.co/KaedeTai/gpt-sovits-tw>.

**Reference audio**: include any 3-10 s mono wav of your target
speaker. A starter reference (`tw_samples/ref_001.wav` + transcript) is
included in this repo. The default reference text matches our training
speaker; if you change the reference wav, also pass a transcript that
matches it.

---

## Inference

### CLI

```bash
# Basic
python -m tw_inference.tts_cli "Lí hó."

# Choose your own output file
python -m tw_inference.tts_cli "Lí hó." -o out.mp3

# Read text from file
python -m tw_inference.tts_cli -f input.txt -o out.mp3

# Skip sandhi (rare — for raw POJ input, or for debugging)
python -m tw_inference.tts_cli "Lí hó." --no-sandhi

# Override seed for variation
python -m tw_inference.tts_cli "Lí hó." --seed 43

# Use a different reference audio
python -m tw_inference.tts_cli "Lí hó." --ref /path/to/myvoice.wav

# Don't auto-play, just save
python -m tw_inference.tts_cli "Lí hó." --no-play -o out.mp3

# List the last 20 generations
python -m tw_inference.tts_cli --history
```

Generations are cached by `(text, ref, seed, sandhi-flag)` SHA and
copied (or symlinked) to a timestamped path so you keep a chronological
history.

### Python API

```python
from tw_inference import tw_synth

mp3 = tw_synth.synthesize(
    "Lí kin-á-ji̍t hó--bô?",
    ref=None,                # use default reference
    seed=42,
    apply_sandhi=True,
    verbose=False,
)
print(mp3)  # Path to cached mp3
```

The first call pays the model-load cost (~10-15 s on M1 Max). Subsequent
calls in the same process reuse the loaded model.

### Web UI

```bash
python -m tw_inference.webui
```

Opens a local Flask app at <http://127.0.0.1:5557/>. Features:
- Big text input → Synthesize → audio player + download link
- Recent generations sidebar (last 20)
- Settings: seed, ref audio picker, sandhi toggle
- Same cache + history as the CLI (they share `tw_synth.py`)

---

## Sandhi preprocessing

The Taiwanese tone-sandhi cycle implemented by `sandhi_preprocessor.py`:

```
T1 → T7        (high level → mid level)
T2 → T3        (high falling → low falling, model-specific default)
T3 → T2        (low falling → high falling)
T4 (-h) → T2   (drop -h, add acute)
T4 (-p/-t/-k) → T8
T5 → T7        (rising → mid level, northern convention)
T7 → T3        (mid level → low falling)
T8 (-h) → T3
T8 (-p/-t/-k) → T4
T9 → unchanged (rare)
```

The default flag set reproduces the "v1" configuration that produced
our best-CER eval (`_eval_r4_e15_sandhi/` = 4.44% POJ-CER on the
canonical 5-sentence test set, ~15% on a 13-sentence long-content
test):

```python
apply_sandhi(poj,
             t2_target=3, t5_target=7,
             citation_t3_remap=False,
             t7_to_t3=False)
```

### Important defaults (history notes)

**`t7_to_t3` defaults to `False`** (since commit
[022b744](../../commit/022b744)).
T7→T3 sandhi on non-final T7 syllables actively hurts r4 e15 quality
on long content (POJ-CER 19.48% → 15.43% on the 13-sentence audio-pass
overlap; two previously collapsed sentences become real speech). The
canonical 5-sentence test set is byte-identical before/after the flip
because no non-final T7 appears there.

**`citation_t3_remap` defaults to `False`** (since commit
[ce197de](../../commit/ce197de)). The earlier `True` default was a
"v2" calibration that regressed at r4 e17. Callers wanting the
calibration remap must opt in explicitly.

### Flag reference

All 13 flags can be toggled:

```python
apply_sandhi(poj_text,
             t2_target=3, t5_target=7,        # tone targets
             t1_to_t7=True,
             t2_to_target=True,
             t3_to_t2=True,
             t4h_to_t2=True,
             t4ptk_to_t8=True,
             t5_to_target=True,
             t7_to_t3=False,                   # ← see history note 2
             t8h_to_t3=True,
             t8ptk_to_t4=True,
             phrase_boundary=True,
             enclitic_handling=True,
             citation_t3_remap=False,          # ← see history note 1
             citation_t3_to=5,
             sandhi_after_double_dash=False)
```

See `sandhi_preprocessor.py` for the full documentation.

---

## Training (reproduce from scratch)

See [`tw_train/README.md`](./tw_train/README.md) for the full recipe.
Brief overview:

### Data requirements
- **~15-25 hours** of Taiwanese audio paired with POJ transcripts. We
  used the MoE Tâi-uân-gí example sentence corpus + Common Voice
  `nan-tw` validated split.
- Audio: 32 kHz mono wav, ~3-12 s segments, normalized loudness.
- Labels: POJ with diacritics. **Critical**: labels should be the
  sandhi-aligned form (what the speaker actually produces), not the
  citation form. The sandhi preprocessor handles input at inference,
  but training labels need to match what was recorded.

### Two-stage training
1. **S2 first** (~24 h on M1 Max) — full SoVITS v2ProTw finetune from
   `s2Gv2Pro.pth`. Use `s2_train_mps.py` with a config pointing at
   your prepared dataset.
2. **S1 next** (~12-30 h depending on schedule) — `s1_train_mps_arpa_freeze.py`
   from `s1v3.ckpt`, with the ARPA row freeze patch. Use either the
   cosine schedule (`configs/s1_tai_finetune.yaml`) or the
   `warmup_const_linear` schedule (added 2026-05-24, see
   `WarmupConstThenLinearLRSchedule`).
3. **Embedding transplant** (optional, recommended for trilingual) —
   after S1 training, transplant Mandarin embedding rows 0..731 from
   a clean base S1 ckpt back into the TW-finetuned ckpt. Script in
   `tw_train/transplant_embeddings.py` (TODO).

### Patched files (already applied in this fork)

- `GPT_SoVITS/AR/modules/lr_schedulers.py` — removed upstream hardcode
  that locked LR to constant 0.002; added `WarmupConstThenLinearLRSchedule`.
- `GPT_SoVITS/text/__init__.py`, `symbols2_tw.py` — TW vocab routing.
- `GPT_SoVITS/module/{attentions,commons,models,modules,core_vq}.py` —
  `.view()` → `.reshape()` for MPS compatibility.
- `GPT_SoVITS/module/losses.py` — `.contiguous().float()` to fix MPS
  backward in `kl_loss`.
- `GPT_SoVITS/module/data_utils.py`, `process_ckpt.py`, `s2_train_mps.py`,
  `s1_train_mps_arpa_freeze.py` — `v2ProTw` / `v2ProPlusTw` version
  threading.

---

## Known limitations & future work

- **English is weak.** The base `s1v3` had no real English training;
  our trilingual S1 keeps the token slots only for completeness. Most
  English sentences sound off. Don't ship this for English use cases.
- **Long sentences drift.** Past ~60 syllables, S1 occasionally
  collapses to silence or repeats. Splitting at punctuation in the
  inference pipeline (`tts_long.py`) mitigates this but doesn't
  eliminate it.
- **Code-switching not supported.** A single utterance can be entirely
  `{tw:...}` or entirely `{zh:...}`, but mixed code requires separate
  segments.
- **Single training speaker.** The TW corpus we used is multi-speaker
  (MoE Tâi-uân-gí + Common Voice), but reference cloning at inference
  is limited to one speaker per ref wav. Quality varies with how
  close the reference voice is to the corpus.
- **No tones-from-Hàn-jī.** The model takes POJ as input. If you want
  to type Han characters, you need an external Han-to-POJ converter
  (the MoE dict is one option).

### Future work we'd like community help on:

1. Better ZH/EN within the trilingual model (more careful transplant,
   or LoRA-style additional finetune that protects ZH).
2. Multi-speaker reference adaptation (currently one ref per call).
3. Tâi-lô input alongside POJ (mostly notation conversion).
4. Han-character input pipeline.
5. Larger TW corpus (this is the most impactful thing).

---

## Lessons learned

> The hard-won wisdom that took us months to accumulate. Sharing in
> case anyone else is starting from `s1v3` + a TW corpus.

**S1 was the bottleneck, not S2.** We spent weeks retraining S2 with
different vocoder hyperparameters before realizing S2 had been good
enough since epoch ~8 of finetune run r4. The bad output was the AR
model picking wrong tokens; the vocoder was faithfully rendering the
wrong tokens it was given.

**Label/audio mismatch is the silent killer.** If your training labels
are citation-tone POJ but the recordings have natural sandhi, the
model learns a confusing distribution. Either (a) preprocess training
labels to match audio (what we did), or (b) train inference-time
*untransformation* (much harder). We tried both ARPA freeze and full
finetune; ARPA freeze alone was insufficient — the labels themselves
had to change.

**Embedding transplant works.** This is the single most important
trick for the trilingual model. After ~15 epochs of TW-only finetune,
the Mandarin embedding rows are degraded but recoverable: copying
rows 0..731 from a clean S1 back into the finetuned ckpt restores
Mandarin almost perfectly without touching the TW rows we just trained.

**The LR scheduler was secretly hardcoded upstream.** `lr_schedulers.py`
had a line `self.lr = lr = self.end_lr = 0.002` that overrode every
config-specified learning rate. Every run we did before catching this
was effectively running at LR=0.002. Patching this and using a real
cosine decay (peak 1e-2, end 1e-4, warmup 2000 steps) materially
changed quality. See commit history for the full diff.

**ASR-based CER is misleading.** BreezeASR-26 (MediaTek) and the
linshoufan/whisper-small-nan-tw-pinyin model are useful for
*identifying when output is garbage* but don't separate good from
great. We had eval runs where CER moved 1-2 percentage points but
human listeners couldn't reliably tell the difference. Always
listen with your ears at the top of the quality curve.

**Reproducibility is hard.** Seed 42 + same git SHA + same model
weights still produces audibly different output across runs on the
same machine due to MPS nondeterminism. Document your seed but
expect 5-10% spread.

---

## Repo layout (TW-specific)

```
GPT-SoVITS/
├── TAIWANESE.md                  ← you are here
├── TAIWANESE.zh-tw.md            ← Traditional Chinese version
├── sandhi_preprocessor.py        ← POJ tone-sandhi v1 (13-flag, refactored)
├── tw_inference/                 ← inference glue (CLI + Python API + web UI)
│   ├── README.md
│   ├── tw_synth.py
│   ├── tts_cli.py
│   ├── webui.py
│   └── templates/
├── tw_train/                     ← training recipe + patches
│   └── README.md
├── tw_samples/                   ← reference audio + demo mp3s
│   ├── ref_001.wav               ← starter reference
│   ├── ref_001.txt               ← matching transcript
│   └── demo_*.mp3                ← demo outputs
├── configs/
│   ├── s1_tai.yaml               ← S1 from-scratch (50 ep)
│   └── s1_tai_finetune.yaml      ← S1 finetune (300 ep, cosine)
├── s1_train_mps_arpa_freeze.py   ← S1 trainer (ARPA-row freeze; MPS)
├── s2_train_mps.py               ← S2 trainer (MPS; v2ProTw aware)
└── GPT_SoVITS/                   ← upstream library + our patches
    ├── AR/modules/lr_schedulers.py        ← removed 0.002 hardcode
    ├── module/{attentions,commons,...}.py ← MPS .view→.reshape
    ├── module/losses.py                   ← .contiguous() MPS fix
    ├── text/symbols2_tw.py                ← 1033-token TW vocab
    └── text/__init__.py                   ← v2ProTw routing
```

---

## Credits & license

- **Upstream**: [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) by
  RVC-Boss and contributors. License: MIT.
- **TW adaptation**: KaedeTai (this fork). Same MIT license.
- **Sandhi rules**: standard descriptions in introductory Taiwanese
  linguistics references; implementation our own.

## Acknowledgments

- **MoE Tâi-uân-gí 教育部臺灣閩南語常用詞辭典** example sentence corpus
  (most of the TW training audio is sourced from here).
- **Common Voice `nan-tw`** (Mozilla, contributors).
- **BreezeASR-26** (MediaTek) — used for TW ASR-based eval.
- **linshoufan/whisper-small-nan-tw-pinyin** — Whisper-small finetune
  for POJ ASR; used for tonal CER.
- The Taiwanese voice-cloning community for prior experiments and
  encouragement.

---

## Get in touch

- Issues, discussion: GitHub Issues on this repo.
- Upstream GPT-SoVITS questions: please direct to
  [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS).
