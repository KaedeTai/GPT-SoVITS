# GPT-SoVITS Taiwanese (Hokkien / 台語) Voice Cloning

A fork of [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) adapted
for **Taiwanese Hokkien (Pe̍h-ōe-jī / POJ)** few-shot TTS, with a trilingual
S1 that also handles Mandarin (and weakly, English) via embedding
transplant.

> 🇹🇼 [繁體中文版本 → TAIWANESE.zh-tw.md](./TAIWANESE.zh-tw.md)

> 📘 **Architecture deep-dive:** for a first-principles walk through how S1, S2,
> the RVQ codebook, and the TW vocab extension work — with `path:line` citations
> into this repo — see [`docs/architecture/index.html`](./docs/architecture/index.html)
> ([中文版](./docs/architecture/index.zh-tw.html)).

---

## What this is

A two-stage neural TTS that takes **POJ-with-diacritics** or
**Tâi-lô-with-diacritics** (e.g. `Lí hó, lí kin-á-ji̍t kòe liáu hó--bô?`
or `Lí hó, lí kin-á-ji̍t kuè liáu hó--bô?`) and synthesizes natural
Taiwanese speech in the cloned voice of a single reference speaker.

> **Updated 2026-06-05 — orthography**: the model trains and operates
> internally in **Tâi-lô**. POJ input is accepted by every public entry
> (CLI, `tw_synth.synthesize`, web UI, recording sheets, eval files) and
> is converted at the G2P boundary by `poj_to_tailo.normalize()`. The
> normalizer is idempotent so already-Tâi-lô input passes through
> unchanged. Full spec: `../ORTHOGRAPHY_CONVENTION.md`.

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

**0. Orthography normalization (POJ → Tâi-lô) at the G2P entry.**

`poj_to_tailo.py` is the single canonical normalizer. Every code path
that goes "user text → `tw_*` phoneme tokens" must call
`poj_to_tailo.normalize()` **before** vocab lookup. Wired into:

```
sandhi_preprocessor.py           ← calls normalize() on input
GPT_SoVITS/text/__init__.py      ← G2P entry; calls normalize()
../_lang_router/router.py        ← TW span → normalize() → S1
_s1_r*/scripts/build_manifest.py ← training data prep; calls normalize()
```

Mapping table (complete; see `../ORTHOGRAPHY_CONVENTION.md` for rationale
and worked examples):

| POJ | Tâi-lô |
|---|---|
| `chh` | `tsh` |
| `ch` (initial) | `ts` |
| `oa` | `ua` |
| `oe` | `ue` |
| `eng` (rime) | `ing` |
| `ek` (rime) | `ik` |
| `o͘` (POJ dotted o) | `oo` |
| `ⁿ` (nasal superscript) | `nn` (rime suffix) |

Property required of any update: `normalize(normalize(s)) == normalize(s)`
for any `s`. Add an idempotency test case to `poj_to_tailo.py:__main__`
when you add a rule.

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

The default flag set today is **sandhi v8.8**, which builds on v5
(mono-token forward-join inside every phrase, iterated to a fixed
point, with the proclitic exception list emptied) and adds the
following inference-time rules:

- **v6 — proper-noun guard**: tokens with a non-initial Cap segment
  (`tùi-Tâi-tiong`, `kàu-Thô-hn̂g`) or members of the `PROPER_NOUNS`
  dictionary do not forward-join.
- **v7 — break-before-particle**: the chain breaks if the next
  token starts with one of `ê / kàu / tuì / tùi / sī / sì / khì /
  lóng / to / mā / tō / chiū / a̍h / iah / kah / kap`, plus the
  degree adverbs `chin / tsin / chiok / tsiok / kài`.
- **v7.2 — NP-aware suppression**: the pronoun-chain protection
  from v3/v4 only fires when the chain so far is *light* (purely
  pronoun + break-particle). As soon as a real content noun joins
  (e.g. `chhia`), the break-before-particle rule resumes.
- **v8 — manual `|` hard-break**: a user-written `|` in source POJ is
  treated as a hard chain break with no effect on sandhi tones
  (escape hatch for open-class content verbs the rule engine cannot
  tag — e.g. `Chit-phiⁿ sī tùi sin-bûn | hoan-e̍k--ê.`).
- **v8.3 — `NEGATION_HEADS`**: `mài`, `m̄`, `bô`, `bē`, `bōe`
  (POJ/Tâi-lô double-spelling). When the previous bare-mono token
  is one of these, a single-step UNLESS exception bypasses the
  break-before-particle rule.
- **v8.4 — hyphenated-word no forward-chain**: a multi-syllable
  hyphenated token (containing `-` but not the `--` enclitic) does
  not forward-join, and its last syllable stays at citation. So
  `Ji̍t-pún-uē guá` — `uē` keeps citation tone.
- **v8.6 — `siūⁿ`/`siūnn`** added to `BREAK_BEFORE_UNLESS_PRONOUN`.
- **v8.7 — `oāⁿ`/`uānn`** added to `BREAK_BEFORE_UNLESS_PRONOUN`.
- **v8.8 — pronoun-tail pass-through (the headline rule)**: v8.3's
  pronoun exception fires when the chain head **OR** chain tail is
  a pronoun (originally just head). Intuition: a pronoun
  *passes-through forward* across whatever it's attached to. Case:
  `Kā goá kóng.` — chain so far is `Kā-goá`, head = `Kā` (not a
  pronoun) but tail = `goá` (pronoun) — so `kóng` is allowed to
  join → `Kà-gua-kóng.`. Regressions are safe: `Mài koh kóng che`
  has chain `Mài-koh` with tail = `koh` (not a pronoun), so the
  break fires; `Sin-bûn kóng` still breaks via v8.4
  hyphenated-word-no-forward-chain.

The current TW primary, **r14 e5**, was trained on **v5** labels;
v6/v7/v7.2/v8.x reshape chain boundaries at inference time. The 4.44%
POJ-CER baseline above was measured under the historical "v1"
config (sandhi cycle only, no auto-join).

```python
# r7+/r14 stack (current TW primary: r14 e5 + v8.8 runtime)
apply_sandhi(poj,
             t2_target=1, t5_target=7,     # textbook bare T2 landing
             citation_t3_remap=False,
             t7_to_t3=True,
             auto_join_subject_pronouns=True,  # v5: every mono token chains
             proper_noun_guard=True,           # v6
             break_before_unless_pronoun=True) # v7/v8.x break-before + v7.2 NP-aware + v8.3 NEGATION_HEADS + v8.8 pronoun-tail pass-through

# r4-era stack (fallback ship)
apply_sandhi(poj,
             t2_target=3, t5_target=7,     # southern grave T2 landing
             citation_t3_remap=False,
             t7_to_t3=True,
             auto_join_subject_pronouns=True,
             proper_noun_guard=True,
             break_before_unless_pronoun=True)
```

The `PROPER_NOUNS` dictionary and `BREAK_BEFORE_PARTICLES` set are
module-level in `sandhi_preprocessor.py` and can be monkey-patched
before the first `apply_sandhi()` call:

```python
import sandhi_preprocessor as S
S.PROPER_NOUNS |= {"Tām-súi", "Sin-tek-koān"}          # extend v6 dict
S.BREAK_BEFORE_PARTICLES -= {"chin", "tsin"}            # roll back the degree-adverb addition
```

The router's `_t2_for_s1(s1_path)` picks `t2_target=3` for r4 paths
and `1` for everything from r7 onward (r7, r11, r12b, r13, r14). See
`SUCCESS_RECIPES.md` Recipe 18 (v5 + per-stack t2 + loop guard) and
Recipe 19 (v6/v7/v7.2/v8.x + r14 e5 as TW primary) for the full write-up.

### Important defaults (history notes)

**`t7_to_t3` default — current value: `True`** (re-enabled 2026-06-05;
backup of the previous default at `sandhi_preprocessor.py.bak.before-t7-on`).

The history of this flag:

1. Original default: `True` (matches the linguistic standard cycle).
2. 2026-05-23: flipped to `False` because T7→T3 on non-final T7 syllables
   hurt r4 e15 long-content quality (POJ-CER 19.48% → 15.43% on the
   13-sentence audio-pass overlap; two collapsed sentences recovered).
   See `~/tts/_long_sandhi_ablation/REPORT.md`.
3. 2026-06-05: flipped back to `True` for the r12b/r13 line, which is
   trained on re-sandhi'd corpora that expect T3 in non-final T7
   positions. Downstream rows like `Bē-lah → Bè-lah` and `tiān-iáⁿ →
   tiàn-iáⁿ` only surface with the flag on. The canonical 5-sentence
   eval is byte-identical before/after the flip (no non-final T7
   appears).

If you run **r4 e15** on long content and see a regression vs the May
22 number, override at the call site: `apply_sandhi(poj, t7_to_t3=False)`.

**`citation_t3_remap` defaults to `False`** (since commit
[ce197de](../../commit/ce197de)). The earlier `True` default was a
"v2" calibration that regressed at r4 e17. Callers wanting the
calibration remap must opt in explicitly.

### Flag reference

All 13 flags can be toggled:

```python
apply_sandhi(poj_text,
             t2_target=3, t5_target=7,        # tone targets (r4-era; r7+ uses t2_target=1)
             t1_to_t7=True,
             t2_to_target=True,
             t3_to_t2=True,
             t4h_to_t2=True,
             t4ptk_to_t8=True,
             t5_to_target=True,
             t7_to_t3=True,                    # ← see history note 2 (re-enabled 2026-06-05)
             t8h_to_t3=True,
             t8ptk_to_t4=True,
             phrase_boundary=True,
             enclitic_handling=True,
             citation_t3_remap=False,          # ← see history note 1
             citation_t3_to=5,
             sandhi_after_double_dash=False,
             # v6/v7/v7.2 runtime flags (2026-06-09)
             auto_join_subject_pronouns=True,  # v5: mono-token forward-join
             proper_noun_guard=True,           # v6: PROPER_NOUNS + non-initial-Cap heuristic
             break_before_unless_pronoun=True) # v7 break-before-particle + v7.2 NP-aware suppression

# Module-level data the runtime flags read:
#   PROPER_NOUNS            : set[str]   — handled by v6 guard
#   BREAK_BEFORE_PARTICLES  : set[str]   — handled by v7 break + v7.2 suppression
```

See `sandhi_preprocessor.py` for the full documentation.

---

## Sandhi rule history (v1 → v7.2)

| ver | date           | rule                                                                                    |
|-----|----------------|------------------------------------------------------------------------------------------|
| v1  | initial        | T2→T1, T3→T2, … phrase-final keeps citation; pronoun forms left at citation              |
| v1.1| 2026-06-05     | T7→T3 promoted to default (`t7_to_t3=True`)                                              |
| v2  | 2026-06-06 mid | + iterated preps in the pronoun pre-pass; reverted same day                              |
| v3  | 2026-06-06 PM  | pronoun auto-join: any pronoun with a successor forward-joins                            |
| v4  | 2026-06-07/08  | generalised to any mono non-PROCLITIC token (catches `khì / beh / ài / kám / mā / ē`)   |
| v5  | 2026-06-09     | `PROCLITIC_STAYS_ALONE = frozenset()` — every mono token chains, including `Kā / Hō͘ / Tuì / Kah / Kap` (r14 e5 trained on this labelling) |
| v6  | 2026-06-09     | **Proper-noun guard.** Tokens with a non-initial Cap segment (`tùi-Tâi-tiong`, `kàu-Thô-hn̂g`) or in `PROPER_NOUNS` dict do not forward-join |
| v7  | 2026-06-09     | **Break-before-particle.** Chain breaks if next token starts with one of `ê / kàu / tuì / tùi / sī / sì / khì / lóng / to / mā / tō / chiū / a̍h / iah / kah / kap` + degree adverbs `chin / tsin / chiok / tsiok / kài` |
| **v7.2** | **2026-06-09** | **NP-aware suppression.** Pronoun-chain protection only fires while the chain is *light* (pronoun + break-particle). Once a real content noun joins, break-before-particle resumes. Closes `Goá ê chhia chin hó` → 2 prosodic groups (NP / VP) |

## S1 generation loop guard (2026-06-09)

`t2s_model.py:infer_panel_naive` wraps the AR sampling loop with a
six-layer guard (default ON; env disable `S1_LOOP_GUARD=0`):

- **RUN_MASK** — 6 identical tokens in a row → mask -inf
- **1-gram LOOP_KILL** — 15 identical tokens
- **2-gram cycle** — ≥6 cycles
- **3-gram cycle** — ≥5 cycles
- **DOMINANCE** — single token ≥24 of last 40
- **LOW_DIVERSITY** — ≤6 unique in last 40

The underlying bug: `repetition_penalty` used `scatter_` without
accumulation, so duplicate indices in the recent-token window
silently overwrote each other, and the effective penalty was much
smaller than configured. p5_1/r12b_male: 60 s of looped audio → 10 s.
Backup of pre-fix file: `t2s_model.py.bak.before-loop-debug`.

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
2. Multi-speaker reference adaptation (currently one ref per call —
   though the r12b "resume from a strong same-domain ckpt + add new
   speaker on top" recipe works for **training**; runtime ref-cloning
   is still single-speaker).
3. ~~Tâi-lô input alongside POJ~~ — done as of 2026-06-05; see
   `../ORTHOGRAPHY_CONVENTION.md` and `poj_to_tailo.py`.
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
├── poj_to_tailo.py               ← POJ → Tâi-lô normalizer (idempotent; canonical, 2026-06-05)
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
