# tw_train — Reproducing the Taiwanese fine-tune from scratch

This document records what we actually did to produce the trilingual S1
+ r4 e15 S2 stack. Numbers are concrete; "we tried, didn't work" notes
are in the **Lessons learned** section of
[../TAIWANESE.md](../TAIWANESE.md#lessons-learned).

> **Disclaimer.** Audio quality at the end of this recipe depends
> heavily on your corpus. Our corpus was a multi-speaker, multi-style
> mixture (MoE example sentences + Common Voice `nan-tw`), which
> caps perceived voice consistency. With a single-speaker 10-hour
> corpus we'd expect higher fidelity but narrower coverage.

## Data

Target: **~15-25 h of TW audio + POJ labels**.

What we used:
- MoE Tâi-uân-gí 教育部臺灣閩南語常用詞辭典 example sentences (most of
  the corpus).
- Common Voice `nan-tw` validated split (filler / variation).

Pre-processing pipeline (one-time, run on each new corpus):

1. **Resample to 32 kHz mono wav.** ffmpeg `-ar 32000 -ac 1`.
2. **Segment to ~3-12 s clips.** Slice on silence (we use
   `slice_yt.py` originally written for YouTube prep — works fine on
   any wav input).
3. **Loudness normalise** to ~-23 LUFS (sox/ffmpeg).
4. **Generate POJ labels.** If you have authoritative POJ, use it
   directly. Otherwise: ASR with linshoufan/whisper-small-nan-tw-pinyin
   → manual cleanup (this is the long pole).
5. **CRITICAL: Sandhi-align the labels.** Apply the sandhi
   preprocessor to the POJ so the written form matches what the
   speaker actually produced. The model trained on citation labels
   will mispronounce systematically because the audio signal does
   not match what the model is being told the label is.

   ```bash
   python -c "from sandhi_preprocessor import apply_sandhi; \
              import sys; \
              print(apply_sandhi(sys.stdin.read(), t2_target=3, t5_target=7))" \
       < citation.txt > sandhi.txt
   ```

6. **Manifest** in the format upstream GPT-SoVITS expects:
   `2-name2text.txt` and `6-name2semantic_all.tsv` (see upstream docs).
   Speaker embedding (`7-sv_cn/`) is mandatory for v2Pro and v2ProTw.

## Two-stage training

You **must** train both S1 and S2. Re-using upstream S2 weights with a
TW S1 doesn't work — the speaker characteristics in our reference are
absent from the upstream vocoder and the output becomes monotonic.

### Stage 1: S2 (SoVITS v2ProTw)

Goal: vocoder + voice characteristics.

- Script: `s2_train_mps.py` (in the repo root; patched to recognise
  `v2ProTw`, `v2ProPlusTw` and to resume from `s2_full_*.pth` full-state
  checkpoints).
- Pretrained init: `pretrained_models/s2Gv2Pro.pth` (downloaded by
  `download_pretrained.sh`).
- Wall-clock: ~24 h on an M1 Max for our corpus (run "r4").
- Recipe summary:
  - Batch size 4
  - Mixed precision off (MPS instability with v2Pro); fp32
  - 15 epochs is the sweet spot; we eventually used `s2_full_15.pth`
  - Save full state every epoch (we wanted to be able to resume
    cleanly across MPS-related crashes)

### Stage 2: S1 (trilingual GPT)

Goal: AR token model that maps POJ tokens to semantic codes.

- Script: `s1_train_mps_arpa_freeze.py` (in the repo root).
- Pretrained init: `pretrained_models/s1v3.ckpt`.
- Vocab routing: `version="v2ProTw"` (732 ZH + 301 TW = 1033 rows).
- Wall-clock: 12-30 h depending on the schedule.
- Two schedules supported:
  - **Cosine** (`configs/s1_tai_finetune.yaml`): standard
    warmup → cosine decay. Use this unless you have a specific reason
    to want a different shape.
  - **Warmup-const-linear** (added 2026-05-24): warmup → flat at peak
    LR → linear decay to end LR. Set `optimizer.schedule:
    warmup_const_linear` and `optimizer.const_until_step: <N>` in the
    config. We used this for an Arm B ablation; the cosine recipe is
    what produced the released e15 checkpoint.
- Critical settings (in `s1_tai_finetune.yaml`):
  - `epochs: 300` (we early-stopped around 15)
  - `precision: 32` (MPS)
  - `batch_size: 4`
  - `lr: 1e-2`, `lr_init: 1e-5`, `lr_end: 1e-4`
  - `warmup_steps: 2000`, `decay_steps: 40000`
  - `phoneme_vocab_size: 732` (this is for the *upstream* ZH symbols;
    the TW symbols are tracked via `version="v2ProTw"`)
  - `pretrained_s1: pretrained_models/s1v3.ckpt`

> The LR settings are what they are because we caught an upstream
> hardcode that was locking every run to LR=0.002 regardless of
> config. See the **Lessons learned** section in TAIWANESE.md.

### Stage 3 (optional, recommended): Embedding transplant

Goal: restore Mandarin in the trilingual model after TW-only
finetune degrades the ZH embedding rows.

After S1 finishes, the rows 0..731 (ZH symbols) have drifted away
from where they were in the base `s1v3` because the optimizer touched
them while learning TW. We restore them in-place:

```python
import torch

tw  = torch.load("s1_tai_e15.ckpt", map_location="cpu")
base = torch.load("pretrained_models/s1v3.ckpt", map_location="cpu")

# State dict key path may vary across PL versions; verify with your ckpt.
key = "model.ar_text_embedding.weight"

tw[key][:732] = base[key][:732]    # restore ZH rows
# leave [732:1033] untouched — that's the trained TW work
torch.save(tw, "arm_A_e15_trilingual.ckpt")
```

This produced our `arm_A_e15_trilingual.ckpt`. ZH inference recovered
near-base quality. TW quality was unchanged. Caveats:

- Both checkpoints must have identical shapes for `ar_text_embedding`
  (1033 × 512 in our setup).
- The transformer / LM head weights still come from the TW-finetuned
  model, so ZH prosody won't be identical to the base — but it's
  intelligible and usable.

The transplant script we used is reproducible from the snippet above;
we have not bundled a one-shot CLI for it yet.

## Files

| File | What |
|------|------|
| (this file) | Training overview |
| `../configs/s1_tai.yaml`          | S1 from-scratch config (50 ep) |
| `../configs/s1_tai_finetune.yaml` | S1 finetune config (300 ep cosine) |
| `../s1_train_mps_arpa_freeze.py`  | S1 trainer with ARPA-row freeze (MPS) |
| `../s2_train_mps.py`              | S2 trainer (MPS, v2ProTw aware) |
| `../sandhi_preprocessor.py`       | Apply at preprocessing time AND inference |

## Patches already in this fork

See [TAIWANESE.md → Patched files](../TAIWANESE.md#patched-files-already-applied-in-this-fork)
for the full list. All apply to make MPS-on-Mac training viable and
to thread the `v2ProTw` / `v2ProPlusTw` versions through the upstream
code.

## Reproducibility caveats

- Same seed + same git SHA + same machine → audibly different output
  across runs due to MPS nondeterminism. Document seeds; expect spread.
- Our reported eval numbers (4.44% CER on the 5-sentence canonical
  set, ~15% on 13-sentence long content) are with the exact stack
  in this repo. They are not a benchmark; they are a record.

## What we'd do differently

- More careful corpus curation (single-speaker if voice consistency
  matters; multi-speaker for coverage). Multi-speaker MoE + Common
  Voice was a compromise driven by data availability.
- Start with the sandhi preprocessor from day one, not after weeks of
  S2 retrains.
- Build the embedding-transplant step into the training pipeline,
  not as a post-hoc cleanup.
