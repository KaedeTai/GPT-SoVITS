# tw_samples

Reference audio and demo outputs for the trilingual TW S1 + r4 e15 S2
production stack.

## Reference

| File | What | Speaker | Length |
|------|------|---------|--------|
| `ref_001.wav` | Default reference for `tw_synth.synthesize(...)` | Single TW speaker from the training corpus | ~5 s |
| `ref_001.txt` | Matching transcript (POJ, with `{tw:...}` wrapper) | — | — |

The reference text is what the upstream inference pipeline uses to
"prime" the voice cloning. If you change `ref_001.wav` without updating
`ref_001.txt`, output quality degrades. To use your own voice, drop
your own `wav` + matching POJ `txt` here and pass `--ref <path>` (or
set `TW_TTS_REF`).

## Demo outputs

Five demo mp3s from the canonical 5-sentence test set, generated with
the production stack (S1 trilingual e15 + S2 r4 e15, sandhi v1 with
`t2_target=3`, `t5_target=7`, `sandhi_after_double_dash=False`). These
are the results reported in the README as 4.44% POJ-CER on
BreezeASR-26-derived eval.

| Demo | Citation POJ | After sandhi | Mandarin gloss | Whisper-ASR Mandarin readback |
|------|--------------|--------------|----------------|-------------------------------|
| `demo_01_li_tsiah_pa_be.mp3`     | `Lí tsia̍h-pá--bē?`            | `Lí tsià-pá--bē?`            | 你吃飽了沒 | 你吃飽了嗎 |
| `demo_02_kin_a_jit_thinn_khi.mp3`| `Kin-á-ji̍t thinn-khì tsiok hó.` | `Kīn-à-ji̍t thīnn-khì tsiok hó.` | 今天天氣很好 | (see `eval_summary.json`) |
| `demo_03_gua_beh_tng_khi_ah.mp3` | `Goá beh tńg-khì--ah.`         | `Goà bê tńg-khì--ah.`        | 我要回去了   | (see `eval_summary.json`) |
| `demo_04_li_khi_to_ui.mp3`       | `Lí khì tó-uī?`                | `Lì khí tó-uī?`              | 你要去哪裡   | (see `eval_summary.json`) |
| `demo_05_toh_sia_li.mp3`         | `To̍h-siā lí.`                 | `Tò-siā lí.`                 | 謝謝你       | (see `eval_summary.json`) |

The full eval metadata — sandhi parameters, per-sentence Mandarin
readback from BreezeASR-26, per-sentence CER — is in
`eval_summary.json`.

## Regenerate locally

```bash
python -m tw_inference.tts_cli "Lí tsia̍h-pá--bē?" -o /tmp/demo01.mp3
# matches demo_01_li_tsiah_pa_be.mp3 to within MPS nondeterminism (~5-10%)
```
