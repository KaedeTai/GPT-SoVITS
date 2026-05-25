# tw_inference

Inference glue for the trilingual (TW + ZH + weak EN) GPT-SoVITS fork.
Three entry points share one synthesis path, cache, and history log:

| Use case | Entry point |
|----------|-------------|
| Shell one-liner | `python -m tw_inference.tts_cli "Lí hó."` |
| Local web UI | `python -m tw_inference.webui` → http://127.0.0.1:5557/ |
| Python import | `from tw_inference import tw_synth; tw_synth.synthesize(...)` |

For background on the model itself, sandhi preprocessor, etc., see
[../TAIWANESE.md](../TAIWANESE.md).

## Setup

1. From the repo root, follow the [main install steps](../TAIWANESE.md#install).
2. Download the trained weights into `./models/`:

   ```bash
   hf download KaedeTai/gpt-sovits-tw s1_trilingual.ckpt --local-dir ./models
   hf download KaedeTai/gpt-sovits-tw s2_r4_e15.pth      --local-dir ./models
   ```

3. (Optional) override paths via env vars:

   | Variable | Default | Notes |
   |----------|---------|-------|
   | `TW_TTS_S1` | `./models/s1_trilingual.ckpt` | S1 GPT checkpoint |
   | `TW_TTS_S2` | `./models/s2_r4_e15.pth` | S2 SoVITS v2ProTw weights |
   | `TW_TTS_REF` | `./tw_samples/ref_001.wav` | Default reference wav |
   | `TW_TTS_REF_TEXT` | reads `tw_samples/ref_001.txt` | Matching POJ transcript, with `{tw:...}` wrapper |
   | `TW_TTS_REF_DIR` | `./tw_samples` | Folder of selectable refs in the web UI |
   | `TW_TTS_OUT` | `./out` | Output + cache directory |
   | `TW_TTS_SEED` | `42` | Default RNG seed |

## Files

| File | Purpose |
|------|---------|
| `tw_synth.py` | Shared synthesis function with caching + history. |
| `tts_cli.py` | Argparse CLI; thin wrapper around `tw_synth.synthesize`. |
| `webui.py` | Flask web UI; thin wrapper around `tw_synth.synthesize`. |
| `templates/index.html` | Web UI template (single page, vanilla JS). |

## Cache behaviour

Generations are keyed on `SHA256(text + ref + seed + sandhi-flag)[:16]`
and stored at `$TW_TTS_OUT/cache/<key>.mp3`. Re-generating with the
same inputs is essentially free (~50 ms). A timestamped symlink is
also written to `$TW_TTS_OUT/<ts>_<key8>.mp3` so you keep a
chronological history alongside the deduped cache.

A JSONL history of every call is appended to `$TW_TTS_OUT/history.jsonl`
— this is what `--history` and the web UI sidebar read.

## How `synthesize()` works (1-screen tour)

1. Apply sandhi v1 (unless `apply_sandhi=False`).
2. Wrap in `{tw:...}` so the upstream inference recognises the language.
3. Compute cache key. If hit, return the cached mp3.
4. Lazy-load `tts_long.py` (the long-text wrapper around GPT-SoVITS
   inference). On first call this loads S1, S2, BERT, hubert, etc. —
   takes ~10-15 s on an M1 Max.
5. Run inference under a process-wide lock (the model isn't safe for
   concurrent calls).
6. Append a history record and return the mp3 path.

## Compared with `~/tts/bin/`

In this repo, `tw_inference/` is the portable, package-relative version.
The author's local `~/tts/bin/{tts, tw_synth.py}` and
`~/tts/_tts_webui/app.py` are kept in their original locations with
absolute paths for their personal workflow. The behaviour is the same;
only the import paths and default file locations differ.
