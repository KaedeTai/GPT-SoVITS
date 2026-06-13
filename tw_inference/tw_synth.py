#!/usr/bin/env python3
"""
tw_synth.py — shared TW TTS synthesis module.

Default model paths (override via environment variables):
  TW_TTS_S1     S1 GPT checkpoint           default ./models/s1_trilingual.ckpt
  TW_TTS_S2     S2 SoVITS v2ProTw weights   default ./models/s2_r4_e15.pth
  TW_TTS_REF    Reference wav (3-10 s mono) default ./tw_samples/ref_001.wav
  TW_TTS_REF_TEXT  Transcript of ref wav (matching POJ; include {tw:...} wrapper)
                   default reads tw_samples/ref_001.txt
  TW_TTS_OUT    Output directory             default ./out/
  TW_TTS_SEED   Default RNG seed             default 42

The user types POJ-with-diacritics; we wrap as {tw:...}, optionally apply
the sandhi v1 preprocessor, then synthesize via tts_long.synthesize.
Outputs are cached under $TW_TTS_OUT/cache/ keyed on
(text, ref, seed, sandhi-flag) and a timestamped pointer is also written
to $TW_TTS_OUT/ for a chronological history.

Heavy imports (tts_long, torch, etc.) are lazy — `import tw_synth` is
fast; the model is loaded on the first call to `synthesize()`.
"""
from __future__ import annotations
import hashlib
import json
import os
import sys
import time
import threading
import unicodedata
from datetime import datetime
from pathlib import Path

# -----------------------------------------------------------------------------
# Resolve repo root and defaults
# -----------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent          # .../GPT-SoVITS/tw_inference
REPO = _HERE.parent                              # .../GPT-SoVITS


def _env_path(var: str, default: Path) -> Path:
    v = os.environ.get(var)
    return Path(v).expanduser() if v else default


S1 = _env_path("TW_TTS_S1", REPO / "models" / "s1_trilingual.ckpt")
S2 = _env_path("TW_TTS_S2", REPO / "models" / "s2_r4_e15.pth")
DEFAULT_REF = _env_path("TW_TTS_REF", REPO / "tw_samples" / "ref_001.wav")
OUT_DIR = _env_path("TW_TTS_OUT", REPO / "out")
DEFAULT_SEED = int(os.environ.get("TW_TTS_SEED", "42"))

# Reference transcript: env var → tw_samples/ref_001.txt → built-in fallback.
_REF_TEXT_FALLBACK = (
    "{tw:I hit ê lâng tō sī bô-liōng, bē-kham-tit khuànn lâng hó.}"
)


def _read_ref_text() -> str:
    v = os.environ.get("TW_TTS_REF_TEXT")
    if v:
        return v
    txt_path = REPO / "tw_samples" / "ref_001.txt"
    if txt_path.exists():
        return txt_path.read_text(encoding="utf-8").strip()
    return _REF_TEXT_FALLBACK


DEFAULT_REF_TEXT = _read_ref_text()

CACHE_DIR = OUT_DIR / "cache"
HISTORY_LOG = OUT_DIR / "history.jsonl"

# Lazy / thread-safe TTS model handle
_tts_long = None
_tts_lock = threading.Lock()
_inference_lock = threading.Lock()


def _ensure_dirs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _get_tts_long():
    """Lazy-import the heavy inference module. tts_long.py must live at
    the repo root (it's the long-text wrapper around GPT-SoVITS' inference
    pipeline). If you move it, update sys.path here."""
    global _tts_long
    with _tts_lock:
        if _tts_long is None:
            sys.path.insert(0, str(REPO))
            import tts_long  # heavy
            _tts_long = tts_long
    return _tts_long


def _apply_sandhi_v1(poj: str) -> str:
    """Apply the sandhi preprocessor with standard TW connected-speech
    defaults (T2->T1, T5->T7, citation_t3_remap=False).

    Historical note: the older r4-model code path used t2_target=3
    (an r4-specific quirk where T2->T3 trained better than the
    canonical T2->T1).  The r4 model has been retired; this caller
    now uses the module's standard defaults.
    """
    sys.path.insert(0, str(REPO))
    from sandhi_preprocessor import apply_sandhi  # heavy-ish (regex tables)
    return unicodedata.normalize(
        "NFC",
        apply_sandhi(
            unicodedata.normalize("NFC", poj),
            # t2_target, t5_target, t7_to_t3, citation_t3_remap all
            # default to the standard TW config in sandhi_preprocessor
            # (T2->T1, T5->T7, T7 keeps, no T3 calibration remap).
        ),
    )


def _hash_key(text: str, ref: Path, seed: int, apply_sandhi: bool) -> str:
    h = hashlib.sha256()
    h.update(unicodedata.normalize("NFC", text).encode("utf-8"))
    h.update(b"|ref=")
    h.update(str(ref).encode("utf-8"))
    h.update(f"|seed={seed}".encode("utf-8"))
    h.update(f"|sandhi={int(bool(apply_sandhi))}".encode("utf-8"))
    return h.hexdigest()[:16]


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _wrap_tw(text: str) -> str:
    """Wrap raw POJ in {tw:...} markup if not already wrapped."""
    t = text.strip()
    if t.startswith("{tw:") and t.endswith("}"):
        return t
    return "{tw:" + t + "}"


def _append_history(rec: dict):
    _ensure_dirs()
    with HISTORY_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_history(n: int = 20) -> list:
    """Return the last n generations (newest first)."""
    if not HISTORY_LOG.exists():
        return []
    lines = HISTORY_LOG.read_text(encoding="utf-8").splitlines()
    out = []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(out) >= n:
            break
    return out


def synthesize(
    text: str,
    *,
    ref: Path | str | None = None,
    seed: int = DEFAULT_SEED,
    apply_sandhi: bool = True,
    verbose: bool = False,
) -> Path:
    """Synthesize TW POJ text → mp3.  Returns Path to the cached mp3.

    A timestamped pointer (symlink, or copy on filesystems without symlink
    support) is also written to TW_TTS_OUT/ so you keep a chronological
    history of every generation.

    Args:
        text: POJ-with-diacritics. May be wrapped in {tw:...}; if not,
              it is wrapped automatically.
        ref:  Path to a 3-10 s mono wav reference (default DEFAULT_REF).
        seed: RNG seed. Same seed + text + ref + sandhi setting → same
              cache key (and re-uses cached mp3).
        apply_sandhi: If True, runs the sandhi v1 preprocessor on the
              text before tokenization (recommended).
        verbose: If True, prints tts_long progress.
    """
    _ensure_dirs()
    ref_path = Path(ref).expanduser() if ref else DEFAULT_REF
    if not ref_path.exists():
        raise FileNotFoundError(f"ref audio not found: {ref_path}")
    if not S1.exists():
        raise FileNotFoundError(
            f"S1 checkpoint not found at {S1}. "
            f"Download from KaedeTai/gpt-sovits-tw on HuggingFace or set "
            f"TW_TTS_S1 to point at your local copy."
        )
    if not S2.exists():
        raise FileNotFoundError(
            f"S2 weights not found at {S2}. "
            f"Download from KaedeTai/gpt-sovits-tw on HuggingFace or set "
            f"TW_TTS_S2 to point at your local copy."
        )

    raw = text.strip()
    if apply_sandhi:
        processed = _apply_sandhi_v1(raw)
    else:
        processed = unicodedata.normalize("NFC", raw)

    wrapped = _wrap_tw(processed)

    key = _hash_key(processed, ref_path, seed, apply_sandhi)
    cache_mp3 = CACHE_DIR / f"{key}.mp3"

    elapsed = 0.0
    cached = cache_mp3.exists()
    if not cached:
        # tts_long writes .mp3 alongside the .wav (also_mp3=True).
        wav_out = CACHE_DIR / f"{key}.wav"
        tts_long = _get_tts_long()
        t0 = time.time()
        with _inference_lock:
            tts_long.synthesize(
                wrapped,
                wav_out,
                s1=S1,
                s2=S2,
                ref_wav=ref_path,
                ref_text=DEFAULT_REF_TEXT,
                max_chars=80,
                also_mp3=True,
                verbose=verbose,
                phoneticize=None,       # leave POJ untouched
                normalize=False,
                min_dur_per_char=0,
                asr_check="off",
                max_retries=0,
                seed=int(seed),
            )
        elapsed = time.time() - t0
        if not cache_mp3.exists():
            raise RuntimeError(f"synthesis produced no mp3 at {cache_mp3}")

    # Drop a timestamped pointer in OUT_DIR for chronological history.
    ts_mp3 = OUT_DIR / f"{_ts()}_{key[:8]}.mp3"
    try:
        if not ts_mp3.exists():
            os.symlink(os.path.relpath(cache_mp3, ts_mp3.parent), ts_mp3)
    except OSError:
        import shutil
        shutil.copyfile(cache_mp3, ts_mp3)

    _append_history({
        "ts": datetime.now().isoformat(timespec="seconds"),
        "text": raw,
        "processed": processed,
        "ref": str(ref_path),
        "seed": seed,
        "apply_sandhi": apply_sandhi,
        "key": key,
        "cache_mp3": str(cache_mp3),
        "out_mp3": str(ts_mp3),
        "cached": cached,
        "elapsed_s": round(elapsed, 2),
    })

    return cache_mp3
