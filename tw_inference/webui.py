#!/usr/bin/env python3
"""
TW TTS local web UI.

Run with:
    python -m tw_inference.webui

Then open http://127.0.0.1:5557/ — features:
  - Big text input → Synthesize → audio player + download link
  - Recent generations sidebar (last 20)
  - Collapsed settings: seed, ref audio picker, sandhi toggle

Backend re-uses tw_synth so CLI and web share the same synth path,
cache, and history log.
"""
from __future__ import annotations
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_file, abort, render_template

from . import tw_synth

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parent
OUT_DIR = tw_synth.OUT_DIR
CACHE_DIR = tw_synth.CACHE_DIR

# Where to look for selectable reference audio files. Default is the
# bundled tw_samples/ directory; override via TW_TTS_REF_DIR.
REF_DIR = Path(os.environ.get("TW_TTS_REF_DIR", REPO / "tw_samples"))

app = Flask(
    __name__,
    template_folder=str(_HERE / "templates"),
    static_folder=str(_HERE / "static"),
)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/refs")
def list_refs():
    """List available reference audios under REF_DIR."""
    if not REF_DIR.exists():
        return jsonify({"refs": [], "default": str(tw_synth.DEFAULT_REF)})
    files = sorted(p.name for p in REF_DIR.glob("*.wav"))
    return jsonify({
        "refs": [{"name": n, "path": str(REF_DIR / n)} for n in files],
        "default": str(tw_synth.DEFAULT_REF),
    })


@app.route("/api/history")
def history():
    n = int(request.args.get("n", 20))
    return jsonify({"items": tw_synth.read_history(n)})


@app.route("/api/synthesize", methods=["POST"])
def synthesize():
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is empty"}), 400
    seed = int(data.get("seed", 42))
    apply_sandhi = bool(data.get("apply_sandhi", True))
    ref = data.get("ref") or None

    try:
        mp3 = tw_synth.synthesize(
            text,
            ref=ref,
            seed=seed,
            apply_sandhi=apply_sandhi,
            verbose=False,
        )
    except Exception as e:
        return jsonify({"error": repr(e)}), 500

    return jsonify({
        "mp3": str(mp3),
        "key": Path(mp3).stem,
        "url": f"/audio/{Path(mp3).stem}.mp3",
    })


@app.route("/audio/<name>")
def audio(name: str):
    """Serve cached mp3 by key. No path traversal."""
    if "/" in name or ".." in name:
        abort(400)
    p = CACHE_DIR / name
    if p.exists():
        return send_file(p, mimetype="audio/mpeg")
    # also look in OUT_DIR (timestamped copies/symlinks)
    p2 = OUT_DIR / name
    if p2.exists():
        return send_file(p2, mimetype="audio/mpeg")
    abort(404)


def main():
    print("[tw-tts-webui] starting on http://127.0.0.1:5557/", flush=True)
    # Local-only.  No auth.  No reload (we hold a TTS model in memory).
    app.run(host="127.0.0.1", port=5557, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
