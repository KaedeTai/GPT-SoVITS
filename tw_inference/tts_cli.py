#!/usr/bin/env python3
"""
tts_cli — Taiwanese TTS command line.

Run with:
    python -m tw_inference.tts_cli "Lí hó."
    python -m tw_inference.tts_cli "..." -o out.mp3
    python -m tw_inference.tts_cli -f input.txt -o out.mp3
    python -m tw_inference.tts_cli --no-play          # don't auto-play
    python -m tw_inference.tts_cli --no-sandhi        # skip sandhi v1
    python -m tw_inference.tts_cli --seed 43          # override seed
    python -m tw_inference.tts_cli --ref some.wav     # different reference
    python -m tw_inference.tts_cli --history          # list last 20 gens

Lazy-imports the heavy TTS module so --help / --history stay fast.
"""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def _play(path: Path):
    """macOS uses afplay; on Linux fall back to mpg123/play/ffplay."""
    if shutil.which("afplay"):
        subprocess.run(["afplay", str(path)], check=False)
        return
    for cmd in ("mpg123", "play", "ffplay"):
        exe = shutil.which(cmd)
        if exe:
            args = [exe]
            if cmd == "ffplay":
                args += ["-autoexit", "-nodisp"]
            subprocess.run(args + [str(path)], check=False)
            return
    print(f"[warn] no audio player found; mp3 at {path}", file=sys.stderr)


def _cmd_history():
    from . import tw_synth
    rows = tw_synth.read_history(20)
    if not rows:
        print("(no generations yet)")
        return
    print(f"{'when':<20}  {'seed':>4}  {'sandhi':<6}  text  →  mp3")
    print("-" * 100)
    for r in rows:
        ts = r.get("ts", "")[:19]
        seed = r.get("seed", "")
        sandhi = "yes" if r.get("apply_sandhi") else "no"
        text = (r.get("text") or "")[:40].replace("\n", " ")
        out = r.get("out_mp3") or r.get("cache_mp3") or ""
        print(f"{ts:<20}  {seed:>4}  {sandhi:<6}  {text!r:<44}  {out}")


def main():
    p = argparse.ArgumentParser(
        prog="tts_cli",
        description="Taiwanese TTS — type POJ-with-diacritics, get audio.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("text", nargs="?", help="Text to synthesize (POJ).")
    p.add_argument("-f", "--file", help="Read text from this file (UTF-8).")
    p.add_argument("-o", "--output", help="Output mp3 path.")
    p.add_argument("--no-play", action="store_true",
                   help="Don't auto-play after synthesis.")
    p.add_argument("--no-sandhi", action="store_true",
                   help="Skip sandhi v1 preprocessor (default: apply).")
    p.add_argument("--seed", type=int, default=42,
                   help="RNG seed (default 42).")
    p.add_argument("--ref", help="Reference audio path.")
    p.add_argument("--history", action="store_true",
                   help="List last 20 generations and exit.")
    p.add_argument("--verbose", action="store_true",
                   help="Print tts_long progress.")
    args = p.parse_args()

    if args.history:
        _cmd_history()
        return 0

    if args.file:
        text = Path(args.file).expanduser().read_text(encoding="utf-8").strip()
    elif args.text:
        text = args.text.strip()
    else:
        p.error("provide TEXT or -f FILE (or --history)")

    if not text:
        p.error("empty input text")

    # Lazy import — heavy.
    from . import tw_synth

    mp3 = tw_synth.synthesize(
        text,
        ref=args.ref,
        seed=args.seed,
        apply_sandhi=not args.no_sandhi,
        verbose=args.verbose,
    )

    final = Path(mp3)
    if args.output:
        dst = Path(args.output).expanduser()
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mp3, dst)
        final = dst

    print(f"[ok] {final}")

    if not args.no_play:
        _play(final)

    return 0


if __name__ == "__main__":
    sys.exit(main())
