"""
tw_inference — TW TTS inference glue.

  from tw_inference import tw_synth
  mp3 = tw_synth.synthesize("Lí hó.", seed=42, apply_sandhi=True)

See README.md in this directory for full usage.
"""
from . import tw_synth   # noqa: F401
