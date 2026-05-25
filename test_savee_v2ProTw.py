"""Test that savee() handles model_version='v2ProTw' without KeyError.

Loads s2_full_2.pth from r4, extracts the model state_dict, and calls
savee() with version='v2ProTw'. Writes weight-only output to a temp dir
so we don't pollute s2_weights_r4/.
"""
import os
import sys
import tempfile
import types

import torch

# Make GPT_SoVITS importable
GPTSOV_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, GPTSOV_ROOT)
sys.path.insert(0, os.path.join(GPTSOV_ROOT, "GPT_SoVITS"))

from GPT_SoVITS.process_ckpt import savee, model_version2byte, head2version

assert "v2ProTw" in model_version2byte, "v2ProTw missing from dict"
print(f"model_version2byte['v2ProTw'] = {model_version2byte['v2ProTw']!r}")

# Load a real full checkpoint
src = "/Users/kaede/tts/tw_finetune_synthetic/s2_logs_r4/s2_full_2.pth"
print(f"Loading {src} ...")
full = torch.load(src, map_location="cpu", weights_only=False)
state_dict = full["model"] if isinstance(full, dict) and "model" in full else full
print(f"State dict has {len(state_dict)} keys; "
      f"first keys: {list(state_dict.keys())[:3]}")

# Build a minimal hps shim — savee needs hps.save_weight_dir, and stores it
# as opt['config']. We'll route to a temp dir.
tmpdir = tempfile.mkdtemp(prefix="savee_test_v2ProTw_")
hps = types.SimpleNamespace()
hps.save_weight_dir = tmpdir

out_name = "s2G_test_v2ProTw"
result = savee(state_dict, out_name, epoch=2, steps=12345, hps=hps,
               model_version="v2ProTw")
print(f"savee() result: {result!r}")
assert result == "Success.", f"savee() failed: {result}"

out_path = os.path.join(tmpdir, out_name + ".pth")
assert os.path.exists(out_path), f"output not written: {out_path}"
size = os.path.getsize(out_path)
print(f"Wrote {out_path} ({size/1024/1024:.1f} MiB)")

# Header byte should be b"05" (same as v2Pro)
with open(out_path, "rb") as f:
    head = f.read(2)
print(f"Header bytes: {head!r}")
assert head == b"05", f"Expected b'05', got {head!r}"

# Reverse lookup — head2version maps b"05" -> ["v2", "v2Pro", False]
print(f"head2version[b'05'] = {head2version[b'05']}")

# Sanity: try loading the saved file back via load_sovits_new
from GPT_SoVITS.process_ckpt import load_sovits_new
reloaded = load_sovits_new(out_path)
print(f"Reloaded successfully; keys: {list(reloaded.keys())}")
print(f"  info: {reloaded.get('info')!r}")
print(f"  weight tensors: {len(reloaded['weight'])}")

# Cleanup
os.remove(out_path)
os.rmdir(tmpdir)
print("\nPASS: savee(model_version='v2ProTw') works")
