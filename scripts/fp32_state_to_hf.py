"""EXP-006 D2: wrap a full-precision FSDP state dict (.pt) as a loadable HF dir.

The state dict produced by replay_update_step.py (dump-only or replay) uses
the HF model's own key names (``model.`` prefix included). We copy config and
tokenizer files from a reference HF dir (e.g. a verl model_merger output) and
verify the key sets match that reference before writing.

    python3 scripts/fp32_state_to_hf.py --state replayed_full_model.pt \
      --reference /path/to/merged_hf --output /path/to/new_hf_dir
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

import torch
from safetensors.torch import save_file


def _hf_keys(reference_dir):
    keys = set()
    for f in sorted(glob.glob(os.path.join(reference_dir, "*.safetensors"))):
        from safetensors import safe_open

        with safe_open(f, framework="pt") as sf:
            keys.update(sf.keys())
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    if os.path.exists(args.output):
        raise FileExistsError(f"output dir exists: {args.output}")
    os.makedirs(args.output)

    state = torch.load(args.state, map_location="cpu", weights_only=False)
    state = {k: v.contiguous() for k, v in state.items()}

    ref_keys = _hf_keys(args.reference)
    new_keys = set(state.keys())
    # tied lm_head may be absent in one side; report but only hard-fail on
    # genuine architecture mismatches beyond the tied head.
    ignorable = {"lm_head.weight"}
    missing = (ref_keys - new_keys) - ignorable
    extra = (new_keys - ref_keys) - ignorable
    if missing or extra:
        raise ValueError(f"key mismatch vs reference: missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")

    save_file(state, os.path.join(args.output, "model.safetensors"), metadata={"format": "pt"})
    for f in glob.glob(os.path.join(args.reference, "*")):
        b = os.path.basename(f)
        if b.endswith(".safetensors") or b in ("model.safetensors.index.json",):
            continue
        if os.path.isfile(f):
            shutil.copy(f, args.output)

    meta = {"source_state": args.state, "reference": args.reference, "n_tensors": len(state)}
    with open(os.path.join(args.output, "xrl_provenance.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {args.output} ({len(state)} tensors)")


if __name__ == "__main__":
    main()
