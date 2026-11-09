#!/usr/bin/env python3
"""Runtime driver for chapter4 feature_dynamics resume (rebuilt 2026-09-25).

The 2026-09-24 driver lived in /tmp and was lost with the old node. This rebuild
implements the same three documented shims, without touching the sealed module:

1. np.lib.format.open_memmap(mode="w+") → stage on local overlay (/tmp), flush()
   byte-copies to the NAS target (NFS/FUSE rejects write-mmap growth).
2. Pre-import transformers.models.qwen2.modeling_qwen2 (meta-context lazy import
   crash in merge_fsdp).
3. Pin attn_implementation="sdpa" for extraction model loads (merged FSDP configs
   would otherwise resolve to eager and poison base-vs-RL comparisons).

First log line announces the shims; then dispatches to the sealed module CLI.
"""
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np

STAGE = Path("/tmp/fdyn_staging")
STAGE.mkdir(parents=True, exist_ok=True)

print(f"[fdyn_driver] shims active: memmap-w+ staging->{STAGE}, qwen2 pre-import, sdpa pin", flush=True)

# (2) pre-import before any meta-device context
import transformers.models.qwen2.modeling_qwen2  # noqa: F401

# (1) memmap staging
_real_open_memmap = np.lib.format.open_memmap


class _StagedMemmap(np.memmap):
    _stage_file = None
    _final_file = None
    _orig = None

    def flush(self):
        self._orig.flush()
        shutil.copyfile(self._stage_file, self._final_file)


def _staged_open_memmap(filename, mode="r+", *args, **kwargs):
    if mode != "w+":
        return _real_open_memmap(filename, mode=mode, *args, **kwargs)
    final = Path(filename)
    stage = STAGE / (hashlib.sha256(str(final).encode()).hexdigest()[:16] + "-" + final.name)
    orig = _real_open_memmap(stage, mode=mode, *args, **kwargs)
    view = orig.view(_StagedMemmap)
    view._orig = orig
    view._stage_file = stage
    view._final_file = final
    return view


np.lib.format.open_memmap = _staged_open_memmap

# (3) sdpa pin — prepare.py bound local_model at import time; patch its namespace
import xrl_analysis.feature_dynamics.prepare as _prep

_orig_local_model = _prep.local_model


def _sdpa_local_model(path, device, dtype, **kwargs):
    kwargs["attention"] = "sdpa"
    return _orig_local_model(path, device, dtype, **kwargs)


_prep.local_model = _sdpa_local_model

from xrl_analysis.feature_dynamics.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
