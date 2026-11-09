# Chapter 3→4 frozen-SAE readout bridge

frozen-SAE scalar readout bridge; same anchor/selection/source gradients as the referenced output-readout run; PG-only identity-preconditioner cached steps

positive means increased frozen-feature activation on the fixed response, not increased accuracy and not a causal-mediator claim

hook `model.layers.13`; dictionary `c0e1a6e76a0d1b25…`; features frozen per probe by argmax mean target-token activation at the anchor.

16 calibration items (2 cached source gradients × {η, η/2} × 4 probes); resolved 16/16; matching signs 16/16.
Residuals are reported against both the ideal step and the stored FP32 step; no mediator or difficulty-level claim is made.

![SAE bridge](bridge_figure.png)
