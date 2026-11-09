# Chapter 3 4-by-4 local transfer example

PG-only isolated G8 group token mean; M=I; all parameters; one common anchor; not historical AdamW

positive means increased fixed-response log-probability, not increased accuracy

4 real G8 source groups and 4 fixed probe responses (hard/frontier-hard/frontier-easy/easy); all 16 linear predictions are reported.
Calibrated 2 nonzero sources at eta and eta/2; resolved probe comparisons: 16/16; matching signs: 16/16.
Uncalibrated actual effects are blank, not zero. A zero PG signal has undefined kappa (N/A).

The calibration compares actual forward changes against both the ideal SGD direction and the parameter step actually stored in fp32. Rounding error and unresolved output changes remain explicit.
No statistical difficulty-level claim or automatic calibration-pass claim is made.

![Five by five example](transfer_example.png)
