# Spatial features experiment (2026-12-23, desktop parallel)

Branch `exp/spatial-features` off 6131cde. MSI lr experiment untouched.

## Added (+12 dims, heading-relative, no absolute coordinates)
allyA/B forward/right/distance (6), clearance back/left/right (3),
LOS flag, cover flag, nearest-enemy distance (3). See SpatialFeatures.java.
Recorded additively as `"spatial":[...]` per maid in trajectory JSONL;
existing fields unchanged, so old tooling keeps working.

## Verified
- Pure geometry core compiled and unit-smoked on desktop
  (E:\code\TLMNN-spatial-exp, javac 24): ally right/behind signs,
  short back-clearance, LOS/cover, no-enemy sentinel all pass.

## Not yet verified
- Full Forge compile (desktop tree TLMNN-commander-check is 2026-12-20
  vintage; MSI tree holds the current 85-feature NN2 pipeline and is busy
  with the lr experiment, so it was not touched).
- Wiring into the 85-feature NN2 input (85 -> 97) and retraining: needs
  the MSI-side CommanderNn2Features, to be merged after lr experiment.
- Fixed evaluation (33 faces x 15 completions, normal-29 primary):
  run only after NN2 wiring; gate +2pt vs 71.72% baseline, both seeds
  same direction, retreat rate not worse.

## Merge plan
Cherry-pick SpatialFeatures.java + CommanderFeatures spatialFor() +
trajectory field onto MSI tree, append spatial[12] to NN2 feature vector,
retrain BC from same data, then Step-0 fixed evaluation.
