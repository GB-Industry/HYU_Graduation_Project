# Loaded RF release: actor and observation-normalization attribution

## Protocol

This is a frozen audit of the **32,768-decision** loaded pilot, not a replay of training. The queue named the directory `100k`, but its actual requested and committed cap was 32,768. The audit verified the queue completion and archived evaluation pins, checkpoint manifest and state bytes, every file in the frozen `source.zip`, matching runtime dependency versions, exact model XML, and the live development contracts. It used the historical worker's checkpoint compatibility check and loader, which check the train-to-development policy ABI, array inventory, shapes, dtypes, and finite values. The historical carrier is `CReleaseEnv` from release `13a9c5cb9e5914ec205d4d84d7ba1cd9a7f870bd`, extracted from the pinned archive and imported unchanged, not taken from the current core checkout.

- Checkpoint: `checkpoint-0000000004` from training run `20261208T041140Z-e8d5e2511111`.
- Manifest SHA-256: `642cb57f5dcdc31c82a15e68b61418b0d921834484c0fea0ab7acb31eac308c3`.
- State SHA-256: `00855ebb1bcb0624cf9a02e4f690dee0ecfa2cd6d44a64b4fa49a7c090125945`.
- Restored historical state: 41 verified leaves; 4 rollouts, 32,768 training decisions, 16 accepted of 16 optimizer attempts, no BC. The learned observation-stat count was 1,024, not 32,768. Learner-tree and checkpoint input hashes were unchanged after evaluation. The **audit** performed no training, optimizer updates, BC, or observation-stat fitting.

Every profile starts from the same single readmitted 24-world state: alternating cases 420 and 421, 12 lanes each, with environment seed 42. In stochastic profiles the worker splits the same seed sequence (3101, 3102, 3103) once per decision and draws the full `(24, 31)` noise array. No lane compaction or restart occurs. Completed lanes receive zero action; a new profile always starts from the original admitted state. Diverging policies naturally produce different subsequent observations and contact states. Both lanes and seed draws are matched within this evaluation; the lanes are not 12 distinct physical cases.

The primary 2x2 crosses the hidden layers and actor head (fresh seed 42 vs. the restored network) with the observation statistics (empty count-zero identity-with-clipping vs. the restored count, mean, and M2). It does not swap the critic into the policy computation. Deterministic actions are `tanh(mu)`. Stochastic actions are `tanh(mu + sigma * eps)` with each actor/normalizer cell run under **both** initial (0.12) and checkpoint latent scale. Zero-mean controls use `tanh(sigma * eps)` and are independent of normalization. The feedback control is the historical zero residual, not a frozen reference or a powered hold.

The secondary normalization split keeps the trained network fixed. Center-only applies the learned observation mean with unit variance. Scale-only uses zero mean with learned variance. Both retain the exact historical observation clip to `[-10,10]` and variance floor `1e-4`.

## Results

Each cell is **case 420, case 421** successes. The deterministic denominator is 12 per case; the stochastic denominator is 36 per case. In parentheses are numerators for seeds `3101 / 3102 / 3103`, each out of 12. A dash means not run.

| Actor | Observation stats | Deterministic | Gaussian, initial sigma | Gaussian, checkpoint sigma |
| --- | --- | --- | --- | --- |
| Initial | Empty | 0/12, 12/12 | 0/36 (0/0/0), 12/36 (4/3/5) | 0/36 (0/0/0), 12/36 (4/3/5) |
| Initial | Learned | 0/12, 10/12 | 0/36 (0/0/0), 12/36 (4/3/5) | 0/36 (0/0/0), 12/36 (4/3/5) |
| Trained | Empty | 0/12, 12/12 | 0/36 (0/0/0), 12/36 (4/3/5) | 0/36 (0/0/0), 12/36 (4/3/5) |
| Trained | Learned | 0/12, 12/12 | 1/36 (1/0/0), 18/36 (7/6/5) | 1/36 (1/0/0), 18/36 (7/6/5) |
| Trained | Center only | 0/12, 12/12 | - | 0/36 (0/0/0), 12/36 (4/3/5) |
| Trained | Scale only | 0/12, 8/12 | - | 1/36 (1/0/0), 12/36 (4/3/5) |
| Zero mean | Not used | - | 0/36 (0/0/0), 12/36 (4/3/5) | 0/36 (0/0/0), 12/36 (4/3/5) |
| Zero residual (feedback) | Not used | 0/12, 12/12 | - | - |

**Attribution on these paired trials:** Neither trained weights with empty stats nor learned stats with initial weights reproduced the stochastic gain. Together they gave six additional case 421 successes over the trained/empty cell (three at seed 3101 and three at seed 3102, with no lost successes at checkpoint sigma). Neither centering nor observation scaling alone gave those six. Swapping the latent exploration scale changed **no lane's binary success** in any paired 2x2 cell or in the zero-mean control. Checkpoint sigma was only `0.11995154` to `0.12007052` versus the initial `0.12`. There was no deterministic success gain over zero-residual feedback.

The case 420 success was seed 3101, world 22, tick 598 with learned stats at either latent scale, matching the archive. Observation scaling without centering also released that same lane at tick 597 (with checkpoint sigma); centering alone did not. These are counterfactual versions of **one** matched noise draw and lane, not additional independent release successes. No case 420 deterministic or noise-only run passed. This is a local result on two development cases, not evidence of robust release or connected transfer.

## Archive Parity

The historical checkpoint is exactly restored; the initial network and normalizer are reconstructed from the archived seed-42 scratch recipe and the byte-matched initializer, not from a saved initial learner. The original evaluations did not save a full physics reset snapshot or action tape. On the saved world-1 trace, max absolute component differences at start were `1.17e-5` for initial, `3.40e-6` for frozen and `1.23e-5` for feedback. Readmitted case 420/421 source loads were about 82.338/85.191 N, versus about 82.331/85.182 N for the frozen archive. Comparisons across the 43 current profiles all start from exactly the same readmitted state; comparisons to the archive do not.

All 360 directly compared lane outcomes matched archived binary success, including every frozen Gaussian lane. Success/failure-code/termination tuples matched 359/360; 148/360 also matched the terminal tick. Outcome-matching rows drifted by at most 10 ticks (20 ms). The sole tuple mismatch was still a failure: frozen archive random seed 3102, case 421/world 5, code 1 at tick 419 versus audit code 2 at tick 372. The observed counts are exact for this run, not a claim of bitwise replay.

## Run Provenance

The attribution agent ran `matched-v2` in the auxiliary worktree `/home/yuchan/Desktop/project/boulder_prototype-c-release-attribution` at detached HEAD `34bb0878cd63f0516a497b609a65382795305636`. It used a GTX 1660, verified 700 archived source files, and finished 43 profiles (1,032 lane episodes) in 339 seconds including compilation. It used 9,175 active evaluation decisions (cap 63,984) and 440,001 evaluation intervals, plus 6,360 admission intervals. Training decisions and optimizer updates were both zero; statistics were frozen.

The following files in `boulder_prototype-c-core` are byte-identical, read-only copies of the completed run under local, Git-ignored `outputs/`. No evaluation was rerun for the port. The original worktree is intact; paths in the evidence retain the original run and archive provenance. Extracted source and caches were not copied.

| Local artifact | SHA-256 |
| --- | --- |
| [Report](../../outputs/c-release-attribution/matched-v2/report.json) | `17e74bbad4463c3ed4f4f1a2443a270cb94db4d8ff61dca56a6a4fd551cc782a` |
| [Admission snapshot](../../outputs/c-release-attribution/matched-v2/initial.npz) | `877b9c85bc2868c5c0498c6d095b9124423dab296326e610ae9fbf618cd15a69` |
| [Run log](../../outputs/c-release-attribution/matched-v2.log) | `352f170ae1952d281145e8ece216b0766e7ca152a63ff3c30e05de909bb2c776` |

The complete `report.json` includes every lane's terminal result, failure code and ticks, the matching historical rows' outcome/tick deltas, checkpoint manifest and provenance, and first-action fingerprints. `initial.npz` contains the audit's readmitted batch integration inputs, observations, owner and task state, and checkpoint running statistics; it is not the historical reset snapshot.

## Reproduce

For a separate future evaluation, run from `boulder_prototype-c-core` with exclusive GPU access, a fresh output name, and the archived Python environment. The [script](../../scripts/audit_c_release_attribution.py) reads the historical `boulder_prototype-c-release` archive without writing to it and extracts the pinned source into the new local output directory. It aborts on an operational abort, contract or cohort mismatch, nonfinite state, or any profile that does not finish within the original 62-decision horizon. All cache and output paths are local to the invoking worktree.

```bash
PY=../boulder_prototype-adaptive-natural/.venv/bin/python
env -u PYTHONPATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  timeout --kill-after=10s 600s "$PY" -B scripts/audit_c_release_attribution.py --name repeat
```
