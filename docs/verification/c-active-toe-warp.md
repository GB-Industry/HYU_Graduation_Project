# C active toe press on production Warp

**The nominal live-PD comparison passed the full 4.250 s on CUDA Warp** for `passive`, `ankle-9`, and `sync-9`. `ankle-9` demonstrated an active, loaded right toe press; `sync-9` demonstrated an active press with supported elevation. This is one pointed start on `compact_anchor` with the stock production directional grip and both physical `toe-v1` colliders. It is not evidence for a jump, a toe release or pivot, any other reset or layout, or training admission.

## Matched results

One cold, detached reset per preload, both source hands acquired on tick one, then 625 guarded 2 ms ticks with the same planned settle inputs. Each case branched from that same immutable Warp state, including the solver history. Nominal final calm dwell was 0.908 s (0.500 s required). At settle, the right toe carried 284.3 N, with 20.17 mm heel clearance, -23.05 Nm ankle motor torque, and +23.40 Nm contact moment about the pitch axis. The 2.5 s active ramp and 0.5 s hold are the [Native probe's command plans](c-active-toe-native.md); `passive` is the original powered PD hold, not an unpowered foot.

| Nominal case | RF heel vs passive (mm) | RF toe load vs passive (N) | COM Z from settle / vs passive (mm) | RF ankle work (J) | Peak post-settle slip (mm/s) |
|---|---:|---:|---:|---:|---:|
| `passive` | 0 | 0 | -1.58 / 0 | +0.022 | 5.96 |
| `ankle-9` | +32.47 | +12.67 | +4.02 / +5.60 | +4.992 | 8.37 |
| `sync-9` | +13.20 | +13.10 | +19.31 / +20.86 | +4.031 | 6.81 |

Deltas are matched-tick medians over the final 0.500 s. Work sums every post-settle interval; peak slip covers every positive-normal source row of both feet across applied, endpoint and current solves. In both active cases, 100% of the measured RF normal load was on rows forward of +57 mm in the anatomical box frame, with positive heel clearance and zero heel load in every post-settle solve. Heel height increased 28.44 mm (`ankle-9`) and 9.17 mm (`sync-9`) from settle. In `sync-9`, COM, heel and toe load first exceeded matched passive by 1 mm, 1 mm and 3 N at 1.724, 1.764 and 1.880 s, respectively. This does not establish toe load as the cause of the rise.

The earlier [1.218 s stop](c-toe-warp-training.md#pointed-and-rotating-foot) replayed a fixed Native motor trace. Its production XML hash and FP32 cold pose match this probe, but these runs recompute the planned-reference PD controls from each live Warp state. At old stop tick 609, nominal live PD measured RF slip of 5.585 mm/s at endpoint/current, versus 11.066 mm/s in the earlier replay. That replay remains a failure; this is qualification of the feedback comparison, not a claim of exact playback parity or an isolated explanation of the earlier divergence.

## Bounded preload contrast

No calibration was necessary. Tested only constant -2 and +2 Nm offsets to the right ankle pitch feedforward, with no pose change or gain change; the same offset applies from the first motor command through the end of all three cases in that group.

| Shared preload | Calm at settle | `passive` | `ankle-9` | `sync-9` |
|---|---:|---|---|---|
| -2 Nm (plantarflexion) | 1.008 s | Full pass | Full press | Full supported elevation |
| +2 Nm (dorsiflexion) | 0.802 s | Full pass | Clean through 2.080 s; failed at 2.082 s | Clean through 2.622 s; failed at 2.624 s |

The +2 Nm stops were `RF:support` and `RF:slip` in endpoint/current. RF slip at applied / endpoint / current was 8.967 / 10.587 / 10.587 mm/s for `ankle-9`, and 9.477 / 11.111 / 11.111 mm/s for `sync-9`, against the unchanged 10 mm/s limit. RF was still loaded at the stops (263.2 N and 266.2 N). Relative to that group's passive case, the clean `ankle-9` prefix (0.830 s after settle) reached +5.33 mm heel and +1.10 N toe; `sync-9` (1.372 s after settle) reached +6.35 mm heel, +4.79 N toe and +10.41 mm COM Z. Neither prefix gets a press or elevation pass: neither finished the ramp or entered the final dwell.

## Guards and artifacts

- The probe uses `WarpContactEnv.step` with a read-only diagnostic attachment at the production solve epochs. Guards retain the physical source-pair bindings, hand acquisition/validity and release, both feet's support and slip, unintended loads, ROM, finite and valid Warp solves, and motor-only actuation. Scratch geometry preflight remained `UNCERTIFIED` (57 unsupported signed-distance queries); no checked reset pairs or actual Warp reset manifold rows failed. There were no live writes, model edits, applied forces, root actuation, or clipped motor inputs.
- Each case saves `model.xml`, `unified-trace.npz` and `command-tape.npz`. Frame 0 is the cold reset and is not scored. Frame `k` includes the true state after tick `k`, with applied/endpoint/current summaries from the actual solves, including the first failed frame (`clean=false`) if there was a stop. `time` is the backend's FP32 clock; `tick_time_s` is tick count times 2 ms. Feet are LF/RF. Toe/heel diagnostics bin loaded rows in the retained anatomical frame; the owner's sole-bottom regions are saved separately. Work uses applied hinge torque and the measured hinge increment, not endpoint diagnostic torque.
- Artifact checks verified XML SHA-256, exact PD recomputation, exact common settle arrays, epoch alignment, work, and clean-mask support/slip/grip invariants. Two completed CUDA runs produced the same decisions and stop ticks but not bit-identical states (maximum absolute coordinate difference about `3.11e-5`). The renderer uses saved states and kinematics only. Its slip overlay is cumulative; close-up geom speed between saved states is not the loaded contact-row slip used by the guard.

## Reproduce

Local evidence: [nominal report](../../outputs/c-active-toe-warp-final/nominal/report.json), [-2 Nm report](../../outputs/c-active-toe-warp-final/rf-plantar-2/report.json), [+2 Nm report](../../outputs/c-active-toe-warp-final/rf-dorsi-2/report.json). Videos: [passive](../../outputs/c-active-toe-warp-final/nominal/passive/actual.mp4), [ankle-9](../../outputs/c-active-toe-warp-final/nominal/ankle-9/actual.mp4), [sync-9](../../outputs/c-active-toe-warp-final/nominal/sync-9/actual.mp4), [+2 Nm sync-9 stop](../../outputs/c-active-toe-warp-final/rf-dorsi-2/sync-9/actual.mp4).

From the C training worktree, with a free GPU (GTX 1660, MuJoCo 3.14.0 and Warp 1.17.0 in this check), use a fresh output directory and isolated caches. No install into the adaptive-natural environment is needed. Omit both extra `--preload` arguments for just the nominal comparison.

```bash
cd /home/yuchan/Desktop/project/boulder_prototype-c-training
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
E=outputs/c-active-toe-warp-repro
nvidia-smi
env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 \
  XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  WARP_CACHE_PATH="$PWD/outputs/.c-active-toe-warp-wp" \
  JAX_COMPILATION_CACHE_DIR="$PWD/outputs/.c-active-toe-warp-jax" \
  XDG_CACHE_HOME="$PWD/outputs/.c-active-toe-warp-xdg" \
  "$PY" -B scripts/probe_c_active_toe_warp.py --out "$E" \
  --preload nominal --preload rf-plantar-2 --preload rf-dorsi-2
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

CPU rendering with the machine's existing read-only Pillow 13.0.0 (set `E=outputs/c-active-toe-warp-final` for the original traces and use new video paths if the files already exist):

```bash
PIL_SITE=/home/yuchan/.cache/uv/archive-v0/2vWdIhEcdxaOH36v
export CUDA_VISIBLE_DEVICES= MUJOCO_GL=osmesa LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD:$PIL_SITE" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/outputs/.c-active-toe-warp-xdg"
for case in passive ankle-9 sync-9; do
  D="$E/nominal/$case"
  "$PY" -B scripts/render_unified_learning.py --source "$D" --output "$D/actual.mp4" \
    --mp4 --speed 1 --fps 25 --focus-geom right_toe_shoe_geom --label "CUDA Warp nominal | $case"
done
D="$E/rf-dorsi-2/sync-9"
"$PY" -B scripts/render_unified_learning.py --source "$D" --output "$D/actual.mp4" \
  --mp4 --speed 1 --fps 25 --focus-geom right_toe_shoe_geom \
  --label 'CUDA Warp +2 Nm contrast | sync-9 | RF slip stop'
```
