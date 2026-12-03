# C active ankle readiness

Base `efaeebecfe4865a2787c1f626e5f1acefd55451a`. No model strength, joint range, foot articulation, contact law, slip limit, policy action, or policy observation changed. No BC or PPO was run.

## Required torque and active work

The [compiled audit](c-ankle-audit.md) verified the two original ankle axes: local +X pitch (-45 to +35 degrees, negative is plantarflexion) and +Y roll (-25 to +25 degrees). The direct transmissions give +/-55 and +/-40 Nm, respectively. The pitch/roll PD gains are 40 Nm/rad and 2 Nm s/rad, with a further 2 Nm s/rad of passive damping and zero passive spring stiffness. Eight unloaded Native trials tracked the requested -35/+25 degree pitch and +/-20 degree roll to within 0.001 degree after settling. There is no ankle yaw actuator.

The loaded compact RF rest required **-23.05 Nm** pitch motor torque against a **+23.40 Nm** measured contact moment at 284.29 N. The requirement was reconstructed from actual per-row forces and joint moment arms, gravity, passive damping and coupled acceleration, not from normal load alone. The normal component had an effective 89.1 mm lever. A same-geometry extrapolation to full 70 kg body weight would put the normal moment alone near 61 Nm, above the 55 Nm cap; that is not a measured one-foot climbing limit, because the force direction, contact location and joint posture change. The present evidence supports retaining the current caps, not assuming unlimited single-foot authority.

| Physical probe | Active result | Qualification |
| --- | --- | --- |
| Native guided 250 N / 400 N payload | Heel +27.3 / +27.7 mm; payload +15.6 / +15.8 mm; delivered +3.76 / +6.19 J. At 400 N the motor peaked at 40.06 Nm magnitude and loaded slip at 4.04 mm/s. | Motor-only work after an unscored settling period, with a passive guide for lateral and rotational reactions. Not a single-leg full-body climbing test. |
| Native and Warp ankle-only compact C | Heel +28.44 mm from settled start and +32.47 mm vs powered hold; +12.67 N of sole forefoot normal load vs hold; about +4.99 J ankle work and 8.37 mm/s peak post-settle slip. | Active press and loaded heel raise, not passive toe loading. Both shoes and both source hand grips stayed valid through the final 0.50 s. |
| Native and Warp coordinated compact C | COM +19.31 mm from settle, +20.86 mm vs hold; heel +13.20 mm vs hold; +13.10 N RF toe load vs hold; +4.03 J RF ankle work and 6.81 mm/s peak post-settle slip. | Supported rise, not foot launch or transfer. Other commanded hip/knee motors also performed positive net work. |

The ankle-only case increased load while reducing the final contact moment (23.36 to 20.51 Nm versus hold), consistent with a changed lever geometry. Its signed vertical RF reaction impulse was +21.06 N s relative to hold; the coordinated case was +20.77 N s, **RF contribution only**, not total-body impulse or proof of takeoff. The hip/knee-only contrast still raised COM by 12.99 mm, but lowered the heel and reduced toe load relative to hold. Toe load did not reliably precede COM motion. The experiment supports an ankle contribution to supported extension, not an ankle-only causal account of the full rise.

The 0.50 s fast guided contrast crossed the unchanged slip guard at 1.658 s (10.037 mm/s at the endpoint). On Warp, +2 Nm dorsiflexion preload left the powered hold valid but stopped the active ankle and coordinated trials at 2.082 s and 2.624 s on endpoint slip; the nominal and -2 Nm comparisons passed. Native +/-5 degree roll press trials both completed the original support guards and shifted load to their intended side, but neither met a 70% same-side forefoot load through the final 0.50 s (final hold medians 60.66% medial and 68.34% lateral). No dominant full-body side press, high-step rock-over, dynamic toe release, aerial push-off, or sequential transfer qualified in this assignment. This is evidence about these commands and fixtures, not a reason to add an MTP actuator, increase motor strength, or relax contact guards. See the [fixture](c-ankle-fixture.md), [Native](c-active-toe-native.md), and [Warp](c-active-toe-warp.md) protocols.

## Diagnostic telemetry and learning boundary

`ContactSample.forefoot_N` adds toe-v1 measurements in `[total forefoot, medial intersection, lateral intersection]` order, indexed by limb and hold. It sums the actual normal force of each tread-admissible row, in the retained anatomical box frame. Forward threshold is 0.6 of box half-length (57 mm); side thresholds are 0.55 of box half-width (22 mm), mirrored left/right. Side membership is a same-row intersection, not the product of two independent fractions. Unlike the legacy sole-bottom bands it does not discard admissible bevel contacts because they fall above a flat-sole height cutoff. For the verified Warp terminal ankle press, the new sum was 292.79 N, versus 284.22 N in the legacy bottom toe bin, and it matched the raw independent toe sum. Neither field by itself substitutes for an all-epoch support/slip verdict. The added field is optional, does not feed any existing policy observation or reward, and does not change checkpoint contracts. A repeat of the toe detached-motion feedback after the change passed 8/8 at 2.860 s (`outputs/c-toe-warp/evals/20261203T052438Z-9931664dc666`).

GoalMotor can already command an anatomical frame or full-ROM reference while clipping original motors; the loaded witnesses use explicit ankle references with the existing feedback, not an injected reaction force. The existing stance actor can command ankle offsets, but landing and detached motion expose very small ankle trims around their goal feedback and cannot be treated as loaded push-off training. Preserve the existing [toe-shoe detached-motion runbook](c-toe-warp-training.md) and checkpoint boundaries. The new active tests are diagnostic scripts, not a new BC/PPO preset. Before a user-operated push-off task, qualify additional live starts, a stronger single-leg-dominant free-body case, and a faster trajectory with retained-contact margin; record demonstrations under that task's actual action space. The motor tapes here are not 30-wide actor labels.

## Reproduce

Run from `/home/yuchan/Desktop/project/boulder_prototype-c-training` with a free local GPU for the Warp command only. Output names must be fresh.

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CUDA_VISIBLE_DEVICES= "$PY" -B scripts/audit_c_ankle.py --outputs outputs
CUDA_VISIBLE_DEVICES= "$PY" -B scripts/probe_c_ankle_fixture.py --out outputs/repro-ankle-fixture --render
CUDA_VISIBLE_DEVICES= "$PY" -B scripts/probe_c_active_toe.py --out outputs/repro-active-toe --verify-replay
CUDA_VISIBLE_DEVICES= "$PY" -B scripts/probe_c_side_toe_press.py --out outputs/repro-side-press
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda WARP_CACHE_PATH="$PWD/outputs/.c-active-toe-warp-wp" \
  JAX_COMPILATION_CACHE_DIR="$PWD/outputs/.c-active-toe-warp-jax" \
  "$PY" -B scripts/probe_c_active_toe_warp.py --out outputs/repro-active-toe-warp \
  --preload nominal --preload rf-plantar-2 --preload rf-dorsi-2
```

Full native motion, failed prefixes, reference/command traces, loaded-point force and moment, COM positions and applied work are saved under `outputs/c-active-toe-native-evidence`, `outputs/c-active-toe-warp-final`, `outputs/c-active-toe-warp-telemetry`, `outputs/c-ankle-fixture` and `outputs/c-side-toe-press-v1`. Decoded frames were inspected from Native ankle-only and Warp coordinated rise. Normal-speed `annotated-1x.mp4` clips show current solve ankle torque and angle, toe load, heel clearance and COM elevation relative to the first frame; report deltas use the measured settled start or matched powered hold as specified. Use the [MP4 reproduction setup](unified-mp4.md) and `--focus-geom right_toe_shoe_geom` for fixed-foot close-ups.
