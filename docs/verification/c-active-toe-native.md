# Native C active toe press and supported elevation

The production `toe-v1` shoe reproduced the [pointed full-body C start](c-body-toe.md) on `compact_anchor`. An ankle-only ramp raised the loaded right heel; synchronized hip/knee extension and right ankle plantarflexion raised the heel and the whole climber. Both hands and both feet remained required. This is a **supported rise under load**, not a jump, toe release, stationary toe pivot, or proof that the ankle alone produced the elevation.

## Matched results

Native MuJoCo 3.14.0, 2 ms physics. Each trial starts detached at the same pointed pose with zero velocity, acquires both source hands on tick one, and holds the original PD reference and feedforward for 1.250 s. Every trial reproduced the same settle bit-for-bit, including 0.908 s of final clean/calm dwell (gate: 0.500 s). At settle RF carried 284.285 N, all toe load, with 20.17 mm heel clearance; the ankle was at +9.114 deg, with -23.049 Nm motor torque and +23.396 Nm shoe/tread moment about its pitch axis. `passive` keeps the original **motor hold** for the next 3.0 s; it is not an unpowered control.

The active reference offsets are at most 9 deg in any hinge and use one smooth ramp (2.5 s, or 1.6 s for `sync-8-fast`). Feedforward, gains, geometry and guards are the same across cases. Values below are medians over the final 0.500 s at the same ticks as passive, except work (clean post-settle intervals) and peak slip (both feet, all three solves of those intervals).

| Case | RF heel vs passive (mm) | RF toe load vs passive (N) | COM Z from settle / vs passive (mm) | RF ankle work (J) | Peak clean slip (mm/s) |
|---|---:|---:|---:|---:|---:|
| `passive` | 0 | 0 | -1.58 / 0 | +0.022 | 5.96 |
| `ankle-6` | +22.51 | +11.36 | +2.42 / +4.00 | +3.451 | 8.53 |
| `ankle-9` | **+32.47** | +12.67 | +4.02 / +5.60 | **+4.992** | 8.37 |
| `sync-no-ankle` | -15.28 | -16.04 | +12.99 / +14.58 | -0.255 | 9.26 |
| `sync-8` | +10.64 | +8.32 | +17.98 / +19.53 | +3.676 | 6.89 |
| `sync-9` | +13.20 | **+13.10** | **+19.31 / +20.86** | +4.031 | 6.81 |
| `sync-8-fast` | +10.39 | +8.32 | +17.85 / +19.43 | +3.692 | 6.89 |

- **Ankle only:** `ankle-9` raised the actual heel 28.44 mm from settle and plantarflexed 12.91 deg more than matched passive in the final dwell. It first cleared passive by 1 mm at 1.654 s, reached 1 deg extra plantarflexion at 1.834 s, and reached 3 N extra toe load at 2.018 s. At the terminal current solve RF carried 292.787 N on the toe, with 48.59 mm heel clearance. Compared with passive, the RF contact moment **fell** from +23.358 to +20.507 Nm and the motor torque changed from -23.009 to -20.201 Nm. The active evidence is motion, added toe load, and positive motor work, not increased final plantarflexor torque.
- **Synchronized rise:** `sync-9` applied RF hip/knee/ankle offsets of -4/-6/-9 deg and LF hip/knee offsets of -3/-6 deg on the same ramp. Actual terminal changes from settle were RF -1.46/-9.50/-10.07 deg and LF -2.32/-8.62 deg. All five motors performed positive net work. Relative to passive, COM crossed +1 mm at 1.724 s, heel crossed +1 mm at 1.764 s, and toe load crossed +3 N at 1.880 s. These thresholds do not put toe load before elevation and do not establish a toe-driven causal sequence. `sync-no-ankle` removed only the RF ankle offset from `sync-8`; it still rose, but lowered the heel and reduced the toe load. Both top cases (`ankle-9`, `sync-9`) had 100% RF toe share and zero RF heel load in every post-settle solve. The RF toe landmark drifted up to 14.71 and 18.50 mm respectively. Low loaded-row speed is not a fixed material-point constraint.
- **Failure prefix:** `sync-slip-contrast` stopped in hold at tick 2052 (4.104 s), with 9.731 / 10.079 / 10.079 mm/s RF slip at applied / endpoint / current, tripping `RF:support` and `RF:slip` in the last two epochs. RF still carried 287.15 N normal load at current, entirely on the toe. The clean prefix reached 19.95 mm COM gain over passive, but never exceeded passive heel height by 1 mm. It receives no final-dwell credit. The archived trace includes the failed integrated frame (`clean=false`).

The report's press label is descriptive, not a physics guard: complete the horizon, retain at least 95% RF toe share and positive unloaded-heel clearance, then show at least +5 mm heel vs passive, +3 mm heel vs settle, +3 N toe and +1 deg plantarflexion vs passive over the final median, and positive RF ankle work above passive. The supported-elevation label also requires at least +10 mm COM height vs passive and settle. These are probe thresholds, not admission criteria or general limits. The measured guards are the existing Native three-epoch checks with physical source pairs, ROM, root/applied-force and release checks. All eight trials had zero external/root actuation and motor clipping. Mesh reset geometry remains `UNCERTIFIED` for 57 unsupported queries; all measured reset and manifold screens passed. No scene-clearance claim follows.

## Measurements and chronology

- `unified-trace.npz` is paired with the case's `model.xml`. Frame 0 is the real cold reset (`is_reset=true`, not scored); frame `i>0` is the integrated state after tick `i`. `applied` is the solve at the start of that tick; `endpoint` is the new pose before any grip-release re-solve and `current` is the owner state afterward. `epoch_time_s` and motor angle/velocity use their matching solve, not the post-integration `qpos` for the applied epoch. The reset solve is repeated across the three epoch slots for shape only.
- RF/LF normal and toe/heel loads sum assembled rows over the production force tolerance; toe/heel bands use +/-57 mm in the retained anatomical box Y axis. Heel clearance comes from the rear mesh vertices over the tread plane. Slip is max tangential relative point speed over **all** positive-normal source rows, even rows not accepted for support. The trace also contains Native owner support/normal metrics, mesh gap, world force, shear, COP, normal centroid and loaded row counts. `row_spans[frame,epoch,foot]` gives half-open offsets into `source_rows` with `source_row_columns` naming the fields. Feet are ordered LF, RF.
- The actual shoe wrench on the foot at each loaded row contributes `(point - ankle_anchor) x force + row_couple`; the signed ankle moment is its projection on the live hinge axis. The trace separates the normal-only component and includes a virtual-work (`mj_jac`) cross-check, with max error below `5.4e-14 Nm`. Actual motor torque is `qfrc_actuator` on the hinge. `motor_work_J` is applied motor torque times measured integrated hinge increment; `motor_power_W` is solve torque times matching angular velocity. Endpoint diagnostics do not do work. COM is the actual `climber_root` subtree COM. RF vertical reaction impulse relative to passive is also saved in the report; this is a single contact's contribution, not the net whole-body impulse.
- Fresh owners reproduced all trace arrays exactly from the saved controls and intents, including raw rows and the failing prefix. Separate artifact checks matched applied/endpoint times, work, source row reductions, XML hashes, state/control alignment and guard masks. Four existing toe-shoe tests passed.

## Reproduce and hand off

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -B scripts/probe_c_active_toe.py --out outputs/c-active-toe-repeat --verify-replay
```

Use repeatable `--case ankle-9 --case sync-9` for a smaller run; passive is always included. Local evidence is in [`outputs/c-active-toe-native-evidence/`](../../outputs/c-active-toe-native-evidence/), with a [report](../../outputs/c-active-toe-native-evidence/report.json) and CPU OSMesa videos for [passive](../../outputs/c-active-toe-native-evidence/passive/actual.mp4), [ankle-9](../../outputs/c-active-toe-native-evidence/ankle-9/actual.mp4), [sync-9](../../outputs/c-active-toe-native-evidence/sync-9/actual.mp4) and the [failed contrast](../../outputs/c-active-toe-native-evidence/sync-slip-contrast/actual.mp4). The renderer reads `qpos`, `time`, `anchors`, `eq_active` and optional true-state overlays; it does not step the recording.

Each case provides `command-tape.npz` (`c-active-toe-v1`, `allow_pickle=False`). `pointed_setup()` returns `(cm, initial_qpos, nominal_feedforward, ik_report)` using `build_contact_model(..., Variant.DIRECTIONAL, shoe="toe-v1")`; `command_tape(cm, pose, ff, CASES[name])` builds the same planned arrays. Consumers should check `model_sha256`, timestep, actuator order and source hold indices. Reset **once** with `initial_qpos` and `initial_qvel`; do not import Native anchors or mid-run states. Tick `k` (zero-based) uses `intent[k]`, `target[k]` and either of these inputs:

- **Exact command comparison:** `executed_ctrl[k]` is the actual clipped actuator input in model order, including the failing tick if one ran. Stop at the end of this array or earlier on the replay backend's own guard failure.
- **Matched controller comparison:** Calculate `clip((feedforward_Nm[k] + kp*(reference_rad[k] - qpos[qpos_adr]) - kd*qvel[dof_adr])/gear, *ctrlrange.T)` from the replay backend's own state. The planned arrays span the full horizon and are not evidence that any unexecuted tick is safe.

For a Warp consumer the corresponding entry points are `WarpContactEnv.reset(qpos, qvel)` and `step(state, control, intent, target, mode="hybrid")` with a leading world dimension. This probe neither imports nor runs Warp and does not establish parity.
