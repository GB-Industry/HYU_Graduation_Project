# C toe-mesh easy slab transfer probe

**Result:** One C `toe-v1` slab seed earned a real four-contact entry on Native CPU. Six-hinge RF IK found a sampled lift/cross/hover/tread-touch path from the measured stance. All three live attempts stopped during unloading on retained LF slip. No separation, crossing, hover or landing was demonstrated. This is a development geometry, not a route, training preset, or unseen holdout.

## Fixture and entry

Base `54333aa`, MuJoCo 3.14.0, 2 ms, `directional-v1`, baseline body. `easy_slab_rf_v1` keeps the authored `slab` wall (-9 degrees), four source holds, and the other three destinations. Only the RF destination changes. It is 115 mm farther right and 22 mm higher in the wall frame, without changing wall depth. The compiled treads face slightly differently from the wall: their top centers differ by **115.0 mm lateral, 5.7 mm along the tread, 21.3 mm normal**. The RF source and destination treads are 120 x 150 mm and 80 x 150 mm, respectively, both 60 mm thick, with a **15 mm lateral edge gap**. The 80 mm destination is comparable to the shoe's full width; the toe mesh narrows toward the 28 mm nose, and the first proposed placement is flat, not a bevel catch or yaw pivot. The target has a separate tread and a measurable initial collider gap (35.0 mm), without demanding a high step.

Generic preparation on the toe model stalled in scratch IK. Instead, the probe uses the stock preparation's cold coordinates and motor preload on the identical layout, checking that the compiled inertias, hinge limits and actuators match. This is a seed only. On the toe model, both hands acquired via the Native directional owner, both meshes carried load, and no disallowed pair carried load over **625 clean ticks (1.25 s)**. The final calm streak was **1.188 s** against a **0.50 s** requirement. Entry-end normal load was 297.4 N LF and 296.4 N RF; hand net load magnitudes were 93.4 N LH and 92.2 N RH. Peak LF/RF slip over the entire entry was 4.106/3.317 mm/s against 10 mm/s. No foot equality, root actuation or external force was used. The four recorded sessions had identical numeric entry traces.

## Scratch path

Root and all non-RF hinges are frozen at the qualified live endpoint, on separate `MjData`. The intended order is lift 45 mm along the source tread normal, cross at that normal height, drop to a 12 mm destination hover, then descend along the normal to scratch touch. The full foot frame is fitted using the retained anatomical box; actual collision queries use the toe mesh. The site chord is 117.1 mm, and the waypoint polyline is 183.8 mm. All four goals fitted to better than 1 micrometre and 1 microradian. Sampling checks the RF hinge interpolants at no more than 0.004 rad per hinge, explicit shoe-pair distances, and unexpected moving-leg manifolds. This is discrete screening, not swept-volume certification or dynamic feasibility.

| Segment | Samples including ends | Native scratch result |
| --- | ---: | --- |
| Lift | 31 | Source contact allowed at departure; endpoint gaps 44.74 mm source, 42.15 mm destination |
| Cross | 61 | Closest checked shoe gap 20.40 mm, to the destination rail |
| Hover | 13 | Smallest gap 11.92 mm, to the destination; 36.40 mm from source at endpoint |
| Touch (scratch only) | 13 | Four tread-normal manifold points at -0.131 mm mesh gap; source still 25.90 mm clear |

At scratch touch the manifold spans about 75 mm laterally and 94 mm along the tread. These are unloaded geometric points, not a measured support patch. There were no unexpected moving-leg manifolds at the sampled poses. No scratch state was installed in the live owner.

## Guarded live prefix

After the static gate, the same Native owner ramps from the cold preload toward a constrained three-support motor prior, fitted using the measured LF mesh load centroid. Both hands keep their links. RF may unload against its source tread but must stay below 20% of its entry load (59.27 N) for 0.10 s in applied, endpoint and current solves before the lift is enabled. The destination must remain clear. Retained-foot support and slip, directional grip, motor ROM, forbidden loads, and RF loaded-row validity are still checked. After separation the probe would enforce both hold gaps, no old manifold, and a short coast/reference collision lookahead; that branch was not reached.

| Nominal LF load share / ramp | Guard stop (simulation s) | Lowest clean worst-epoch RF load (N) | Stop LF endpoint load (N) / slip (mm/s) |
| --- | ---: | ---: | ---: |
| 0.65 / 3 s | 3.396 | 61.13 | 451.10 / 10.0040 |
| 0.55 / 3 s | 3.014 | 111.91 | 383.51 / 10.0158 |
| 0.65 / 5 s | 4.700 | 70.66 | 443.83 / 10.0005 |

Every stop was LF slip at endpoint/current, invalidating its support bit while it still carried hundreds of newtons. None earned even one full unload-gate tick. Clean RF site travel was 4.5-8.0 mm while still at the source, not flight. More time or a lower nominal load share did not fix this preload law. The next useful CPU test is a motor-only unload with feedback on **retained contact point velocity and load distribution**, or a measured whole-body weight shift before unloading. Require the original three-epoch guard and a low-load dwell before attempting the 45 mm lift. There is no indication here to raise friction, relax slip, change motor strength, or revisit the high step.

## Warp adapter assessment (code review only)

`WarpContactEnv` in `unified_gpu.py` already separates `collision_geoms` for solver-row attribution from `limb_geoms` for anatomical frames, and keeps anchors, grip state, and support clocks per lane. One compiled model is shared across lanes. This fixture compiles with zero geom/pair margins and gaps. Those facts make the owner a plausible reuse point, not a parity result. `WarpContactEnv.gap()` queries anatomical boxes, not the mesh. Its conservative enclosure plus real manifolds can be screened first; separately tag that clearance capability and report when it is inconclusive rather than silently substituting it for the Native mesh gaps. Check charted wall/edge pairs and all moving-leg manifolds, not just the destination.

Group one owner per compiled XML hash and contact/task ABI (include shoe, `dt`, solver settings, task guard and clearance method). Same-model lanes can carry separate reset coordinates, anchors and motor state; different wall/hold geometry or body parameters require separate models. Keep static capability separate from continuous unload/lift/hover and landing; this receipt supplies only Native static and scratch geometry evidence. The one-model grouping in `diverse_layouts.geometry_groups` is a useful pattern, not a compatible fixture adapter. The existing `CLandingEnv` constructor and `bind_live_hover` are calibrated to the high-step option; `CFootMotionEnv` starts at a calibrated detached hover and is not a landing carrier. A new task adapter must take the easy-slab seed, tread pose and intent explicitly, qualify entry on Warp, and hand off the **same** owner, anchors, support clocks, reference and rate once a real hover is earned. Start with Native/Warp entry parity and a mixed-lane intent/overflow check, then compare the guarded unload failure and its three-epoch contact metrics before training or claiming transfer. No Warp instantiation or GPU run was performed.

## Reproduction and artifacts

Run from `boulder_prototype-c-climbing`. Each run requires a fresh output directory and refuses to overwrite one. `model.xml` is the actual toe model; `unified-trace.npz` contains every executed tick including the first failed one, marked `clean=false`; `scratch-path.npz` is explicitly not simulated. `report.json` labels solve epochs, phases, and trace columns.

```bash
PY=/home/yuchan/Desktop/project/boulder_prototype-adaptive-natural/.venv/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -B scripts/probe_c_easy_transfer.py --out /tmp/opencode/c-easy-transfer-repro-default
"$PY" -B scripts/probe_c_easy_transfer.py --unload-share .55 --out /tmp/opencode/c-easy-transfer-repro-share55
"$PY" -B scripts/probe_c_easy_transfer.py --ramp-s 5 --out /tmp/opencode/c-easy-transfer-repro-ramp5
"$PY" -B scripts/probe_c_easy_transfer.py --static-only --out /tmp/opencode/c-easy-transfer-repro-static
```

The recorded outputs are `/tmp/opencode/c-easy-transfer-54333aa-{default,share55,ramp5,static}`. Existing Native, preparation, and shoe unittest suites passed (21 tests).
