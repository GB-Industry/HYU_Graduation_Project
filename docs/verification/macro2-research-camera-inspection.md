# Research Camera Inspection

Actual supervised export:
`outputs/macro2-research-mode-v1/81015a09b2164ec5a424a326dc7a0ffd`.
Source evaluation: `3204de7c92a841178c4dde83d9f03f1c`.

The assistant visually inspected these **MP4-decoded**, not pre-encode, images
using image-capable reads for every zero/positive/PPO panel:

| View | Files | Frame Indices |
| --- | --- | --- |
| Behind climber | `behind_climber-decoded-initial.png`, `behind_climber-decoded-mid.png`, `behind_climber-decoded-last.png` | 0, 180, 359 |
| Rear oblique | `rear_oblique-decoded-initial.png`, `rear_oblique-decoded-mid.png`, `rear_oblique-decoded-last.png` | 0, 180, 359 |
| Side | `side-decoded-initial.png`, `side-decoded-mid.png`, `side-decoded-last.png` | 0, 180, 359 |

All three actual H.264 exports are 1440x540, 360 frames at 30 fps, 12 seconds.
The opaque wall is a background in the primary view, not an occluder between
the camera and climber. The primary view shows the back, hips, separated legs,
shoes and bilateral arm/hand positions. Oblique/side views reveal the crouched
hip/knee geometry, arm extension and shoe/hold relationship. No wall-opacity or
physics changes were used.

The side view has expected self-overlap of the bilateral arms/feet, so it does
not independently resolve every limb. Complementary views are necessary. Small
hand holds are visible but tiny at this overview resolution. The inspected rest
trial has no hand/foot contact transition; this is not transition visibility or
naturalness evidence. Its one-cycle PPO panel is correctly labeled unsuccessful
for the selected raised-start rest goal; the positive panel succeeds.

The last movie cursor is 11.9667 s and uses the latest earlier 11.960 s physical
sample. Exact 12-second terminal snapshots are separate images, not movie
frames. They and decoded transition frames were not included in this initial
nine-image inspection. The sealed exporter reports remain unchanged, including
their deliberately default `pixel_visibility_verified=false` flags; this file
records the subsequent human-visible inspection separately.
