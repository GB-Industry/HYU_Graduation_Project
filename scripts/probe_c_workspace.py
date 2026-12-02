#!/usr/bin/env python3
"""CPU-only fixed-root workspace audit of the compiled directional C rig."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform

import mujoco as mj
import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from boulder_v1.schema import Limb
from boulder_v1.unified_body import Variant
from boulder_v1.unified_contact import build_contact_model
from boulder_v1.unified_layouts import make_unified_layout
from boulder_v1.unified_preparation import prepare_unified_source

if __package__:
    from .probe_stance_authority import SPANS
else:
    from probe_stance_authority import SPANS


SEED = 1727924
GRID = .01
PEN = 1e-6
POS_TOL = .002
ANGLE_TOL = 2.
ROT_WEIGHT = .15
DOMAINS = ('rom', 'old_span')
SCREENS = ('raw', 'self_clear', 'scene_clear')


def old_span(name):
    return SPANS[name.removeprefix('left_').removeprefix('right_').split('_')[0]]


def compiled_audit(m):
    joints, actuators, bodies, geoms, sites = {}, {}, {}, {}, {}
    for i in range(m.njnt):
        j = m.joint(i)
        hinge = m.jnt_type[i] == mj.mjtJoint.mjJNT_HINGE
        joints[j.name] = dict(id=i, body=m.body(int(m.jnt_bodyid[i])).name,
                             type=mj.mjtJoint(int(m.jnt_type[i])).name,
                             qpos_address=int(m.jnt_qposadr[i]), dof_address=int(m.jnt_dofadr[i]),
                             anchor_body_m=m.jnt_pos[i].tolist(),
                             axis_body=m.jnt_axis[i].tolist() if hinge else None,
                             limited=bool(m.jnt_limited[i]),
                             range_rad=m.jnt_range[i].tolist() if hinge else None,
                             range_deg=np.degrees(m.jnt_range[i]).tolist() if hinge else None)
    for i, j in enumerate(m.actuator_trnid[:, 0]):
        gear = m.actuator_gear[i]
        # These are unit-gain direct hinge motors, not position servos.
        if not (m.actuator_trntype[i] == mj.mjtTrn.mjTRN_JOINT
                and m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE and m.actuator_ctrllimited[i]
                and m.actuator_gaintype[i] == mj.mjtGain.mjGAIN_FIXED and m.actuator_gainprm[i, 0] == 1.
                and m.actuator_biastype[i] == mj.mjtBias.mjBIAS_NONE
                and not (m.actuator_forcelimited[i] or m.jnt_actfrclimited[j])):
            raise ValueError('expected uncapped force on a ctrl-limited direct hinge motor')
        actuators[m.actuator(i).name] = dict(id=i, joint=m.joint(int(j)).name, gear=gear.tolist(),
                                            ctrl_range=m.actuator_ctrlrange[i].tolist(),
                                            torque_range_Nm=sorted(gear[0] * m.actuator_ctrlrange[i]),
                                            actuator_and_joint_force_limited=False)
    for i in range(1, m.nbody):
        if m.body_weldid[i]:
            bodies[m.body(i).name] = dict(parent=m.body(int(m.body_parentid[i])).name,
                                         offset_parent_m=m.body_pos[i].tolist(),
                                         quat_parent_wxyz=m.body_quat[i].tolist(), mass_kg=float(m.body_mass[i]))
    for i in range(m.ngeom):
        geoms[m.geom(i).name] = dict(body=m.body(int(m.geom_bodyid[i])).name,
                                    type=mj.mjtGeom(int(m.geom_type[i])).name,
                                    pos_m=m.geom_pos[i].tolist(), quat_wxyz=m.geom_quat[i].tolist(),
                                    size_m=m.geom_size[i].tolist(),
                                    contype=int(m.geom_contype[i]), conaffinity=int(m.geom_conaffinity[i]),
                                    margin_m=float(m.geom_margin[i]), gap_m=float(m.geom_gap[i]))
    for i in range(m.nsite):
        if m.body_weldid[m.site_bodyid[i]]:
            sites[m.site(i).name] = dict(body=m.body(int(m.site_bodyid[i])).name,
                                        pos_m=m.site_pos[i].tolist(), quat_wxyz=m.site_quat[i].tolist())
    offsets = {side: {seg: bodies[f'{side}_{child}']['offset_parent_m'] for seg, child in
                      (('upper_arm', 'forearm'), ('forearm', 'hand'), ('thigh', 'shin'), ('shin', 'foot'))}
               for side in ('left', 'right')}
    return dict(nq=m.nq, nv=m.nv, nu=m.nu, joints=joints, actuators=actuators, bodies=bodies,
                total_mass_kg=float(m.body_subtreemass[m.body('climber_root').id]), segment_offsets_m=offsets,
                neutral_shoulder_width_m=float(m.body('right_upper_arm').pos[0] - m.body('left_upper_arm').pos[0]),
                neutral_hip_joint_width_m=float(m.body('right_thigh').pos[0] - m.body('left_thigh').pos[0]),
                geoms=geoms, sites=sites, disabled_option_bits=int(m.opt.disableflags),
                explicit_pairs=[dict(geoms=[m.geom(int(g)).name for g in (a, b)], condim=int(m.pair_dim[i]),
                                     friction=m.pair_friction[i].tolist())
                                for i, (a, b) in enumerate(zip(m.pair_geom1, m.pair_geom2))],
                body_excludes=[[m.body(int(k)).name for k in (s >> 16, s & 65535)]
                               for s in m.exclude_signature])


class Chain:
    """One moving limb, with every other qpos coordinate frozen at the same reference."""

    def __init__(self, cm, index, reference):
        self.m, self.d = cm.native, mj.MjData(cm.native)
        m = self.m
        self.limb = tuple(Limb)[index]
        self.name = self.limb.value.lower()
        self.hand = self.limb.is_hand
        self.right = self.name.startswith('right')
        side = self.name.split('_')[0]
        self.site = int(cm.capture_sites[index]) if self.hand else m.site(f'{side}_sole').id
        self.geom = int(cm.limb_geoms[index])
        body = int(m.geom_bodyid[self.geom])
        joints = []
        while m.body(body).name.startswith(side + '_'):
            joints[:0] = range(m.body_jntadr[body], m.body_jntadr[body] + m.body_jntnum[body])
            body = int(m.body_parentid[body])
        if len(joints) != 6 or not (m.jnt_limited[joints].all() and
                                   (m.jnt_type[joints] == mj.mjtJoint.mjJNT_HINGE).all()):
            raise ValueError('expected six limited hinges on each compiled limb chain')
        self.joints = [m.joint(j).name for j in joints]
        self.qa, self.va = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.d.qpos[:] = reference
        self.d.eq_active[:] = False
        self.ref = reference[self.qa].copy()
        rom = m.jnt_range[joints]
        if np.any(self.ref < rom[:, 0]) or np.any(self.ref > rom[:, 1]):
            raise ValueError('prepared source outside compiled hinge ROM')
        span = np.array([old_span(n) for n in self.joints])
        self.bounds = dict(rom=rom, old_span=np.column_stack((np.maximum(rom[:, 0], self.ref - span),
                                                              np.minimum(rom[:, 1], self.ref + span))))
        self.reflect = (m.jnt_axis[joints, 0] == 0.) & self.right
        self.world_geom = m.body_weldid[m.geom_bodyid] == 0
        self.geom_names = [m.geom(g).name for g in range(m.ngeom)]
        self.ignore = {tuple(sorted((int(cm.limb_geoms[i]), int(cm.hold_geoms[h]))))
                       for i, h in enumerate(cm.source) if i != index and h >= 0}
        pos, rot = self.pose(self.ref)
        self.pos0, self.rot0 = pos.copy(), rot.copy()

    def pose(self, q):
        self.d.qpos[self.qa] = q
        mj.mj_kinematics(self.m, self.d)
        rot = self.d.site_xmat[self.site] if self.hand else self.d.geom_xmat[self.geom]
        return self.d.site_xpos[self.site], rot.reshape(3, 3)

    def penetrations(self):
        mj.mj_comPos(self.m, self.d)
        mj.mj_collision(self.m, self.d)
        self_hits, world_hits = {}, {}
        for c in self.d.contact:
            pair = tuple(sorted((c.geom1, c.geom2)))
            if not np.isfinite(c.dist):
                raise ValueError('nonfinite native contact distance')
            if c.dist < -PEN and pair not in self.ignore:
                hits = world_hits if any(self.world_geom[g] for g in pair) else self_hits
                hits[pair] = min(hits.get(pair, 0.), float(c.dist))
        return self_hits, world_hits

    def named_hits(self, hits):
        return {' / '.join(self.geom_names[g] for g in pair): dist for pair, dist in sorted(hits.items())}

    def scan(self, domain, unit):
        unit = np.where(self.reflect, 1. - unit, unit)
        lo, hi = self.bounds[domain].T
        q = np.vstack((self.ref, np.clip(lo + unit * (hi - lo), lo, hi)))
        pos, normal = np.empty((2, len(q), 3))
        self_clear, scene_clear = np.ones((2, len(q)), dtype=bool)
        hit_counts = [Counter(), Counter()]
        for i, qi in enumerate(q):
            p, r = self.pose(qi)
            pos[i], normal[i] = p, r[:, 2]
            a, b = self.penetrations()
            self_clear[i], scene_clear[i] = not a, not (a or b)
            for counter, hits in zip(hit_counts, (a, b)):
                counter.update(self.named_hits(hits).keys())
        return dict(q_rad=q, xyz_m=pos, plus_z=normal, self_clear=self_clear, scene_clear=scene_clear), hit_counts

    def targets(self):
        """Virtual goals in this fixture, not contact destinations from a transfer tape."""
        out = 1. if self.right else -1.
        setback = (0., -.07, 0.)
        if self.hand:
            specs = [('short_setback', (0., -.025, 0.), (0., 0., 0.)),
                     ('setback', setback, (0., 0., 0.)),
                     ('crossbody_short', (-out * .25, -.13, .05), (0., 0., 0.)),
                     ('crossbody', (-out * .33, -.06, .13), (0., 0., 0.)),
                     ('steep_approach', setback, (60., 0., 0.)),
                     ('clocked_grip', setback, (0., 90., 0.))]
        else:
            specs = [('step_10cm', (out * .06, -.05, .10), (0., 0., 0.)),
                     ('high_step_19cm', (out * .13, -.07, .19), (0., 0., 0.)),
                     ('near_hip_step_45cm', (out * .10, -.07, .45), (0., 0., 0.)),
                     ('crossbody', (-out * .34, -.07, .21), (0., 0., 0.)),
                     ('toe_out', setback, (0., 0., out * 30.)),
                     ('edge_tilt', setback, (0., out * 25., 0.))]
        return [(name, self.pos0 + offset, Rotation.from_rotvec(turn, degrees=True).as_matrix() @ self.rot0)
                for name, offset, turn in specs]

    def assess(self, domain, scan, target, target_r, mode):
        lo, hi = self.bounds[domain].T
        cols = {'position': [], 'axis': [2], 'frame': [0, 1, 2]}[mode]
        target_vectors = target_r[:, cols].T
        jp, jr = np.zeros((2, 3, self.m.nv))

        def residual(q, jac=False):
            p, r = self.pose(q)
            vectors = r[:, cols].T
            if not jac:
                return np.r_[p - target, ROT_WEIGHT * (vectors - target_vectors).ravel()]
            mj.mj_comPos(self.m, self.d)
            mj.mj_jacSite(self.m, self.d, jp, jr, self.site)
            dr = np.cross(jr[:, self.va].T[:, None, :], vectors).reshape(len(q), -1)
            return np.vstack((jp[:, self.va], ROT_WEIGHT * dr.T))

        # Seed with nearest raw and scene-clear samples, not just the stance pose.
        score = np.linalg.norm(scan['xyz_m'] - target, axis=1)
        if cols:
            score += ROT_WEIGHT * np.linalg.norm(scan['plus_z'] - target_r[:, 2], axis=1)
        nearest = np.argsort(score, kind='stable')
        starts = dict.fromkeys([0, *nearest[:6], *nearest[scan['scene_clear'][nearest]][:6]])
        best, witnesses = None, {}
        for i in starts:
            sol = least_squares(residual, scan['q_rad'][i], jac=lambda q: residual(q, True),
                                bounds=(lo, hi), max_nfev=100, ftol=1e-9, xtol=1e-9, gtol=1e-9)
            p, r = self.pose(sol.x)
            err = float(np.linalg.norm(p - target))
            axis = float(np.degrees(np.arccos(np.clip(r[:, 2] @ target_r[:, 2], -1., 1.))))
            frame = float(Rotation.from_matrix(target_r.T @ r).magnitude() * 180. / np.pi)
            angle = {'position': 0., 'axis': axis, 'frame': frame}[mode]
            rank = err + ROT_WEIGHT * np.deg2rad(angle)
            accept = err <= POS_TOL and angle <= ANGLE_TOL
            if accept or best is None or rank < best[0]:
                a, b = self.penetrations()
                row = dict(q_rad=sol.x.tolist(), xyz_m=p.tolist(), rotation_world=r.tolist(),
                           position_error_m=err, plus_z_error_deg=axis, frame_error_deg=frame,
                           self_penetration_m=self.named_hits(a), world_penetration_m=self.named_hits(b))
                if best is None or rank < best[0]:
                    best = rank, row
                if accept:
                    for label, ok in zip(SCREENS, (True, not a, not (a or b))):
                        if ok and (label not in witnesses or rank < witnesses[label][0]):
                            witnesses[label] = rank, row
        return dict(starts=len(starts), closest_objective_pose=best[1],
                    witnesses={k: witnesses[k][1] if k in witnesses else None for k in SCREENS})

    def target_fits(self, domain, scan, target, rot):
        fits = {mode: self.assess(domain, scan, target, rot, mode) for mode in ('position', 'axis', 'frame')}
        # A stronger fit may witness a weaker criterion that found a worse IK branch.
        for weaker, stronger in (('axis', 'frame'), ('position', 'axis')):
            a, b = (fits[mode]['witnesses'] for mode in (weaker, stronger))
            for subset in SCREENS:
                if a[subset] is None and b[subset] is not None:
                    a[subset] = dict(b[subset], inherited_from=stronger)
        return fits


def cells(points, axes):
    return np.unique(np.floor(points[:, axes] / GRID).astype(int), axis=0)


def summarize(scan, counts, source):
    p = scan['xyz_m']
    rows = {}
    for name in SCREENS:
        points = p if name == 'raw' else p[scan[name]]
        row = rows[name] = dict(samples=len(points), fraction=len(points) / len(p),
                                occupied_10mm_voxels=len(cells(points, (0, 1, 2))),
                                occupied_10mm_xz_cells=len(cells(points, (0, 2))),
                                occupied_10mm_yz_cells=len(cells(points, (1, 2))))
        if len(points):
            row.update(xyz_min_m=points.min(axis=0).tolist(), xyz_max_m=points.max(axis=0).tolist(),
                       max_delta_z_m=float(points[:, 2].max() - source[2]),
                       max_displacement_m=float(np.linalg.norm(points - source, axis=1).max()))
    return dict(subsets=rows, penetrations_by_pair=dict(self=dict(counts[0]), world=dict(counts[1])))


def plot(scans, refs):
    """Equal-scale projections of occupied cells, not filled reach envelopes."""
    w, h, scale = 1080, 1518, 165  # px, with the same metres-to-px scale in both views
    colors = [('#e1e7ed', 'ROM raw'), ('#9ab6d3', 'ROM: self-clear'), ('#255a86', 'ROM: scene-clear'),
              ('#d35321', 'Old span: scene-clear')]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img">',
           '<title>Fixed-root C workspace, two projections for each limb</title>',
           '<rect width="100%" height="100%" fill="#fcfdfe"/>',
           '<g font-family="system-ui,sans-serif" fill="#142738">',
           '<text x="36" y="38" font-size="25" font-weight="700">C workspace | fixed root, one limb at a time</text>',
           '<text x="36" y="64" font-size="14">Occupied 1 cm projected cells, world metres. Cross = source. No contact loads or paths.</text>']
    for i, (color, label) in enumerate(colors):
        x = 36 + i * 218
        out += [f'<rect x="{x}" y="83" width="16" height="13" fill="{color}" stroke="#60778a" stroke-width=".4"/>',
                f'<text x="{x+23}" y="94" font-size="13">{label}</text>']
    z_limits = {}
    for kind in ('hand', 'foot'):
        z = np.concatenate([scan['xyz_m'][:, 2] for (name, _), scan in scans.items() if name.endswith(kind)])
        z_limits[kind] = (np.floor((z.min() - GRID) * 20) / 20, np.ceil((z.max() + GRID) * 20) / 20)
    for i, (name, ref) in enumerate(refs.items()):
        top = 119 + i * 344
        out.append(f'<text x="36" y="{top+23}" font-size="18" font-weight="700">{name.replace("_", " ").title()}</text>')
        for col, (axis, label, x0) in enumerate(((0, 'Front: X (right)', -1.), (1, 'Side: Y (into wall)', -1.6))):
            x, y = 154 + col * 475, top + 35
            zlo, z0 = z_limits[name.split('_')[1]]
            lx, lz = 2., z0 - zlo
            xy = lambda u, z: (x + (u - x0) * scale, y + (z0 - z) * scale)
            out.append(f'<text x="{x}" y="{y-10}" font-size="14">{label}; Z up</text>')
            out.append(f'<rect x="{x}" y="{y}" width="{lx*scale}" height="{lz*scale}" fill="#fff" stroke="#b7c8d7"/>')
            for tick in np.arange(np.ceil(x0 * 4) / 4, x0 + lx + 1e-9, .25):
                u, _ = xy(tick, z0)
                out.append(f'<path d="M{u} {y}v{lz*scale}" stroke="#e8eef3"/>')
                out.append(f'<text x="{u}" y="{y+lz*scale+16}" text-anchor="middle" font-size="10">{tick:g}</text>')
            for tick in np.arange(np.ceil((z0-lz) * 4) / 4, z0 + 1e-9, .25):
                _, v = xy(x0, tick)
                out.append(f'<path d="M{x} {v}h{lx*scale}" stroke="#e8eef3"/>')
                out.append(f'<text x="{x-7}" y="{v+4}" text-anchor="end" font-size="10">{tick:g}</text>')
            rom, old = (scans[name, d] for d in DOMAINS)
            layers = (rom['xyz_m'], rom['xyz_m'][rom['self_clear']], rom['xyz_m'][rom['scene_clear']],
                      old['xyz_m'][old['scene_clear']])
            step = scale * GRID
            for (color, _), layer in zip(colors, layers):
                path = []
                for u, z in cells(layer, (axis, 2)) * GRID:
                    if not (x0 - 1e-9 <= u <= x0 + lx - GRID + 1e-9
                            and z0 - lz - 1e-9 <= z <= z0 - GRID + 1e-9):
                        raise ValueError('plot domain does not cover a sampled cell')
                    a, b = xy(u, z + GRID)
                    path.append(f'M{a:.2f},{b:.2f}h{step:g}v{step:g}h-{step:g}z')
                out.append(f'<path fill="{color}" d="{"".join(path)}"/>')
            a, b = xy(ref[axis], ref[2])
            out.append(f'<path d="M{a-5:.2f},{b:.2f}h10m-5,-5v10" stroke="#102333" stroke-width="1.5"/>')
    return '\n'.join([*out, '</g></svg>\n'])


def run(out, power):
    cm = build_contact_model(make_unified_layout('compact_anchor'), Variant.DIRECTIONAL)
    prep = prepare_unified_source(cm)
    if prep.failure_reason or prep.qpos is None:
        raise RuntimeError(f'C source preparation failed: {prep.failure_reason}')
    reference = np.asarray(prep.qpos)
    unit = np.vstack((qmc.Sobol(6, scramble=True, seed=SEED).random_base2(power), list(product((0., 1.), repeat=6))))
    report = dict(schema='c_fixed_root_workspace_v1', variant=cm.variant.value, profile=cm.profile.name,
                  layout=cm.layout.name, timestep_s=float(cm.native.opt.timestep), model_xml_sha256=cm.model_sha256,
                  probe_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  versions=dict(mujoco=mj.__version__, numpy=np.__version__, scipy=scipy.__version__,
                                python=platform.python_version()),
                  reference_qpos=reference.tolist(), reference_qpos_le_f64_sha256=sha256(reference.astype('<f8').tobytes()).hexdigest(),
                  fixed_coordinates='Free root (all 7 qpos), waist and other three limbs at prepared source; one limb varies.',
                  frame='World X right / Y into wall / Z up. Hands: C capture site and +Z approach. '
                        'Feet: sole-center site position and shoe geom rotation (+Z dorsal).',
                  sample=dict(sobol_seed=SEED, sobol_count=2**power, corners=64, reference_count=1,
                              right_reflected_on_non_X_hinges=True, cell_width_m=GRID),
                  old_span=dict(source='probe_stance_authority.SPANS (CPU mirror of whole_body_env.residual_ranges)',
                                half_width_rad=SPANS, clip='compiled hinge ROM', dynamics_applied=False),
                  screen=dict(method='native mj_collision at each FK endpoint, penetration only, no active equalities',
                              penetration_tolerance_m=PEN, self_clear='no detected moving-body/body penetration',
                              scene_clear='self clear plus no detected world penetration, except the three frozen source pairs',
                              continuous_certified=False, contact_loads_evaluated=False),
                  ik=dict(position_tol_m=POS_TOL, angle_tol_deg=ANGLE_TOL, rotation_weight_m=ROT_WEIGHT,
                          method='bounded least squares, up to 100 evaluations per seed, collision checked after fit',
                          no_witness_means='not found by this search, not an infeasibility proof'),
                  compiled=compiled_audit(cm.native), limbs={})
    scans, refs = {}, {}
    for i, limb in enumerate(Limb):
        chain = Chain(cm, i, reference)
        name = chain.name
        refs[name] = chain.pos0
        item = report['limbs'][name] = dict(joints=chain.joints, reference_xyz_m=chain.pos0.tolist(),
                                           reference_rotation_world=chain.rot0.tolist(),
                                           position_site=cm.native.site(chain.site).name,
                                           ignored_frozen_source_pairs=[[chain.geom_names[g] for g in pair]
                                                                        for pair in sorted(chain.ignore)], domains={})
        for domain in DOMAINS:
            scan, counts = chain.scan(domain, unit)
            scans[name, domain] = scan
            item['domains'][domain] = dict(bounds_rad=chain.bounds[domain].tolist(),
                                           **summarize(scan, counts, chain.pos0), targets={})
        for label, target, rot in chain.targets():
            for domain in DOMAINS:
                item['domains'][domain]['targets'][label] = dict(
                    xyz_m=target.tolist(), delta_from_source_m=(target-chain.pos0).tolist(), rotation_world=rot.tolist(),
                    fits=chain.target_fits(domain, scans[name, domain], target, rot))
    svg = plot(scans, refs)
    (out / 'model.xml').write_text(cm.xml, encoding='utf-8')
    (out / 'workspace.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'workspace.svg').write_text(svg, encoding='utf-8')
    np.savez_compressed(out / 'samples.npz', **{f'{name}__{domain}__{key}': value
                                               for (name, domain), scan in scans.items() for key, value in scan.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/c-motion-workspace'), help='fresh output directory')
    parser.add_argument('--power', type=int, default=14, choices=range(4, 19), metavar='4..18',
                        help='log2 of Sobol samples per limb and domain (default 14)')
    args = parser.parse_args()
    try:
        args.out.mkdir()  # Require an existing parent and refuse to overwrite any run.
    except (FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))
    run(args.out, args.power)
    print(f'Wrote native C workspace evidence to {args.out}')


if __name__ == '__main__':
    main()
