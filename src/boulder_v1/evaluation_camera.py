"""Pure NumPy/XML camera geometry. No engine, renderer, account or rollout imports.

``wall_surfaces_from_scene(bank, xml)`` accepts bank.scene or
bank.fixture_metadata.scene (both must agree if present). Scene wall ``size`` is
the MJCF box *half-size*, not a full extent. Walls are matched by exact world
center and local half-size, never by a wall-name prefix. An optional geom_name
disambiguates otherwise identical boxes. XML positions are composed through
static body/frame ancestors, including geom orientation. Unsupported inherited
geometry or moving walls fail closed rather than approximating compiled MJCF.

Serialized surfaces contain center_world_m, half_size_m, world_transform (4x4,
box to world), normal_world, plane_point_world_m, face_axis/sign and provenance.
The declared scene normal must select an actual box face and point towards the
XML climber_root source position. This is independent of any coordinate sign.

camera_for_view bounds: minimum_world_m/maximum_world_m, optional
vertical_fov_deg (default 45). Landmarks: each LANDMARKS key maps to (..., 3)
world points, with matching sample counts across keys. Union all panels/times
before calling, including failed/frozen states and target support extents.
Visibility is wall-only analytic segment geometry, NOT pixel verification.
"""
from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET

import numpy as np

LANDMARKS = ("back", "pelvis", "left_hand", "right_hand", "left_foot", "right_foot")
TOL = 1e-6  # Scene/MJCF decimal serialization, never an extent inflation.


def _array(value, shape, label):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("Invalid " + label)
    return a.astype(float)


def _numbers(text):
    return np.array([float(value) for value in text.split()])


def _rotation(element, angle, sequence):
    keys = [k for k in ("quat", "axisangle", "euler", "xyaxes", "zaxis") if k in element.attrib]
    if len(keys) > 1:
        raise ValueError("Ambiguous XML orientation")
    if not keys:
        return np.eye(3)
    key = keys[0]
    a = _numbers(element.get(key))
    a = _array(a, ({"quat": 4, "axisangle": 4, "euler": 3, "xyaxes": 6, "zaxis": 3}[key],), key)
    if key == "quat":
        if not math.isclose(float(a @ a), 1., abs_tol=TOL):
            raise ValueError("XML quaternion must be unit length")
        w, x, y, z = a / np.linalg.norm(a)
        return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    if key == "xyaxes":
        x, y = a[:3], a[3:]
        if np.linalg.norm(x) == 0:
            raise ValueError("Degenerate xyaxes")
        x = x / np.linalg.norm(x)
        y = y - x * (x @ y)
        if np.linalg.norm(y) == 0:
            raise ValueError("Degenerate xyaxes")
        y = y / np.linalg.norm(y)
        return np.column_stack((x, y, np.cross(x, y)))
    if key == "euler":
        result = np.eye(3)
        for axis, theta in zip(sequence, a * angle):
            unit = np.eye(3)["xyz".index(axis.lower())]
            cross = np.array([[0., -unit[2], unit[1]], [unit[2], 0., -unit[0]], [-unit[1], unit[0], 0.]])
            r = np.eye(3) + math.sin(theta)*cross + (1-math.cos(theta))*(cross @ cross)
            result = result @ r if axis.islower() else r @ result
        return result
    if key == "zaxis":
        if np.linalg.norm(a) == 0:
            raise ValueError("Degenerate zaxis")
        z = a / np.linalg.norm(a)
        axis = np.cross([0., 0., 1.], z)
        theta = math.acos(float(np.clip(z[2], -1., 1.)))
        if np.linalg.norm(axis) < 1e-12:
            return np.eye(3) if z[2] > 0 else np.diag([1., -1., -1.])
    else:
        axis, theta = a[:3], a[3] * angle
    if np.linalg.norm(axis) == 0:
        raise ValueError("Degenerate rotation axis")
    x, y, z = axis / np.linalg.norm(axis)
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + math.sin(theta)*cross + (1-math.cos(theta))*(cross @ cross)


def _xml_geometry(xml):
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml:
        raise ValueError("Require standalone XML")
    root = ET.fromstring(xml)
    if root.tag != "mujoco" or any(e.tag in ("include", "attach", "model", "plugin", "extension", "replicate", "composite")
                                  or "}" in e.tag or "file" in e.attrib for e in root.iter()):
        raise ValueError("Require standalone explicit XML geometry")
    compiler = root.find("compiler")
    attrs = {} if compiler is None else compiler.attrib
    if attrs.get("coordinate", "local") != "local" or attrs.get("angle", "degree") not in ("degree", "radian"):
        raise ValueError("Unsupported XML compiler coordinates/angle")
    sequence = attrs.get("eulerseq", "xyz")
    if len(sequence) != 3 or any(c.lower() not in "xyz" for c in sequence):
        raise ValueError("Invalid eulerseq")
    angle = math.pi / 180 if attrs.get("angle", "degree") == "degree" else 1.
    pose_keys = {"pos", "quat", "euler", "axisangle", "xyaxes", "zaxis", "fromto", "size", "type"}
    if any(pose_keys.intersection(e.attrib) for d in root.findall("default") for e in d.iter("geom")):
        raise ValueError("Inherited XML geometry is not supported by pure preflight")
    geoms, bodies = [], {}

    def walk(parent, transform, moving=False):
        for e in parent:
            if e.tag not in ("body", "frame", "geom"):
                continue
            local = np.eye(4)
            local[:3, :3] = _rotation(e, angle, sequence)
            local[:3, 3] = _array(_numbers(e.get("pos", "0 0 0")), (3,), "XML position")
            world = transform @ local
            dynamic = moving or e.find("joint") is not None or e.find("freejoint") is not None
            if e.tag == "geom":
                if not moving:
                    geoms.append((e, world))
            else:
                name = e.get("name")
                if name:
                    if name in bodies:
                        raise ValueError("Duplicate XML body/frame name")
                    bodies[name] = world
                walk(e, world, dynamic)

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Missing XML worldbody")
    walk(worldbody, np.eye(4))
    return geoms, bodies


def scene_from_bank(bank):
    scene = bank.get("scene", bank.get("fixture_metadata", {}).get("scene"))
    if not isinstance(scene, dict) or not scene.get("walls") or scene.get("scale", 1.) != 1.:
        raise ValueError("Require bank scene with metre-scale walls")
    for other in (bank.get("scene"), bank.get("fixture_metadata", {}).get("scene"), bank.get("layout", {}).get("scene")):
        if other is not None and other != scene:
            raise ValueError("Bank scene sources disagree")
    return scene


def wall_surfaces_from_scene(bank, model_xml):
    """Serialize and validate scene walls against exact static XML oriented boxes."""
    scene = scene_from_bank(bank)
    geoms, bodies = _xml_geometry(model_xml)
    if "climber_root" not in bodies:
        raise ValueError("Missing XML source character climber_root")
    source = bodies["climber_root"][:3, 3]
    result, used = [], set()
    for wall in scene["walls"]:
        center = _array(wall["center"], (3,), "scene wall center")
        half = _array(wall["size"], (3,), "scene wall half-size")
        normal = _array(wall["normal"], (3,), "scene wall normal")
        if np.any(half <= 0) or not math.isclose(float(normal @ normal), 1., abs_tol=TOL):
            raise ValueError("Invalid scene wall extents/normal")
        matches = []
        for geom, transform in geoms:
            if geom.get("type") != "box" or "fromto" in geom.attrib:
                continue
            size = _numbers(geom.get("size", ""))
            if (size.shape == (3,) and np.allclose(size, half, atol=TOL, rtol=0)
                    and np.allclose(transform[:3, 3], center, atol=TOL, rtol=0)
                    and ("geom_name" not in wall or geom.get("name") == wall["geom_name"])):
                matches.append((geom, transform, size))
        if len(matches) != 1:
            raise ValueError("Require one exact static XML box for scene wall " + wall["id"])
        geom, transform, size = matches[0]
        name = geom.get("name")
        if not name or name in used:
            raise ValueError("Wall XML geometry must be uniquely named")
        used.add(name)
        local_normal = transform[:3, :3].T @ normal
        axis = int(np.argmax(np.abs(local_normal)))
        sign = 1 if local_normal[axis] > 0 else -1
        expected = transform[:3, axis] * sign
        if not np.allclose(normal, expected, atol=TOL, rtol=0):
            raise ValueError("Declared normal does not select an XML box face")
        point = transform[:3, 3] + expected * size[axis]
        clearance = float((source - point) @ expected)
        if clearance <= TOL:
            raise ValueError("Declared normal faces away from source character accessible side")
        result.append(dict(id=wall["id"], geom_name=name, center_world_m=transform[:3, 3].tolist(),
            half_size_m=size.tolist(), world_transform=transform.tolist(), normal_world=expected.tolist(),
            plane_point_world_m=point.tolist(), face_axis=axis, face_sign=sign,
            source_character_world_m=source.tolist(), source_plane_clearance_m=clearance,
            normal_provenance="bank.scene.walls.normal, verified against XML box face and climber_root side",
            box_provenance="standalone XML composed static body/frame/geom transforms; size is half-size",
            model_xml_sha256=hashlib.sha256(model_xml.encode()).hexdigest()))
    return result


def support_bounds_from_scene(bank, model_xml, region_ids):
    """Exact AABBs of named static target/support boxes, spheres or ellipsoids."""
    scene = scene_from_bank(bank)
    geoms, _ = _xml_geometry(model_xml)
    points = []
    for identity in region_ids:
        regions = [r for r in scene.get("contact_regions", []) if r["id"] == identity]
        if len(regions) != 1:
            raise ValueError("Missing unique target/support region")
        name = regions[0].get("geom_name", "geom_" + identity)
        matches = [(g, t) for g, t in geoms if g.get("name") == name]
        if len(matches) != 1:
            raise ValueError("Missing static target/support XML geom " + name)
        geom, transform = matches[0]
        shape = geom.get("type")
        size = _numbers(geom.get("size", ""))
        if "fromto" in geom.attrib or shape not in ("box", "sphere", "ellipsoid"):
            raise ValueError("Unsupported exact target/support geometry")
        size = _array(size, (1 if shape == "sphere" else 3,), "support half-size")
        if np.any(size <= 0):
            raise ValueError("Invalid support half-size")
        r = transform[:3, :3]
        extent = (np.repeat(size[0], 3) if shape == "sphere" else
                  np.abs(r) @ size if shape == "box" else np.sqrt((r*r) @ (size*size)))
        points.extend([transform[:3, 3] - extent, transform[:3, 3] + extent])
    if not points:
        raise ValueError("Require target/support bounds")
    return dict(minimum_world_m=np.min(points, axis=0).tolist(), maximum_world_m=np.max(points, axis=0).tolist())


def _surface(surface):
    transform = _array(surface["world_transform"], (4, 4), "wall world transform")
    r, center = transform[:3, :3], transform[:3, 3]
    half = _array(surface["half_size_m"], (3,), "wall half-size")
    normal = _array(surface["normal_world"], (3,), "wall normal")
    axis, sign = surface["face_axis"], surface["face_sign"]
    if (type(axis) is not int or axis not in range(3) or type(sign) is not int or sign not in (-1, 1)
            or np.any(half <= 0) or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-9, rtol=0) or not math.isclose(np.linalg.det(r), 1., abs_tol=1e-9)
            or not np.allclose(center, surface["center_world_m"], atol=TOL, rtol=0)
            or not np.allclose(normal, sign*r[:, axis], atol=TOL, rtol=0)
            or not np.allclose(surface["plane_point_world_m"], center + normal*half[axis], atol=TOL, rtol=0)):
        raise ValueError("Inconsistent serialized wall box/normal/selected face")
    source = _array(surface["source_character_world_m"], (3,), "wall source character")
    if (source - (center + normal*half[axis])) @ normal <= TOL:
        raise ValueError("Wall normal disagrees with source character side")
    return r, center, half, normal


def segment_box_intersection(eye, endpoint, surface):
    """Slab intersection of [eye, endpoint) with a world oriented box.

    An endpoint exactly on a face is allowed. A segment entering solid before
    the endpoint is occluded; no opacity, ray extension or infinite plane test.
    """
    eye = _array(eye, (3,), "ray eye")
    endpoint = _array(endpoint, (3,), "ray endpoint")
    enter, leave, hit = _segments(eye, endpoint[None], _surface(surface))
    return dict(enter_fraction=float(enter[0]), exit_fraction=float(leave[0])) if hit[0] else None


def _segments(eye, points, surface):
    r, center, half, _ = surface
    origin, delta = r.T @ (eye-center), (points-eye) @ r
    enter, leave = np.zeros(len(points)), np.ones(len(points))
    valid = np.ones(len(points), dtype=bool)
    for axis in range(3):
        parallel = np.abs(delta[:, axis]) < 1e-14
        valid &= ~parallel | (abs(origin[axis]) <= half[axis])
        denominator = np.where(parallel, 1., delta[:, axis])
        a, b = (-half[axis]-origin[axis])/denominator, (half[axis]-origin[axis])/denominator
        enter = np.maximum(enter, np.where(parallel, -np.inf, np.minimum(a, b)))
        leave = np.minimum(leave, np.where(parallel, np.inf, np.maximum(a, b)))
    return enter, leave, valid & (leave >= enter) & (enter < 1.-1e-9) & (leave > 0.)


def camera_for_view(bounds, wall_surfaces, landmarks, view="behind_climber"):
    """Return a JSON camera plus reconstructed-eye and wall-only LOS evidence.

    Behind uses the outward wall normal. Rear-oblique adds exactly 35 degrees
    along its tangent; side uses 75 degrees, not an edge-on wall plane. All stay
    on the accessible side. Side can overlap actor parts; LOS is wall-only.
    MuJoCo's forward convention is
    eye = lookat - distance*(cos(el)cos(az), cos(el)sin(az), sin(el)).
    Angles are derived from the chosen actual eye, never a sign-based azimuth.
    """
    if view not in ("behind_climber", "rear_oblique", "side") or not wall_surfaces:
        raise ValueError("Require behind_climber/rear_oblique/side and verified walls")
    lo = _array(bounds["minimum_world_m"], (3,), "bounds minimum")
    hi = _array(bounds["maximum_world_m"], (3,), "bounds maximum")
    fovy = bounds.get("vertical_fov_deg", 45.)
    if np.any(hi < lo) or type(fovy) not in (int, float) or not math.isfinite(fovy) or not 0 < fovy < 180:
        raise ValueError("Invalid shared bounds/FOV")
    surfaces = [_surface(s) for s in wall_surfaces]
    normal = surfaces[0][3]
    tangent = np.cross([0., 0., 1.], normal)
    if np.linalg.norm(tangent) < 1e-10:
        tangent = surfaces[0][0][:, (wall_surfaces[0]["face_axis"] + 1) % 3]
    tangent = tangent / np.linalg.norm(tangent)
    theta = math.radians({"behind_climber": 0., "rear_oblique": 35., "side": 75.}[view])
    outward = math.cos(theta)*normal + math.sin(theta)*tangent
    lookat = (lo + hi) / 2
    distance = max(.05, float(np.linalg.norm((hi-lo)/2))) * 1.12 / math.sin(math.radians(fovy/2))
    for s, (_, _, _, n) in zip(wall_surfaces, surfaces):
        projection = float(outward @ n)
        if projection <= 1e-10:
            raise ValueError("No common accessible camera side for selected walls")
        distance = max(distance, (.05 - float((lookat-np.asarray(s["plane_point_world_m"])) @ n))/projection)
    eye = lookat + distance*outward
    if not np.isfinite(eye).all() or not math.isfinite(distance):
        raise ValueError("Nonfinite derived camera geometry")
    forward = (lookat-eye) / distance
    azimuth = math.degrees(math.atan2(forward[1], forward[0])) % 360
    elevation = math.degrees(math.asin(float(np.clip(forward[2], -1., 1.))))
    az, el = math.radians(azimuth), math.radians(elevation)
    reconstructed = np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
    reconstructed_eye = lookat-distance*reconstructed
    clearances = []
    for s, (r, center, half, n) in zip(wall_surfaces, surfaces):
        clearance = float((reconstructed_eye-np.asarray(s["plane_point_world_m"])) @ n)
        in_solid = bool(np.all(np.abs(r.T @ (reconstructed_eye-center)) <= half))
        if clearance <= 0 or in_solid:
            raise ValueError("Camera eye must be outside wall solid with positive plane clearance")
        clearances.append(dict(wall_id=s["id"], plane_clearance_m=clearance, eye_in_solid=in_solid))
    checks, count = {}, None
    for name in LANDMARKS:
        points = np.asarray(landmarks[name])
        if points.ndim < 1 or points.shape[-1] != 3 or points.dtype.kind not in "fiu" or not np.isfinite(points).all():
            raise ValueError("Invalid landmark " + name)
        points = points.reshape(-1, 3)
        if not len(points) or count is not None and len(points) != count:
            raise ValueError("Landmark sample counts differ or are empty")
        count = len(points)
        hits = []
        for s, values in zip(wall_surfaces, surfaces):
            enter, leave, hit = _segments(reconstructed_eye, points, values)
            hits.extend(dict(sample_index=int(index), wall_id=s["id"], enter_fraction=float(enter[index]),
                exit_fraction=float(leave[index])) for index in np.flatnonzero(hit))
        checks[name] = dict(ray_count=count, all_clear=not hits, intersections=hits)
    return dict(view=view, minimum_world_m=lo.tolist(), maximum_world_m=hi.tolist(),
        lookat_world_m=lookat.tolist(), distance_m=float(distance), azimuth_deg=azimuth, elevation_deg=elevation,
        eye_world_m=eye.tolist(), reconstructed_eye_world_m=reconstructed_eye.tolist(),
        reconstructed_forward_world=reconstructed.tolist(), outward_normal_world=normal.tolist(),
        tangent_world=tangent.tolist(), oblique_angle_deg=math.degrees(theta), vertical_fov_deg=fovy,
        wallclearance=min(c["plane_clearance_m"] for c in clearances), wall_clearances=clearances,
        eye_outside_all_wall_solids=True, normal_provenance=[s["normal_provenance"] for s in wall_surfaces],
        eye_provenance="shared bounds center + distance * outward normal/tangent; angles derived eye-to-lookat",
        ray_checks=dict(validated=True, scope="wall-only oriented-box segments; not actor/hold/pixel visibility",
            all_clear=all(c["all_clear"] for c in checks.values()), landmarks=checks),
        wall_display="unchanged; no opacity edits", fixed_over_entire_recording=True,
        framing_margin_factor=1.12, pixel_visibility_verified=False)
