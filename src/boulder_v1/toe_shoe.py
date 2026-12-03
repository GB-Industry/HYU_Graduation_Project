"""Opt-in toe collision geometry for diagnostic copies of builder MJCF."""

import xml.etree.ElementTree as ET


TOE_SHOE_GEOMS = ("left_toe_shoe_geom", "right_toe_shoe_geom")


def toe_shoe_xml(xml: str) -> str:
    """Replace collision on both builder foot boxes with one convex mesh each.

    Only the direct ``{left,right}_foot_geom`` boxes on ``{left,right}_foot``
    are replaced for collision. They remain as hidden, noncolliding inertia
    and frame references. Filter contacts by ``{left,right}_toe_shoe_geom``;
    measure points in the retained box frame (+Y toe, +X left medial, -X
    right medial, -Z bottom). MuJoCo recenters/rotates compiled meshes, so
    their geom poses and sizes are not anatomical box frames/half extents.

    Margins and gaps are retained. The current C layouts compile with both
    zero, so Warp 3.14's nonzero box/mesh margin restriction with multicontact
    does not require an MJCF change. Some other mesh pairs have only one
    contact; neither this transform nor Native results establish Warp parity
    or qualify box-specific clearance and admission routines for meshes.
    """
    root = ET.fromstring(xml, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    if root.tag != "mujoco":
        raise ValueError("Expected builder MJCF")
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    # Left outline in mm, CCW from the heel. The +X (medial) toe extends
    # farther sideways than the lateral toe; the right shoe reflects X.
    outline = ((-34, -95), (34, -95), (40, 15), (32, 60),
               (22, 95), (-6, 95), (-24, 60), (-40, 15))
    n = len(outline)
    faces = []
    # Triangulate the flat sole, bevel and top with outward winding.
    for ring in ((7, 6, 3, 2, 1, 0), (6, 5, 4, 3), tuple(range(n, 2 * n))):
        faces.extend((ring[0], a, b) for a, b in zip(ring[1:], ring[2:]))
    for a in range(n):
        b = (a + 1) % n
        faces.extend(((a, b, b + n), (a, b + n, a + n)))

    collision_geoms = {}
    for (side, sign), geom_name in zip((("left", 1), ("right", -1)), TOE_SHOE_GEOMS):
        body = root.find(f"./worldbody//body[@name='{side}_foot']")
        box_name = f"{side}_foot_geom"
        box = None if body is None else body.find(f"geom[@name='{box_name}']")
        if (box is None or box.get("type") != "box" or box.get("fromto") is not None
                or tuple(map(float, box.get("size", "").split())) != (.040, .095, .018)):
            raise ValueError(f"Expected the builder's {box_name} box on {side}_foot")

        mesh_name = f"{side}_toe_shoe_mesh"
        if (asset.find(f"mesh[@name='{mesh_name}']") is not None
                or root.find(f".//geom[@name='{geom_name}']") is not None):
            raise ValueError(f"Toe shoe name already in use for {side}_foot")

        # The flat sole keeps the old -18 mm plane; the last 35 mm rise
        # 12 mm to the nose. All triangles bound one closed convex solid.
        bottom = [(sign * x, y, -6 if y == 95 else -18) for x, y in outline]
        top = [(sign * x, y, 18) for x, y in outline]
        ET.SubElement(asset, "mesh", name=mesh_name,
                      vertex=" ".join(f"{v / 1000:g}" for point in bottom + top for v in point),
                      face=" ".join(str(i) for face in faces for i in (face if sign == 1 else face[::-1])))

        attrs = dict(box.attrib, name=geom_name, type="mesh", mesh=mesh_name, mass="0")
        del attrs["size"]
        ET.SubElement(body, "geom", attrs)
        box.attrib.update(contype="0", conaffinity="0", rgba="0 0 0 0")
        collision_geoms[box_name] = geom_name

    # Explicit pairs bypass geom collision masks; move them, do not copy them.
    for pair in root.findall("./contact/pair"):
        for key in ("geom1", "geom2"):
            if pair.get(key) in collision_geoms:
                pair.set(key, collision_geoms[pair.get(key)])
    return ET.tostring(root, encoding="unicode")
