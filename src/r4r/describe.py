"""The robot description r4r publishes (docs/output-spec.md): a URDF written from the compiled
kinematic tree (`r4r.rago.robot.Robot`), so its forward kinematics is exactly r4r's.

MuJoCo's body model maps onto URDF joints one to one. A body `b` with parent `p`, offset `P_b`
and joints `j` (anchor `a`, unit axis `u`, reference `r`, in order) is

    W_b = W_p · P_b · Π_j M_j(q_j − r_j)
    hinge: M(θ) = T(a) · R(u, θ) · T(−a)      slide: M(d) = T(u d)

so each hinge becomes a revolute joint with origin `T_prev · T(a) · R(u, −r)` and the next joint
(or a fixed joint to `b`) starts from `T(−a)`; a slide becomes a prismatic joint with origin
`T_prev · T(−u r)`. Intermediate links (`<body>__<joint>`) appear only where an anchor or a
second joint needs them. Joint values are MuJoCo's `qpos`: the URDF joint value is the same
number. Couplings become `<mimic>`.

Floating bases (`bases`: a body whose pose is given per frame) hang from `world` by a
`floating` joint; the floating chain that drove a handheld device in r4r's description (its six
recorded-pose joints, `priors.floating`) is dropped, since the device's pose is the base.

Visuals: a URDF source's own `<visual>` elements per link (link frames are MuJoCo body
frames); an MJCF source's geoms (meshes, boxes, spheres, cylinders, capsules as cylinders).
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco

    from r4r.rago.robot import Robot

WORLD = "world"


def _rpy(rotation: np.ndarray) -> tuple[float, float, float]:
    """URDF roll, pitch, yaw of `R = Rz(yaw) Ry(pitch) Rx(roll)`.

    Yaw and pitch first, then roll from what they leave (`Ry(−pitch) Rz(−yaw) R = Rx(roll)`):
    at pitch ±90° (gimbal lock, e.g. AgiBot G1's arm joint 3) yaw is set to 0 and roll takes
    the whole turn, instead of two angles from rounding noise that disagree."""

    from r4r.replay import rpy_matrix

    cos_pitch = math.hypot(rotation[0, 0], rotation[1, 0])
    pitch = math.atan2(-rotation[2, 0], cos_pitch)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0]) if cos_pitch > 1e-9 else 0.0
    rest = rpy_matrix(0.0, pitch, yaw).T @ rotation
    roll = math.atan2(rest[2, 1], rest[2, 2])
    return roll, pitch, yaw


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """4×4 rotation about the unit `axis` by `angle` (Rodrigues)."""

    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    out = np.eye(4)
    out[:3, :3] = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)
    return out


def _translation(vector: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, 3] = vector
    return out


def _origin(parent: ET.Element, pose: np.ndarray) -> None:
    roll, pitch, yaw = _rpy(pose[:3, :3])
    ET.SubElement(
        parent,
        "origin",
        xyz=" ".join(repr(float(v)) for v in pose[:3, 3]),
        rpy=f"{roll!r} {pitch!r} {yaw!r}",
    )


def _quat_matrix(wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = wxyz / np.linalg.norm(wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _pose(pos: np.ndarray, wxyz: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = _quat_matrix(np.asarray(wxyz, dtype=np.float64))
    out[:3, 3] = pos
    return out


class Assets:
    """Mesh files the URDF references: source path → content-addressed name under `assets/`.

    Content hashing makes asset filenames independent of group export order and prevents
    partial/incremental URDF exports from aliasing different meshes with the same basename
    (e.g. YAM crank_4310/gripper.stl vs linear_4310/gripper.stl)."""

    def __init__(self) -> None:
        self.files: dict[Path, str] = {}
        self._by_name: dict[str, bytes] = {}

    def add(self, source: Path) -> str:
        source = source.resolve()
        if source not in self.files:
            data = source.read_bytes()
            digest = hashlib.sha256(data).hexdigest()[:8]
            name = f"{source.stem}-{digest}{source.suffix}"
            if (prev := self._by_name.get(name)) is not None and prev != data:
                name = f"{source.stem}-{hashlib.sha256(data).hexdigest()[:16]}{source.suffix}"
            self._by_name[name] = data
            self.files[source] = name
        return f"assets/{self.files[source]}"


def _mesh_path(raw: str, directory: Path) -> Path | None:
    """A source URDF's mesh `filename` resolved on disk (absolute, relative, `package://`)."""

    if raw.startswith("package://"):
        raw = raw.removeprefix("package://").partition("/")[2]
    for candidate in (Path(raw), directory / raw, directory / Path(raw).name):
        if candidate.is_file():
            return candidate
    return None


def _urdf_visuals(source: Path, assets: Assets) -> dict[str, list[ET.Element]]:
    """Per link, a source URDF's `<visual>` elements with their meshes moved under `assets/`
    (a visual whose mesh is missing is left out; a link left with none shows its collision
    geometry, e.g. OBJ conversions of COLLADA visuals)."""

    # Comments dropped first: some hold `--`, which XML forbids and MuJoCo's parser accepts
    text = re.sub(r"<!--.*?-->", "", source.read_text(), flags=re.DOTALL)
    root = ET.fromstring(text)
    out: dict[str, list[ET.Element]] = {}
    for link in root.iter("link"):
        visuals = _copied(link.findall("visual"), source, assets)
        if not visuals:
            visuals = _copied(link.findall("collision"), source, assets)
            for visual in visuals:
                visual.tag = "visual"
        out[link.get("name", "")] = visuals
    return out


def _copied(elements: list[ET.Element], source: Path, assets: Assets) -> list[ET.Element]:
    """Copies of `elements` with their meshes moved under `assets/` (missing meshes dropped)."""

    visuals = []
    for element in elements:
        visual = copy.deepcopy(element)
        mesh = visual.find("geometry/mesh")
        if mesh is not None:
            found = _mesh_path(mesh.get("filename", ""), source.parent)
            if found is None:
                continue
            mesh.set("filename", assets.add(found))
        visuals.append(visual)
    return visuals


def _mjcf_visuals(
    model: mujoco.MjModel, meshdir: Path, assets: Assets
) -> dict[str, list[ET.Element]]:
    """Per body, an MJCF's geoms as URDF visuals (a mesh at its file's own frame: the compiler
    re-centres mesh vertices by `mesh_pos/mesh_quat`, so the file sits at `G · M⁻¹`)."""

    import mujoco

    paths = bytes(model.paths)
    out: dict[str, list[ET.Element]] = {}
    for g in range(model.ngeom):
        body = model.body(int(model.geom_bodyid[g])).name
        kind = int(model.geom_type[g])
        size = model.geom_size[g]
        pose = _pose(model.geom_pos[g], model.geom_quat[g])
        visual = ET.Element("visual")
        geometry = ET.Element("geometry")
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[g])
            start = int(model.mesh_pathadr[mesh])
            if start < 0:
                continue
            name = paths[start : paths.index(b"\0", start)].decode()
            path = Path(name) if Path(name).is_absolute() else meshdir / name
            if not path.is_file():
                continue
            pose = pose @ np.linalg.inv(_pose(model.mesh_pos[mesh], model.mesh_quat[mesh]))
            scale = " ".join(repr(float(v)) for v in model.mesh_scale[mesh])
            ET.SubElement(geometry, "mesh", filename=assets.add(path), scale=scale)
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            ET.SubElement(geometry, "box", size=" ".join(repr(float(2 * v)) for v in size))
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            ET.SubElement(geometry, "sphere", radius=repr(float(size[0])))
        elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            length = 2 * float(size[1])
            ET.SubElement(geometry, "cylinder", radius=repr(float(size[0])), length=repr(length))
        else:
            continue
        _origin(visual, pose)
        visual.append(geometry)
        material = ET.SubElement(visual, "material", name=f"geom{g}")
        ET.SubElement(material, "color", rgba=" ".join(repr(float(v)) for v in model.geom_rgba[g]))
        out.setdefault(body, []).append(visual)
    return out


def urdf(  # noqa: C901  (one pass over the tree; the cases are the module doc's)
    robot: Robot[int, int, int],
    name: str,
    source: Path,
    bases: dict[str, tuple[str, ...]],
    assets: Assets | None = None,
) -> tuple[str, dict[Path, str]]:
    """The URDF of `robot` (module doc) and its meshes (source file → name under `assets/`).

    `bases`: floating base body → the joints of the floating chain that drove it (dropped,
    with every body that held only those joints)."""

    from r4r.rago.robot import HINGE, compile_model

    assets = assets or Assets()  # shared by the descriptions of one dataset
    model = compile_model(source)
    if source.suffix.lower() == ".urdf":
        visuals = _urdf_visuals(source, assets)
    else:
        visuals = _mjcf_visuals(model, source.parent, assets)
    chain = {j for joints in bases.values() for j in joints}
    held = {robot.joint_body[i] for i, j in enumerate(robot.joint_names) if j in chain}
    dropped = {b for b in held if robot.body_names[b] not in bases}
    names = list(robot.body_names)
    names[0] = WORLD
    assert len(set(names)) == len(names), "body names must be unique (and none `world`)"

    root = ET.Element("robot", name=name)
    root.append(ET.Comment(" Written by r4r from its compiled description: docs/output-spec.md "))
    joint_of = {robot.joint_qpos[i]: j for i, j in enumerate(robot.joint_names)}
    mimic = {joint_of[t]: (joint_of[s], offset, gain) for t, s, offset, gain in robot.coupling}

    def link(name: str) -> None:
        element = ET.SubElement(root, "link", name=name)
        for visual in visuals.get(name, []):
            element.append(visual)

    def joint(kind: str, jname: str, parent: str, child: str, pose: np.ndarray) -> ET.Element:
        element = ET.SubElement(root, "joint", name=jname, type=kind)
        _origin(element, pose)
        ET.SubElement(element, "parent", link=parent)
        ET.SubElement(element, "child", link=child)
        return element

    link(WORLD)
    offsets = robot.parent_from_body.double().cpu().numpy()
    axes = robot.joint_axis.double().cpu().numpy()
    anchors = robot.joint_anchor.double().cpu().numpy()
    references = robot.joint_reference.double().cpu().numpy()
    for b in range(1, len(names)):
        if b in dropped:
            continue
        body = names[b]
        link(body)
        if body in bases:
            joint("floating", f"{body}__floating", WORLD, body, np.eye(4))
            assert not [
                j
                for i, j in enumerate(robot.joint_names)
                if robot.joint_body[i] == b and j not in chain
            ], f"{body}: a floating base with joints of its own"
            continue
        parent = names[robot.body_parent[b]]
        assert robot.body_parent[b] not in dropped, f"{body}: under a dropped floating chain"
        joints = [i for i, j in enumerate(robot.joint_body) if j == b]
        start = offsets[b]
        for k, i in enumerate(joints):
            last = k == len(joints) - 1
            axis, anchor, reference = axes[i], anchors[i], float(references[i])
            jname = robot.joint_names[i]
            limit = robot.joint_limits[i] if i < len(robot.joint_limits) else None
            if robot.joint_kind[i] == HINGE:
                pose = start @ _translation(anchor) @ _axis_angle(axis, -reference)
                after = _translation(-anchor)
                kind = "revolute" if limit is not None else "continuous"
            else:
                pose = start @ _translation(-axis * reference)
                after = np.eye(4)
                kind = "prismatic"
            direct = last and np.allclose(after, np.eye(4), atol=0, rtol=0)
            child = body if direct else f"{body}__{jname}"
            if not direct:
                link(child)
            element = joint(kind, jname, parent, child, pose)
            ET.SubElement(element, "axis", xyz=" ".join(repr(float(v)) for v in axis))
            if kind == "revolute" and limit is not None:
                ET.SubElement(
                    element,
                    "limit",
                    lower=repr(limit[0]),
                    upper=repr(limit[1]),
                    effort="0",
                    velocity="0",
                )
            elif kind == "prismatic":
                lo, hi = limit if limit is not None else (-1e3, 1e3)
                ET.SubElement(
                    element,
                    "limit",
                    lower=repr(lo),
                    upper=repr(hi),
                    effort="0",
                    velocity="0",
                )
            if robot.joint_names[i] in mimic:
                source_joint, offset, gain = mimic[robot.joint_names[i]]
                ET.SubElement(
                    element, "mimic", joint=source_joint, multiplier=repr(gain), offset=repr(offset)
                )
            parent, start = child, after
        if not joints or parent != body:
            joint("fixed", f"{body}__fixed", parent, body, start)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n", assets.files


def origin_vector(pose: np.ndarray) -> list[float]:
    """A 4×4 transform as `[x, y, z, qx, qy, qz, qw]` (`qw ≥ 0`), float64."""

    from r4r.replay import pose_vector

    return [float(v) for v in pose_vector(pose)]


def joint_origin(
    robot: Robot[int, int, int], body: int, parent_from_body: np.ndarray
) -> np.ndarray:
    """The origin of the first URDF joint into `body` (module doc) for a corrected offset
    `parent_from_body`: a per-episode override of that joint's `<origin>`."""

    from r4r.rago.robot import HINGE

    joints = [i for i, j in enumerate(robot.joint_body) if j == body]
    if not joints:
        return parent_from_body
    i = joints[0]
    axis = robot.joint_axis[i].double().cpu().numpy()
    reference = float(robot.joint_reference[i])
    if robot.joint_kind[i] == HINGE:
        anchor = robot.joint_anchor[i].double().cpu().numpy()
        return parent_from_body @ _translation(anchor) @ _axis_angle(axis, -reference)
    return parent_from_body @ _translation(-axis * reference)


def first_joint_name(robot: Robot[int, int, int], body: int) -> str:
    """The URDF joint whose origin places `body` (its first joint, else its fixed joint)."""

    joints = [i for i, j in enumerate(robot.joint_body) if j == body]
    return robot.joint_names[joints[0]] if joints else f"{robot.body_names[body]}__fixed"
