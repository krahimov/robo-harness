"""Names for the numbers in a recording: which joint each `qpos` entry is, and which body each geom belongs to.

A recorded frame stores `qpos` as a bare vector and most code-native geoms as `geom_<id>`. The MJCF saved with the
same recording says what they are. This module reads that XML as text. It never compiles it, so a recording's model
(which may have been written by a scene author) is not loaded into the server process, and no file it refers to is
opened. Only what MuJoCo's documented ordering fixes is derived; anything else is reported as unavailable.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

from fastapi import APIRouter

from studio import storage as db

router = APIRouter(prefix="/api")

QPOS_SIZE = {"free": 7, "ball": 4, "slide": 1, "hinge": 1}
# Elements that generate further bodies or joints when MuJoCo compiles them, so the text alone does not fix the ordering.
EXPANDING = {"include", "replicate", "composite", "flexcomp", "attach", "flex"}


class LayoutUnavailable(ValueError):
    """The saved XML does not determine the layout without compiling it."""


def _children(element: ET.Element):
    """Body-level children, looking through `<frame>` wrappers (which only offset their contents)."""
    for child in element:
        if child.tag == "frame":
            yield from _children(child)
        else:
            yield child


def _joint_defaults(root: ET.Element) -> dict[str, dict[str, str]]:
    table: dict[str, dict[str, str]] = {}

    def walk(node: ET.Element, inherited: dict[str, str], top: bool) -> None:
        merged = {**inherited}
        joint = node.find("joint")
        if joint is not None:
            merged.update(joint.attrib)
        table[node.get("class") or "main"] = merged
        if top:
            table["main"] = merged
        for child in node.findall("default"):
            walk(child, merged, False)

    for node in root.findall("default"):
        walk(node, table.get("main", {}), True)
    return table


def read_layout(xml: str) -> dict[str, Any]:
    """Joints in `qpos` order and geoms in id order, from MJCF text."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        raise LayoutUnavailable("The saved model is not readable XML.") from None
    found = {element.tag for element in root.iter()} & EXPANDING
    if found:
        raise LayoutUnavailable(f"The model uses <{sorted(found)[0]}>, which MuJoCo expands when it compiles the scene.")
    compiler: dict[str, str] = {}
    for element in root.findall("compiler"):
        compiler.update(element.attrib)
    degrees = compiler.get("angle", "degree") == "degree"
    auto_limits = compiler.get("autolimits", "true") == "true"
    defaults = _joint_defaults(root)
    joints: list[dict[str, Any]] = []
    geoms: list[dict[str, Any]] = []
    bodies = [0]
    address = [0]

    def add_joint(element: ET.Element, body: str, childclass: str | None) -> str:
        if element.tag == "freejoint":
            kind, attributes = "free", dict(element.attrib)
        else:
            attributes = {**defaults.get(element.get("class") or childclass or "main", defaults.get("main", {})), **element.attrib}
            kind = attributes.get("type", "hinge")
        if kind not in QPOS_SIZE:
            raise LayoutUnavailable(f"Unknown joint type {kind!r}.")
        limits = None
        limited = attributes.get("limited", "auto")
        if kind in {"hinge", "slide"} and attributes.get("range") and (limited == "true" or (limited == "auto" and auto_limits)):
            try:
                low, high = (float(value) for value in attributes["range"].split())
            except ValueError:
                low = high = 0.0
            if high > low:
                scale = math.pi / 180 if degrees and kind == "hinge" else 1.0
                limits = [round(low * scale, 6), round(high * scale, 6)]
        joints.append({
            "name": attributes.get("name") or f"joint_{len(joints)}",
            "type": kind,
            "unit": {"hinge": "rad", "slide": "m"}.get(kind),
            "qpos": address[0],
            "size": QPOS_SIZE[kind],
            "range": limits,
            "body": body,
        })
        address[0] += QPOS_SIZE[kind]
        return kind

    def add_geom(element: ET.Element, body: str, role: str) -> None:
        geoms.append({"id": len(geoms), "name": element.get("name"), "body": body, "role": role})

    def joint_kinds(element: ET.Element) -> set[str]:
        kinds: set[str] = set()
        for child in _children(element):
            if child.tag == "freejoint":
                kinds.add("free")
            elif child.tag == "joint":
                attributes = {**defaults.get(child.get("class") or "main", {}), **child.attrib}
                kinds.add("free" if attributes.get("type") == "free" else "jointed")
            elif child.tag == "body":
                kinds |= joint_kinds(child)
        return kinds

    def visit(element: ET.Element, childclass: str | None, role: str | None) -> None:
        bodies[0] += 1
        name = element.get("name") or f"body_{bodies[0] - 1}"
        childclass = element.get("childclass") or childclass
        if role is None:
            # A whole tree has one role: something that articulates is the robot or a mechanism (its fixed base
            # included), something that only floats is a movable object, and the rest is scenery.
            kinds = joint_kinds(element)
            role = "mechanism" if "jointed" in kinds else "object" if "free" in kinds else "static"
        for child in _children(element):
            if child.tag == "geom":
                add_geom(child, name, role)
            elif child.tag in {"joint", "freejoint"}:
                add_joint(child, name, childclass)
        for child in _children(element):
            if child.tag == "body":
                visit(child, childclass, role)

    worlds = root.findall("worldbody")
    if not worlds:
        raise LayoutUnavailable("The saved model has no worldbody.")
    bodies[0] = 1
    for world in worlds:
        for child in _children(world):
            if child.tag == "geom":
                add_geom(child, "world", "static")
    for world in worlds:
        for child in _children(world):
            if child.tag == "body":
                visit(child, world.get("childclass"), None)
    return {"joints": joints, "nq": address[0], "geoms": geoms, "bodies": bodies[0]}


def artifact_layout(artifact: dict[str, Any]) -> dict[str, Any]:
    """The layout of one recording, checked against the recording itself."""
    frames = artifact.get("frames") or []
    recorded = len(frames[0].get("qpos") or []) if frames else 0
    if not artifact.get("xml") or not recorded:
        return {"available": False, "reason": "This recording has no joint positions or no saved model."}
    try:
        layout = read_layout(artifact["xml"])
    except LayoutUnavailable as exc:
        return {"available": False, "reason": str(exc)}
    if layout["nq"] != recorded:
        return {"available": False, "reason": f"The saved model describes {layout['nq']} joint coordinates but the recording stores {recorded}."}
    # A recorded geom is named after its MJCF name, or `geom_<id>` when it has none.
    # Composed robots record one merged mesh per link instead, named `robot_<body>`.
    names = {f"robot_{geom['body']}": geom for geom in layout["geoms"]}
    names.update({geom["name"] or f"geom_{geom['id']}": geom for geom in layout["geoms"]})
    roles = {}
    for geom in frames[0].get("geoms") or []:
        match = names.get(geom["name"])
        if match is not None:
            roles[geom["name"]] = {"body": match["body"], "role": match["role"]}
    return {"available": True, "joints": layout["joints"], "nq": layout["nq"], "bodies": layout["bodies"], "geoms": roles}


@router.get("/artifacts/{id}/layout")
def layout(id: str):
    return artifact_layout(db.read_artifact(id))
