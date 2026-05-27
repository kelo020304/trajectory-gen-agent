"""Small trajectory SDK for LLM-authored `generate_traj.py` programs."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import List


@dataclass
class Camera:
    """Single camera view in a z-up right-handed world."""

    position: List[float]
    lookat: List[float]
    fov: float = 90.0
    up: List[float] | None = None

    def to_dict(self) -> dict:
        return {
            "position": [float(value) for value in self.position],
            "lookat": [float(value) for value in self.lookat],
            "up": [float(value) for value in (self.up or [0.0, 0.0, 1.0])],
            "fov": float(self.fov),
        }


class Trajectory:
    """Trajectory built from a sequence of camera views."""

    def __init__(self) -> None:
        self.cameras: List[Camera] = []

    def add(self, position, lookat, fov: float = 90.0):
        """Append one camera view."""
        self.cameras.append(Camera(_vec3(position, "position"), _vec3(lookat, "lookat"), float(fov)))

    def add_orbit(self, center, radius: float, height: float, n_views: int, lookat=None):
        """Append evenly spaced orbit views around `center` at a fixed z height."""
        if int(n_views) <= 0:
            raise ValueError("n_views must be positive")
        center_xy = [float(center[0]), float(center[1])]
        target = _vec3(lookat, "lookat") if lookat is not None else [center_xy[0], center_xy[1], float(height)]
        for idx in range(int(n_views)):
            angle = 2.0 * math.pi * idx / int(n_views)
            self.add(
                [
                    center_xy[0] + float(radius) * math.cos(angle),
                    center_xy[1] + float(radius) * math.sin(angle),
                    float(height),
                ],
                target,
            )

    def add_room_coverage(self, scene, n_views: int = 10, height: float | None = None, lookat_height: float | None = None):
        """Append room-coverage views from the room interior boundary.

        Unlike `add_orbit`, each camera looks at a different room sector so the
        trajectory covers walls, corners, tables, screens, and side objects
        instead of collapsing onto one central object.
        """
        count = int(n_views)
        if count <= 0:
            raise ValueError("n_views must be positive")
        min_x, min_y, min_z = [float(value) for value in scene.aabb_min]
        max_x, max_y, max_z = [float(value) for value in scene.aabb_max]
        span_x = max(max_x - min_x, 0.1)
        span_y = max(max_y - min_y, 0.1)
        inset = max(0.15, min(span_x, span_y) * 0.12)
        cam_z = float(height) if height is not None else min(float(scene.floor_z) + 1.6, max_z - 0.25)
        if cam_z < float(scene.floor_z) + 0.8:
            cam_z = float(scene.floor_z) + 0.8
        target_z = float(lookat_height) if lookat_height is not None else min(float(scene.floor_z) + 1.2, max_z - 0.35)
        cameras_xy = _room_boundary_points(min_x, min_y, max_x, max_y, inset, count)
        lookats_xy = _coverage_targets(min_x, min_y, max_x, max_y, count)
        for idx in range(count):
            self.add(
                [cameras_xy[idx][0], cameras_xy[idx][1], cam_z],
                [lookats_xy[idx][0], lookats_xy[idx][1], target_z],
            )

    def to_pose_list(self) -> list[dict]:
        """Return JSON-serializable poses."""
        return [camera.to_dict() for camera in self.cameras]


@dataclass(frozen=True)
class Scene:
    """Scene metadata available to trajectory programs."""

    aabb_min: List[float]
    aabb_max: List[float]
    center: List[float]
    floor_z: float

    @classmethod
    def load(cls, path):
        """Load scene metadata from `aabb.json`, a webv3 scene dir, or a webv3 job root."""
        source = Path(path)
        if source.name == "aabb.json":
            aabb_path = source
            scene_dir = source.parent
        else:
            scene_dir = _resolve_scene_dir(source)
            aabb_path = scene_dir / "aabb.json"
        if aabb_path.is_file():
            payload = json.loads(aabb_path.read_text(encoding="utf-8"))
            aabb_min = [float(value) for value in payload["min"]]
            aabb_max = [float(value) for value in payload["max"]]
        else:
            aabb_min, aabb_max = _aabb_from_scene_point_cloud(scene_dir)
        floor_path = scene_dir / "floor_height.txt"
        floor_z = float(floor_path.read_text(encoding="utf-8").strip()) if floor_path.is_file() else float(aabb_min[2])
        center = [(aabb_min[idx] + aabb_max[idx]) / 2.0 for idx in range(3)]
        return cls(aabb_min=aabb_min, aabb_max=aabb_max, center=center, floor_z=floor_z)


def _vec3(value, name: str) -> list[float]:
    raw = list(value or [])
    if len(raw) != 3:
        raise ValueError(f"{name} must contain three numbers")
    return [float(item) for item in raw]


def _room_boundary_points(min_x: float, min_y: float, max_x: float, max_y: float, inset: float, count: int) -> list[tuple[float, float]]:
    left = min_x + inset
    right = max_x - inset
    bottom = min_y + inset
    top = max_y - inset
    pattern = [
        (left, bottom),
        ((min_x + max_x) / 2.0, bottom),
        (right, bottom),
        (right, (min_y + max_y) / 2.0),
        (right, top),
        ((min_x + max_x) / 2.0, top),
        (left, top),
        (left, (min_y + max_y) / 2.0),
        (left + (right - left) * 0.25, bottom),
        (right - (right - left) * 0.25, top),
        (right, bottom + (top - bottom) * 0.25),
        (left, top - (top - bottom) * 0.25),
    ]
    return [pattern[idx % len(pattern)] for idx in range(count)]


def _coverage_targets(min_x: float, min_y: float, max_x: float, max_y: float, count: int) -> list[tuple[float, float]]:
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    qx1 = min_x + (max_x - min_x) * 0.30
    qx2 = min_x + (max_x - min_x) * 0.70
    qy1 = min_y + (max_y - min_y) * 0.30
    qy2 = min_y + (max_y - min_y) * 0.70
    pattern = [
        (qx2, qy2),
        (cx, qy2),
        (qx1, qy2),
        (qx1, cy),
        (qx1, qy1),
        (cx, qy1),
        (qx2, qy1),
        (qx2, cy),
        (cx, cy),
        (cx, cy),
        (qx1, qy2),
        (qx2, qy1),
    ]
    return [pattern[idx % len(pattern)] for idx in range(count)]


def _resolve_scene_dir(source: Path) -> Path:
    if (source / "reconstruction").is_dir() or (source / "aabb.json").is_file():
        return source
    if (source / "scene").is_dir():
        return source / "scene"
    return source


def _aabb_from_scene_point_cloud(scene_dir: Path) -> tuple[list[float], list[float]]:
    candidates = [
        scene_dir / "reconstruction" / "combined_pcd.ply",
        scene_dir / "reconstruction" / "snap_click_input.ply",
        scene_dir / "reconstruction" / "snap_input.ply",
        scene_dir / "reconstruction" / "raw_gs_splat.ply",
    ]
    for path in candidates:
        if path.is_file():
            return _aabb_from_ply(path)
    raise FileNotFoundError(
        f"could not find aabb.json or a reconstruction point cloud under {scene_dir}; "
        "expected reconstruction/combined_pcd.ply or raw_gs_splat.ply"
    )


def _aabb_from_ply(path: Path) -> tuple[list[float], list[float]]:
    data = path.read_bytes()
    header_end = data.find(b"end_header")
    if header_end < 0:
        raise ValueError(f"PLY header missing end_header: {path}")
    header_end = data.find(b"\n", header_end) + 1
    if header_end <= 0:
        raise ValueError(f"PLY header truncated: {path}")
    header = data[:header_end].decode("ascii", errors="replace").splitlines()
    fmt = None
    vertex_count = None
    property_names: list[str] = []
    property_types: list[str] = []
    in_vertex = False
    for line in header:
        parts = line.strip().split()
        if not parts:
            continue
        if parts[:2] == ["format", "ascii"]:
            fmt = "ascii"
        elif parts[:2] == ["format", "binary_little_endian"]:
            fmt = "binary_little_endian"
        elif parts[:2] == ["element", "vertex"]:
            vertex_count = int(parts[2])
            in_vertex = True
        elif parts[0] == "element" and parts[1] != "vertex":
            in_vertex = False
        elif in_vertex and parts[0] == "property" and parts[1] != "list":
            property_types.append(parts[1])
            property_names.append(parts[-1])
    if fmt not in {"ascii", "binary_little_endian"}:
        raise ValueError(f"unsupported PLY format for AABB: {path}")
    if vertex_count is None:
        raise ValueError(f"PLY vertex count missing: {path}")
    if not {"x", "y", "z"}.issubset(property_names):
        raise ValueError(f"PLY vertex x/y/z missing: {path}")
    x_idx, y_idx, z_idx = (property_names.index(axis) for axis in ("x", "y", "z"))
    mins = [float("inf"), float("inf"), float("inf")]
    maxs = [float("-inf"), float("-inf"), float("-inf")]
    if fmt == "ascii":
        for line in data[header_end:].decode("utf-8", errors="replace").splitlines()[:vertex_count]:
            values = line.strip().split()
            if len(values) <= max(x_idx, y_idx, z_idx):
                continue
            xyz = [float(values[x_idx]), float(values[y_idx]), float(values[z_idx])]
            _update_bounds(mins, maxs, xyz)
    else:
        row_format = "<" + "".join(_PLY_STRUCT_TYPES[prop_type] for prop_type in property_types)
        row_size = struct.calcsize(row_format)
        offset = header_end
        for _ in range(vertex_count):
            values = struct.unpack_from(row_format, data, offset)
            offset += row_size
            _update_bounds(mins, maxs, [float(values[x_idx]), float(values[y_idx]), float(values[z_idx])])
    if not all(math.isfinite(value) for value in mins + maxs):
        raise ValueError(f"could not derive finite AABB from {path}")
    return mins, maxs


def _update_bounds(mins: list[float], maxs: list[float], xyz: list[float]) -> None:
    for idx, value in enumerate(xyz):
        mins[idx] = min(mins[idx], value)
        maxs[idx] = max(maxs[idx], value)


_PLY_STRUCT_TYPES = {
    "char": "b",
    "uchar": "B",
    "int8": "b",
    "uint8": "B",
    "short": "h",
    "ushort": "H",
    "int16": "h",
    "uint16": "H",
    "int": "i",
    "uint": "I",
    "int32": "i",
    "uint32": "I",
    "float": "f",
    "float32": "f",
    "double": "d",
    "float64": "d",
}
