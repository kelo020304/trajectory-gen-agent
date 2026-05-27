"""Rendering adapters for trajectory agent feedback."""
from __future__ import annotations

from pathlib import Path
import math
import shutil
import struct


class DummyRenderer:
    """Deterministic image writer for tests and offline harness smoke."""

    def render(self, poses: list[dict], out_dir: Path) -> list[str]:
        from PIL import Image, ImageDraw

        out_dir.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []
        for idx, pose in enumerate(poses):
            path = out_dir / f"view_{idx}.png"
            image = Image.new("RGB", (320, 240), _color(idx))
            draw = ImageDraw.Draw(image)
            draw.text((12, 12), f"view {idx}", fill=(255, 255, 255))
            draw.text((12, 34), str([round(float(v), 2) for v in pose["position"]]), fill=(255, 255, 255))
            image.save(path)
            paths.append(str(path))
        return paths


class PointCloudRenderer:
    """Standalone point-cloud renderer for SDK smoke tests and LLM feedback.

    This renderer intentionally does not depend on the host repo's 3DGS stack.
    It projects `scene/reconstruction/combined_pcd.ply` into each generated
    camera and writes simple RGB previews that are good enough for trajectory
    debugging and GPT visual feedback.
    """

    def __init__(
        self,
        scene_path: Path,
        *,
        width: int = 640,
        height: int = 480,
        fx: float | None = None,
        fy: float | None = None,
    ):
        self.scene_path = Path(scene_path)
        self.width = int(width)
        self.height = int(height)
        self.fx = float(fx) if fx is not None else None
        self.fy = float(fy) if fy is not None else None

    def render(self, poses: list[dict], out_dir: Path) -> list[str]:
        from PIL import Image, ImageDraw

        out_dir.mkdir(parents=True, exist_ok=True)
        points = _load_point_cloud(self.scene_path)
        if not points:
            return DummyRenderer().render(poses, out_dir)
        paths: list[str] = []
        for idx, pose in enumerate(poses):
            image = Image.new("RGB", (self.width, self.height), (4, 7, 6))
            draw = ImageDraw.Draw(image)
            projected = _project_points_for_pose(points, pose, self.width, self.height, self.fx, self.fy)
            for u, v, _depth, color in projected:
                draw.point((u, v), fill=color)
                if self.width <= 320:
                    continue
                draw.point((u + 1, v), fill=color)
                draw.point((u, v + 1), fill=color)
            draw.text((10, 10), f"view {idx}", fill=(225, 245, 238))
            draw.text((10, 28), str([round(float(v), 2) for v in pose.get("position", [])]), fill=(170, 198, 188))
            path = out_dir / f"view_{idx}.png"
            image.save(path)
            paths.append(str(path))
        return paths


class GsplatRenderer:
    """Render trajectory-agent poses with the repo's gsplat 3DGS renderer."""

    def __init__(
        self,
        scene_path: Path,
        *,
        width: int = 1024,
        height: int = 768,
        fx: float = 1000.0,
        fy: float | None = None,
    ):
        self.scene_path = Path(scene_path)
        self.width = int(width)
        self.height = int(height)
        self.fx = float(fx)
        self.fy = float(fy if fy is not None else fx)

    def render(self, poses: list[dict], out_dir: Path) -> list[str]:
        from utils.synthetic_colmap.orbital_camera import _camera_looking_at_position
        from utils.synthetic_colmap.render_views import Intrinsics, render_views

        gs_path = _resolve_raw_gs_splat(self.scene_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        intrinsics = Intrinsics(
            width=self.width,
            height=self.height,
            fx=self.fx,
            fy=self.fy,
            cx=float(self.width) / 2.0,
            cy=float(self.height) / 2.0,
        )
        rendered_paths: list[str] = []
        for idx, pose in enumerate(poses):
            camera_pose = _camera_looking_at_position(
                target=tuple(float(value) for value in pose["lookat"]),
                camera_position=tuple(float(value) for value in pose["position"]),
            )
            names = render_views(
                gs_path=gs_path,
                poses=[camera_pose],
                intrinsics=intrinsics,
                out_dir=out_dir,
                name_prefix=f"view_{idx:04d}_tmp_",
            )
            if not names:
                continue
            source = out_dir / names[0]
            target = out_dir / f"view_{idx:04d}.jpg"
            if source != target:
                if target.exists():
                    target.unlink()
                shutil.move(str(source), str(target))
            rendered_paths.append(str(target))
        return rendered_paths


def _color(idx: int) -> tuple[int, int, int]:
    palette = [(41, 80, 120), (70, 110, 80), (110, 85, 45), (90, 65, 125)]
    return palette[idx % len(palette)]


def _resolve_raw_gs_splat(scene_path: Path) -> Path:
    source = Path(scene_path)
    candidates = [
        source / "reconstruction" / "raw_gs_splat.ply",
        source / "scene" / "reconstruction" / "raw_gs_splat.ply",
        source / "raw_gs_splat.ply",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"could not find raw_gs_splat.ply for real rendering under {source}; "
        "expected scene/reconstruction/raw_gs_splat.ply"
    )


def _load_point_cloud(scene_path: Path) -> list[tuple[float, float, float, tuple[int, int, int]]]:
    source = Path(scene_path)
    candidates = [
        source / "reconstruction" / "combined_pcd.ply",
        source / "scene" / "reconstruction" / "combined_pcd.ply",
        source / "combined_pcd.ply",
    ]
    for path in candidates:
        if path.is_file():
            return _read_ply_points(path)
    return []


def _read_ply_points(path: Path) -> list[tuple[float, float, float, tuple[int, int, int]]]:
    data = path.read_bytes()
    header_end = data.find(b"end_header")
    if header_end < 0:
        return []
    header_end = data.find(b"\n", header_end) + 1
    header = data[:header_end].decode("ascii", errors="replace").splitlines()
    fmt = None
    names: list[str] = []
    types: list[str] = []
    vertex_count = 0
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
            types.append(parts[1])
            names.append(parts[-1])
    if fmt not in {"ascii", "binary_little_endian"} or not {"x", "y", "z"}.issubset(names):
        return []
    xi, yi, zi = [names.index(axis) for axis in ("x", "y", "z")]
    ri = names.index("red") if "red" in names else None
    gi = names.index("green") if "green" in names else None
    bi = names.index("blue") if "blue" in names else None
    if fmt == "binary_little_endian":
        row_format = "<" + "".join(_PLY_STRUCT_TYPES.get(prop_type, "f") for prop_type in types)
        row_size = struct.calcsize(row_format)
        offset = header_end
        points = []
        for _ in range(vertex_count):
            if offset + row_size > len(data):
                break
            values = struct.unpack_from(row_format, data, offset)
            offset += row_size
            points.append(_point_from_values(values, xi, yi, zi, ri, gi, bi))
        return points
    points = []
    for line in data[header_end:].decode("utf-8", errors="replace").splitlines()[:vertex_count]:
        raw = line.split()
        if len(raw) <= max(xi, yi, zi):
            continue
        points.append(_point_from_values(raw, xi, yi, zi, ri, gi, bi))
    return points


def _point_from_values(values, xi: int, yi: int, zi: int, ri, gi, bi):
    color = (190, 214, 204)
    if ri is not None and gi is not None and bi is not None and len(values) > max(ri, gi, bi):
        color = (
            max(0, min(255, int(float(values[ri])))),
            max(0, min(255, int(float(values[gi])))),
            max(0, min(255, int(float(values[bi])))),
        )
    return (float(values[xi]), float(values[yi]), float(values[zi]), color)


def _project_points_for_pose(points, pose: dict, width: int, height: int, fx, fy):
    position = _vec3(pose.get("position"))
    lookat = _vec3(pose.get("lookat"))
    forward = _normalize([lookat[i] - position[i] for i in range(3)])
    if _norm(forward) <= 1e-9:
        return []
    world_up = [0.0, 0.0, 1.0]
    right = _normalize(_cross(forward, world_up))
    if _norm(right) <= 1e-9:
        right = [1.0, 0.0, 0.0]
    up = _normalize(_cross(right, forward))
    fov = math.radians(float(pose.get("fov", 70.0)))
    focal_x = float(fx) if fx is not None else (width * 0.5) / max(math.tan(fov * 0.5), 1e-6)
    focal_y = float(fy) if fy is not None else focal_x
    cx = width / 2.0
    cy = height / 2.0
    projected = []
    for x, y, z, color in points:
        rel = [x - position[0], y - position[1], z - position[2]]
        depth = _dot(rel, forward)
        if depth <= 1e-4:
            continue
        u = focal_x * _dot(rel, right) / depth + cx
        v = cy - focal_y * _dot(rel, up) / depth
        if 0 <= u < width and 0 <= v < height:
            projected.append((int(round(u)), int(round(v)), depth, color))
    projected.sort(key=lambda item: item[2], reverse=True)
    return projected


def _vec3(value) -> list[float]:
    raw = list(value or [0.0, 0.0, 0.0])
    return [float(raw[i]) for i in range(3)]


def _dot(a, b) -> float:
    return sum(a[i] * b[i] for i in range(3))


def _cross(a, b) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _norm(a) -> float:
    return math.sqrt(sum(float(v) ** 2 for v in a))


def _normalize(a) -> list[float]:
    norm = _norm(a)
    if norm <= 1e-9:
        return [0.0, 0.0, 0.0]
    return [float(v) / norm for v in a]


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
