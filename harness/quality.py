"""Deterministic trajectory quality metrics based on visible point coverage."""
from __future__ import annotations

import math
from pathlib import Path
import struct

from traj_agent.harness.eval_profile import default_eval_profile
from traj_agent.sdk.trajectory import Scene


def evaluate_trajectory_quality(poses: list[dict], scene: Scene, scene_dir: Path, profile: dict | None = None) -> dict:
    """Score trajectory quality by projecting scene points into camera frustums."""
    profile = {**default_eval_profile(), **(profile or {})}
    points = _load_scene_points(scene_dir)
    if not poses or not points:
        return _empty_quality("no poses or point cloud")
    visible_items = [_visible_point_indices_and_depths(points, pose) for pose in poses]
    visible_sets = [item[0] for item in visible_items]
    visible_depths = [item[1] for item in visible_items]
    union = set().union(*visible_sets) if visible_sets else set()
    total = max(len(points), 1)
    per_view = []
    for idx, visible in enumerate(visible_sets):
        per_view.append({
            "index": idx,
            "visible_point_count": len(visible),
            "visible_point_ratio": round(len(visible) / total, 4),
        })
    depth_stats = [
        _view_depth_stats(idx, depths)
        for idx, depths in enumerate(visible_depths)
    ]
    too_low_views = _too_low_views(poses, scene, profile)
    too_close_views = _too_close_views(depth_stats, profile)
    bins = _point_bins(points, scene, grid=4)
    covered_bins = {bins[idx] for idx in union if idx in bins}
    all_bins = set(bins.values())
    uncovered = sorted(all_bins - covered_bins)
    bad_views = [
        {**entry, "reason": "low_visible_points", "suggested_fix": "replace_with_uncovered_region_view"}
        for entry in per_view
        if entry["visible_point_ratio"] < 0.03
    ]
    duplicate_pairs = _duplicate_visible_pairs(visible_sets)
    regions = [
        _region_suggestion(region_id, points, bins, scene)
        for region_id in uncovered[:8]
    ]
    union_ratio = len(union) / total
    spatial_ratio = len(covered_bins) / max(len(all_bins), 1)
    mean_ratio = sum(entry["visible_point_ratio"] for entry in per_view) / max(len(per_view), 1)
    novelty_ratio = _mean_view_novelty(visible_sets)
    object_proxy_score = _object_proxy_score(union_ratio, spatial_ratio, mean_ratio, novelty_ratio, too_low_views, too_close_views)
    quality_pass = (
        union_ratio >= float(profile["min_union_visible_point_ratio"])
        and spatial_ratio >= float(profile["min_spatial_bin_coverage"])
        and mean_ratio >= float(profile["min_mean_visible_point_ratio"])
        and len(bad_views) <= int(profile["max_bad_views"])
        and len(duplicate_pairs) <= int(profile["max_duplicate_pairs"])
        and not too_low_views
        and not too_close_views
    )
    return {
        "quality_pass": bool(quality_pass),
        "eval_profile": profile["name"],
        "union_visible_point_ratio": round(union_ratio, 4),
        "spatial_bin_coverage": round(spatial_ratio, 4),
        "mean_visible_point_ratio": round(mean_ratio, 4),
        "mean_view_novelty_ratio": round(novelty_ratio, 4),
        "object_proxy_score": round(object_proxy_score, 4),
        "visible_point_count": len(union),
        "total_point_count": len(points),
        "per_view": per_view,
        "view_depth_stats": depth_stats,
        "too_low_views": too_low_views,
        "too_close_views": too_close_views,
        "bad_views": bad_views[:8],
        "duplicate_view_pairs": duplicate_pairs[:8],
        "uncovered_regions": regions,
        "profile_thresholds": {
            "min_camera_height_m": profile["min_camera_height_m"],
            "max_camera_height_m": profile["max_camera_height_m"],
            "min_median_visible_depth_m": profile["min_median_visible_depth_m"],
            "min_p10_visible_depth_m": profile["min_p10_visible_depth_m"],
            "target_replacement_distance_m": profile["target_replacement_distance_m"],
        },
    }


def candidate_ops_from_quality(quality: dict) -> list[dict]:
    """Produce safe high-level edit candidates from quality diagnostics."""
    ops: list[dict] = []
    regions = quality.get("uncovered_regions") or []
    profile = quality.get("profile_thresholds") or {}
    for view in quality.get("too_low_views") or []:
        ops.append({
            "op": "raise_low_view",
            "index": int(view.get("index", 0)),
            "target_height": float(view.get("target_height", profile.get("min_camera_height_m", 1.1))),
            "reason": f"raise low view {view.get('index')}",
        })
    for view in quality.get("too_close_views") or []:
        op = {
            "op": "replace_too_close_view",
            "index": int(view.get("index", 0)),
            "target_distance": float(profile.get("target_replacement_distance_m", 1.4)),
            "reason": f"replace too-close view {view.get('index')}",
        }
        if regions:
            op["region_id"] = regions[0].get("region_id")
            op["candidate"] = 0
        ops.append(op)
    bad_views = quality.get("bad_views") or []
    for view, region in zip(bad_views, regions):
        if len(ops) >= 4:
            break
        ops.append({
            "op": "replace_view_with_uncovered_region",
            "index": int(view.get("index", 0)),
            "region_id": region.get("region_id"),
            "candidate": 0,
            "reason": f"replace low-coverage view {view.get('index')} with {region.get('region_id')}",
        })
    if regions and len(ops) < 4:
        ops.append({
            "op": "add_uncovered_region_view",
            "region_id": regions[0].get("region_id"),
            "candidate": 0,
            "reason": f"add coverage for {regions[0].get('region_id')}",
        })
    for pair in quality.get("duplicate_view_pairs") or []:
        if regions and len(ops) < 4:
            ops.append({
                "op": "replace_duplicate_view",
                "index": int(pair[1]),
                "region_id": regions[0].get("region_id"),
                "candidate": 0,
                "reason": f"replace duplicate view {pair[1]}",
            })
    return ops[:4]


def _empty_quality(reason: str) -> dict:
    return {
        "quality_pass": False,
        "reason": reason,
        "union_visible_point_ratio": 0.0,
        "spatial_bin_coverage": 0.0,
        "mean_visible_point_ratio": 0.0,
        "mean_view_novelty_ratio": 0.0,
        "object_proxy_score": 0.0,
        "visible_point_count": 0,
        "total_point_count": 0,
        "per_view": [],
        "view_depth_stats": [],
        "too_low_views": [],
        "too_close_views": [],
        "bad_views": [],
        "duplicate_view_pairs": [],
        "uncovered_regions": [],
    }


def _visible_point_indices(points: list[tuple[float, float, float]], pose: dict) -> set[int]:
    return _visible_point_indices_and_depths(points, pose)[0]


def _visible_point_indices_and_depths(points: list[tuple[float, float, float]], pose: dict) -> tuple[set[int], list[float]]:
    position = _vec3(pose.get("position"))
    lookat = _vec3(pose.get("lookat"))
    forward = _normalize([lookat[i] - position[i] for i in range(3)])
    if _norm(forward) == 0:
        return set(), []
    world_up = [0.0, 0.0, 1.0]
    right = _normalize(_cross(forward, world_up))
    if _norm(right) == 0:
        right = [1.0, 0.0, 0.0]
    up = _normalize(_cross(right, forward))
    half_fov = math.radians(float(pose.get("fov", 90.0)) / 2.0)
    max_tan = math.tan(half_fov)
    visible = set()
    depths = []
    for idx, point in enumerate(points):
        rel = [point[i] - position[i] for i in range(3)]
        depth = _dot(rel, forward)
        if depth <= 0.05:
            continue
        x = abs(_dot(rel, right) / depth)
        y = abs(_dot(rel, up) / depth)
        if x <= max_tan and y <= max_tan:
            visible.add(idx)
            depths.append(float(depth))
    return visible, depths


def _view_depth_stats(index: int, depths: list[float]) -> dict:
    values = sorted(float(value) for value in depths if math.isfinite(value) and value > 0)
    if not values:
        return {
            "index": int(index),
            "visible_depth_count": 0,
            "p10_visible_depth": None,
            "median_visible_depth": None,
            "p90_visible_depth": None,
        }
    return {
        "index": int(index),
        "visible_depth_count": len(values),
        "p10_visible_depth": round(_percentile(values, 0.10), 4),
        "median_visible_depth": round(_percentile(values, 0.50), 4),
        "p90_visible_depth": round(_percentile(values, 0.90), 4),
    }


def _too_low_views(poses: list[dict], scene: Scene, profile: dict) -> list[dict]:
    min_height = float(profile["min_camera_height_m"])
    target_height = float(scene.floor_z) + min_height
    output = []
    for idx, pose in enumerate(poses):
        position = pose.get("position") or []
        if len(position) != 3:
            continue
        z = float(position[2])
        if z < target_height:
            output.append({
                "index": idx,
                "reason": "camera_height_below_profile",
                "height_above_floor": round(z - float(scene.floor_z), 4),
                "target_height": round(target_height, 4),
            })
    return output[:8]


def _too_close_views(depth_stats: list[dict], profile: dict) -> list[dict]:
    min_median = float(profile["min_median_visible_depth_m"])
    min_p10 = float(profile["min_p10_visible_depth_m"])
    output = []
    for stats in depth_stats:
        median = stats.get("median_visible_depth")
        p10 = stats.get("p10_visible_depth")
        if median is None:
            continue
        if float(median) < min_median or (p10 is not None and float(p10) < min_p10):
            output.append({
                "index": int(stats["index"]),
                "reason": "visible_points_too_close",
                "median_visible_depth": float(median),
                "p10_visible_depth": None if p10 is None else float(p10),
                "min_median_visible_depth": min_median,
                "min_p10_visible_depth": min_p10,
            })
    return output[:8]


def _percentile(values: list[float], fraction: float) -> float:
    if len(values) == 1:
        return values[0]
    pos = min(max(float(fraction), 0.0), 1.0) * (len(values) - 1)
    lower = int(math.floor(pos))
    upper = int(math.ceil(pos))
    if lower == upper:
        return values[lower]
    weight = pos - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _mean_view_novelty(visible_sets: list[set[int]]) -> float:
    if not visible_sets:
        return 0.0
    novelty = []
    previous: set[int] = set()
    for visible in visible_sets:
        if not visible:
            novelty.append(0.0)
            continue
        new_count = len(visible - previous)
        novelty.append(new_count / max(len(visible), 1))
        previous |= visible
    return sum(novelty) / max(len(novelty), 1)


def _object_proxy_score(
    union_ratio: float,
    spatial_ratio: float,
    mean_ratio: float,
    novelty_ratio: float,
    too_low_views: list[dict],
    too_close_views: list[dict],
) -> float:
    base = 0.42 * union_ratio + 0.34 * spatial_ratio + 0.14 * min(mean_ratio / 0.2, 1.0) + 0.10 * novelty_ratio
    penalty = 0.06 * len(too_low_views) + 0.08 * len(too_close_views)
    return min(max(base - penalty, 0.0), 1.0)


def _duplicate_visible_pairs(visible_sets: list[set[int]]) -> list[list[int]]:
    pairs = []
    for i in range(len(visible_sets)):
        for j in range(i + 1, len(visible_sets)):
            a = visible_sets[i]
            b = visible_sets[j]
            if not a or not b:
                continue
            overlap = len(a & b) / max(len(a | b), 1)
            if overlap > 0.85:
                pairs.append([i, j])
    return pairs


def _point_bins(points: list[tuple[float, float, float]], scene: Scene, grid: int) -> dict[int, str]:
    min_x, min_y = scene.aabb_min[:2]
    max_x, max_y = scene.aabb_max[:2]
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    bins = {}
    for idx, point in enumerate(points):
        bx = min(grid - 1, max(0, int((point[0] - min_x) / span_x * grid)))
        by = min(grid - 1, max(0, int((point[1] - min_y) / span_y * grid)))
        bins[idx] = f"xy_bin_{bx}_{by}"
    return bins


def _region_suggestion(region_id: str, points: list[tuple[float, float, float]], bins: dict[int, str], scene: Scene) -> dict:
    region_points = [points[idx] for idx, item in bins.items() if item == region_id]
    center = [sum(p[axis] for p in region_points) / max(len(region_points), 1) for axis in range(3)]
    center[2] = min(max(center[2], scene.floor_z + 0.9), scene.aabb_max[2] - 0.2)
    cam_z = min(max(scene.floor_z + 1.6, scene.aabb_min[2] + 0.4), scene.aabb_max[2] - 0.15)
    scene_center = scene.center
    direction = _normalize([scene_center[0] - center[0], scene_center[1] - center[1], 0.0])
    if _norm(direction) == 0:
        direction = [1.0, 0.0, 0.0]
    span = max(scene.aabb_max[0] - scene.aabb_min[0], scene.aabb_max[1] - scene.aabb_min[1])
    dist = max(0.6, min(span * 0.35, 2.2))
    candidates = []
    for scale in (1.0, -0.8):
        pos = [
            center[0] + direction[0] * dist * scale,
            center[1] + direction[1] * dist * scale,
            cam_z,
        ]
        candidates.append(_clamp_position(pos, scene))
    return {
        "region_id": region_id,
        "center": [round(v, 4) for v in center],
        "suggested_lookat": [round(center[0], 4), round(center[1], 4), round(center[2], 4)],
        "suggested_camera_positions": [[round(v, 4) for v in pos] for pos in candidates],
    }


def _clamp_position(pos: list[float], scene: Scene) -> list[float]:
    inset_x = max((scene.aabb_max[0] - scene.aabb_min[0]) * 0.05, 0.05)
    inset_y = max((scene.aabb_max[1] - scene.aabb_min[1]) * 0.05, 0.05)
    return [
        min(max(pos[0], scene.aabb_min[0] + inset_x), scene.aabb_max[0] - inset_x),
        min(max(pos[1], scene.aabb_min[1] + inset_y), scene.aabb_max[1] - inset_y),
        min(max(pos[2], scene.floor_z + 0.8), scene.aabb_max[2] - 0.1),
    ]


def _load_scene_points(scene_dir: Path) -> list[tuple[float, float, float]]:
    path = scene_dir / "reconstruction" / "combined_pcd.ply"
    if not path.is_file():
        return []
    return _read_xyz_ply(path)


def _read_xyz_ply(path: Path) -> list[tuple[float, float, float]]:
    data = path.read_bytes()
    marker = data.find(b"end_header")
    if marker < 0:
        return []
    body_start = data.find(b"\n", marker) + 1
    header = data[:body_start].decode("ascii", errors="replace").splitlines()
    fmt = None
    if any(line.startswith("format ascii") for line in header):
        fmt = "ascii"
    elif any(line.startswith("format binary_little_endian") for line in header):
        fmt = "binary_little_endian"
    if fmt not in {"ascii", "binary_little_endian"}:
        return []
    names = []
    types = []
    vertex_count = 0
    in_vertex = False
    for line in header:
        parts = line.split()
        if parts[:2] == ["element", "vertex"]:
            vertex_count = int(parts[2])
            in_vertex = True
        elif parts[:1] == ["element"] and parts[1:2] != ["vertex"]:
            in_vertex = False
        elif in_vertex and parts[:1] == ["property"] and parts[1:2] != ["list"]:
            types.append(parts[1])
            names.append(parts[-1])
    if not {"x", "y", "z"}.issubset(names):
        return []
    xi, yi, zi = [names.index(axis) for axis in ("x", "y", "z")]
    if fmt == "binary_little_endian":
        try:
            row_format = "<" + "".join(_PLY_STRUCT_TYPES[prop_type] for prop_type in types)
        except KeyError:
            return []
        row_size = struct.calcsize(row_format)
        points = []
        offset = body_start
        for _ in range(vertex_count):
            if offset + row_size > len(data):
                break
            values = struct.unpack_from(row_format, data, offset)
            offset += row_size
            points.append((float(values[xi]), float(values[yi]), float(values[zi])))
        return points
    points = []
    for line in data[body_start:].decode("utf-8", errors="replace").splitlines()[:vertex_count]:
        raw = line.split()
        if len(raw) <= max(xi, yi, zi):
            continue
        points.append((float(raw[xi]), float(raw[yi]), float(raw[zi])))
    return points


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
