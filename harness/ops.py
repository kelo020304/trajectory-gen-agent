"""Constrained pose operations for trajectory-agent revisions."""
from __future__ import annotations

import json
from pathlib import Path


def apply_pose_ops(run_dir: Path, poses: list[dict], ops: list[dict], quality: dict) -> dict:
    """Apply safe high-level pose operations and regenerate `generate_traj.py`."""
    updated = [dict(pose) for pose in poses]
    regions = {item.get("region_id"): item for item in (quality.get("uncovered_regions") or [])}
    errors: list[str] = []
    for op in list(ops or [])[:4]:
        name = op.get("op")
        try:
            if name in {"replace_view_with_uncovered_region", "replace_duplicate_view"}:
                idx = int(op.get("index"))
                region = _region_for_op(regions, op)
                updated[idx] = _pose_from_region(region, int(op.get("candidate", 0)))
            elif name == "add_uncovered_region_view":
                if len(updated) >= 12:
                    raise ValueError("cannot add view; maximum view count is 12")
                region = _region_for_op(regions, op)
                updated.append(_pose_from_region(region, int(op.get("candidate", 0))))
            elif name == "raise_low_view":
                idx = int(op.get("index"))
                updated[idx] = _raise_pose(updated[idx], float(op.get("target_height", 1.1)))
            elif name == "replace_too_close_view":
                idx = int(op.get("index"))
                if op.get("region_id") or op.get("target_region_id"):
                    region = _region_for_op(regions, op)
                    updated[idx] = _pose_from_region(region, int(op.get("candidate", 0)))
                else:
                    updated[idx] = _back_away_pose(updated[idx], float(op.get("target_distance", 1.4)))
            elif name == "delete_view":
                if len(updated) <= 8:
                    raise ValueError("cannot delete view; minimum view count is 8")
                del updated[int(op.get("index"))]
            elif name == "replace_view":
                updated[int(op.get("index"))] = _explicit_pose(op)
            elif name == "adjust_view":
                idx = int(op.get("index"))
                updated[idx] = _adjust_pose(updated[idx], op)
            elif name == "finish":
                continue
            else:
                raise ValueError(f"unsupported op: {name}")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    if errors:
        return {"success": False, "error": "; ".join(errors), "poses": poses}
    _write_generated_script(Path(run_dir) / "generate_traj.py", updated)
    (Path(run_dir) / "poses.json").write_text(json.dumps(updated, indent=2), encoding="utf-8")
    return {"success": True, "error": None, "poses": updated, "applied_ops": list(ops or [])[:4]}


def _region_for_op(regions: dict, op: dict) -> dict:
    region_id = op.get("region_id") or op.get("target_region_id")
    region = regions.get(region_id)
    if not region:
        raise ValueError(f"unknown region_id: {region_id}")
    return region


def _pose_from_region(region: dict, candidate: int) -> dict:
    positions = region.get("suggested_camera_positions") or []
    if not positions:
        raise ValueError(f"region {region.get('region_id')} has no camera candidates")
    idx = min(max(int(candidate), 0), len(positions) - 1)
    return {
        "position": [float(v) for v in positions[idx]],
        "lookat": [float(v) for v in region.get("suggested_lookat")],
        "up": [0.0, 0.0, 1.0],
        "fov": 90.0,
    }


def _explicit_pose(op: dict) -> dict:
    return {
        "position": _vec3(op.get("position"), "position"),
        "lookat": _vec3(op.get("lookat"), "lookat"),
        "up": [0.0, 0.0, 1.0],
        "fov": float(op.get("fov", 90.0)),
    }


def _adjust_pose(pose: dict, op: dict) -> dict:
    pos_delta = _vec3(op.get("position_delta", [0, 0, 0]), "position_delta")
    look_delta = _vec3(op.get("lookat_delta", [0, 0, 0]), "lookat_delta")
    return {
        "position": [float(pose["position"][i]) + pos_delta[i] for i in range(3)],
        "lookat": [float(pose["lookat"][i]) + look_delta[i] for i in range(3)],
        "up": [0.0, 0.0, 1.0],
        "fov": float(pose.get("fov", 90.0)),
    }


def _raise_pose(pose: dict, target_height: float) -> dict:
    updated = dict(pose)
    position = _vec3(updated.get("position"), "position")
    position[2] = max(position[2], float(target_height))
    updated["position"] = position
    updated["up"] = [0.0, 0.0, 1.0]
    updated["fov"] = float(updated.get("fov", 90.0))
    return updated


def _back_away_pose(pose: dict, target_distance: float) -> dict:
    position = _vec3(pose.get("position"), "position")
    lookat = _vec3(pose.get("lookat"), "lookat")
    direction = [position[i] - lookat[i] for i in range(3)]
    norm = sum(value * value for value in direction) ** 0.5
    if norm <= 1e-8:
        direction = [1.0, 0.0, 0.0]
        norm = 1.0
    distance = max(float(target_distance), norm)
    return {
        "position": [lookat[i] + direction[i] / norm * distance for i in range(3)],
        "lookat": lookat,
        "up": [0.0, 0.0, 1.0],
        "fov": float(pose.get("fov", 90.0)),
    }


def _vec3(value, name: str) -> list[float]:
    raw = list(value or [])
    if len(raw) != 3:
        raise ValueError(f"{name} must contain 3 numbers")
    return [float(v) for v in raw]


def _write_generated_script(path: Path, poses: list[dict]) -> None:
    lines = [
        "from sdk.trajectory import Trajectory",
        "",
        "",
        "def build_trajectory():",
        "    traj = Trajectory()",
    ]
    for pose in poses:
        position = _format_vec(pose.get("position"))
        lookat = _format_vec(pose.get("lookat"))
        fov = float(pose.get("fov", 90.0))
        lines.append(f"    traj.add({position}, {lookat}, fov={fov:g})")
    lines.append("    return traj")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _format_vec(values) -> str:
    return "[" + ", ".join(repr(float(v)) for v in values) + "]"
