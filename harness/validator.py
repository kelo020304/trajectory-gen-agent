"""Trajectory validation for generated camera programs."""
from __future__ import annotations

import math

from traj_agent.sdk.trajectory import Scene


def validate_poses(poses: list[dict], scene: Scene) -> dict:
    """Check simple legality: inside AABB, above floor, and non-duplicate."""
    invalid: list[int] = []
    for idx, pose in enumerate(poses):
        position = pose.get("position") or []
        if len(position) != 3:
            invalid.append(idx)
            continue
        x, y, z = [float(value) for value in position]
        if x < scene.aabb_min[0] or x > scene.aabb_max[0]:
            invalid.append(idx)
        elif y < scene.aabb_min[1] or y > scene.aabb_max[1]:
            invalid.append(idx)
        elif z < scene.floor_z + 0.2 or z > scene.aabb_max[2] + 0.2:
            invalid.append(idx)
    duplicates = []
    for i in range(len(poses)):
        for j in range(i + 1, len(poses)):
            if _distance(poses[i].get("position", []), poses[j].get("position", [])) < 0.05:
                duplicates.append([i, j])
    return {
        "poses_in_invalid_position": invalid,
        "duplicate_poses": duplicates,
    }


def _distance(a, b) -> float:
    if len(a) != 3 or len(b) != 3:
        return float("inf")
    return math.sqrt(sum((float(a[idx]) - float(b[idx])) ** 2 for idx in range(3)))

