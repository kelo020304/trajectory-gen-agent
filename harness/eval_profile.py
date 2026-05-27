"""Evaluation profile for standalone trajectory quality checks."""
from __future__ import annotations


DEFAULT_INDOOR_EVAL_PROFILE = {
    "name": "indoor_whole_room_v1",
    "min_camera_height_m": 1.1,
    "max_camera_height_m": 2.3,
    "min_median_visible_depth_m": 0.8,
    "min_p10_visible_depth_m": 0.35,
    "target_replacement_distance_m": 1.4,
    "min_union_visible_point_ratio": 0.55,
    "min_spatial_bin_coverage": 0.50,
    "min_mean_visible_point_ratio": 0.08,
    "max_bad_views": 2,
    "max_duplicate_pairs": 2,
}


def default_eval_profile() -> dict:
    """Return a mutable copy of the default indoor trajectory eval profile."""
    return dict(DEFAULT_INDOOR_EVAL_PROFILE)
