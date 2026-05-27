"""Tools exposed to the trajectory-planning agent."""
from __future__ import annotations

from dataclasses import dataclass
import ast
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

from traj_agent.harness.renderer import DummyRenderer
from traj_agent.harness.quality import candidate_ops_from_quality, evaluate_trajectory_quality
from traj_agent.harness.validator import validate_poses
from traj_agent.sdk.trajectory import Scene, Trajectory


@dataclass
class ToolContext:
    run_dir: Path
    scene_dir: Path
    renderer: object | None = None

    def __post_init__(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        _ensure_scene_link(self.run_dir / "scene", Path(self.scene_dir), overwrite=False)
        self.renderer = self.renderer or DummyRenderer()


def setup_run_dir(scene_dir: Path, output_dir: Path, *, overwrite: bool = False) -> ToolContext:
    """Create a runnable workspace and seed `generate_traj.py`."""
    if overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _ensure_scene_link(output_dir / "scene", Path(scene_dir), overwrite=False)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "docs" / "example.py", output_dir / "generate_traj.py")
    return ToolContext(run_dir=output_dir, scene_dir=Path(scene_dir))


def read_file(ctx: ToolContext, path: str) -> str:
    """Read `generate_traj.py` or docs files."""
    target = _safe_path(ctx, path)
    return target.read_text(encoding="utf-8")


def edit_file(ctx: ToolContext, path: str, new_content: str) -> dict:
    """Overwrite `generate_traj.py` in the run directory."""
    try:
        target = _safe_path(ctx, path)
        if target.name != "generate_traj.py":
            raise ValueError("edit_file may only write generate_traj.py")
        target.write_text(str(new_content), encoding="utf-8")
        return {"success": True, "error": None}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def compile_trajectory(ctx: ToolContext) -> dict:
    """Execute generated code, validate poses, render feedback images."""
    source = ctx.run_dir / "generate_traj.py"
    try:
        _check_safe_source(source.read_text(encoding="utf-8"))
        trajectory = _load_generated_trajectory(source, ctx)
        if not hasattr(trajectory, "to_pose_list"):
            raise TypeError("build_trajectory() must return a Trajectory-like object with to_pose_list()")
        poses = trajectory.to_pose_list()
        scene = Scene.load(ctx.scene_dir)
        validation = validate_poses(poses, scene)
        quality = evaluate_trajectory_quality(poses, scene, ctx.scene_dir)
        candidate_ops = candidate_ops_from_quality(quality)
        (ctx.run_dir / "poses.json").write_text(json.dumps(poses, indent=2), encoding="utf-8")
        (ctx.run_dir / "quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
        (ctx.run_dir / "candidate_ops.json").write_text(json.dumps(candidate_ops, indent=2), encoding="utf-8")
        render_paths = ctx.renderer.render(poses, ctx.run_dir / "renders")
        return {
            "success": True,
            "n_poses": len(poses),
            "validation": validation,
            "quality": quality,
            "candidate_ops": candidate_ops,
            "render_paths": render_paths[:10],
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "n_poses": 0,
            "validation": {"poses_in_invalid_position": [], "duplicate_poses": []},
            "quality": {},
            "candidate_ops": [],
            "render_paths": [],
            "error": str(exc),
        }


def view_renders(ctx: ToolContext, pose_indices: list[int]) -> list[str]:
    """Return existing render paths for selected pose indices."""
    return [str(ctx.run_dir / "renders" / f"view_{int(idx)}.png") for idx in pose_indices]


def _safe_path(ctx: ToolContext, path: str) -> Path:
    if path.startswith("docs/"):
        target = Path(__file__).resolve().parents[1] / path
    else:
        target = ctx.run_dir / path
    resolved = target.resolve()
    allowed = [ctx.run_dir.resolve(), (Path(__file__).resolve().parents[1] / "docs").resolve()]
    if not any(resolved == root or root in resolved.parents for root in allowed):
        raise ValueError(f"path outside allowed workspace: {path}")
    return resolved


def _ensure_scene_link(link_path: Path, scene_dir: Path, *, overwrite: bool) -> None:
    target = scene_dir.resolve()
    if os.path.lexists(link_path):
        if link_path.is_symlink() and link_path.resolve(strict=False) == target:
            return
        if overwrite:
            if link_path.is_dir() and not link_path.is_symlink():
                shutil.rmtree(link_path)
            else:
                link_path.unlink()
        else:
            raise FileExistsError(
                f"{link_path} already exists and does not point to {target}. "
                "Use a fresh --output directory or pass --overwrite."
            )
    link_path.symlink_to(target, target_is_directory=True)


def _check_safe_source(source: str) -> None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name != "sdk.trajectory":
                    raise ValueError(f"blocked import: {alias.name}")
        if isinstance(node, ast.ImportFrom):
            if node.module != "sdk.trajectory":
                raise ValueError(f"blocked import: {node.module}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"open", "exec", "eval", "__import__"}:
            raise ValueError(f"blocked call: {node.func.id}")


def _load_generated_trajectory(source: Path, ctx: ToolContext) -> Trajectory:
    sdk_parent = str(Path(__file__).resolve().parents[1])
    run_dir = str(ctx.run_dir.resolve())
    old_path = list(sys.path)
    old_cwd = Path.cwd()
    sys.path[:0] = [sdk_parent, run_dir]
    try:
        os.chdir(ctx.run_dir)
        spec = importlib.util.spec_from_file_location("traj_agent_generated", source)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"could not load {source}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        build = getattr(module, "build_trajectory", None)
        if build is None:
            raise AttributeError("generate_traj.py must define build_trajectory()")
        return build()
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path
