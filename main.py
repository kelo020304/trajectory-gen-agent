"""Articraft-style edit-execute-validate loop for trajectory generation."""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
from pathlib import Path
import shutil

from traj_agent.harness.renderer import GsplatRenderer, PointCloudRenderer
from traj_agent.harness.ops import apply_pose_ops
from traj_agent.harness.tools import ToolContext, compile_trajectory, read_file, setup_run_dir
from traj_agent.sdk.trajectory import Scene


SYSTEM_PROMPT = """You are a 3D scene viewpoint planning agent for indoor 3DGS scenes.

You revise `generate_traj.py` through constrained pose operations; you do not directly output final pose numbers. Each round, respond with strict JSON:
{"reasoning": "...", "tool_call": {"name": "apply_ops|compile_trajectory|finish", "args": {...}}}
Finish with {"reasoning": "...", "tool_call": {"name": "finish", "args": {}}}.

Allowed action space:
- apply_ops: apply constrained pose operations suggested by the quality report
- compile_trajectory: execute `generate_traj.py`, validate poses, render feedback images
- finish: stop after a successful compile

Do not call edit_file, read_file, view_renders, shell commands, network tools, or any file tool.
Prefer high-level ops such as replace_view_with_uncovered_region, add_uncovered_region_view,
replace_duplicate_view, delete_view, adjust_view, and finish. Use candidate_ops from the
quality report whenever possible instead of inventing raw coordinates.

Goal: produce 8-12 useful views, ideally about 10, for downstream whole-room 3D instance segmentation.
The trajectory must cover the entire room, not just one central object. Avoid a tight orbit focused on a monitor, table, sofa, or any single object.
Prefer boundary / aisle viewpoints looking into different room sectors: both long walls, corners, table area, chairs, screens, shelves, doors/windows, and side objects.
Avoid empty walls, pure ceiling, and wasteful floor-only views. Keep cameras inside the scene AABB and above the floor.

Workflow:
1. You already receive the SDK docs and current `generate_traj.py` in the user message.
2. Use apply_ops to revise the current pose list based on trajectory_quality and candidate_ops.
3. Run compile_trajectory.
4. Inspect the returned rendered images and validation JSON, then edit again if views are bad.
5. Finish only after at least one successful compile_trajectory call, rendered views look useful, and validation is clean."""


def run_agent(
    scene_path: Path,
    output: Path,
    *,
    max_iter: int = 8,
    target_n_views: int = 10,
    llm_client=None,
    overwrite: bool = False,
    renderer=None,
) -> dict:
    """Run the trajectory agent. Without an LLM client, compile the seeded example once."""
    ctx = setup_run_dir(scene_path, output, overwrite=overwrite)
    if renderer is not None:
        ctx.renderer = renderer
    trace_path = output / "trace.jsonl"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _initial_user_prompt(ctx, scene_path, target_n_views)},
    ]
    if llm_client is None:
        result = compile_trajectory(ctx)
        _append_trace(trace_path, {"iter": 0, "mode": "seed_compile", "result": result})
        return _finalize(ctx, result)
    result = compile_trajectory(ctx)
    compiled_once = bool(result.get("success"))
    last_compile_result = result if result.get("success") else None
    poses_dirty = False
    messages.append(_feedback_message_for_llm(result))
    _append_trace(trace_path, _seed_compile_trace_entry(result))
    for idx in range(int(max_iter)):
        _append_trace(trace_path, _llm_request_trace_entry(idx))
        response = llm_client.complete(messages, tools=[])
        content = response.get("content", "") if isinstance(response, dict) else str(response)
        messages.append({"role": "assistant", "content": content})
        try:
            action = _parse_action(content)
        except ValueError as exc:
            reasoning = _parse_reasoning(content)
            result = {
                "success": False,
                "error": str(exc),
                "n_poses": 0,
                "validation": {"poses_in_invalid_position": [], "duplicate_poses": []},
                "render_paths": [],
            }
            messages.append(_feedback_message_for_llm(result))
            _append_trace(trace_path, _trace_entry(idx, response=response, action={"name": "invalid_json", "args": {}}, result=result, reasoning=reasoning))
            continue
        reasoning = _parse_reasoning(content)
        if action is None:
            action = {"name": "finish", "args": {}}
        if action.get("name") == "finish" and poses_dirty:
            result = {
                "success": False,
                "error": "finish requires compile_trajectory after apply_ops changed the pose list",
                "n_poses": 0,
                "validation": {"poses_in_invalid_position": [], "duplicate_poses": []},
                "quality": {},
                "candidate_ops": [],
                "render_paths": [],
            }
            messages.append(_feedback_message_for_llm(result))
            _append_trace(trace_path, _trace_entry(idx, response=response, action=action, result=result, reasoning=reasoning))
            continue
        if action.get("name") == "finish":
            finish_result = _execute_action(ctx, action)
            _append_trace(trace_path, _trace_entry(idx, response=response, action=action, result=finish_result, reasoning=reasoning, finished=True))
            break
        result = _execute_action(ctx, action)
        if action.get("name") == "apply_ops" and result.get("success"):
            poses_dirty = True
        if action.get("name") == "compile_trajectory" and result.get("success"):
            compiled_once = True
            last_compile_result = result
            poses_dirty = False
        messages.append(_feedback_message_for_llm(result))
        _append_trace(trace_path, _trace_entry(idx, response=response, action=action, result=result, reasoning=reasoning, finished=action.get("name") == "finish"))
        if action.get("name") == "finish":
            break
    if poses_dirty:
        result = compile_trajectory(ctx)
        _append_trace(trace_path, {
            "iteration": "final",
            "iter": "final",
            "phase": "final_compile_after_apply_ops",
            "action_name": "compile_trajectory",
            "status": "success" if result.get("success") else "error",
            "reasoning": "Final safety compile because apply_ops changed poses after the previous compile.",
            "n_poses": result.get("n_poses"),
            "validation": result.get("validation"),
            "quality": result.get("quality"),
            "candidate_ops": result.get("candidate_ops") or [],
            "render_paths": result.get("render_paths") or [],
            "error": result.get("error"),
            "result": result,
        })
        if result.get("success"):
            compiled_once = True
            last_compile_result = result
        else:
            return _finalize(ctx, result)
    if not compiled_once:
        result = {
            "success": False,
            "error": "agent ended before a successful compile_trajectory call",
            "n_poses": 0,
            "validation": {"poses_in_invalid_position": [], "duplicate_poses": []},
            "render_paths": [],
        }
        _append_trace(trace_path, {"iter": "final", "result": result})
    elif last_compile_result is not None:
        result = last_compile_result
    return _finalize(ctx, result)


def _finalize(ctx: ToolContext, result: dict) -> dict:
    if not (ctx.run_dir / "generate_traj.py").is_file():
        shutil.copyfile(Path(__file__).resolve().parent / "docs" / "example.py", ctx.run_dir / "generate_traj.py")
    validation = result.get("validation") or {}
    is_valid = not validation.get("poses_in_invalid_position") and not validation.get("duplicate_poses")
    return {
        "success": bool(result.get("success")) and is_valid,
        "output": str(ctx.run_dir),
        "poses": str(ctx.run_dir / "poses.json"),
        "trace": str(ctx.run_dir / "trace.jsonl"),
        "renders": str(ctx.run_dir / "renders"),
        "result": result,
    }


def _initial_user_prompt(ctx: ToolContext, scene_path: Path, target_n_views: int) -> str:
    quickstart = read_file(ctx, "docs/sdk_quickstart.md")
    seed = read_file(ctx, "generate_traj.py")
    scene_meta = Scene.load(scene_path)
    scene = json.dumps(
        {
            "min": scene_meta.aabb_min,
            "max": scene_meta.aabb_max,
            "center": scene_meta.center,
            "floor_z": scene_meta.floor_z,
        },
        ensure_ascii=False,
        indent=2,
    )
    floor_path = Path(scene_path) / "floor_height.txt"
    floor = floor_path.read_text(encoding="utf-8").strip() if floor_path.is_file() else "not provided"
    return "\n\n".join(
        [
            f"Generate about {target_n_views} useful views for scene {scene_path}.",
            f"Scene metadata derived by Scene.load:\n```json\n{scene}\n```",
            f"floor_height.txt: {floor}",
            f"docs/sdk_quickstart.md:\n```markdown\n{quickstart}\n```",
            f"Current generate_traj.py:\n```python\n{seed}\n```",
            "You already have the SDK docs and current file content. Use only apply_ops, compile_trajectory, or finish.",
        ]
    )


def _append_trace(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _seed_compile_trace_entry(result: dict) -> dict:
    validation = result.get("validation") or {}
    return {
        "iteration": "seed",
        "iter": "seed",
        "phase": "internal_seed_compile",
        "action_name": "seed_compile",
        "status": "internal" if result.get("success") else "error",
        "reasoning": "Internal seed trajectory validated/rendered for LLM feedback; not published as the Web overlay yet.",
        "n_poses": result.get("n_poses"),
        "validation": validation,
        "render_paths": result.get("render_paths") or [],
        "error": result.get("error"),
        "result": result,
    }


def _llm_request_trace_entry(iteration: int) -> dict:
    return {
        "iteration": int(iteration) + 1,
        "iter": iteration,
        "phase": "waiting_for_llm",
        "action_name": "llm_request",
        "status": "running",
        "reasoning": "Waiting for LLM to inspect rendered feedback and choose apply_ops, compile_trajectory, or finish.",
        "n_poses": None,
        "validation": None,
        "render_paths": [],
    }


def _parse_action(content: str) -> dict | None:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON response: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("invalid JSON response: root must be an object")
    action = payload.get("tool_call")
    return action if action else None


def _parse_reasoning(content: str) -> str:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict):
        return ""
    return str(payload.get("reasoning") or "")


def _execute_action(ctx: ToolContext, action: dict) -> dict:
    name = action.get("name")
    args = action.get("args") or {}
    try:
        if name == "apply_ops":
            poses_path = ctx.run_dir / "poses.json"
            quality_path = ctx.run_dir / "quality.json"
            if not poses_path.is_file():
                raise FileNotFoundError("apply_ops requires an existing poses.json from compile_trajectory")
            poses = json.loads(poses_path.read_text(encoding="utf-8"))
            quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.is_file() else {}
            result = apply_pose_ops(ctx.run_dir, poses, list(args.get("ops") or []), quality)
            if result.get("success"):
                result["n_poses"] = len(result.get("poses") or [])
                result["validation"] = None
                result["quality"] = quality
                result["candidate_ops"] = []
                result["render_paths"] = []
            return result
        if name == "compile_trajectory":
            return compile_trajectory(ctx)
        if name == "finish":
            return {"success": True, "error": None}
        return {"success": False, "error": f"action {name!r} not allowed; allowed actions are apply_ops, compile_trajectory, finish"}
    except Exception as exc:
        return {"success": False, "error": f"{name} failed: {exc}"}


def _trace_entry(iteration, *, response: dict, action: dict, result: dict, reasoning: str, finished: bool = False) -> dict:
    action_name = str(action.get("name") or "")
    return {
        "iteration": int(iteration) + 1 if isinstance(iteration, int) else iteration,
        "iter": iteration,
        "phase": action_name,
        "reasoning": reasoning,
        "action_name": action_name,
        "action": action,
        "status": "success" if result.get("success") else "error",
        "error": result.get("error"),
        "n_poses": result.get("n_poses"),
        "validation": result.get("validation"),
        "quality": result.get("quality"),
        "candidate_ops": result.get("candidate_ops") or [],
        "render_paths": result.get("render_paths") or [],
        "finished": bool(finished),
        "response": response,
        "result": result,
    }


def _feedback_for_messages(result: dict) -> dict:
    feedback = {
        "tool_result": result,
        "trajectory_quality": result.get("quality") or {},
        "candidate_ops": result.get("candidate_ops") or [],
    }
    render_paths = result.get("render_paths") or []
    if render_paths:
        feedback["rendered_views"] = render_paths[:10]
    return feedback


def _feedback_message_for_llm(result: dict) -> dict:
    feedback = _feedback_for_messages(result)
    render_paths = list(feedback.pop("rendered_views", []))
    if not render_paths:
        return {"role": "user", "content": json.dumps(feedback, ensure_ascii=False)}
    content = [
        {
            "type": "text",
            "text": json.dumps({**feedback, "rendered_views": render_paths}, ensure_ascii=False),
        }
    ]
    for path in render_paths[:10]:
        content.append({"type": "image_url", "image_url": {"url": _image_data_url(Path(path))}})
    return {"role": "user", "content": content}


def _image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-iter", type=int, default=8)
    parser.add_argument("--target-n-views", type=int, default=10)
    parser.add_argument("--use-llm", action="store_true", help="Run the JSON edit/compile/view loop with an OpenAI-compatible client.")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--renderer", choices=("dummy", "pointcloud", "gsplat"), default="pointcloud")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--fx", type=float, default=1000.0)
    parser.add_argument("--fy", type=float)
    parser.add_argument("--overwrite", action="store_true", help="Delete the output directory before starting.")
    args = parser.parse_args(argv)
    llm_client = None
    if args.use_llm:
        from traj_agent.harness.llm_client import LlmClient

        llm_client = LlmClient(model=args.model)
    renderer = None
    if args.renderer == "pointcloud":
        renderer = PointCloudRenderer(Path(args.scene), width=args.width, height=args.height, fx=args.fx, fy=args.fy)
    elif args.renderer == "gsplat":
        renderer = GsplatRenderer(Path(args.scene), width=args.width, height=args.height, fx=args.fx, fy=args.fy)
    result = run_agent(
        Path(args.scene),
        Path(args.output),
        max_iter=args.max_iter,
        target_n_views=args.target_n_views,
        llm_client=llm_client,
        overwrite=args.overwrite,
        renderer=renderer,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
