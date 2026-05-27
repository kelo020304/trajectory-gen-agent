# Trajectory Agent

Minimal Articraft-style trajectory agent for indoor 3DGS scene view planning.

This package does not require the Web v3 viewer. The default renderer is a
standalone point-cloud preview renderer that projects
`scene/reconstruction/combined_pcd.ply` into generated camera views.

## Minimal Scene Layout

```text
scene/
├── aabb.json                         # optional if combined_pcd.ply exists
├── floor_height.txt                  # optional
└── reconstruction/
    ├── combined_pcd.ply              # required for pointcloud rendering/eval
    └── raw_gs_splat.ply              # optional, only for --renderer gsplat
```

`aabb.json` shape:

```json
{"min": [-2, -2, 0], "max": [2, 2, 3]}
```

## Install

```bash
python -m pip install -r traj_agent/requirements.txt
```

`openai` is only needed when running the LLM loop with `--use-llm`.

## Run Without LLM

```bash
python -m traj_agent \
  --scene /path/to/scene \
  --output /tmp/traj_agent_out \
  --renderer pointcloud \
  --overwrite
```

Outputs:

```text
/tmp/traj_agent_out/
├── generate_traj.py
├── poses.json
├── quality.json
├── candidate_ops.json
├── trace.jsonl
└── renders/
```

## Run With GPT Router

```bash
export OPENROUTER_API_KEY=...
export OPENROUTER_BASE_URL=https://api-router.evad.mioffice.cn/v1

python -m traj_agent \
  --scene /path/to/scene \
  --output /tmp/traj_agent_out \
  --renderer pointcloud \
  --use-llm \
  --model gpt-5.5 \
  --max-iter 8 \
  --overwrite
```

The agent action space is intentionally small: it can only apply constrained
pose ops, compile the trajectory, or finish. It cannot edit arbitrary files.

## Quality Signals

`quality.json` scores trajectories with generic point-cloud visibility metrics:

- union visible point ratio
- spatial bin coverage
- mean per-view visible point ratio
- mean view novelty
- too-low camera views
- too-close camera views
- uncovered room regions

These metrics are object-agnostic, so they are suitable before semantic
segmentation is available.

## Tests

```bash
python -m unittest discover -s traj_agent/tests -v
```

