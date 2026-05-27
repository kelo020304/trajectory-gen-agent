from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest


class StandaloneTrajectorySdkTests(unittest.TestCase):
    def test_quality_flags_too_low_and_too_close_views(self):
        from traj_agent.harness.tools import ToolContext, compile_trajectory, edit_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            scene_dir = root / "scene"
            recon = scene_dir / "reconstruction"
            run_dir.mkdir()
            recon.mkdir(parents=True)
            _write_xyz_ply(
                recon / "combined_pcd.ply",
                [
                    (0.0, 0.08, 0.65),
                    (0.08, 0.12, 0.70),
                    (-0.08, 0.12, 0.70),
                    (0.0, 0.18, 0.75),
                    (2.0, 2.0, 1.0),
                ],
            )
            (scene_dir / "aabb.json").write_text(
                json.dumps({"min": [-2, -2, 0], "max": [2, 2, 3]}),
                encoding="utf-8",
            )
            ctx = ToolContext(run_dir=run_dir, scene_dir=scene_dir)
            edit_file(
                ctx,
                "generate_traj.py",
                "\n".join(
                    [
                        "from sdk.trajectory import Trajectory",
                        "def build_trajectory():",
                        "    traj = Trajectory()",
                        "    traj.add([0.0, -0.20, 0.70], [0.0, 0.20, 0.70])",
                        "    return traj",
                    ]
                ),
            )

            result = compile_trajectory(ctx)

            self.assertTrue(result["success"], result)
            quality = result["quality"]
            self.assertFalse(quality["quality_pass"])
            self.assertEqual(quality["too_low_views"][0]["index"], 0)
            self.assertEqual(quality["too_close_views"][0]["index"], 0)
            self.assertLess(quality["view_depth_stats"][0]["median_visible_depth"], 0.8)
            op_names = [item["op"] for item in result["candidate_ops"]]
            self.assertIn("raise_low_view", op_names)
            self.assertIn("replace_too_close_view", op_names)

    def test_point_cloud_renderer_writes_visible_view_images_without_repo_renderer(self):
        from traj_agent.harness.renderer import PointCloudRenderer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_dir = root / "scene"
            recon = scene_dir / "reconstruction"
            recon.mkdir(parents=True)
            _write_xyz_rgb_ply(
                recon / "combined_pcd.ply",
                [
                    (0.0, 0.0, 0.5, 255, 0, 0),
                    (0.2, 0.0, 0.5, 0, 255, 0),
                    (-0.2, 0.0, 0.5, 0, 0, 255),
                ],
            )
            poses = [
                {"position": [0.0, -1.0, 0.8], "lookat": [0.0, 0.0, 0.5], "fov": 70.0},
                {"position": [1.0, 0.0, 0.8], "lookat": [0.0, 0.0, 0.5], "fov": 70.0},
            ]

            paths = PointCloudRenderer(scene_dir, width=160, height=120).render(poses, root / "renders")

            self.assertEqual(len(paths), 2)
            for path in paths:
                self.assertTrue(Path(path).is_file())
                self.assertGreater(Path(path).stat().st_size, 100)

    def test_package_entrypoint_runs_minimal_pointcloud_agent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_dir = root / "scene"
            recon = scene_dir / "reconstruction"
            recon.mkdir(parents=True)
            _write_xyz_rgb_ply(
                recon / "combined_pcd.ply",
                [
                    (-1.0, -1.0, 0.4, 255, 64, 64),
                    (1.0, -1.0, 0.6, 64, 255, 64),
                    (-1.0, 1.0, 0.8, 64, 64, 255),
                    (1.0, 1.0, 1.0, 255, 255, 64),
                    (0.0, 0.0, 1.4, 255, 64, 255),
                ],
            )
            (scene_dir / "aabb.json").write_text(
                json.dumps({"min": [-2, -2, 0], "max": [2, 2, 2.5]}),
                encoding="utf-8",
            )
            output = root / "out"

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "traj_agent",
                    "--scene",
                    str(scene_dir),
                    "--output",
                    str(output),
                    "--renderer",
                    "pointcloud",
                    "--width",
                    "160",
                    "--height",
                    "120",
                    "--overwrite",
                ],
                cwd=Path(__file__).resolve().parents[2],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertTrue((output / "poses.json").is_file())
            self.assertTrue((output / "quality.json").is_file())
            self.assertTrue(list((output / "renders").glob("view_*.png")))


def _write_xyz_ply(path: Path, points):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("end_header\n")
        for point in points:
            handle.write("%g %g %g\n" % point)


def _write_xyz_rgb_ply(path: Path, points):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("end_header\n")
        for point in points:
            handle.write("%g %g %g %d %d %d\n" % point)


if __name__ == "__main__":
    unittest.main()
