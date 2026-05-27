# Trajectory SDK Quickstart

You edit `generate_traj.py` and return a `Trajectory`.

Core API:
- `Scene.load("scene")`: loads `aabb_min`, `aabb_max`, `center`, and `floor_z`.
  It reads `aabb.json` when present, otherwise derives bounds from webv3 reconstruction point clouds.
- `traj.add(position, lookat, fov=90.0)`: adds one camera.
- `traj.add_orbit(center, radius, height, n_views, lookat=None)`: adds evenly spaced orbit cameras.
- `traj.add_room_coverage(scene, n_views=10)`: adds whole-room coverage views from the room interior boundary. Prefer this as the baseline for scene-level segmentation.

Coordinate convention:
- Right-handed world, z-up.
- `position` and `lookat` are `[x, y, z]`.
- Use `up=[0, 0, 1]`, already the default.

Rules of thumb:
- Camera height: `scene.floor_z + 1.2` to `scene.floor_z + 2.5`.
- Distance to objects: about 1 to 4 meters.
- Use 8-12 views, never more than 15 unless explicitly requested.
- Avoid views looking mostly at empty wall, ceiling, or floor.
- Do not aim every camera at the same center object. Cover the full room: both long walls, corners, table area, chairs, screens, and side objects.

Minimal example:

```python
from sdk.trajectory import Trajectory, Scene

def build_trajectory() -> Trajectory:
    scene = Scene.load("scene")
    traj = Trajectory()
    traj.add_room_coverage(scene, n_views=10)
    return traj
```
