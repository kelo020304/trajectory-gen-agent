from sdk.trajectory import Trajectory, Scene


def build_trajectory() -> Trajectory:
    scene = Scene.load("scene")
    traj = Trajectory()
    traj.add_room_coverage(scene, n_views=10)
    return traj
