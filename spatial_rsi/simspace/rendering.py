from dataclasses import dataclass

import numpy as np

GROUND = -1
SKY = -2
WALL = -3
NO_FACE = -1

_T_MIN = 1e-6
IN_VIEW_MIN_DEPTH = 0.3

SKY_COLOR = (168, 204, 238)
GROUND_COLOR = (196, 186, 168)
WALL_COLOR = (226, 224, 214)
HORIZON_COLOR = (60, 60, 60)
OBJECT_COLORS = np.array(
    [
        (214, 39, 40),
        (31, 119, 180),
        (44, 160, 44),
        (255, 127, 14),
        (148, 103, 189),
        (140, 86, 75),
        (227, 119, 194),
        (23, 190, 207),
        (188, 189, 34),
        (127, 0, 127),
        (0, 128, 128),
        (128, 128, 0),
    ],
    dtype=np.float64,
)
FACE_SHADES = np.array([0.70, 0.90, 0.55, 1.00, 0.80, 0.95])


@dataclass(eq=False)
class View:
    object_ids: np.ndarray
    faces: np.ndarray
    image: np.ndarray = None


def slab_intersection(o, d, half):
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1 = (-half - o) * inv
        t2 = (half - o) * inv
    t_near, t_far = np.minimum(t1, t2), np.maximum(t1, t2)
    parallel = d == 0.0
    if parallel.any():
        inside = np.broadcast_to(np.abs(o) <= half, d.shape)
        t_near = np.where(parallel, np.where(inside, -np.inf, np.inf), t_near)
        t_far = np.where(parallel, np.where(inside, np.inf, -np.inf), t_far)
    return t_near, t_far


def cast_rays(state, pose, camera):
    pose = np.asarray(pose, dtype=np.float64)
    H, W = camera.H, camera.W
    P = H * W
    u = (np.arange(W, dtype=np.float64) - camera.cx) / camera.fx
    v = (np.arange(H, dtype=np.float64) - camera.cy) / camera.fy
    d_camera = np.empty((H, W, 3), dtype=np.float64)
    d_camera[..., 0], d_camera[..., 1], d_camera[..., 2] = u[None, :], v[:, None], 1.0
    d = d_camera.reshape(P, 3) @ pose[:3, :3].T
    o = pose[:3, 3]

    best = np.full(P, np.inf)
    object_ids = np.full(P, SKY, dtype=np.int16)
    faces = np.full(P, NO_FACE, dtype=np.int8)

    with np.errstate(divide="ignore", invalid="ignore"):
        t = -o[1] / d[:, 1]
    hit = np.isfinite(t) & (t > _T_MIN)
    best[hit] = t[hit]
    object_ids[hit] = GROUND

    room = state.room
    if room.walls:
        half = np.array([room.extent[0] / 2.0, room.extent[1] / 2.0])
        t_near, t_far = slab_intersection(o[[0, 2]], d[:, [0, 2]], half)
        t_in, t_out = t_near.max(axis=1), t_far.min(axis=1)
        with np.errstate(invalid="ignore"):
            y_out = o[1] + t_out * d[:, 1]
            hit = (
                (t_out >= t_in)
                & (t_out > _T_MIN)
                & np.isfinite(t_out)
                & (y_out >= 0.0)
                & (y_out <= room.wall_height)
                & (t_out < best)
            )
        best[hit] = t_out[hit]
        object_ids[hit] = WALL

    for k, obj in enumerate(state.objects):
        R = obj.rotation()
        o_local = R.T @ (o - obj.center)
        d_local = d @ R
        t_near, t_far = slab_intersection(o_local, d_local, obj.size / 2.0)
        axis = t_near.argmax(axis=1)
        t_in, t_out = t_near.max(axis=1), t_far.min(axis=1)
        hit = (t_out >= t_in) & (t_in > _T_MIN) & (t_in < best)
        if not hit.any():
            continue
        best[hit] = t_in[hit]
        object_ids[hit] = k
        hit_axis = axis[hit]
        faces[hit] = (2 * hit_axis + (d_local[hit, hit_axis] < 0)).astype(np.int8)

    return View(object_ids=object_ids.reshape(H, W), faces=faces.reshape(H, W))


def flat_colors(view, pose, camera):
    image = np.empty((camera.H, camera.W, 3), dtype=np.uint8)
    image[view.object_ids == SKY] = SKY_COLOR
    image[view.object_ids == GROUND] = GROUND_COLOR
    image[view.object_ids == WALL] = WALL_COLOR
    covered = view.object_ids >= 0
    if covered.any():
        ids, faces = view.object_ids[covered], view.faces[covered]
        shade = FACE_SHADES[faces]
        image[covered] = np.round(OBJECT_COLORS[ids % len(OBJECT_COLORS)] * shade[:, None]).astype(np.uint8)
    u = (np.arange(camera.W) - camera.cx) / camera.fx
    v = (np.arange(camera.H) - camera.cy) / camera.fy
    dy = pose[1, 0] * u[None, :] + pose[1, 1] * v[:, None] + pose[1, 2]
    horizon = np.zeros((camera.H, camera.W), dtype=bool)
    horizon[:-1] = (dy[:-1] > 0) != (dy[1:] > 0)
    image[horizon & ((view.object_ids == SKY) | (view.object_ids == GROUND))] = HORIZON_COLOR
    return image


def render(scene):
    state = scene.state
    views = []
    for pose in state.camera_poses:
        view = cast_rays(state, pose, state.camera)
        view.image = flat_colors(view, pose, state.camera)
        views.append(view)
    return views


def in_view(obj, pose, camera, border):
    R, t = pose[:3, :3], pose[:3, 3]
    p = (obj.corners() - t) @ R
    if (p[:, 2] < IN_VIEW_MIN_DEPTH).any():
        return False
    u = camera.fx * p[:, 0] / p[:, 2] + camera.cx
    v = camera.fy * p[:, 1] / p[:, 2] + camera.cy
    return bool(
        (u >= border).all()
        and (u <= camera.W - 1 - border).all()
        and (v >= border).all()
        and (v <= camera.H - 1 - border).all()
    )


def visible_pixels(state, pose, camera):
    view = cast_rays(state, pose, camera)
    return {obj.name: int((view.object_ids == k).sum()) for k, obj in enumerate(state.objects)}
