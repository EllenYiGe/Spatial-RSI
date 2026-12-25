import math
from dataclasses import replace

import numpy as np

from spatial_rsi.schema import Capability, ReferenceFrame
from spatial_rsi.simspace.reference_answers import reference_answer
from spatial_rsi.simspace.rendering import in_view, visible_pixels
from spatial_rsi.simspace.scene import (
    OBJECT_SIZES,
    SIZE_SPREAD,
    UP,
    Camera,
    Convention,
    Question,
    Room,
    Scene,
    SceneObject,
    SceneState,
    look_at,
    yaw_rotation,
)

SCENE_TYPES = {
    "Egocentric View": "Camera Frame",
    "Specified Viewpoint": "Camera Frame",
    "Pitched Camera": "Camera Frame",
    "Counter-Aligned Frame": "Object Frame",
    "Aligned Frame": "Object Frame",
}

CAMERA = Camera.from_fov(288, 384, 62.0)
VIEWPOINT_CAMERA = Camera.from_fov(192, 256, 62.0)
EYE = np.array([0.0, 1.4, 0.0])
TRIES = 400
VIEWPOINT_TRIES = 300
MIN_PIXELS = 150
VIEWPOINT_MIN_PIXELS = 100

MIN_DEPTH_GAP = 0.5
MIN_LATERAL = 0.4
EGOCENTRIC_QUESTION = (
    "From the camera's perspective, is the {target} to the {reference}'s left-front, left-back, right-front, "
    "or right-back?"
)

VIEWPOINT_OBJECTS = ("chair", "box", "lamp", "trash can", "stool", "plant")
VIEWPOINT_MIN_BOUNDARY_DISTANCE = 0.4
VIEWPOINT_QUESTION = (
    "In frame {x} of {n}, is the {target} to the {reference}'s left-front, left-back, right-front, or right-back?"
)

FACING_DIAGONALS_DEG = (45.0, 135.0, -45.0, -135.0)
FACING_WITHIN_DEG = 3.0
MIN_COMPONENT = 0.4
OBJECT_FRAME_QUESTION = (
    "From the chair's own perspective, is the box to its left-front, left-back, right-front, or right-back?"
)

PITCHED_EYE_HEIGHT = (2.4, 2.8)
PITCHED_MIN_DEG = 30.0
RAISE = (0.9, 1.5)
MIN_UP = 0.4
UP_DIFFERENCE_RELATIVE = 0.25
UP_DIFFERENCE_M = 0.05
PITCHED_QUESTION = "Is the {target} above or below the {reference}?"


def _sized(rng, name):
    spread = SIZE_SPREAD[name]
    return np.array(OBJECT_SIZES[name], dtype=np.float64) * rng.uniform(1.0 - spread, 1.0 + spread, size=3)


def _half(camera):
    return Camera(
        H=camera.H // 2,
        W=camera.W // 2,
        fx=camera.fx / 2.0,
        fy=camera.fy / 2.0,
        cx=camera.cx / 2.0,
        cy=camera.cy / 2.0,
    )


def _yaw_towards(source_xz, destination_xz):
    d = np.asarray(destination_xz, dtype=np.float64) - np.asarray(source_xz, dtype=np.float64)
    return float(math.atan2(d[0], d[1]))


def _quadrant(forward, right):
    return (forward > 0.0, right > 0.0)


def _wrap_degrees(angle):
    return (float(angle) + 180.0) % 360.0 - 180.0


def event_frame(x, n, total_frames):
    if not 1 <= x <= n or total_frames < 1:
        raise ValueError(f"need 1 <= x <= n and total_frames >= 1, got x={x}, n={n}, total_frames={total_frames}")
    return 0 if n == 1 else int(round((x - 1) / (n - 1) * (total_frames - 1)))


def facing_angle(facing, pose):
    forward = np.asarray(pose, dtype=float)[:3, 2]
    forward = forward - float(forward @ UP) * UP
    length = float(np.linalg.norm(forward))
    if length == 0.0:
        raise ValueError("no facing angle for a camera that looks straight up or down")
    forward = forward / length
    right = np.cross(forward, UP)
    d = np.asarray(facing, dtype=float)
    return float(np.degrees(np.arctan2(-float(d @ right), float(d @ forward))))


def egocentric_view(rng):
    sagittal, lateral = float(rng.choice((-1.0, 1.0))), float(rng.choice((-1.0, 1.0)))
    check_camera = _half(CAMERA)
    for _ in range(TRIES):
        reference_size = _sized(rng, "refrigerator")
        target_size = np.array(OBJECT_SIZES["window"], dtype=np.float64) * rng.uniform(0.75, 1.0, size=3)
        reference_depth, reference_x = rng.uniform(3.4, 4.4), rng.uniform(-0.5, 0.5)
        target_depth = reference_depth + sagittal * rng.uniform(1.2, 1.9)
        target_x = reference_x + lateral * rng.uniform(0.9, 1.3)
        if not 2.0 <= target_depth <= 6.4:
            continue
        reference_xz, target_xz = np.array([reference_x, -reference_depth]), np.array([target_x, -target_depth])
        spread = math.radians(30.0)
        reference = SceneObject(
            "refrigerator",
            [reference_x, reference_size[1] / 2.0, -reference_depth],
            reference_size,
            yaw=_yaw_towards(reference_xz, (0.0, 0.0)) + rng.uniform(-spread, spread),
        )
        target = SceneObject(
            "window",
            [target_x, target_size[1] / 2.0, -target_depth],
            target_size,
            yaw=_yaw_towards(target_xz, (0.0, 0.0)) + rng.uniform(-spread, spread),
        )
        middle = (reference.center + target.center) / 2.0
        pose = look_at(EYE, [middle[0], 0.9, middle[2]])
        state = SceneState([reference, target], Room(extent=(10.0, 14.0)), CAMERA, pose, [0])
        if not all(in_view(obj, pose, CAMERA, border=4.0) for obj in state.objects):
            continue
        question = Question(
            EGOCENTRIC_QUESTION.format(target="window", reference="refrigerator"),
            Capability.DIRECTION_AND_RELATIVE_POSITION,
            "window",
            "refrigerator",
            ReferenceFrame.CAMERA,
        )
        scene = Scene(state, question)
        answer = reference_answer(scene)
        if abs(answer.forward) < MIN_DEPTH_GAP + 2.0 * answer.half_extent or abs(answer.right) < MIN_LATERAL:
            continue
        if min(visible_pixels(state, pose, check_camera).values()) < MIN_PIXELS:
            continue
        return scene
    raise RuntimeError(f"egocentric_view: no scene in {TRIES} tries")


def specified_viewpoint(rng):
    total = int(rng.choice((48, 60, 90, 120)))
    n = int(rng.choice((8, 16)))
    x = int(rng.integers(n // 2 + 1, n + 1))
    frames = [event_frame(k, n, total) for k in range(1, n + 1)]
    named = event_frame(x, n, total)
    sweep = float(rng.choice((-1.0, 1.0))) * math.radians(rng.uniform(80.0, 120.0))
    yaw0 = rng.uniform(-math.pi, math.pi)

    def heading(frame):
        return yaw_rotation(yaw0 + sweep * frame / (total - 1)) @ np.array([0.0, 0.0, -1.0])

    poses = np.stack([look_at(EYE, EYE + heading(frame) - [0.0, 0.15, 0.0]) for frame in frames])
    pose = poses[frames.index(named)]
    forward = heading(named)
    right = np.cross(forward, UP)
    names = [str(name) for name in rng.choice(VIEWPOINT_OBJECTS, size=2, replace=False)]
    for _ in range(VIEWPOINT_TRIES):
        reference_size, target_size = _sized(rng, names[1]), _sized(rng, names[0])
        reference_xz = EYE + forward * rng.uniform(3.5, 4.5)
        phi = rng.uniform(0.0, 2.0 * math.pi)
        distance = rng.uniform(1.0, 1.5)
        offset = distance * (math.cos(phi) * forward + math.sin(phi) * right)
        reference = SceneObject(
            names[1],
            [reference_xz[0], reference_size[1] / 2.0, reference_xz[2]],
            reference_size,
            yaw=rng.uniform(-math.pi, math.pi),
        )
        target_xz = reference_xz + offset
        target = SceneObject(
            names[0],
            [target_xz[0], target_size[1] / 2.0, target_xz[2]],
            target_size,
            yaw=rng.uniform(-math.pi, math.pi),
        )
        state = SceneState([target, reference], Room(extent=(14.0, 14.0)), VIEWPOINT_CAMERA, poses, frames)
        question = Question(
            VIEWPOINT_QUESTION.format(x=x, n=n, target=names[0], reference=names[1]),
            Capability.DIRECTION_AND_RELATIVE_POSITION,
            names[0],
            names[1],
            ReferenceFrame.CAMERA,
            frame_index=named,
        )
        scene = Scene(state, question)
        at_named = reference_answer(scene)
        at_first = reference_answer(Scene(state, replace(question, frame_index=None)))
        if at_named.boundary_distance < VIEWPOINT_MIN_BOUNDARY_DISTANCE or at_named.value == at_first.value:
            continue
        if not all(in_view(obj, pose, VIEWPOINT_CAMERA, border=2.0) for obj in state.objects):
            continue
        if min(visible_pixels(state, pose, VIEWPOINT_CAMERA).values()) < VIEWPOINT_MIN_PIXELS:
            continue
        return scene
    raise RuntimeError(f"specified_viewpoint: no scene in {VIEWPOINT_TRIES} tries")


def _object_frame_pair(reference_size, target_size, depth, x, yaw, forward, right, target_yaw):
    reference = SceneObject("chair", [x, reference_size[1] / 2.0, -depth], reference_size, yaw=yaw)
    forward_axis, right_axis = reference.facing(), np.cross(reference.facing(), UP)
    center = reference.center + forward * forward_axis + right * right_axis
    target = SceneObject("box", [center[0], target_size[1] / 2.0, center[2]], target_size, yaw=target_yaw)
    middle = (reference.center + target.center) / 2.0
    return reference, target, look_at(EYE, [middle[0], 0.5, middle[2]])


def object_frame(rng):
    check_camera = _half(CAMERA)
    for _ in range(TRIES):
        reference_size, target_size = _sized(rng, "chair"), _sized(rng, "box")
        depth, x = rng.uniform(3.0, 4.0), rng.uniform(-0.6, 0.6)
        wanted = float(rng.choice(FACING_DIAGONALS_DEG)) + float(rng.uniform(-0.8, 0.8)) * FACING_WITHIN_DEG
        forward = rng.uniform(0.6, 1.3) * float(rng.choice((-1.0, 1.0)))
        right = rng.uniform(0.6, 1.3) * float(rng.choice((-1.0, 1.0)))
        target_yaw = float(rng.uniform(-math.pi, math.pi))
        yaw = math.pi + math.radians(wanted)
        for _step in range(8):
            reference, target, pose = _object_frame_pair(
                reference_size, target_size, depth, x, yaw, forward, right, target_yaw
            )
            error = _wrap_degrees(facing_angle(reference.facing(), pose) - wanted)
            if abs(error) < 0.05:
                break
            yaw -= math.radians(error)
        if abs(_wrap_degrees(wanted - round(wanted / 45.0) * 45.0)) + abs(error) > FACING_WITHIN_DEG:
            continue
        state = SceneState([reference, target], Room(extent=(10.0, 14.0)), CAMERA, pose, [0])
        if not all(in_view(obj, pose, CAMERA, border=4.0) for obj in state.objects):
            continue
        question = Question(
            OBJECT_FRAME_QUESTION,
            Capability.DIRECTION_AND_RELATIVE_POSITION,
            "box",
            "chair",
            ReferenceFrame.OBJECT,
        )
        scene = Scene(state, question)
        in_object_frame = reference_answer(scene)
        in_camera_frame = reference_answer(Scene(state, replace(question, reference_frame=ReferenceFrame.CAMERA)))
        if min(abs(in_object_frame.forward), abs(in_object_frame.right)) < MIN_COMPONENT:
            continue
        if _quadrant(in_object_frame.forward, in_object_frame.right) == _quadrant(
            in_camera_frame.forward, in_camera_frame.right
        ):
            continue
        if min(visible_pixels(state, pose, check_camera).values()) < MIN_PIXELS:
            continue
        return scene
    raise RuntimeError(f"object_frame: no scene in {TRIES} tries")


def pitched_camera(rng):
    check_camera = _half(CAMERA)
    for _ in range(TRIES):
        target_is_raised = bool(rng.integers(0, 2))
        box_size = _sized(rng, "box")
        window_size = np.array(OBJECT_SIZES["window"], dtype=np.float64) * rng.uniform(0.6, 0.85, size=3)
        box_depth, window_depth = rng.uniform(2.2, 3.4), rng.uniform(2.2, 3.4)
        box_x, window_x = rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)
        window_y = box_size[1] + rng.uniform(*RAISE)
        box = SceneObject("box", [box_x, box_size[1] / 2.0, -box_depth], box_size, yaw=float(rng.uniform(-0.4, 0.4)))
        window = SceneObject("window", [window_x, window_y, -window_depth], window_size, yaw=0.0)
        target, reference = (window, box) if target_is_raised else (box, window)
        eye = np.array([0.0, rng.uniform(*PITCHED_EYE_HEIGHT), 0.0])
        look = np.array([(box_x + window_x) / 2.0, 0.0, -(box_depth + window_depth) / 2.0 + rng.uniform(-0.3, 0.3)])
        line_of_sight = look - eye
        pitch = math.degrees(math.atan2(-line_of_sight[1], math.hypot(line_of_sight[0], line_of_sight[2])))
        if pitch < PITCHED_MIN_DEG:
            continue
        pose = look_at(eye, look)
        state = SceneState([reference, target], Room(extent=(10.0, 14.0)), CAMERA, pose, [0])
        if not all(in_view(obj, pose, CAMERA, border=4.0) for obj in state.objects):
            continue
        question = Question(
            PITCHED_QUESTION.format(target=target.name, reference=reference.name),
            Capability.DIRECTION_AND_RELATIVE_POSITION,
            target.name,
            reference.name,
            ReferenceFrame.CAMERA,
            options={"A": "above", "B": "below"},
            convention=Convention(partition="vertical"),
        )
        scene = Scene(state, question)
        world_up = reference_answer(scene).up
        camera_up = reference_answer(
            Scene(state, replace(question, convention=Convention(up="camera", partition="vertical")))
        ).up
        if (
            abs(world_up) < MIN_UP
            or abs(world_up - camera_up)
            <= 2.0 * UP_DIFFERENCE_RELATIVE * max(abs(world_up), abs(camera_up)) + UP_DIFFERENCE_M
        ):
            continue
        if min(visible_pixels(state, pose, check_camera).values()) < MIN_PIXELS:
            continue
        return scene
    raise RuntimeError(f"pitched_camera: no scene in {TRIES} tries")


BUILDERS = {
    "Egocentric View": egocentric_view,
    "Specified Viewpoint": specified_viewpoint,
    "Pitched Camera": pitched_camera,
    "Counter-Aligned Frame": object_frame,
    "Aligned Frame": object_frame,
}


def scene_type(scene):
    question = scene.question
    if question.reference_frame is ReferenceFrame.OBJECT:
        reference = scene.state.object(question.reference)
        angle = facing_angle(reference.facing(), scene.state.camera_pose(question.frame_index))
        return "Aligned Frame" if abs(angle) < 90.0 else "Counter-Aligned Frame"
    if question.reference_frame is not ReferenceFrame.CAMERA:
        raise ValueError(f"no scene type for a direction in the {question.reference_frame.value}")
    if question.convention.partition == "vertical":
        return "Pitched Camera"
    if question.frame_index is not None:
        return "Specified Viewpoint"
    return "Egocentric View"


def generate(rng, requested):
    if requested not in BUILDERS:
        raise ValueError(f"unknown scene type {requested!r}; known: {list(BUILDERS)}")
    for _ in range(TRIES):
        scene = BUILDERS[requested](rng)
        if scene_type(scene) == requested:
            return scene
    raise RuntimeError(f"generate: no {requested} scene in {TRIES} tries")
