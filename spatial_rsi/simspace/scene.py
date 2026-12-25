import itertools
from dataclasses import dataclass

import numpy as np

from spatial_rsi.schema import Capability, ReferenceFrame

_EPS = 1e-9

UP = np.array([0.0, 1.0, 0.0])

OBJECT_SIZES = {
    "chair": (0.50, 0.90, 0.50),
    "stool": (0.40, 0.50, 0.40),
    "refrigerator": (0.75, 1.75, 0.70),
    "lamp": (0.30, 1.50, 0.30),
    "plant": (0.50, 1.00, 0.50),
    "trash can": (0.30, 0.45, 0.30),
    "box": (0.40, 0.30, 0.40),
    "window": (1.20, 1.20, 0.10),
}
SIZE_SPREAD = {
    "chair": 0.20,
    "stool": 0.20,
    "refrigerator": 0.15,
    "lamp": 0.30,
    "plant": 0.40,
    "trash can": 0.30,
    "box": 0.40,
}

_CORNER_SIGNS = np.array(list(itertools.product((-0.5, 0.5), repeat=3)), dtype=np.float64)


def yaw_rotation(yaw):
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def look_at(position, target):
    position = np.asarray(position, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - position
    n = np.linalg.norm(forward)
    if n < _EPS:
        raise ValueError("look_at: position and target coincide")
    forward = forward / n
    right = np.cross(forward, UP)
    rn = np.linalg.norm(right)
    right = np.array([1.0, 0.0, 0.0]) if rn < 1e-6 else right / rn
    down = np.cross(forward, right)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = right, down, forward, position
    return pose


def intrinsics(H, W, fov_x_deg):
    if not 0.0 < fov_x_deg < 180.0:
        raise ValueError(f"fov_x_deg must be in (0, 180), got {fov_x_deg}")
    fx = (W / 2.0) / float(np.tan(np.deg2rad(fov_x_deg) / 2.0))
    return fx, fx, W / 2.0, H / 2.0


@dataclass(eq=False)
class SceneObject:
    name: str
    center: np.ndarray
    size: np.ndarray
    yaw: float = 0.0

    def __post_init__(self):
        self.center = np.array(self.center, dtype=np.float64)
        self.size = np.array(self.size, dtype=np.float64)
        if self.center.shape != (3,) or self.size.shape != (3,):
            raise ValueError(f"object {self.name!r}: center and size must have shape (3,)")
        self.yaw = float(self.yaw)
        if not (np.isfinite(self.center).all() and np.isfinite(self.size).all() and np.isfinite(self.yaw)):
            raise ValueError(f"object {self.name!r}: center, size and yaw must be finite")
        if not (self.size > 0).all():
            raise ValueError(f"object {self.name!r}: size must be positive, got {self.size.tolist()}")

    def rotation(self):
        return yaw_rotation(self.yaw)

    def facing(self):
        return self.rotation() @ np.array([0.0, 0.0, 1.0])

    def corners(self):
        return self.center + (_CORNER_SIGNS * self.size) @ self.rotation().T


@dataclass(frozen=True)
class Room:
    extent: tuple = None
    wall_height: float = 2.6
    walls: bool = True

    def __post_init__(self):
        if self.extent is not None:
            extent = tuple(float(v) for v in self.extent)
            if len(extent) != 2 or not np.isfinite(extent).all() or min(extent) <= 0:
                raise ValueError(f"the room extent must be two positive lengths, got {self.extent}")
            object.__setattr__(self, "extent", extent)
        wall_height = float(self.wall_height)
        if not np.isfinite(wall_height) or wall_height <= 0:
            raise ValueError(f"the wall height must be a positive length, got {self.wall_height}")
        object.__setattr__(self, "wall_height", wall_height)
        object.__setattr__(self, "walls", bool(self.walls) and self.extent is not None)


@dataclass(frozen=True)
class Camera:
    H: int
    W: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        finite = np.isfinite([self.fx, self.fy, self.cx, self.cy]).all()
        if min(self.H, self.W) < 1 or not finite or min(self.fx, self.fy) <= 0:
            raise ValueError(f"the camera must have a positive image size and positive focal lengths, got {self}")

    @classmethod
    def from_fov(cls, H, W, fov_x_deg):
        fx, fy, cx, cy = intrinsics(H, W, fov_x_deg)
        return cls(H=int(H), W=int(W), fx=fx, fy=fy, cx=cx, cy=cy)


@dataclass(eq=False)
class SceneState:
    objects: list
    room: Room
    camera: Camera
    camera_poses: np.ndarray
    frame_indices: list

    def __post_init__(self):
        self.objects = list(self.objects)
        names = [o.name for o in self.objects]
        if len(set(names)) != len(names):
            raise ValueError(f"object names must be unique, got {names}")
        self.camera_poses = np.array(self.camera_poses, dtype=np.float64)
        if self.camera_poses.shape == (4, 4):
            self.camera_poses = self.camera_poses[None]
        if self.camera_poses.ndim != 3 or self.camera_poses.shape[1:] != (4, 4):
            raise ValueError(f"camera poses must have shape (N, 4, 4), got {self.camera_poses.shape}")
        if not np.isfinite(self.camera_poses).all():
            raise ValueError("camera poses must be finite")
        self.frame_indices = [int(i) for i in self.frame_indices]
        if len(self.frame_indices) != len(self.camera_poses):
            raise ValueError(f"{len(self.camera_poses)} camera poses but {len(self.frame_indices)} frame indices")
        if len(set(self.frame_indices)) != len(self.frame_indices):
            raise ValueError(f"frame indices must be unique, got {self.frame_indices}")

    def object(self, name):
        for o in self.objects:
            if o.name == name:
                return o
        raise KeyError(f"no object named {name!r}; the scene state has {[o.name for o in self.objects]}")

    def camera_pose(self, frame_index=None):
        if frame_index is None:
            return self.camera_poses[0]
        if frame_index not in self.frame_indices:
            raise KeyError(f"frame {frame_index} is not one of the frame indices {self.frame_indices}")
        return self.camera_poses[self.frame_indices.index(frame_index)]


@dataclass(frozen=True)
class Convention:
    up: str = "world"
    partition: str = "quadrant"

    def __post_init__(self):
        if self.up not in ("world", "camera"):
            raise ValueError(f"up must be 'world' or 'camera', got {self.up!r}")
        if self.partition not in ("quadrant", "vertical"):
            raise ValueError(f"partition must be 'quadrant' or 'vertical', got {self.partition!r}")


@dataclass(frozen=True)
class Question:
    text: str
    capability: Capability
    target: str
    reference: str
    reference_frame: ReferenceFrame
    frame_index: int = None
    options: dict = None
    convention: Convention = Convention()

    def __post_init__(self):
        object.__setattr__(self, "capability", Capability(self.capability))
        object.__setattr__(self, "reference_frame", ReferenceFrame(self.reference_frame))


@dataclass(eq=False)
class Scene:
    state: SceneState
    question: Question
