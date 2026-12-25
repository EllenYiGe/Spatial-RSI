from dataclasses import dataclass

import numpy as np

from spatial_rsi.schema import Capability, ReferenceFrame
from spatial_rsi.simspace.scene import UP


@dataclass(frozen=True)
class ReferenceAnswer:
    value: str
    forward: float
    right: float
    up: float
    boundary_distance: float
    half_extent: float


def direction_components(d, forward, right):
    d = np.asarray(d, dtype=np.float64)
    return float(d @ np.asarray(forward, dtype=np.float64)), float(d @ np.asarray(right, dtype=np.float64))


def half_extent(obj, direction):
    return 0.5 * float(np.abs(obj.rotation().T @ direction) @ obj.size)


def _normalized(text):
    return ", ".join(part.strip() for part in str(text).lower().split(","))


def matching_option(label, options):
    if not options:
        return label
    keys = [key for key, text in options.items() if _normalized(text) == _normalized(label)]
    if len(keys) != 1:
        raise ValueError(
            f"the label {label!r} matches {len(keys)} options of {options}; exactly one option must state it"
        )
    return keys[0]


def direction(state, question):
    convention = question.convention
    target = state.object(question.target)
    reference = state.object(question.reference)
    pose = state.camera_pose(question.frame_index)
    camera_forward, camera_right, camera_up = pose[:3, 2], pose[:3, 0], -pose[:3, 1]
    up_axis = UP if convention.up == "world" else camera_up
    d = target.center - reference.center
    if question.reference_frame is ReferenceFrame.CAMERA:
        forward_axis, right_axis = camera_forward, camera_right
    elif question.reference_frame is ReferenceFrame.OBJECT:
        forward_axis, right_axis = reference.facing(), np.cross(reference.facing(), UP)
    else:
        raise ValueError(f"no direction in the {question.reference_frame.value}")
    forward, right = direction_components(d, forward_axis, right_axis)
    up = float(d @ up_axis)
    if convention.partition == "vertical":
        label = "above" if up > 0 else "below"
        boundary_distance = abs(up)
        extent_axis = up_axis
    else:
        lateral = "right" if right > 0 else "left"
        sagittal = "front" if forward > 0 else "back"
        label = f"{lateral}-{sagittal}"
        boundary_distance = min(abs(forward), abs(right))
        extent_axis = forward_axis
    extent = max(half_extent(obj, extent_axis) for obj in (target, reference))
    return ReferenceAnswer(
        matching_option(label, question.options), forward, right, up, float(boundary_distance), extent
    )


def reference_answer(scene):
    if scene.question.capability is not Capability.DIRECTION_AND_RELATIVE_POSITION:
        raise ValueError(f"no reference answer for {scene.question.capability.value}")
    return direction(scene.state, scene.question)
