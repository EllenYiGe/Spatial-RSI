import re
from dataclasses import replace

import numpy as np

from spatial_rsi.simspace.scene import Room, Scene, SceneObject, SceneState

SCALING = 1.5
MIRROR = np.diag([-1.0, 1.0, 1.0, 1.0])

_WORD_EDGE = r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])"


def identity(scene):
    return scene


def scaling(scene):
    state = scene.state
    camera_poses = state.camera_poses.copy()
    camera_poses[:, :3, 3] *= SCALING
    room = state.room
    if room.extent is not None:
        room = Room(
            extent=(room.extent[0] * SCALING, room.extent[1] * SCALING),
            wall_height=room.wall_height * SCALING,
            walls=room.walls,
        )
    objects = [SceneObject(obj.name, obj.center * SCALING, obj.size * SCALING, obj.yaw) for obj in state.objects]
    return Scene(SceneState(objects, room, state.camera, camera_poses, state.frame_indices), scene.question)


def reflection(scene):
    state = scene.state
    camera = replace(state.camera, cx=(state.camera.W - 1.0) - state.camera.cx)
    camera_poses = MIRROR @ state.camera_poses @ MIRROR
    objects = [SceneObject(obj.name, obj.center * [-1.0, 1.0, 1.0], obj.size, -obj.yaw) for obj in state.objects]
    return Scene(SceneState(objects, state.room, camera, camera_poses, state.frame_indices), scene.question)


def exchange_roles(text, target, reference):
    text, target, reference = str(text or ""), str(target or "").strip(), str(reference or "").strip()
    if not text or not target or not reference or target.lower() == reference.lower():
        return None
    target_word = re.compile(_WORD_EDGE % re.escape(target), re.IGNORECASE)
    reference_word = re.compile(_WORD_EDGE % re.escape(reference), re.IGNORECASE)
    if len(target_word.findall(text)) != 1 or len(reference_word.findall(text)) != 1:
        return None
    at_target, at_reference = target_word.search(text), reference_word.search(text)
    if not (at_target.end() <= at_reference.start() or at_reference.end() <= at_target.start()):
        return None
    (first, first_word), (second, second_word) = sorted(
        [(at_target, reference), (at_reference, target)], key=lambda pair: pair[0].start()
    )
    return text[: first.start()] + first_word + text[first.end() : second.start()] + second_word + text[second.end() :]


def permutation(scene):
    question = scene.question
    text = exchange_roles(question.text, question.target, question.reference)
    if text is None:
        raise ValueError("permutation needs a question that names the target and the reference once each")
    return Scene(scene.state, replace(question, text=text, target=question.reference, reference=question.target))


TRANSFORMATIONS = {"identity": identity, "scaling": scaling, "reflection": reflection, "permutation": permutation}


def applicable(scene):
    question = scene.question
    names = ["identity", "scaling", "reflection"]
    if exchange_roles(question.text, question.target, question.reference) is not None:
        names.append("permutation")
    return names
