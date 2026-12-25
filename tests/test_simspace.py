from dataclasses import replace
from functools import lru_cache

import numpy as np

from spatial_rsi.schema import Capability, ReferenceFrame
from spatial_rsi.simspace.generators import GENERATORS
from spatial_rsi.simspace.generators.direction import SCENE_TYPES, event_frame, generate, scene_type
from spatial_rsi.simspace.reference_answers import matching_option, reference_answer
from spatial_rsi.simspace.rendering import SKY, render
from spatial_rsi.simspace.scene import UP, Camera, Convention, Question, Room, Scene, SceneObject, SceneState, look_at
from spatial_rsi.simspace.transformations import applicable, permutation, reflection, scaling

ROWS = {
    "Direction (Camera)": ("Egocentric View", "Specified Viewpoint", "Pitched Camera"),
    "Direction (Object)": ("Counter-Aligned Frame", "Aligned Frame"),
}
FRAMES = {"Direction (Camera)": ReferenceFrame.CAMERA, "Direction (Object)": ReferenceFrame.OBJECT}
QUADRANT = ("Egocentric View", "Specified Viewpoint", "Counter-Aligned Frame", "Aligned Frame")
DRAWS = range(5)
TEXT = "Is the box to the chair's left-front, left-back, right-front, or right-back?"


@lru_cache(maxsize=None)
def _scene(requested, draw):
    return generate(np.random.default_rng(draw), requested)


def _scenes(requested_types):
    return [_scene(requested, draw) for requested in requested_types for draw in DRAWS]


def _pair(chair, box, pose, reference_frame, convention=Convention(), room=Room()):
    state = SceneState([chair, box], room, Camera.from_fov(4, 4, 90.0), pose, [0])
    question = Question(
        TEXT, Capability.DIRECTION_AND_RELATIVE_POSITION, "box", "chair", reference_frame, convention=convention
    )
    return Scene(state, question)


def _quadrant(forward, right):
    return f"{'right' if right > 0 else 'left'}-{'front' if forward > 0 else 'back'}"


def _words(scene):
    answer = reference_answer(scene)
    return (scene.question.options or {}).get(answer.value, answer.value).split("-")


def _raises(error, function, *arguments, **named):
    try:
        function(*arguments, **named)
    except error:
        return True
    return False


def test_a_scene_supplies_the_geometry_and_the_question():
    for scene in _scenes(SCENE_TYPES):
        state, question = scene.state, scene.question
        assert state.camera_poses.shape == (len(state.frame_indices), 4, 4)
        for obj in state.objects:
            assert obj.center.shape == (3,) and obj.size.shape == (3,) and isinstance(obj.yaw, float)
        assert question.text
        assert {question.target, question.reference} <= {obj.name for obj in state.objects}
        assert isinstance(question.reference_frame, ReferenceFrame)
        assert question.convention.up in ("world", "camera")
        assert question.convention.partition in ("quadrant", "vertical")


def test_each_scene_type_of_direction_is_built():
    assert GENERATORS[Capability.DIRECTION_AND_RELATIVE_POSITION] is generate
    assert sorted(SCENE_TYPES) == sorted(name for row in ROWS.values() for name in row)
    for row, requested_types in ROWS.items():
        for requested in requested_types:
            assert SCENE_TYPES[requested] == FRAMES[row].value
            for draw in DRAWS:
                scene = _scene(requested, draw)
                assert scene_type(scene) == requested
                assert scene.question.reference_frame is FRAMES[row]
                assert scene.question.capability is Capability.DIRECTION_AND_RELATIVE_POSITION


def test_a_generator_builds_the_same_scene_from_the_same_draw():
    for requested in SCENE_TYPES:
        first = generate(np.random.default_rng(3), requested)
        second = generate(np.random.default_rng(3), requested)
        assert first.question == second.question
        assert np.array_equal(first.state.camera_poses, second.state.camera_poses)
        for a, b in zip(first.state.objects, second.state.objects):
            assert a.name == b.name and a.yaw == b.yaw
            assert np.array_equal(a.center, b.center) and np.array_equal(a.size, b.size)


def test_the_reference_answer_is_computed_from_the_geometry_and_the_question():
    for scene in _scenes(("Egocentric View",)):
        state, question = scene.state, scene.question
        d = state.object(question.target).center - state.object(question.reference).center
        pose = state.camera_poses[0]
        assert reference_answer(scene).value == _quadrant(float(d @ pose[:3, 2]), float(d @ pose[:3, 0]))


def test_a_specified_viewpoint_is_the_camera_of_the_frame_that_the_question_names():
    assert [event_frame(x, 8, 48) for x in range(1, 9)] == [0, 7, 13, 20, 27, 34, 40, 47]
    for scene in _scenes(("Specified Viewpoint",)):
        state, question = scene.state, scene.question
        assert (
            f"frame {state.frame_indices.index(question.frame_index) + 1} of {len(state.frame_indices)}"
            in question.text
        )
        d = state.object(question.target).center - state.object(question.reference).center
        named, first = state.camera_pose(question.frame_index), state.camera_poses[0]
        assert reference_answer(scene).value == _quadrant(float(d @ named[:3, 2]), float(d @ named[:3, 0]))
        assert reference_answer(scene).value != _quadrant(float(d @ first[:3, 2]), float(d @ first[:3, 0]))


def test_a_pitched_camera_asks_whether_the_target_is_above_or_below_the_reference():
    for scene in _scenes(("Pitched Camera",)):
        state, question = scene.state, scene.question
        assert state.camera_poses[0][1, 2] < 0
        higher = state.object(question.target).center[1] > state.object(question.reference).center[1]
        assert question.options[reference_answer(scene).value] == ("above" if higher else "below")


def test_above_and_below_follow_the_up_axis_of_the_convention():
    chair, box = SceneObject("chair", (0.0, 0.5, -3.0), (0.5, 0.9, 0.5)), SceneObject(
        "box", (0.0, 1.0, -2.0), (0.4, 0.3, 0.4)
    )
    pose = look_at((0.0, 2.6, 0.0), (0.0, 0.0, -2.6))
    world = _pair(chair, box, pose, ReferenceFrame.CAMERA, Convention(up="world", partition="vertical"))
    camera = _pair(chair, box, pose, ReferenceFrame.CAMERA, Convention(up="camera", partition="vertical"))
    assert reference_answer(world).value == "above"
    assert reference_answer(camera).value == "below"


def test_the_reference_faces_toward_the_camera_in_a_counter_aligned_frame_and_away_in_an_aligned_frame():
    for requested, sign in (("Counter-Aligned Frame", -1.0), ("Aligned Frame", 1.0)):
        for scene in _scenes((requested,)):
            facing = scene.state.object(scene.question.reference).facing()
            assert sign * float(facing @ scene.state.camera_poses[0][:3, 2]) > 0


def test_the_object_frame_gives_the_direction_of_a_target_in_the_frame_of_the_reference_object():
    chair = SceneObject("chair", (0.0, 0.5, -4.0), (0.5, 0.9, 0.5), yaw=0.0)
    box = SceneObject("box", (1.0, 0.5, -3.0), (0.4, 0.3, 0.4), yaw=np.pi / 2)
    pose = look_at((0.0, 0.5, 0.0), (0.0, 0.5, -4.0))
    in_object_frame = _pair(chair, box, pose, ReferenceFrame.OBJECT)
    in_camera_frame = _pair(chair, box, pose, ReferenceFrame.CAMERA)
    assert reference_answer(in_object_frame).value == "left-front"
    assert reference_answer(in_camera_frame).value == "right-back"
    assert reference_answer(permutation(in_object_frame)).value == "left-back"
    assert reference_answer(permutation(in_camera_frame)).value == "left-front"


def test_a_component_of_zero_counts_as_left_back_or_below():
    chair, box = SceneObject("chair", (0.0, 0.5, -4.0), (0.5, 0.9, 0.5)), SceneObject(
        "box", (1.0, 0.5, -4.0), (0.4, 0.3, 0.4)
    )
    pose = look_at((0.0, 0.5, 0.0), (0.0, 0.5, -4.0))
    assert reference_answer(_pair(chair, box, pose, ReferenceFrame.CAMERA)).value == "right-back"
    vertical = _pair(chair, box, pose, ReferenceFrame.CAMERA, Convention(partition="vertical"))
    assert reference_answer(vertical).value == "below"


def test_scaling_multiplies_distances_and_keeps_directions():
    for row in ROWS.values():
        for scene in _scenes(row):
            before, after = reference_answer(scene), reference_answer(scaling(scene))
            assert after.value == before.value
            assert np.allclose(
                (after.forward, after.right, after.up),
                (1.5 * before.forward, 1.5 * before.right, 1.5 * before.up),
            )
    chair, box = SceneObject("chair", (1.0, 0.5, -4.0), (1.0, 1.0, 2.0), yaw=0.3), SceneObject(
        "box", (0.0, 0.2, -3.0), (0.4, 0.4, 0.4)
    )
    scene = _pair(
        chair, box, look_at((0.0, 1.4, 0.0), (0.0, 1.4, -1.0)), ReferenceFrame.CAMERA, room=Room((10.0, 14.0))
    )
    scaled = scaling(scene).state
    assert np.allclose(scaled.objects[0].center, (1.5, 0.75, -6.0))
    assert np.allclose(scaled.objects[0].size, (1.5, 1.5, 3.0))
    assert scaled.objects[0].yaw == 0.3
    assert np.allclose(scaled.camera_poses[0][:3, 3], (0.0, 2.1, 0.0))
    assert np.array_equal(scaled.camera_poses[0][:3, :3], scene.state.camera_poses[0][:3, :3])
    assert np.allclose(scaled.room.extent, (15.0, 21.0)) and np.isclose(scaled.room.wall_height, 3.9)


def test_reflection_exchanges_left_and_right():
    exchanged = {"left": "right", "right": "left"}
    for scene in _scenes(QUADRANT):
        lateral, sagittal = _words(scene)
        assert _words(reflection(scene)) == [exchanged[lateral], sagittal]
    for scene in _scenes(("Pitched Camera",)):
        assert _words(reflection(scene)) == _words(scene)


def test_permutation_reverses_the_answer_in_the_camera_frame():
    reversed_word = {
        "left": "right",
        "right": "left",
        "front": "back",
        "back": "front",
        "above": "below",
        "below": "above",
    }
    for scene in _scenes(ROWS["Direction (Camera)"]):
        assert _words(permutation(scene)) == [reversed_word[word] for word in _words(scene)]


def test_permutation_recomputes_the_answer_in_the_object_frame():
    for scene in _scenes(ROWS["Direction (Object)"]):
        permuted = permutation(scene)
        state, question = permuted.state, permuted.question
        reference = state.object(question.reference)
        d = state.object(question.target).center - reference.center
        forward, right = float(d @ reference.facing()), float(d @ np.cross(reference.facing(), UP))
        assert reference_answer(permuted).value == _quadrant(forward, right)


def test_permutation_exchanges_target_and_reference_in_the_question_while_the_state_stays_fixed():
    for scene in _scenes(SCENE_TYPES):
        question = scene.question
        permuted = permutation(scene)
        assert permuted.state is scene.state
        assert (permuted.question.target, permuted.question.reference) == (question.reference, question.target)
        assert permuted.question.text != question.text
        assert permutation(permuted).question == question
    assert permutation(_scene("Egocentric View", 0)).question.text == (
        "From the camera's perspective, is the refrigerator to the window's left-front, left-back, right-front, "
        "or right-back?"
    )


def test_a_question_that_does_not_name_both_objects_once_cannot_be_permuted():
    scene = _scene("Egocentric View", 0)
    unnamed = Scene(scene.state, replace(scene.question, text="Which object is farther from the camera?"))
    assert applicable(scene) == ["identity", "scaling", "reflection", "permutation"]
    assert applicable(unnamed) == ["identity", "scaling", "reflection"]
    assert _raises(ValueError, permutation, unnamed)


def test_reflecting_twice_returns_the_scene_state():
    for scene in _scenes(SCENE_TYPES):
        state, twice = scene.state, reflection(reflection(scene)).state
        assert np.isclose(twice.camera.cx, state.camera.cx)
        assert np.allclose(twice.camera_poses, state.camera_poses)
        for obj, again in zip(state.objects, twice.objects):
            assert np.allclose(again.center, obj.center) and np.isclose(again.yaw, obj.yaw)
            assert np.allclose(again.size, obj.size)


def test_views_show_the_objects_in_flat_colors():
    for requested in SCENE_TYPES:
        scene = _scene(requested, 0)
        state = scene.state
        views = render(scene)
        assert len(views) == len(state.frame_indices)
        named = views[state.frame_indices.index(scene.question.frame_index or state.frame_indices[0])]
        assert named.image.shape == (state.camera.H, state.camera.W, 3) and named.image.dtype == np.uint8
        for k in range(len(state.objects)):
            colors = np.unique(named.image[named.object_ids == k], axis=0)
            assert 1 <= len(colors) <= 6


def test_a_view_shows_each_object_where_the_geometry_puts_it():
    chair, box = SceneObject("chair", (0.0, 1.0, -5.0), (2.0, 2.0, 2.0)), SceneObject(
        "box", (2.5, 1.0, -5.0), (2.0, 2.0, 2.0)
    )
    scene = _pair(chair, box, look_at((0.0, 1.0, 0.0), (0.0, 1.0, -5.0)), ReferenceFrame.CAMERA)
    view = render(scene)[0]
    assert view.object_ids[2].tolist() == [SKY, SKY, 0, 1]
    assert tuple(view.image[2, 2]) != tuple(view.image[2, 3])
    assert reference_answer(scene).value == "right-back"


def test_the_views_of_a_reflected_scene_are_mirrored():
    for requested in SCENE_TYPES:
        scene = _scene(requested, 0)
        for view, mirrored in zip(render(scene), render(reflection(scene))):
            assert np.array_equal(mirrored.object_ids, view.object_ids[:, ::-1])


def test_a_question_without_a_reference_answer_raises_an_error():
    scene = _scene("Egocentric View", 0)
    cardinal = Scene(scene.state, replace(scene.question, reference_frame=ReferenceFrame.CARDINAL))
    assert _raises(ValueError, reference_answer, cardinal)
    assert _raises(ValueError, scene_type, cardinal)
    assert _raises(ValueError, replace, scene.question, reference_frame="Side Frame")
    assert _raises(ValueError, matching_option, "above", {"A": "left", "B": "right"})
    assert _raises(ValueError, matching_option, "above", {"A": "above", "B": "Above"})
    assert _raises(ValueError, generate, np.random.default_rng(0), "Side View")


def test_a_scene_state_with_values_that_are_not_finite_and_positive_raises_an_error():
    chair, box = SceneObject("chair", (0, 0.5, -4), (0.5, 1.0, 0.5)), SceneObject("box", (1, 0.5, -3), (0.4, 0.3, 0.4))
    pose = look_at((0, 1.4, 0), (0, 1.4, -1))
    assert _raises(ValueError, Room, (float("nan"), 14.0))
    assert _raises(ValueError, Room, (10.0, 14.0), 0.0)
    assert _raises(ValueError, Camera, 4, 4, 0.0, 2.0, 2.0, 2.0)
    assert _raises(ValueError, SceneState, [chair, box], Room(), Camera.from_fov(4, 4, 90.0), pose * float("nan"), [0])
    straight_down = look_at((0, 3.0, 0), (0, 0, 0))
    assert _raises(ValueError, scene_type, _pair(chair, box, straight_down, ReferenceFrame.OBJECT))
