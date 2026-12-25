import numpy as np

from spatial_rsi.config import load_config
from spatial_rsi.empirical_validation import adds_exemplars_only, adopt, net_wins, query_outcome, restore_default
from spatial_rsi.geometric_feedback import loss, numerical_tolerance, pass_condition, scenes_with_recorded_pass
from spatial_rsi.inference import select_answer
from spatial_rsi.memory import Memory, ValidationRun, update
from spatial_rsi.schema import Capability
from spatial_rsi.simspace.generators.direction import generate
from spatial_rsi.simspace.reference_answers import reference_answer
from spatial_rsi.simspace.transformations import permutation
from spatial_rsi.workflow import Workflow

CONFIG = load_config()
TOLERANCES = CONFIG.tolerances
COMPARISON = CONFIG.tolerances.comparison
MARGIN = CONFIG.adoption.margin
DIRECTION = Capability.DIRECTION_AND_RELATIVE_POSITION
GEOMETRIC_TOOLS = {"reconstruct", "distance", "ego_motion"}
DEFAULT = Workflow(
    procedure=("Locate the target and the reference.", "Compare their positions."),
    conventions=("Left and right follow the camera.",),
    exemplars=("first program",),
)
REVISION = Workflow(
    procedure=("Reconstruct the scene.", "Compare the positions of the target and the reference."),
    conventions=DEFAULT.conventions,
    exemplars=DEFAULT.exemplars,
)


def _raises(error, function, *arguments):
    try:
        function(*arguments)
    except error:
        return True
    return False


def test_the_loss_is_zero_when_the_answer_is_valid_and_matches_the_reference_answer():
    assert loss("right-front", "right-front", DIRECTION, TOLERANCES) == 0
    assert loss("front right", "right-front", DIRECTION, TOLERANCES) == 0
    assert loss("behind and to the right", "right-back", DIRECTION, TOLERANCES) == 0
    assert loss("left-front", "right-front", DIRECTION, TOLERANCES) == 1
    assert loss("right", "right-back", DIRECTION, TOLERANCES) == 1
    assert loss("unsure", "right-back", DIRECTION, TOLERANCES) == 1
    options = {"A": "above", "B": "below"}
    assert loss("above", "A", DIRECTION, TOLERANCES, options) == 0
    assert loss("A", "A", DIRECTION, TOLERANCES, options) == 0
    assert loss("a.", "A", DIRECTION, TOLERANCES, options) == 0
    assert loss("below", "A", DIRECTION, TOLERANCES, options) == 1
    assert loss("sideways", "A", DIRECTION, TOLERANCES, options) == 1


def test_a_missing_answer_has_loss_one():
    assert loss(None, "right-front", DIRECTION, TOLERANCES) == 1
    assert loss("  ", "right-front", DIRECTION, TOLERANCES) == 1
    assert loss(None, "A", DIRECTION, TOLERANCES, {"A": "above", "B": "below"}) == 1


def test_a_numerical_answer_is_within_10_percent_for_a_distance_a_size_or_an_area_and_5_percent_for_other_numbers():
    for capability in (
        Capability.ABSOLUTE_DISTANCE,
        Capability.OBJECT_SIZE,
        Capability.ROOM_AREA,
        Capability.CAMERA_DISPLACEMENT,
        Capability.CAMERA_OBJECT_DISTANCE,
    ):
        assert numerical_tolerance(capability, TOLERANCES) == 0.10
    assert numerical_tolerance(Capability.COUNT, TOLERANCES) == 0.05
    assert loss(4.2, 4.0, Capability.ABSOLUTE_DISTANCE, TOLERANCES) == 0
    assert loss(5.0, 4.0, Capability.ABSOLUTE_DISTANCE, TOLERANCES) == 1
    assert loss(110, 100, Capability.ABSOLUTE_DISTANCE, TOLERANCES) == 0
    assert loss(111, 100, Capability.CAMERA_OBJECT_DISTANCE, TOLERANCES) == 1
    assert loss(4.3, 4.0, "Absolute Distance", TOLERANCES) == 0
    assert loss(103, 100, Capability.COUNT, TOLERANCES) == 0
    assert loss(105, 100, Capability.COUNT, TOLERANCES) == 0
    assert loss(106, 100, Capability.COUNT, TOLERANCES) == 1
    assert loss(11, 10, Capability.COUNT, TOLERANCES) == 1
    assert loss("about four", 4, Capability.COUNT, TOLERANCES) == 1


def test_scenes_with_recorded_pass_by_the_default_or_the_current_workflow():
    evaluated = ("s1", "s2", "s3")
    assert scenes_with_recorded_pass(evaluated, {"s1": 0, "s2": 1, "s3": 1}, {}) == {"s1"}
    assert scenes_with_recorded_pass(evaluated, {"s1": 1}, {"s2": 0}) == {"s2"}
    assert scenes_with_recorded_pass(evaluated, {"s1": 0}, {"s1": 0, "s2": 0}) == {"s1", "s2"}
    assert scenes_with_recorded_pass(evaluated, {"s1": 1}, {"s2": 1}) == set()
    assert scenes_with_recorded_pass(evaluated, {"s1": 0, "s9": 0}, {}) == {"s1"}


def test_a_revision_passes_when_its_loss_is_zero_on_every_scene_with_a_recorded_pass():
    assert pass_condition({"s1": 0, "s2": 0}, {"s1", "s2"})
    assert not pass_condition({"s1": 0, "s2": 1}, {"s1", "s2"})
    assert pass_condition({"s1": 1}, set())


def test_only_scenes_with_a_recorded_pass_enter_the_pass_condition():
    assert pass_condition({"s1": 0, "s2": 1}, {"s1"})
    assert not pass_condition({"s1": 0, "s2": 1}, {"s2"})


def test_net_wins_sum_the_outcomes_over_shared_valid_validation_results():
    assert net_wins({"q1": 1, "q2": 1, "q3": 0}, {"q1": 0, "q2": 0, "q3": 0}, COMPARISON) == 2
    assert net_wins({"q1": 0, "q2": 1}, {"q1": 1, "q2": 0}, COMPARISON) == 0
    assert net_wins({"q1": 1, "q2": 1}, {"q2": 0}, COMPARISON) == 1
    assert net_wins({"q1": 0.4}, {"q1": 0.9}, COMPARISON) == -1
    a, b = {"q1": 1, "q2": 0, "q3": 0.5}, {"q1": 0, "q2": 0, "q3": 0.8}
    assert net_wins(a, b, COMPARISON) == -net_wins(b, a, COMPARISON)


def test_scores_closer_than_the_comparison_tolerance_count_as_a_tie():
    assert query_outcome(0.55, 0.50, COMPARISON) == 0
    assert query_outcome(0.7, 0.5, COMPARISON) == 1
    assert query_outcome(0.5, 0.7, COMPARISON) == -1
    assert query_outcome(0.3, 0.2, COMPARISON) == 1


def test_a_revision_is_adopted_when_it_passes_and_wins_by_the_margin_and_does_not_lose_to_the_current_workflow():
    passed, failed = {"s1": 0, "s2": 0}, {"s1": 0, "s2": 1}
    recorded_pass = {"s1", "s2"}
    assert adopt(passed, recorded_pass, 2, 0, MARGIN)
    assert not adopt(passed, recorded_pass, 1, 0, MARGIN)
    assert not adopt(passed, recorded_pass, 3, -1, MARGIN)
    assert not adopt(failed, recorded_pass, 3, 1, MARGIN)
    assert adopt(failed, {"s1"}, 2, 0, MARGIN)


def test_a_revision_adds_program_exemplars_and_leaves_the_instructions_unchanged():
    def with_exemplars(*exemplars):
        return Workflow(DEFAULT.procedure, DEFAULT.conventions, exemplars)

    assert adds_exemplars_only(with_exemplars("first program", "second program"), DEFAULT)
    assert not adds_exemplars_only(with_exemplars("first program"), DEFAULT)
    assert not adds_exemplars_only(with_exemplars("second program"), DEFAULT)
    assert not adds_exemplars_only(
        Workflow(REVISION.procedure, DEFAULT.conventions, ("first program", "second program")), DEFAULT
    )
    assert not adds_exemplars_only(
        Workflow(DEFAULT.procedure, ("Front is nearer.",), ("first program", "second program")), DEFAULT
    )


def test_the_default_is_restored_at_net_wins_of_minus_two_or_less():
    threshold = CONFIG.after_adoption.restoring_default
    assert [restore_default(net, threshold) for net in (-3, -2, -1, 0, 2)] == [True, True, False, False, False]


def test_an_adopted_revision_becomes_the_current_workflow():
    memory = Memory(DEFAULT, DEFAULT)
    assert update(memory, REVISION, adopted=True).workflow == REVISION
    assert update(memory, REVISION, adopted=False).workflow == DEFAULT
    assert memory.workflow == DEFAULT


def test_a_valid_new_scene_can_remain_when_the_current_workflow_is_kept():
    scene = generate(np.random.default_rng(0), "Egocentric View")
    memory = update(Memory(DEFAULT, DEFAULT), REVISION, adopted=False, proposed_scene=scene, retained=True)
    assert memory.workflow == DEFAULT
    assert memory.scenes == (scene,)
    assert update(memory, REVISION, adopted=False, proposed_scene=scene, retained=True).scenes == (scene,)
    assert update(memory, REVISION, adopted=True, proposed_scene=scene, retained=False).scenes == (scene,)
    assert update(Memory(DEFAULT, DEFAULT), REVISION, adopted=True, proposed_scene=scene).scenes == ()


def test_validation_runs_are_added_to_the_experience():
    runs = (ValidationRun(REVISION, "q1", 1.0), ValidationRun(DEFAULT, "q1", 0.0))
    kept = update(Memory(DEFAULT, DEFAULT), REVISION, adopted=False, validation_runs=runs)
    adopted = update(kept, REVISION, adopted=True, validation_runs=runs[:1])
    assert kept.experience == runs
    assert adopted.experience == runs + runs[:1]


def test_a_schema_has_an_evolved_workflow_from_an_adoption_until_the_default_is_restored():
    scene = generate(np.random.default_rng(0), "Egocentric View")
    memory = Memory(DEFAULT, DEFAULT)
    assert not memory.has_evolved_workflow
    evolved = update(memory, REVISION, adopted=True, proposed_scene=scene, retained=True)
    assert evolved.has_evolved_workflow
    restored = update(evolved, evolved.default_workflow, adopted=True)
    assert not restored.has_evolved_workflow
    assert restored.scenes == (scene,)


def test_the_default_answer_is_selected_when_only_the_default_run_called_a_geometric_tool():
    assert select_answer("left", {"vqa"}, "right", {"reconstruct", "distance"}, GEOMETRIC_TOOLS) == "right"
    assert select_answer("left", {"ego_motion"}, "right", {"reconstruct"}, GEOMETRIC_TOOLS) == "left"
    assert select_answer("left", {"distance"}, "right", {"vqa"}, GEOMETRIC_TOOLS) == "left"
    assert select_answer("left", {"vqa"}, "right", {"vqa"}, GEOMETRIC_TOOLS) == "left"
    assert select_answer("left", set(), "right", set(), GEOMETRIC_TOOLS) == "left"
    assert select_answer("left", {"vqa"}, "left", {"distance"}, GEOMETRIC_TOOLS) == "left"


def test_the_default_answer_is_returned_when_the_current_answer_is_invalid():
    assert select_answer(None, set(), "right", {"vqa"}, GEOMETRIC_TOOLS) == "right"
    assert select_answer(" ", {"distance"}, "right", set(), GEOMETRIC_TOOLS) == "right"
    assert select_answer(None, set(), None, set(), GEOMETRIC_TOOLS) is None


def test_a_run_without_an_answer_has_called_no_tools():
    assert select_answer("left", {"vqa"}, None, {"distance"}, GEOMETRIC_TOOLS) == "left"
    assert select_answer("left", {"vqa"}, "", {"reconstruct"}, GEOMETRIC_TOOLS) == "left"


def test_a_revision_that_reuses_the_original_displacement_is_rejected_when_the_default_passes_the_permuted_scene():
    scene = generate(np.random.default_rng(0), "Egocentric View")
    permuted = permutation(scene)
    reused = reference_answer(scene).value
    losses = {
        "as built": loss(reused, reference_answer(scene).value, DIRECTION, TOLERANCES),
        "permuted": loss(reused, reference_answer(permuted).value, DIRECTION, TOLERANCES),
    }
    assert losses == {"as built": 0, "permuted": 1}
    recorded_pass = scenes_with_recorded_pass(losses, {"as built": 0, "permuted": 0}, {})
    assert not pass_condition(losses, recorded_pass)
    assert not adopt(losses, recorded_pass, MARGIN, 0, MARGIN)


def test_wrong_input_raises_an_error():
    assert _raises(ValueError, loss, "above", "above", DIRECTION, TOLERANCES, {"A": "above", "B": "below"})
    assert _raises(ValueError, loss, 4.0, 4.0, "Depth Order", TOLERANCES)
    scene = generate(np.random.default_rng(0), "Egocentric View")
    assert _raises(TypeError, loss, "left-back", reference_answer(scene), DIRECTION, TOLERANCES)
    assert _raises(TypeError, loss, "none", None, DIRECTION, TOLERANCES)
    assert _raises(TypeError, query_outcome, None, 1, COMPARISON)
    assert _raises(ValueError, query_outcome, float("nan"), 1, COMPARISON)
    assert _raises(TypeError, select_answer, "left", "vqa", "right", {"distance"}, GEOMETRIC_TOOLS)
    assert _raises(TypeError, Workflow, "Compare their positions.")
    assert _raises(TypeError, Workflow, ["Compare their positions.", None])
