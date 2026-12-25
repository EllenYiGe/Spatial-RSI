import tempfile
from pathlib import Path

from spatial_rsi.config import load_config
from spatial_rsi.schema import Capability, InputModality, ReferenceFrame, Schema
from spatial_rsi.workflow import Workflow

SETTINGS = """
adoption:
  margin: 2
after_adoption:
  restoring_default: -2
tolerances:
  numerical_answer:
    distance_size_area: 0.10
    other: 0.05
  comparison: 0.1
"""


def _error_of(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "settings.yaml"
        path.write_text(text, encoding="utf-8")
        try:
            load_config(path)
        except ValueError as error:
            return str(error)
    return None


def test_a_spatial_schema_records_the_input_modality_requested_capability_and_reference_frame():
    schema = Schema(InputModality.MULTIPLE_VIEWS, Capability.DIRECTION_AND_RELATIVE_POSITION, ReferenceFrame.CAMERA)
    same = Schema(InputModality.MULTIPLE_VIEWS, Capability.DIRECTION_AND_RELATIVE_POSITION, ReferenceFrame.CAMERA)
    other = Schema(InputModality.MULTIPLE_VIEWS, Capability.DIRECTION_AND_RELATIVE_POSITION, ReferenceFrame.OBJECT)
    assert schema.input_modality is InputModality.MULTIPLE_VIEWS
    assert schema.capability is Capability.DIRECTION_AND_RELATIVE_POSITION
    assert schema.reference_frame is ReferenceFrame.CAMERA
    assert len({schema: "workflow", same: "workflow", other: "workflow"}) == 2


def test_the_capabilities_are_those_of_the_capability_table():
    assert [capability.value for capability in Capability] == [
        "Direction and Relative Position",
        "Camera Motion",
        "Camera Displacement",
        "Heading Arithmetic",
        "Cross-View Correspondence",
        "Absolute Distance",
        "Relative Distance",
        "Object Size",
        "Room Area",
        "Camera-Object Distance",
        "Collinearity",
        "Triangle Type",
        "Contact",
        "Count",
        "Existence",
        "Appearance Order",
        "Event Count",
        "Event Order",
        "Frame Index",
        "Object Motion",
        "Object Rotation",
        "Navigation Path",
        "Approach after a Move",
    ]
    try:
        Capability("Depth Order")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown capability was accepted")


def test_the_input_is_a_single_image_multiple_views_or_a_video():
    assert [modality.value for modality in InputModality] == ["single image", "multiple views", "video"]


def test_directions_are_relative_to_a_camera_an_object_or_the_cardinal_directions():
    assert [frame.value for frame in ReferenceFrame] == ["Camera Frame", "Object Frame", "Cardinal Frame"]


def test_a_workflow_holds_a_procedure_conventions_and_exemplars():
    workflow = Workflow(
        procedure=["Locate the target and the reference.", "Compare their positions."],
        conventions=["Left and right follow the camera."],
        exemplars=["program"],
    )
    same = Workflow(
        procedure=("Locate the target and the reference.", "Compare their positions."),
        conventions=("Left and right follow the camera.",),
        exemplars=("program",),
    )
    assert workflow.procedure == ("Locate the target and the reference.", "Compare their positions.")
    assert workflow.conventions == ("Left and right follow the camera.",)
    assert workflow.exemplars == ("program",)
    assert workflow == same
    assert Workflow() == Workflow((), (), ())


def test_the_settings_are_the_printed_margin_and_tolerances():
    config = load_config()
    assert config.adoption.margin == 2
    assert config.after_adoption.restoring_default == -2
    assert config.tolerances.numerical_answer.distance_size_area == 0.10
    assert config.tolerances.numerical_answer.other == 0.05
    assert config.tolerances.comparison == 0.1


def test_an_unknown_or_a_missing_setting_names_its_block_and_key():
    assert _error_of(SETTINGS) is None
    unknown = _error_of(SETTINGS.replace("  margin: 2", "  margin: 2\n  patience: 3"))
    assert "adoption" in unknown and "patience" in unknown
    missing = _error_of(SETTINGS.replace("  comparison: 0.1\n", ""))
    assert "tolerances" in missing and "comparison" in missing
    nested = _error_of(SETTINGS.replace("    other: 0.05\n", ""))
    assert "tolerances.numerical_answer" in nested and "other" in nested
    for value in ("two", "true", "2.0"):
        wrong = _error_of(SETTINGS.replace("margin: 2", f"margin: {value}"))
        assert "adoption" in wrong and "margin" in wrong
    not_finite = _error_of(SETTINGS.replace("comparison: 0.1", "comparison: .nan"))
    assert "tolerances" in not_finite and "comparison" in not_finite
    assert "the settings file" in _error_of("")
