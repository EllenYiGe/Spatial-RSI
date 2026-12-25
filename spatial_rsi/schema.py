from dataclasses import dataclass
from enum import Enum


class InputModality(Enum):
    SINGLE_IMAGE = "single image"
    MULTIPLE_VIEWS = "multiple views"
    VIDEO = "video"


class Capability(Enum):
    DIRECTION_AND_RELATIVE_POSITION = "Direction and Relative Position"
    CAMERA_MOTION = "Camera Motion"
    CAMERA_DISPLACEMENT = "Camera Displacement"
    HEADING_ARITHMETIC = "Heading Arithmetic"
    CROSS_VIEW_CORRESPONDENCE = "Cross-View Correspondence"
    ABSOLUTE_DISTANCE = "Absolute Distance"
    RELATIVE_DISTANCE = "Relative Distance"
    OBJECT_SIZE = "Object Size"
    ROOM_AREA = "Room Area"
    CAMERA_OBJECT_DISTANCE = "Camera-Object Distance"
    COLLINEARITY = "Collinearity"
    TRIANGLE_TYPE = "Triangle Type"
    CONTACT = "Contact"
    COUNT = "Count"
    EXISTENCE = "Existence"
    APPEARANCE_ORDER = "Appearance Order"
    EVENT_COUNT = "Event Count"
    EVENT_ORDER = "Event Order"
    FRAME_INDEX = "Frame Index"
    OBJECT_MOTION = "Object Motion"
    OBJECT_ROTATION = "Object Rotation"
    NAVIGATION_PATH = "Navigation Path"
    APPROACH_AFTER_A_MOVE = "Approach after a Move"


class ReferenceFrame(Enum):
    CAMERA = "Camera Frame"
    OBJECT = "Object Frame"
    CARDINAL = "Cardinal Frame"


@dataclass(frozen=True)
class Schema:
    input_modality: InputModality
    capability: Capability
    reference_frame: ReferenceFrame
