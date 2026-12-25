import re
from numbers import Real

from spatial_rsi.schema import Capability

DISTANCE_SIZE_AREA = (
    Capability.ABSOLUTE_DISTANCE,
    Capability.OBJECT_SIZE,
    Capability.ROOM_AREA,
    Capability.CAMERA_DISPLACEMENT,
    Capability.CAMERA_OBJECT_DISTANCE,
)
DIRECTION_WORDS = {
    "left": "left",
    "right": "right",
    "front": "front",
    "forward": "front",
    "ahead": "front",
    "back": "back",
    "behind": "back",
    "backward": "back",
    "rear": "back",
    "north": "north",
    "south": "south",
    "east": "east",
    "west": "west",
}


def numerical_tolerance(capability, tolerances):
    numerical_answer = tolerances.numerical_answer
    if Capability(capability) in DISTANCE_SIZE_AREA:
        return numerical_answer.distance_size_area
    return numerical_answer.other


def valid(answer):
    return answer is not None and str(answer).strip() != ""


def _normalized(text):
    return ", ".join(part.strip() for part in str(text).strip().lower().split(","))


def _option_key(answer, options):
    text = str(answer).strip()
    for key in options:
        if text.upper() == str(key).upper() or text.upper().rstrip(".").strip() == str(key).upper():
            return key
    keys = [key for key, option in options.items() if _normalized(option) == _normalized(text)]
    return keys[0] if len(keys) == 1 else None


def _direction_words(text):
    words = set()
    for token in re.findall(r"[a-z]+", str(text).lower()):
        if token in DIRECTION_WORDS:
            words.add(DIRECTION_WORDS[token])
        else:
            for prefix in ("north", "south"):
                if token.startswith(prefix) and token[len(prefix) :] in ("east", "west"):
                    words.update((prefix, token[len(prefix) :]))
    return frozenset(words)


def loss(answer, reference_answer, capability, tolerances, options=None):
    capability = Capability(capability)
    if not isinstance(reference_answer, (str, Real)):
        raise TypeError(f"the reference answer is a text or a number, got {reference_answer!r}")
    if options and reference_answer not in options:
        raise ValueError(f"the reference answer {reference_answer!r} is not a key of the options {options}")
    if not valid(answer):
        return 1
    if options:
        return 0 if _option_key(answer, options) == reference_answer else 1
    if _normalized(answer) == _normalized(reference_answer):
        return 0
    if capability is Capability.DIRECTION_AND_RELATIVE_POSITION:
        words = _direction_words(answer)
        return 0 if words and words == _direction_words(reference_answer) else 1
    try:
        value, reference = float(answer), float(reference_answer)
    except (TypeError, ValueError):
        return 1
    relative_error = abs(value - reference) / max(abs(reference), 1e-9)
    return 0 if relative_error <= numerical_tolerance(capability, tolerances) else 1


def scenes_with_recorded_pass(evaluated, default_losses, current_losses):
    return {scene for scene in evaluated if default_losses.get(scene) == 0 or current_losses.get(scene) == 0}


def pass_condition(losses, recorded_pass):
    return all(losses[scene] == 0 for scene in recorded_pass)
