from dataclasses import dataclass


@dataclass(frozen=True)
class Workflow:
    procedure: tuple = ()
    conventions: tuple = ()
    exemplars: tuple = ()

    def __post_init__(self):
        for part in ("procedure", "conventions", "exemplars"):
            texts = getattr(self, part)
            if isinstance(texts, str):
                raise TypeError(f"{part} is given as a sequence of texts, got the string {texts!r}")
            texts = tuple(texts)
            if not all(isinstance(text, str) for text in texts):
                raise TypeError(f"{part} is given as a sequence of texts, got {texts!r}")
            object.__setattr__(self, part, texts)
