from dataclasses import dataclass, replace

from spatial_rsi.workflow import Workflow


@dataclass(frozen=True)
class ValidationRun:
    workflow: Workflow
    query: str
    score: float


@dataclass(frozen=True)
class Memory:
    workflow: Workflow
    default_workflow: Workflow
    scenes: tuple = ()
    experience: tuple = ()

    @property
    def has_evolved_workflow(self):
        return self.workflow != self.default_workflow


def update(memory, revision, adopted, proposed_scene=None, retained=False, validation_runs=()):
    scenes = memory.scenes
    if retained and proposed_scene is not None and proposed_scene not in scenes:
        scenes = scenes + (proposed_scene,)
    return replace(
        memory,
        workflow=revision if adopted else memory.workflow,
        scenes=scenes,
        experience=memory.experience + tuple(validation_runs),
    )
