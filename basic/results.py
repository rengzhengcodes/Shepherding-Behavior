"""The result record of one simulation run."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class RunResult:
    """The outcome of one repetition, as written to the results file.

    Both experiments produce the same fields so that a run of either can be
    loaded into one table. `target_*` describe the target the simulation was
    actually driven towards, which for the morphology experiment is the flock
    centroid and its containment radius rather than the static target.

    Attributes:
        experiment_type: Which driver produced this record.
        space_x: Upper bound of the sheep's starting x. They start in
            [-space_x, space_x] for morphology and [50, space_x] for target.
        space_y: The same for y.
        target_x: x of the target the run was driven towards.
        target_y: y of the target the run was driven towards.
        target_size: Radius the success criterion was measured against.
        boundary_x: Upper x limit of the drawing, which spans
            [-boundary_x // 4, boundary_x]. Only the morphology run draws.
        boundary_y: The same for y.
        tick: Flocking ticks before the shepherds are introduced.
        iterations: Maximum number of ticks with the shepherds.
        n_shepherd: Number of shepherds.
        n_sheep: Number of sheep.
        l3: Distance at which shepherds avoid each other.
        repetition: The repetition number, which is also the seed.
        mode: The shepherds' herding mode.
        final_tick: Tick the run stopped on.
        success: Whether the run met its success criterion.
    """

    experiment_type: str
    space_x: int
    space_y: int
    target_x: float
    target_y: float
    target_size: float
    boundary_x: int
    boundary_y: int
    tick: int
    iterations: int
    n_shepherd: int
    n_sheep: int
    l3: float
    repetition: int
    mode: int
    final_tick: int
    success: bool
