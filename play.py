"""Runs one simulation in a PyGame window: python play.py [--sheep N] [--shepherds N] [--mode M] [--target]"""
import argparse
import random

import numba as nb
import numpy as np
import basic
from basic import MODE, MORPHOLOGY
from basic.draw import run_window

# Same setup as test.py.
Space_x = 150
Space_y = 150
Target_place_x = 400
Target_place_y = 400
Target_size = 125  # radius
Boundary_x = Target_place_x + Target_size + 300
Boundary_y = Target_place_y + Target_size + 300
TICK = 1000
Iterations = 200000


@nb.jit(nopython=True)
def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)


def simulate(N_sheep, N_shepherd, mode, morphology):
    """Yields the state after every tick, following run_morph / run_target in test.py."""
    # The simulation reads MORPHOLOGY when it is imported and numba compiles it in,
    # so the choice of experiment has to be made before these imports.
    basic.MORPHOLOGY = morphology
    from basic.initiation import initiate, initiate_shepherd
    from basic.interaction import evolve

    L3 = np.sqrt(N_sheep / N_shepherd) * 5
    L2 = 10 * (np.sqrt(N_sheep)) * 2 / 3
    target_x, target_y, target_size = Target_place_x, Target_place_y, Target_size
    agents = initiate(N_sheep, N_shepherd, Space_x, Space_y, Target_size)
    shepherd = initiate_shepherd(0, N_shepherd, L3)
    for tick in range(-TICK, Iterations):
        if tick == 0:
            # The self-organized flocking is over, the shepherds come in.
            shepherd = initiate_shepherd(N_shepherd, N_sheep, L3)
        if morphology:
            # Defines the target as the global center of mass.
            target_x, target_y = np.mean(agents[:, 0]), np.mean(agents[:, 1])
            target_size = L2 if tick >= 0 else Target_size
        agents, shepherd, _ = evolve(agents, shepherd, target_x, target_y, target_size, MODE=mode)
        if not morphology:
            done = np.sum(agents[:, 21]) == N_sheep
        else:
            done = bool(np.all(np.sqrt((agents[:, 0] - target_x) ** 2 + (agents[:, 1] - target_y) ** 2) < L2))
        done = done and tick >= 0
        caption = f"Mode {mode} | " + ("flocking" if tick < 0 else f"tick {tick}") + (" | finished" if done else "")
        yield agents, shepherd, target_x, target_y, target_size, caption
        if done:
            return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheep", type=int, default=300)
    parser.add_argument("--shepherds", type=int, default=6)
    parser.add_argument("--mode", type=int, choices=[1, 2, 3, 4], default=MODE)
    parser.add_argument("--target", action="store_true", default=not MORPHOLOGY,
                        help="drive the flock to the fixed target instead of gathering it")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seed_run(args.seed)
    run_window(simulate(args.sheep, args.shepherds, args.mode, not args.target), Boundary_x, Boundary_y, args.mode)
