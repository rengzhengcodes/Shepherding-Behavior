"""
Runs one repetition of test.py and writes a digest of every tick to a file.

Each line is the SHA-256 of every byte evolve returned on one call: the sheep,
the shepherds and the sheep each shepherd is chasing. Two files are equal
exactly when the two runs were bytewise identical from start to finish.

    python trace_run.py SEED OUT [--overwrite]

Run it from the root of the tree to trace. --overwrite fills the columns that
basic/columns.py lists as never read with NaN, and digests them as they were
built, so the file equals the plain one only if the run ignores those columns.
"""

import argparse
import hashlib
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.getcwd())  # trace the tree this is run from
try:
    import turtle  # pylint: disable=unused-import
except ImportError:  # no Tk; basic/draw.py only needs the import to work
    sys.modules["turtle"] = types.ModuleType("turtle")

# pylint: disable=wrong-import-position
import test as sim
from basic import MORPHOLOGY


class Hidden:
    """Columns of one array that hold NaN for the whole run."""

    def __init__(self, columns):
        self.columns = list(columns)
        self.built = None

    def hide(self, build):
        """Wraps the function that builds the array."""

        def wrapper(*args):
            rows = build(*args)
            self.built = rows[:, self.columns].copy()
            rows[:, self.columns] = np.nan
            return rows

        return wrapper

    def restored(self, rows):
        """Returns the array with the columns as they were built."""
        rows = rows.copy()
        rows[:, self.columns] = self.built
        return rows


def main():
    """Traces one repetition."""
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("out")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    sheep, shepherds = Hidden([]), Hidden([])
    if args.overwrite:
        # Imported here so that a tree without the lists can be traced plain.
        # pylint: disable-next=import-outside-toplevel
        from basic.columns import AGENT_NEVER_READ, SHEPHERD_NEVER_READ

        sheep, shepherds = Hidden(AGENT_NEVER_READ), Hidden(SHEPHERD_NEVER_READ)
    sim.initiate = sheep.hide(sim.initiate)
    sim.initiate_shepherds = shepherds.hide(sim.initiate_shepherds)
    evolve = sim.evolve

    with open(args.out, "w", encoding="utf-8") as out:

        def traced(*evolve_args):
            result = evolve(*evolve_args)
            digest = hashlib.sha256(sheep.restored(result[0]).tobytes())
            digest.update(shepherds.restored(result[1]).tobytes())
            digest.update(np.asarray(result[2]).tobytes())
            out.write(digest.hexdigest() + "\n")
            return result

        sim.evolve = traced
        print((sim.run_morph if MORPHOLOGY else sim.run_target)(args.seed))


if __name__ == "__main__":
    main()
