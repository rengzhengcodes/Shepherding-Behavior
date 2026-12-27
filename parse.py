# Creates results folder if it does not exist
import json
import os
from types import SimpleNamespace
import numpy as np
from basic import MODE
from basic.results import RunResult

reps = 1000
# Gets folder
folder = f"{os.getcwd()}/results/morphology_attraction_naïve/{MODE}"
# Gets latest txt file in folder.
filename = [file for file in os.listdir(folder) if file.endswith(".txt")][-1]
with open(os.path.join(folder, filename), "r") as f:
    # Files written before the keys were renamed capitalise them, and only
    # these two fields are read below.
    results = [
        (
            SimpleNamespace(success=r["Success"], final_tick=r["Final_tick"])
            if "Success" in r
            else RunResult(**r)
        )
        for r in json.load(f)
    ]

# Prints out result summary.
successes = sum(result.success for result in results)
print(f"Success rate: {successes}/{reps}")

# Retrieves all final ticks.
final_ticks = [result.final_tick for result in results]
print(f"Average final tick: {np.mean(final_ticks)}")
print(f"Median final tick: {np.median(final_ticks)}")
print(f"Standard deviation: {np.std(final_ticks)}")
print(f"Minimum final tick: {np.min(final_ticks)}")
print(f"Maximum final tick: {np.max(final_ticks)}")

# Gets the rep number of the 0th, 25th, 50th, 75th, and 100th percentile of final ticks.
percentiles = [25, 50, 75]
reps_sorted = np.argsort(final_ticks)
isolated_reps = [
    reps_sorted[int(len(reps_sorted) * percentile / 100)]
    for percentile in percentiles
]
isolated_reps += [reps_sorted[0], reps_sorted[-1]]
# Converts all reps to integers.
isolated_reps = [int(rep) for rep in isolated_reps]
print(isolated_reps)
print([final_ticks[rep] for rep in isolated_reps])
