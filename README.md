# Shepherding-Behavior

An agent-based model of shepherding: a flock of sheep that attract, repel and
align with each other, and a group of shepherds that collect stray sheep and
drive the flock. The simulation kernels are compiled with numba; everything
that is drawn (the interactive viewer, exported frames and the analysis
charts) is rendered with PyGame.

Two experiments are available:

- **Morphology**: the shepherds gather the flock around its own centre of mass.
- **Target**: the shepherds drive the flock into a fixed target area.

The shepherds decide where to stand in one of four modes: `1` vision,
`2` convex hull, `3` visible convex hull, `4` sub-flock convex hulls.
The defaults for both choices are `MORPHOLOGY` and `MODE` in `basic/__init__.py`.

## Install

```
pip install -r requirements.txt
```

The pinned versions in `requirements.txt` target Python 3.9 - 3.12.
`ffmpeg` is optional and only needed to turn exported frames into a video.

## Interactive viewer

```
python play.py
python play.py --sheep 100 --shepherds 3 --mode 2 --target
```

The first launch compiles the simulation, which takes a few tens of seconds
behind a "Compiling..." splash screen.

| Flag | Meaning |
| --- | --- |
| `--sheep N` | number of sheep (default 300) |
| `--shepherds N` | number of shepherds (default 6) |
| `--mode {1,2,3,4}` | shepherd behaviour |
| `--morphology` / `--target` | which experiment to run |
| `--seed N` | random seed (a new one each run by default) |
| `--warmup N` | flocking ticks before the shepherds are introduced (default 1000) |
| `--replay FILE.hdf5` | play back a recording instead of simulating |
| `--speed N` | simulation ticks per frame (default 20) |
| `--size WxH` | window size (default 1280x800) |
| `--record DIR` | save a PNG to DIR every `--record-every K` ticks (default 100) while running |
| `--screenshot PATH` | no window: save one frame to PATH and exit |
| `--frames N` | no window: step N ticks past the warm-up before `--screenshot`, then exit |

`python test.py --view` opens the same viewer on the configuration at the top
of `test.py`.

### Controls

| Input | Action |
| --- | --- |
| Space | pause / resume |
| Right, `.` | single step (pauses) |
| Up / Down, `+` / `-` | more / fewer ticks per frame |
| Mouse wheel | zoom at the cursor |
| Drag | pan |
| Click | select an agent to inspect it |
| F | fit all agents and the target |
| C | follow the flock |
| O | overlays (hulls, sight lines, tethers) |
| L | agent index labels |
| G | grid |
| 1 2 3 4 | switch shepherd mode (live simulation) |
| M | morphology / target experiment, restarts the run (live simulation) |
| R | restart with a new seed (live simulation), back to the first tick (replay) |
| S | screenshot to `./images/` |
| H, `?` | show the controls |
| Esc, Q | quit |

In a replay, Left / Right step back and forward, Home / End jump to the first
and last tick, and the timeline at the bottom can be clicked or dragged to
scrub.

## Replaying saved data

Runs saved with the functions in `basic/save_data.py` (written to `./data/`)
can be played back:

```
python play.py --replay "data/N_sheep=100_N_shepherd=2_Final_tick=5000_Repetition=0_L3=0_MODE=1.hdf5"
```

Files written by `save_all` hold the full agent arrays and show every overlay.
Files written by `save_data` / `save_data_L3` hold positions, headings and
states only, so they are played back without overlays. The final tick and the
mode are read from the file name when present.

## Batch runs

`test.py` runs many repetitions in parallel with joblib. The model parameters
(`N_sheep`, `N_shepherd`, the geometry, `TICK`, `Iterations`) are the
module-level values at the top of the file.

```
python test.py                       # 1000 repetitions on all cores
python test.py --reps 50 --threads 8
python test.py --draw --reps 3       # export frames / videos instead of statistics
python test.py --view                # interactive viewer instead of the batch run
```

Without `--draw` the results go to `results/morphology_attraction_naïve/<MODE>/`
as a JSON list of per-repetition results plus a histogram of the final ticks.
`parse.py` prints a summary of the latest result file.

## Frame export and video

There are three ways to get frames out:

- `python play.py --record DIR` saves `0.png, 1.png, ...` to DIR while the viewer runs.
- `python test.py --draw` (morphology experiment) writes one frame every 100 ticks
  for each repetition and, when `ffmpeg` is on the PATH, encodes them to an
  `.mp4` next to the frame folder and removes the frames. Without `ffmpeg` the
  frames are kept.
- `basic.draw.draw_dynamic(...)` and `basic.draw.plot_snapshot(...)` write frames
  of recorded data from your own scripts.

To encode a folder of numbered frames by hand:

```
ffmpeg -framerate 10 -start_number 0 -i %d.png -c:v libx264 -r 30 -pix_fmt yuv420p output.mp4
```

## Analysis scripts

The scripts in `data_analysis/` read saved runs and draw box plots, success
rates, coordination ratios and shepherd-state charts. They use `basic/charts.py`,
a pyplot-style charting module drawn with PyGame (`from basic import charts as plt`).
`savefig` writes PNG files; `show()` opens a window (Left / Right switch
figures, S saves, Esc or Q closes). Most of these scripts have data paths
hard-coded near the top that need adjusting to your own files.

## Headless use

Nothing needs a display except the windows themselves. On a machine without
one, set the SDL dummy video driver:

```
SDL_VIDEODRIVER=dummy python play.py --sheep 100 --shepherds 3 --frames 2000 --screenshot out.png
SDL_VIDEODRIVER=dummy python test.py --draw --reps 3
```

`play.py --screenshot/--frames`, `test.py` batch runs, frame export and
`savefig` never open a window, and `charts.show()` returns immediately when
there is no display.

## Layout

| Path | Contents |
| --- | --- |
| `basic/initiation.py`, `basic/interaction.py` | the simulation |
| `basic/canvas.py` | low-level PyGame drawing layer |
| `basic/draw.py` | drawing of a simulation state, frame export |
| `basic/viewer.py`, `play.py` | interactive viewer |
| `basic/charts.py` | charts for the analysis scripts |
| `basic/save_data.py` | hdf5 output |
| `test.py` | batch driver |
| `data_analysis/` | analysis and plotting scripts |
