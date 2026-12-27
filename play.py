"""Interactive PyGame interface for the shepherding simulation.

    python play.py                                   # live simulation, test.py's defaults
    python play.py --sheep 100 --shepherds 3 --mode 2 --target
    python play.py --replay data/run.hdf5            # play back a file from basic.save_data
    python play.py --frames 500 --screenshot out.png # no window: step, save one frame, exit
"""
import argparse

from basic import MODE, MORPHOLOGY
from basic.viewer import LiveSimulation, Replay, Viewer


def window_size(text):
    try:
        width, height = (int(part) for part in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, got '{text}'")
    if width < 1 or height < 1:
        raise argparse.ArgumentTypeError("the window size must be positive")
    return width, height


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Interactive viewer for the shepherding simulation.")
    parser.add_argument("--sheep", type=int, default=300, help="number of sheep (default: 300)")
    parser.add_argument("--shepherds", type=int, default=6, help="number of shepherds (default: 6)")
    parser.add_argument("--mode", type=int, choices=(1, 2, 3, 4), default=None,
                        help=f"shepherd behaviour (default: {MODE}, or the mode in a replay's file name)")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--morphology", dest="morphology", action="store_true", default=MORPHOLOGY,
                            help="gather the flock around its own centre of mass"
                                 + (" (default)" if MORPHOLOGY else ""))
    experiment.add_argument("--target", dest="morphology", action="store_false",
                            help="drive the flock into the fixed target area"
                                 + ("" if MORPHOLOGY else " (default)"))
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: a new one each run)")
    parser.add_argument("--warmup", type=int, default=1000,
                        help="flocking ticks before the shepherds are introduced (default: 1000)")
    parser.add_argument("--replay", metavar="FILE.hdf5", default=None,
                        help="play back a recording instead of simulating")
    parser.add_argument("--speed", type=int, default=20, help="simulation ticks per frame (default: 20)")
    parser.add_argument("--size", type=window_size, default=(1280, 800), metavar="WxH",
                        help="window size (default: 1280x800)")
    parser.add_argument("--screenshot", metavar="PATH", default=None,
                        help="no window: save one frame to PATH and exit")
    parser.add_argument("--frames", type=int, default=None, metavar="N",
                        help="no window: step N ticks (after the warm-up) before --screenshot, then exit")
    parser.add_argument("--record", metavar="DIR", default=None,
                        help="save a PNG to DIR every --record-every ticks while running")
    parser.add_argument("--record-every", type=int, default=100, metavar="K",
                        help="ticks between recorded frames (default: 100)")
    args = parser.parse_args(argv)
    for name in ("sheep", "shepherds", "speed", "record_every"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.warmup < 0 or (args.frames is not None and args.frames < 0):
        parser.error("--warmup and --frames cannot be negative")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.replay is not None:
        options = {"morphology": args.morphology}
        if args.mode is not None:
            options["mode"] = args.mode
        source = Replay.from_hdf5(args.replay, **options)
    else:
        source = LiveSimulation(args.sheep, args.shepherds, mode=MODE if args.mode is None else args.mode,
                                morphology=args.morphology, seed=args.seed, warmup=args.warmup, prepare=False)
    viewer = Viewer(source, size=args.size, speed=args.speed, record_dir=args.record,
                    record_every=args.record_every)

    if args.screenshot is not None or args.frames is not None:
        if args.replay is None:
            print("Compiling...", flush=True)
        path = viewer.run_headless(args.frames or 0, args.screenshot)
        print(f"Stopped at tick {source.tick}: {source.arrived} / {source.N_sheep} sheep arrived")
        if path is not None:
            print(f"Saved {path}")
        return
    viewer.run()


if __name__ == "__main__":
    main()
