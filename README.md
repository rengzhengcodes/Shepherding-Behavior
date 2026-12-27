# Shepherding-Behavior

This code implements the shepherding behaviour based on agent-based modelling.

## Running

```
pip install -r requirements.txt
python play.py --sheep 300 --shepherds 6 --mode 3    # watch one run in a PyGame window
python test.py                                       # batch of repetitions, statistics only
```

In the window: Space pauses, Right steps one tick, Up/Down change the speed, the mouse wheel zooms,
dragging pans and Escape quits. Add `--target` to drive the flock to a fixed target instead of gathering it.

The simulation is drawn with PyGame (`basic/draw.py`). matplotlib is only used for the statistical plots in
`data_analysis/`, the final-tick histogram of `test.py` and the vision-field diagnostics.
