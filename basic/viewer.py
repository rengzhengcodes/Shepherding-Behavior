"""Interactive PyGame interface for the shepherding simulation.

`LiveSimulation` runs the model tick by tick, following the run loops in
test.py. `Replay` plays back recorded data with the same read interface.
`Viewer` draws either of them with a HUD and handles the keyboard and mouse.

`Viewer.render` draws one complete frame onto any surface, so frames can be
produced without a window (see `Viewer.run_headless`).
"""
import math
import os
import random
import re
import time

import h5py
import numba as nb
import numpy as np

# canvas goes first: it silences pygame's import banner.
from basic import MODE, MORPHOLOGY, canvas
import pygame

from basic.draw import default_camera, draw_legend, draw_single
from basic.initiation import initiate, initiate_shepherd
from basic.interaction import evolve

MODE_NAMES = {
    1: "Vision",
    2: "Convex hull",
    3: "Visible convex hull",
    4: "Sub-flock convex hulls",
}

SPEEDS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)

PANEL_WIDTH = 300
TIMELINE_HEIGHT = 44
# Longest a single frame may spend stepping the model, so the window stays
# responsive when the requested speed is more than the machine can deliver.
STEP_BUDGET = 1 / 30

ACCENT = (52, 101, 196)
RUNNING = (46, 139, 87)
PAUSED = (201, 128, 0)
FINISHED = (120, 124, 132)
SELECTION = (255, 140, 0)


# Function seeds numpy rng in numba code.
@nb.jit(nopython=True)
def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)


def _distance(agents, x, y):
    return np.sqrt((agents[:, 0] - x) ** 2 + (agents[:, 1] - y) ** 2)


class LiveSimulation:
    """The model, advanced one tick per `step`, as test.py's run_target / run_morph do it.

    The sheep first flock on their own for `warmup` ticks with no shepherds, then
    the shepherds are introduced and `tick` starts counting. `done` is set when
    the experiment's stopping condition is met or `Iterations` ticks have passed.
    """

    live = True
    detailed = True

    def __init__(self, N_sheep=300, N_shepherd=6, mode=MODE, morphology=MORPHOLOGY, seed=None, warmup=1000,
                 Space_x=150, Space_y=150, Target_place_x=400, Target_place_y=400, Target_size=125,
                 L3=None, Iterations=200000, prepare=True):
        self.N_sheep = N_sheep
        self.N_shepherd = N_shepherd
        self.mode = mode
        self.morphology = bool(morphology)
        self.seed = seed
        self.warmup = max(int(warmup), 0)
        self.Space_x = Space_x
        self.Space_y = Space_y
        self.Target_place_x = Target_place_x
        self.Target_place_y = Target_place_y
        self.Target_size = Target_size
        self.Boundary_x = Target_place_x + Target_size + 300
        self.Boundary_y = Target_place_y + Target_size + 300
        # average flock radius per shepherd
        self.L3 = np.sqrt(N_sheep / max(N_shepherd, 1)) * 5 if L3 is None else L3
        #! @note L2 is defined in initiate_shepherd and copied here, as in test.py.
        self.L2 = 10 * (np.sqrt(N_sheep)) * 2 / 3
        self.Iterations = Iterations

        self.ready = False
        self.agents = None
        self.shepherd = None
        self.max_agent_indexes = None
        self.tick = 0
        self.warmup_tick = 0
        self.done = False
        self.success = False
        self._final_target = None
        if prepare:
            self.prepare()

    def prepare(self):
        """Compiles the numba kernels and sets up the first run. Slow on first use."""
        if self.ready:
            return
        # A throwaway step, taken before seeding so it does not use up the run's random stream.
        agents = initiate(self.N_sheep, self.N_shepherd, self.Space_x, self.Space_y, self.Target_size)
        shepherd = initiate_shepherd(0, self.N_shepherd, self.L3)
        evolve(agents, shepherd, float(self.Target_place_x), float(self.Target_place_y),
               float(self.Target_size), self.mode)
        self.ready = True
        self.reset(self.seed)

    def reset(self, seed=None):
        """Starts a new run. Without a seed a fresh random one is drawn."""
        if seed is None:
            seed = random.SystemRandom().randrange(2 ** 31)
        self.seed = int(seed)
        if not self.ready:
            self.prepare()
            return
        seed_run(self.seed)
        self.agents = initiate(self.N_sheep, self.N_shepherd, self.Space_x, self.Space_y, self.Target_size)
        self._match_layout()
        self.shepherd = initiate_shepherd(0, self.N_shepherd, self.L3)
        self.max_agent_indexes = np.zeros(0)
        self.tick = 0
        self.warmup_tick = 0
        self.done = False
        self.success = False
        self._final_target = None
        if self.warmup == 0:
            self._introduce_shepherds()

    def _match_layout(self):
        # initiate() picks the starting area from the package-level MORPHOLOGY flag, which
        # numba fixes at compile time. For the other experiment the same uniform draws are
        # mapped onto the area initiate() would have used, so a seed gives the same run as
        # flipping the flag in basic/__init__.py.
        if self.morphology == MORPHOLOGY:
            return
        for column, space in ((0, self.Space_x), (1, self.Space_y)):
            if MORPHOLOGY:
                draw = (self.agents[:, column] + space) / (2 * space)
            else:
                draw = (self.agents[:, column] - 50) / (space - 50)
            if self.morphology:
                self.agents[:, column] = -space + 2 * space * draw
            else:
                self.agents[:, column] = 50 + (space - 50) * draw

    def _introduce_shepherds(self):
        self.shepherd = initiate_shepherd(self.N_shepherd, self.N_sheep, self.L3)

    @property
    def flocking(self):
        """True during the warm-up, before the shepherds are introduced."""
        return self.warmup_tick < self.warmup

    @property
    def target(self):
        """(x, y, radius) of the target the next tick steers towards."""
        if not self.morphology:
            return self.Target_place_x, self.Target_place_y, self.Target_size
        if self._final_target is not None:
            return self._final_target
        # Defines the target as the global center of mass.
        return (np.mean(self.agents[:, 0]), np.mean(self.agents[:, 1]),
                self.Target_size if self.flocking else self.L2)

    @property
    def arrived(self):
        """Number of sheep currently inside the target."""
        if not self.morphology:
            return int(np.sum(self.agents[:, 21]))
        x, y, size = self.target
        return int(np.count_nonzero(_distance(self.agents, x, y) < size))

    def step(self):
        if not self.ready:
            self.prepare()
        if self.done:
            return
        x, y, size = self.target
        self.agents, self.shepherd, self.max_agent_indexes = evolve(
            self.agents, self.shepherd, float(x), float(y), float(size), self.mode)
        if self.morphology != MORPHOLOGY:
            # The sheep state update at the end of evolve() reads the compile-time flag too.
            self.agents[:, 21] = 0.0 if self.morphology else (_distance(self.agents, x, y) < size)

        if self.flocking:
            self.warmup_tick += 1
            if not self.flocking:
                self._introduce_shepherds()
            return

        self.tick += 1
        if self.morphology:
            # stop if all the sheep are within L2 of the center of mass.
            if np.all(_distance(self.agents, x, y) < size):
                self._finish(True, (x, y, size))
        elif np.sum(self.agents[:, 21]) == self.N_sheep:
            # stop if all the sheep are in the "staying" mode;
            self._finish(True, None)
        if not self.done and self.tick >= self.Iterations:
            self._finish(False, (x, y, size) if self.morphology else None)

    def _finish(self, success, final_target):
        self.done = True
        self.success = success
        self._final_target = final_target

    def finish_warmup(self):
        """Runs whatever is left of the warm-up without stopping."""
        if not self.ready:
            self.prepare()
        while self.flocking:
            self.step()

    def set_mode(self, mode):
        """Switches the shepherd behaviour while the run continues."""
        if mode == self.mode:
            return
        self.mode = mode
        # Hull order, sight bitmask and flock id belong to the mode that wrote them.
        self.agents[:, 22:25] = 0.0

    def set_morphology(self, morphology):
        """Switches between the morphology and target experiments, restarting the run."""
        self.morphology = bool(morphology)
        self.reset(self.seed)


class Replay:
    """Recorded data, shaped (agents, columns, ticks), with the read interface of LiveSimulation."""

    live = False
    ready = True
    flocking = False
    warmup = 0
    warmup_tick = 0

    def __init__(self, Data_agents, Data_shepherds, Target_place_x=400, Target_place_y=400, Target_size=125,
                 mode=MODE, morphology=MORPHOLOGY, final_tick=None, detailed=True):
        Data_agents = np.asarray(Data_agents, dtype=float)
        Data_shepherds = np.asarray(Data_shepherds, dtype=float)
        if Data_agents.ndim != 3 or Data_shepherds.ndim != 3:
            raise ValueError("Replay data must be shaped (agents, columns, ticks).")
        length = min(Data_agents.shape[2], Data_shepherds.shape[2])
        if final_tick is None:
            # Recordings are allocated for the full run; the ticks never reached stay all zero.
            used = np.flatnonzero(np.any(Data_agents[:, 0:2, :length] != 0, axis=(0, 1)))
            final_tick = int(used[-1]) if used.size else 0
        self.length = int(min(max(final_tick + 1, 1), max(length, 1)))
        self.Data_agents = Data_agents
        self.Data_shepherds = Data_shepherds
        self.N_sheep = Data_agents.shape[0]
        self.N_shepherd = Data_shepherds.shape[0]
        self.Target_place_x = Target_place_x
        self.Target_place_y = Target_place_y
        self.Target_size = Target_size
        self.L2 = 10 * (np.sqrt(self.N_sheep)) * 2 / 3
        self.mode = mode
        self.morphology = bool(morphology)
        # False when the file only holds position, heading and state (save_data).
        self.detailed = detailed
        self.seed = None
        self.seek(0)

    @classmethod
    def from_hdf5(cls, path, **kwargs):
        """Loads a file written by basic.save_data: save_all (full arrays) or save_data / save_data_L3."""
        name = os.path.basename(path)
        with h5py.File(path, "r") as f:
            if "agents" in f:
                agents, shepherds = f["agents"][:], f["shepherds"][:]
                detailed = True
            elif "agent_data" in f:
                compact_agents, compact_shepherds = f["agent_data"][:], f["shepherd_data"][:]
                agents = np.zeros((compact_agents.shape[0], 25, compact_agents.shape[2]))
                agents[:, 0:3, :] = compact_agents[:, 0:3, :]
                agents[:, 7, :] = 5  # agent_size, as set in initiate()
                agents[:, 21, :] = compact_agents[:, 3, :]
                shepherds = np.zeros((compact_shepherds.shape[0], 22, compact_shepherds.shape[2]))
                shepherds[:, 0:3, :] = compact_shepherds[:, 0:3, :]
                shepherds[:, 13, :] = compact_shepherds[:, 3, :]
                detailed = False
            else:
                raise ValueError(f"{path} holds neither 'agents' nor 'agent_data'.")
        final_tick = re.search(r"Final_tick=(\d+)", name)
        if final_tick and "final_tick" not in kwargs:
            kwargs["final_tick"] = int(final_tick.group(1))
        mode = re.search(r"MODE=(\d+)", name)
        if mode and "mode" not in kwargs:
            kwargs["mode"] = int(mode.group(1))
        return cls(agents, shepherds, detailed=detailed, **kwargs)

    def prepare(self):
        pass

    def seek(self, tick):
        self.tick = int(min(max(tick, 0), self.length - 1))
        self.agents = np.ascontiguousarray(self.Data_agents[:, :, self.tick])
        self.shepherd = np.ascontiguousarray(self.Data_shepherds[:, :, self.tick])

    def step(self):
        self.seek(self.tick + 1)

    def reset(self, seed=None):
        self.seek(0)

    @property
    def done(self):
        return self.tick >= self.length - 1

    @property
    def success(self):
        if not self.done or self.N_sheep == 0:
            return False
        return self.arrived == self.N_sheep

    @property
    def target(self):
        if not self.morphology:
            return self.Target_place_x, self.Target_place_y, self.Target_size
        if self.N_sheep == 0:
            return 0.0, 0.0, self.L2
        return np.mean(self.agents[:, 0]), np.mean(self.agents[:, 1]), self.L2

    @property
    def arrived(self):
        if not self.morphology:
            return int(np.sum(self.agents[:, 21]))
        x, y, size = self.target
        return int(np.count_nonzero(_distance(self.agents, x, y) < size))


def _grid_step(minimum):
    """The smallest of 1, 2, 5 x 10^n that is at least `minimum`."""
    magnitude = 10 ** math.floor(math.log10(minimum))
    for multiple in (1, 2, 5, 10):
        if multiple * magnitude >= minimum:
            return multiple * magnitude
    return 10 * magnitude


class Viewer:
    """Draws a LiveSimulation or Replay with a HUD and runs the event loop."""

    def __init__(self, source, size=(1280, 800), speed=20, paused=False, record_dir=None, record_every=100):
        self.source = source
        self.size = tuple(size)
        self.speed = max(int(speed), 1)
        self.paused = paused
        self.record_dir = record_dir
        self.record_every = max(int(record_every), 1)

        self.overlays = True
        self.labels = False
        self.grid = True
        self.follow = False
        self.show_help = False
        self.selected = None  # ("sheep" | "shepherd", index)
        self.running = False
        self.fps = 0.0
        self.ticks_per_second = 0.0

        self._steps = 0
        self._recorded = 0
        self._rate_mark = (time.perf_counter(), 0)
        self._message = None
        self._legends = {}
        self._mouse = None
        self._drag = None      # [last position, moved far enough to be a pan]
        self._scrubbing = False
        self._view_set = False

        self.camera = canvas.Camera(0, 1, 0, 1, (0, 0, 1, 1))
        self.layout(self.size)

    # ------------------------------------------------------------------ layout

    def layout(self, size):
        """Splits the window into the world view, the timeline (replays) and the side panel."""
        self.size = (int(size[0]), int(size[1]))
        width, height = self.size
        panel_width = min(PANEL_WIDTH, max(width // 2, 1))
        timeline_height = 0 if self.source.live else min(TIMELINE_HEIGHT, height // 3)
        self.panel_rect = pygame.Rect(width - panel_width, 0, panel_width, height)
        self.world_rect = pygame.Rect(0, 0, max(width - panel_width, 1), max(height - timeline_height, 1))
        self.timeline_rect = pygame.Rect(0, self.world_rect.bottom, self.world_rect.width, timeline_height)
        self.camera.set_rect(self.world_rect)

    def _timeline_bar(self):
        rect = self.timeline_rect
        return pygame.Rect(rect.left + 18, rect.centery - 3, max(rect.width - 150, 10), 6)

    # ------------------------------------------------------------------ camera

    def reset_view(self):
        """The view a new run starts with."""
        if self.source.morphology:
            self.fit_view()
        else:
            x, y, size = self.source.target
            self.camera = default_camera(x + size + 300, y + size + 300, self.world_rect)
        self._view_set = True

    def fit_view(self):
        """Fits the view to every sheep, every shepherd and the target."""
        source = self.source
        x, y, size = source.target
        xs = np.concatenate((source.agents[:, 0], source.shepherd[:, 0], [x - size, x + size]))
        ys = np.concatenate((source.agents[:, 1], source.shepherd[:, 1], [y - size, y + size]))
        pad = 10
        self.camera.fit(xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad, margin=0.08)
        self._view_set = True

    def _follow_flock(self):
        agents = self.source.agents
        if agents.shape[0] > 0:
            self.camera.look_at(np.mean(agents[:, 0]), np.mean(agents[:, 1]))

    # -------------------------------------------------------------- simulation

    def advance(self, ticks, budget=None):
        """Steps the source up to `ticks` times, saving recorded frames as they come due."""
        start = time.perf_counter()
        for _ in range(ticks):
            if self.source.done:
                break
            self.source.step()
            self._steps += 1
            if self.record_dir is not None and self._steps % self.record_every == 0:
                self._record_frame()
            if budget is not None and time.perf_counter() - start > budget:
                break
        if self.source.done:
            self.paused = True

    def _record_frame(self):
        frame = canvas.new_surface(self.size)
        self.render(frame, chrome=False)
        canvas.save(frame, os.path.join(self.record_dir, f"{self._recorded}.png"))
        self._recorded += 1

    def screenshot(self, path=None):
        """Saves the current frame, by default under ./images/."""
        if path is None:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            path = os.path.join(os.getcwd(), "images", f"viewer_{stamp}_tick{self.source.tick}.png")
        frame = canvas.new_surface(self.size)
        self.render(frame, chrome=False)
        canvas.save(frame, path)
        return path

    def _restart(self, seed=None):
        self.source.reset(seed)
        self.selected = None
        self.paused = False
        self.reset_view()

    def _step_once(self, direction=1):
        self.paused = True
        if self.source.live:
            if direction > 0:
                self.advance(1)
        else:
            self.source.seek(self.source.tick + direction)

    def _change_speed(self, direction):
        faster = [speed for speed in SPEEDS if speed > self.speed]
        slower = [speed for speed in SPEEDS if speed < self.speed]
        if direction > 0 and faster:
            self.speed = faster[0]
        elif direction < 0 and slower:
            self.speed = slower[-1]

    def _say(self, message, seconds=2.5):
        self._message = (message, time.perf_counter() + seconds)

    # ------------------------------------------------------------------ events

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.VIDEORESIZE:
            self._resize(event.size)
        elif event.type == pygame.KEYDOWN:
            self._key_down(event)
        elif event.type == pygame.MOUSEWHEEL:
            pos = self._mouse if self._mouse is not None else pygame.mouse.get_pos()
            if self.world_rect.collidepoint(pos):
                self.camera.zoom_at(1.15 ** event.y, pos)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            self._mouse = event.pos
            if event.button == 1:
                if not self.source.live and self.timeline_rect.collidepoint(event.pos):
                    self._scrubbing = True
                    self._scrub(event.pos)
                elif self.world_rect.collidepoint(event.pos):
                    self._drag = [event.pos, False]
        elif event.type == pygame.MOUSEMOTION:
            self._mouse = event.pos
            if self._scrubbing:
                self._scrub(event.pos)
            elif self._drag is not None:
                last, moved = self._drag
                dx, dy = event.pos[0] - last[0], event.pos[1] - last[1]
                # A press that barely moves is a click (select), not a pan.
                if moved or abs(dx) + abs(dy) > 4:
                    self.camera.pan(dx, dy)
                    self.follow = False
                    self._drag = [event.pos, True]
        elif event.type == pygame.MOUSEBUTTONUP:
            self._mouse = event.pos
            if event.button == 1:
                if self._drag is not None and not self._drag[1]:
                    self.selected = self.pick(event.pos)
                self._drag = None
                self._scrubbing = False

    def _resize(self, size):
        size = (max(int(size[0]), 1), max(int(size[1]), 1))
        screen = pygame.display.get_surface()
        # SDL2 resizes the window surface itself; only drivers that do not need the call.
        if screen is not None and screen.get_size() != size:
            pygame.display.set_mode(size, pygame.RESIZABLE)
        self.layout(size)

    def _scrub(self, pos):
        bar = self._timeline_bar()
        fraction = min(max((pos[0] - bar.left) / bar.width, 0.0), 1.0)
        self.source.seek(round(fraction * (self.source.length - 1)))
        self.paused = True

    def _key_down(self, event):
        key = event.key
        source = self.source
        if key in (pygame.K_ESCAPE, pygame.K_q):
            self.running = False
        elif key == pygame.K_h or getattr(event, "unicode", "") == "?":
            self.show_help = not self.show_help
        elif key == pygame.K_SPACE:
            if source.done and not source.live:
                source.seek(0)
                self.paused = False
            elif source.done:
                self._say("Run finished - R starts a new one")
            else:
                self.paused = not self.paused
        elif key == pygame.K_PERIOD or (key == pygame.K_RIGHT and source.live):
            self._step_once()
        elif key == pygame.K_RIGHT:
            self._step_once(1)
        elif key == pygame.K_LEFT and not source.live:
            self._step_once(-1)
        elif key == pygame.K_HOME and not source.live:
            source.seek(0)
            self.paused = True
        elif key == pygame.K_END and not source.live:
            source.seek(source.length - 1)
            self.paused = True
        elif key in (pygame.K_UP, pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self._change_speed(1)
        elif key in (pygame.K_DOWN, pygame.K_MINUS, pygame.K_KP_MINUS):
            self._change_speed(-1)
        elif key == pygame.K_f:
            self.follow = False
            self.fit_view()
        elif key == pygame.K_c:
            self.follow = not self.follow
        elif key == pygame.K_o:
            self.overlays = not self.overlays
        elif key == pygame.K_l:
            self.labels = not self.labels
        elif key == pygame.K_g:
            self.grid = not self.grid
        elif key == pygame.K_s:
            self._say(f"Saved {os.path.relpath(self.screenshot())}")
        elif key == pygame.K_r:
            if source.live:
                self._restart()
                self._say(f"New run, seed {source.seed}")
            else:
                source.seek(0)
        elif key == pygame.K_m:
            if source.live:
                source.set_morphology(not source.morphology)
                self.selected = None
                self.paused = False
                self.reset_view()
            else:
                self._say("The experiment type is fixed for a replay")
        elif key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4,
                     pygame.K_KP1, pygame.K_KP2, pygame.K_KP3, pygame.K_KP4):
            mode = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3, pygame.K_4: 4,
                    pygame.K_KP1: 1, pygame.K_KP2: 2, pygame.K_KP3: 3, pygame.K_KP4: 4}[key]
            if source.live:
                source.set_mode(mode)
                self._say(f"Mode {mode}: {MODE_NAMES[mode]}")
            else:
                self._say("The mode is fixed for a replay")

    def pick(self, pos):
        """The agent under a pixel position, as ("sheep" | "shepherd", index), or None."""
        source = self.source
        best, best_distance = None, None
        for kind, rows in (("shepherd", source.shepherd), ("sheep", source.agents)):
            if rows.shape[0] == 0:
                continue
            points = self.camera.to_screen_array(rows[:, :2])
            distances = np.hypot(points[:, 0] - pos[0], points[:, 1] - pos[1])
            index = int(np.argmin(distances))
            reach = max(self.camera.length(self._agent_size()), 7) + 3
            if distances[index] <= reach and (best is None or distances[index] < best_distance):
                best, best_distance = (kind, index), distances[index]
        return best

    def _agent_size(self):
        agents = self.source.agents
        return agents[0, 7] if agents.shape[0] > 0 else 1.0

    def _selected_row(self):
        if self.selected is None:
            return None
        kind, index = self.selected
        rows = self.source.agents if kind == "sheep" else self.source.shepherd
        if index >= rows.shape[0]:
            return None
        return rows[index]

    # --------------------------------------------------------------- rendering

    def render(self, surface, chrome=True):
        """Draws one full frame. `chrome=False` leaves out the help overlay and status messages."""
        if surface.get_size() != self.size:
            self.layout(surface.get_size())
        if not self.source.ready:
            self._draw_splash(surface)
            return
        if not self._view_set:
            self.reset_view()
        if self.follow:
            self._follow_flock()

        surface.fill(canvas.BACKGROUND)
        self._draw_world(surface)
        if not self.source.live:
            self._draw_timeline(surface)
        self._draw_panel(surface)
        if chrome:
            if self.show_help:
                self._draw_help(surface)
            self._draw_message(surface)

    def _draw_splash(self, surface, dots="..."):
        surface.fill(canvas.BACKGROUND)
        center = surface.get_rect().center
        canvas.text(surface, "Shepherding Behavior", (center[0], center[1] - 44), 40, canvas.TEXT,
                    anchor="center", bold=True)
        canvas.text(surface, "Compiling" + dots, (center[0], center[1] + 4), 28, ACCENT, anchor="center")
        canvas.text(surface, "The simulation kernels are built on first use; this takes a little while.",
                    (center[0], center[1] + 36), 20, canvas.TEXT_MUTED, anchor="center")

    def _draw_world(self, surface):
        source, camera, rect = self.source, self.camera, self.world_rect
        old_clip = surface.get_clip()
        surface.set_clip(rect)
        if self.grid:
            self._draw_grid(surface)
        x, y, size = source.target
        draw_single(surface, camera, source.agents, source.shepherd, x, y, size, source.mode,
                    labels=self.labels, overlays=self.overlays and source.detailed)
        row = self._selected_row()
        if row is not None:
            center = camera.to_screen(row[0], row[1])
            radius = max(int(camera.length(self._agent_size())), 6) + 5
            pygame.draw.circle(surface, SELECTION, center, radius, 2)
        surface.set_clip(old_clip)
        pygame.draw.line(surface, canvas.GRID, rect.topright, rect.bottomright)

    def _draw_grid(self, surface):
        camera, rect = self.camera, self.world_rect
        xmin, ymax = camera.to_world(rect.left, rect.top)
        xmax, ymin = camera.to_world(rect.right, rect.bottom)
        step = _grid_step(90 / camera.scale)
        for value in np.arange(math.ceil(xmin / step) * step, xmax, step):
            px = camera.to_screen(value, 0)[0]
            pygame.draw.line(surface, canvas.GRID, (px, rect.top), (px, rect.bottom))
            canvas.text(surface, f"{value:g}", (px + 4, rect.bottom - 4), 16, canvas.TEXT_MUTED,
                        anchor="bottomleft")
        for value in np.arange(math.ceil(ymin / step) * step, ymax, step):
            py = camera.to_screen(0, value)[1]
            pygame.draw.line(surface, canvas.GRID, (rect.left, py), (rect.right, py))
            if py > rect.bottom - 20:  # the x labels own the bottom edge
                continue
            canvas.text(surface, f"{value:g}", (rect.left + 4, py - 3), 16, canvas.TEXT_MUTED,
                        anchor="bottomleft")

    def _draw_timeline(self, surface):
        source, rect = self.source, self.timeline_rect
        if rect.height == 0:
            return
        pygame.draw.rect(surface, canvas.PANEL, rect)
        pygame.draw.line(surface, canvas.GRID, rect.topleft, rect.topright)
        bar = self._timeline_bar()
        fraction = source.tick / max(source.length - 1, 1)
        knob_x = bar.left + int(round(fraction * bar.width))
        pygame.draw.rect(surface, canvas.GRID, bar, border_radius=3)
        pygame.draw.rect(surface, ACCENT, (bar.left, bar.top, knob_x - bar.left, bar.height), border_radius=3)
        pygame.draw.circle(surface, ACCENT, (knob_x, bar.centery), 8)
        pygame.draw.circle(surface, canvas.BACKGROUND, (knob_x, bar.centery), 3)
        canvas.text(surface, f"{source.tick} / {source.length - 1}", (rect.right - 14, rect.centery), 20,
                    canvas.TEXT, anchor="midright")

    def _status(self):
        source = self.source
        if source.done and source.live:
            return ("FINISHED" if source.success else "TIMED OUT"), FINISHED
        if self.paused:
            return "PAUSED", PAUSED
        return ("PLAYING" if not source.live else "RUNNING"), RUNNING

    def _legend(self, mode):
        if mode not in self._legends:
            scratch = pygame.Surface((PANEL_WIDTH * 2, 600))
            scratch.fill(canvas.PANEL)
            rect = draw_legend(scratch, (0, 0), mode)
            self._legends[mode] = scratch.subsurface(rect.clip(scratch.get_rect())).copy()
        return self._legends[mode]

    def _draw_panel(self, surface):
        source, rect = self.source, self.panel_rect
        old_clip = surface.get_clip()
        surface.set_clip(rect)
        pygame.draw.rect(surface, canvas.PANEL, rect)
        left, right = rect.left + 16, rect.right - 16
        value_x = left + 104
        y = rect.top + 14

        def heading(label):
            nonlocal y
            y += 8
            canvas.text(surface, label.upper(), (left, y), 16, canvas.TEXT_MUTED, bold=True)
            y += 14
            pygame.draw.line(surface, canvas.GRID, (left, y), (right, y))
            y += 6

        def row(label, value, color=canvas.TEXT):
            nonlocal y
            canvas.text(surface, label, (left, y), 19, canvas.TEXT_MUTED)
            canvas.text(surface, value, (value_x, y), 19, color)
            y += 20

        canvas.text(surface, "Shepherding", (left, y), 28, canvas.TEXT, bold=True)
        label, color = self._status()
        badge = canvas.font(17, True).size(label)
        badge_rect = pygame.Rect(0, 0, badge[0] + 14, 20)
        badge_rect.midright = (right, y + 10)
        pygame.draw.rect(surface, color, badge_rect, border_radius=4)
        canvas.text(surface, label, badge_rect.center, 17, (255, 255, 255), anchor="center", bold=True)
        y += 26

        heading("Replay" if not source.live else "Simulation")
        row("Experiment", "Morphology" if source.morphology else "Target")
        row("Mode", f"{source.mode} - {MODE_NAMES.get(source.mode, 'custom')}")
        if source.live:
            row("Seed", str(source.seed))
        if source.flocking:
            row("Phase", f"flocking {source.warmup_tick} / {source.warmup}")
        elif source.live:
            row("Phase", "shepherding" if not source.done else
                ("all sheep gathered" if source.success else "tick limit reached"))
        row("Tick", str(source.tick) if source.live else f"{source.tick} / {source.length - 1}")
        arrived, total = source.arrived, source.N_sheep
        row("Arrived", f"{arrived} / {total} sheep")
        bar = pygame.Rect(left, y + 2, right - left, 6)
        pygame.draw.rect(surface, canvas.GRID, bar, border_radius=3)
        if total > 0 and arrived > 0:
            filled = pygame.Rect(bar.left, bar.top, max(int(bar.width * arrived / total), 6), bar.height)
            pygame.draw.rect(surface, canvas.SHEEP_STAYING, filled, border_radius=3)
        y += 14

        heading("Shepherds")
        shepherd = source.shepherd
        if shepherd.shape[0] == 0:
            canvas.text(surface, "none yet" if source.flocking else "none", (left, y), 19, canvas.TEXT_MUTED)
            y += 20
        else:
            driving = int(np.count_nonzero(shepherd[:, 13] == 1))
            canvas.text(surface, f"{driving} driving, {shepherd.shape[0] - driving} collecting", (left, y), 19,
                        canvas.TEXT)
            y += 22
            shown = min(shepherd.shape[0], 8)
            for index in range(shown):
                drive = shepherd[index, 13] == 1
                color = canvas.SHEPHERD_DRIVE if drive else canvas.SHEPHERD_COLLECT
                pygame.draw.circle(surface, color, (left + 6, y + 6), 5)
                canvas.text(surface, f"S{index}", (left + 18, y), 19, canvas.TEXT)
                state = "drive"
                if not drive:
                    state = f"collect sheep {int(shepherd[index, 16])}" if source.detailed else "collect"
                canvas.text(surface, state, (value_x, y), 19, color)
                y += 19
            if shepherd.shape[0] > shown:
                canvas.text(surface, f"+ {shepherd.shape[0] - shown} more", (left + 18, y), 19, canvas.TEXT_MUTED)
                y += 19

        heading("Playback")
        row("Speed", f"{self.speed} ticks / frame")
        row("Rate", f"{self.ticks_per_second:,.0f} ticks / s")
        row("FPS", f"{self.fps:.0f}")
        toggles = [name for name, on in (("overlays", self.overlays and source.detailed), ("labels", self.labels),
                                         ("grid", self.grid), ("follow", self.follow)) if on]
        row("Showing", ", ".join(toggles) if toggles else "-")

        heading("Selection")
        selected = self._selected_row()
        if selected is None:
            canvas.text(surface, "Click an agent to inspect it", (left, y), 19, canvas.TEXT_MUTED)
            y += 20
        else:
            kind, index = self.selected
            row("Agent", f"{kind} {index}", SELECTION)
            row("Position", f"{selected[0]:.1f}, {selected[1]:.1f}")
            row("Heading", f"{math.degrees(selected[2]):.0f} deg")
            if kind == "sheep":
                row("State", "arrived" if selected[21] == 1 else "moving")
                row("Flock id", str(int(selected[24])) if source.mode == 4 and source.detailed else "-")
            else:
                row("State", "drive" if selected[13] == 1 else "collect")
                if source.detailed:
                    row("Heads for", f"{selected[14]:.1f}, {selected[15]:.1f}")

        footer_y = rect.bottom - 26
        legend = self._legend(source.mode)
        in_panel = y + legend.get_height() <= footer_y - 6
        if in_panel:
            surface.blit(legend, (left, footer_y - 6 - legend.get_height()))
        canvas.text(surface, "H or ? shows the controls", (left, footer_y), 18, canvas.TEXT_MUTED)
        surface.set_clip(old_clip)
        # A full panel (many shepherds, a selection, a short window) moves the legend into the view's corner.
        world = self.world_rect
        if not in_panel and world.width >= legend.get_width() * 2 and world.height >= legend.get_height() * 2:
            surface.blit(legend, legend.get_rect(bottomright=(world.right - 10, world.bottom - 10)))

    def _help_lines(self):
        live = self.source.live
        lines = [("Space", "pause / resume")]
        if live:
            lines.append(("Right  .", "single step (pauses)"))
        else:
            lines += [("Left  Right", "step back / forward"), ("Home  End", "first / last tick"),
                      ("Timeline", "click or drag to scrub")]
        lines += [("Up  Down  +  -", "more / fewer ticks per frame"),
                  ("Wheel", "zoom at the cursor"),
                  ("Drag", "pan"),
                  ("Click", "select an agent"),
                  ("F", "fit all agents and the target"),
                  ("C", "follow the flock"),
                  ("O", "overlays (hulls, sight lines, tethers)"),
                  ("L", "agent index labels"),
                  ("G", "grid")]
        if live:
            lines += [("1  2  3  4", "switch shepherd mode"),
                      ("M", "morphology / target experiment (restarts)"),
                      ("R", "restart with a new seed")]
        else:
            lines.append(("R", "back to the first tick"))
        lines += [("S", "screenshot to ./images/"), ("H  ?", "this help"), ("Esc  Q", "quit")]
        return lines

    def _draw_help(self, surface):
        lines = self._help_lines()
        row_height, key_width = 22, 130
        width = min(470, max(self.world_rect.width - 20, 1))
        box = pygame.Rect(0, 0, width, 54 + row_height * len(lines))
        box.center = self.world_rect.center
        box.top = max(box.top, 6)
        layer = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(layer, (28, 32, 40, 232), layer.get_rect(), border_radius=8)
        surface.blit(layer, box.topleft)
        canvas.text(surface, "Controls", (box.left + 20, box.top + 14), 26, (255, 255, 255), bold=True)
        y = box.top + 46
        for key, description in lines:
            canvas.text(surface, key, (box.left + 20, y), 19, (255, 205, 110))
            canvas.text(surface, description, (box.left + 20 + key_width, y), 19, (235, 235, 235))
            y += row_height

    def _draw_message(self, surface):
        if self._message is None:
            return
        message, until = self._message
        if time.perf_counter() > until:
            self._message = None
            return
        image = canvas.font(19).render(message, True, (255, 255, 255))
        box = image.get_rect().inflate(20, 12)
        box.midtop = (self.world_rect.centerx, self.world_rect.top + 12)
        layer = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(layer, (28, 32, 40, 220), layer.get_rect(), border_radius=6)
        surface.blit(layer, box.topleft)
        surface.blit(image, image.get_rect(center=box.center))

    # -------------------------------------------------------------------- loop

    def _update_rate(self):
        now = time.perf_counter()
        then, steps = self._rate_mark
        if now - then >= 0.5:
            self.ticks_per_second = (self._steps - steps) / (now - then)
            self._rate_mark = (now, self._steps)

    def run(self):
        """Opens the window and runs until it is closed."""
        screen = canvas.open_window(self.size)
        clock = pygame.time.Clock()
        if not self.source.ready:
            # Compiling blocks, so the splash has to be on screen before it starts.
            self.render(screen)
            pygame.display.flip()
            pygame.event.pump()
            self.source.prepare()
            clock.tick()
        self.reset_view()
        self._rate_mark = (time.perf_counter(), self._steps)

        self.running = True
        while self.running:
            for event in pygame.event.get():
                self.handle_event(event)
            if not self.running:
                break
            if not self.paused:
                self.advance(self.speed, budget=STEP_BUDGET)
            self._update_rate()
            self.fps = clock.get_fps()
            self.render(pygame.display.get_surface())
            pygame.display.flip()
            clock.tick(60)
        pygame.display.quit()

    def run_headless(self, frames=0, screenshot=None):
        """Steps `frames` ticks past the warm-up without a window, then optionally saves one frame."""
        self.source.prepare()
        if self.source.live:
            self.source.finish_warmup()
        self.reset_view()
        self.advance(frames)
        if screenshot is None:
            return None
        return self.screenshot(screenshot)


def run_viewer(source=None, size=(1280, 800), speed=20, paused=False, record_dir=None, record_every=100,
               **simulation):
    """Opens the interface on `source`, or on a new LiveSimulation built from the keyword arguments."""
    if source is None:
        source = LiveSimulation(prepare=False, **simulation)
    viewer = Viewer(source, size=size, speed=speed, paused=paused, record_dir=record_dir,
                    record_every=record_every)
    viewer.run()
    return viewer
