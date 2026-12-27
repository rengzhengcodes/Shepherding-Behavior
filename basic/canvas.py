"""Shared PyGame drawing layer for the shepherding simulation.

Everything that renders the simulation goes through this module: a `Camera`
that maps world coordinates (y up) to screen pixels (y down), a palette, and a
handful of world-space primitives (circles, arrows, stars, dashed outlines).

Nothing here needs a window. Surfaces made with `new_surface` can be drawn to
and saved with `save` without a display, which is what batch frame export uses.
"""
import math
import os

# Keeps pygame's import banner out of batch-run logs.
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

# Palette. Semantics follow the original figures: green sheep are moving, blue
# sheep have arrived, a red shepherd is driving and a blue one is collecting.
BACKGROUND = (250, 250, 247)
PANEL = (236, 236, 230)
GRID = (226, 226, 220)
TEXT = (40, 44, 52)
TEXT_MUTED = (120, 124, 132)
SHEEP_MOVING = (46, 139, 87)
SHEEP_STAYING = (52, 101, 196)
SHEPHERD_DRIVE = (214, 48, 49)
SHEPHERD_COLLECT = (52, 101, 196)
TARGET = (52, 101, 196)
TETHER = (0, 172, 193)        # shepherd -> its drive/collect point
COLLECT_LINK = (214, 170, 0)  # shepherd -> the sheep it is collecting
HULL = (46, 139, 87)
SIGHT = (186, 85, 211)        # shepherd -> sheep it can see
MASS_CENTER = (214, 48, 49)
HULL_CENTER = (20, 20, 20)

_fonts = {}


def ensure_init():
    """Initialises the parts of pygame that drawing needs. Safe to call often."""
    if not pygame.font.get_init():
        pygame.font.init()


def open_window(size=(1100, 800), title="Shepherding Behavior", resizable=True):
    """Opens the display window, falling back to a dummy driver without one."""
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY") \
            and os.name == "posix" and os.uname().sysname != "Darwin":
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    ensure_init()
    screen = pygame.display.set_mode(size, pygame.RESIZABLE if resizable else 0)
    pygame.display.set_caption(title)
    return screen


def new_surface(size=(1200, 900)):
    """An offscreen surface, usable without a display."""
    ensure_init()
    return pygame.Surface(size)


def alpha_layer(surface):
    """A transparent surface matching `surface`.

    Draw translucent shapes on it with RGBA colours, then blit it back:
    `surface.blit(layer, (0, 0))`.
    """
    return pygame.Surface(surface.get_size(), pygame.SRCALPHA)


def save(surface, path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    pygame.image.save(surface, path)


def font(size=16, bold=False):
    ensure_init()
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = pygame.font.Font(None, size)
        _fonts[key].set_bold(bold)
    return _fonts[key]


class Camera:
    """Maps a world rectangle into a screen rectangle with equal aspect, y up."""

    def __init__(self, xmin, xmax, ymin, ymax, rect):
        self.rect = pygame.Rect(rect)
        self.fit(xmin, xmax, ymin, ymax)

    def fit(self, xmin, xmax, ymin, ymax, margin=0.0):
        """Centres the view on the given world bounds, keeping all of it visible."""
        width = max(float(xmax - xmin), 1e-9)
        height = max(float(ymax - ymin), 1e-9)
        self.center_x = (xmin + xmax) / 2.0
        self.center_y = (ymin + ymax) / 2.0
        self.scale = min(self.rect.width / width, self.rect.height / height) / (1.0 + margin)

    def set_rect(self, rect):
        """Moves the camera to a new screen rectangle, keeping the world centre."""
        self.rect = pygame.Rect(rect)

    def to_screen(self, x, y):
        return (int(round(self.rect.centerx + (x - self.center_x) * self.scale)),
                int(round(self.rect.centery - (y - self.center_y) * self.scale)))

    def to_screen_array(self, xy):
        """Converts an (N, 2) world array to an (N, 2) integer pixel array."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = np.empty(xy.shape, dtype=float)
        out[:, 0] = self.rect.centerx + (xy[:, 0] - self.center_x) * self.scale
        out[:, 1] = self.rect.centery - (xy[:, 1] - self.center_y) * self.scale
        return np.rint(out).astype(int)

    def to_world(self, px, py):
        return (self.center_x + (px - self.rect.centerx) / self.scale,
                self.center_y - (py - self.rect.centery) / self.scale)

    def length(self, distance):
        """A world distance in pixels."""
        return distance * self.scale

    def zoom_at(self, factor, screen_pos):
        """Zooms by `factor`, keeping the world point under `screen_pos` fixed."""
        wx, wy = self.to_world(*screen_pos)
        self.scale = min(max(self.scale * factor, 1e-3), 1e3)
        nx, ny = self.to_world(*screen_pos)
        self.center_x += wx - nx
        self.center_y += wy - ny

    def pan(self, dx_px, dy_px):
        """Drags the view by a pixel offset (as from a mouse drag)."""
        self.center_x -= dx_px / self.scale
        self.center_y += dy_px / self.scale

    def look_at(self, x, y):
        self.center_x, self.center_y = float(x), float(y)


def circle(surface, camera, x, y, radius, edge=None, fill=None, width=1, min_px=1.5):
    """A circle of world `radius`. Colours may be RGB or RGBA (on an alpha layer)."""
    center = camera.to_screen(x, y)
    r = max(int(round(camera.length(radius))), int(math.ceil(min_px)))
    if fill is not None:
        pygame.draw.circle(surface, fill, center, r)
    if edge is not None:
        pygame.draw.circle(surface, edge, center, r, max(1, width))


def dot(surface, camera, x, y, color, radius_px=4):
    """A filled circle whose size is in pixels, independent of zoom."""
    pygame.draw.circle(surface, color, camera.to_screen(x, y), radius_px)


def line(surface, camera, start, end, color, width=1):
    pygame.draw.line(surface, color, camera.to_screen(*start), camera.to_screen(*end), width)


def dashed_line(surface, camera, start, end, color, width=1, dash_px=6, gap_px=5):
    x0, y0 = camera.to_screen(*start)
    x1, y1 = camera.to_screen(*end)
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    position = 0.0
    while position < length:
        stop = min(position + dash_px, length)
        pygame.draw.line(surface, color,
                         (x0 + ux * position, y0 + uy * position),
                         (x0 + ux * stop, y0 + uy * stop), width)
        position += dash_px + gap_px


def polygon(surface, camera, points, color, width=1, dashed=False, fill=None):
    """A closed outline through world `points` (N, 2). Needs at least 2 points."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if points.shape[0] < 2:
        return
    if fill is not None and points.shape[0] > 2:
        pygame.draw.polygon(surface, fill, camera.to_screen_array(points).tolist())
    if dashed:
        # Two points close onto themselves; drawn twice, the opposing dashes fill each other's gaps.
        for index in range(points.shape[0] if points.shape[0] > 2 else 1):
            dashed_line(surface, camera, points[index], points[(index + 1) % points.shape[0]],
                        color, width, dash_px=3, gap_px=4)
    elif points.shape[0] > 2:
        pygame.draw.polygon(surface, color, camera.to_screen_array(points).tolist(), width)
    else:
        line(surface, camera, points[0], points[1], color, width)


def arrow(surface, camera, x, y, angle, color, length_px=14, width=1, head_px=5):
    """A heading arrow from (x, y) along world `angle`, sized in pixels."""
    x0, y0 = camera.to_screen(x, y)
    # Screen y points down, so the world angle is mirrored.
    dx, dy = math.cos(angle), -math.sin(angle)
    x1, y1 = x0 + dx * length_px, y0 + dy * length_px
    pygame.draw.line(surface, color, (x0, y0), (x1, y1), width)
    left = (x1 - dx * head_px - dy * head_px * 0.6, y1 - dy * head_px + dx * head_px * 0.6)
    right = (x1 - dx * head_px + dy * head_px * 0.6, y1 - dy * head_px - dx * head_px * 0.6)
    pygame.draw.polygon(surface, color, [(x1, y1), left, right])


def star(surface, camera, x, y, color, size_px=7):
    """A five-pointed star marker, sized in pixels."""
    cx, cy = camera.to_screen(x, y)
    points = []
    for index in range(10):
        radius = size_px if index % 2 == 0 else size_px * 0.42
        theta = -math.pi / 2 + index * math.pi / 5
        points.append((cx + radius * math.cos(theta), cy + radius * math.sin(theta)))
    pygame.draw.polygon(surface, color, points)


def text(surface, string, pos, size=16, color=TEXT, anchor="topleft", bold=False, background=None):
    """Draws text at a pixel position. `anchor` is any pygame.Rect attribute name.

    Returns the rectangle the text covers.
    """
    image = font(size, bold).render(str(string), True, color, background)
    rect = image.get_rect(**{anchor: pos})
    surface.blit(image, rect)
    return rect


def world_text(surface, camera, string, x, y, size=14, color=TEXT, offset_px=(6, -6)):
    """Text anchored next to a world position."""
    px, py = camera.to_screen(x, y)
    return text(surface, string, (px + offset_px[0], py + offset_px[1]), size, color, anchor="bottomleft")
