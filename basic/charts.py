"""PyGame-backed charts with a pyplot-style interface.

Analysis scripts use this as a drop-in for the plotting calls they need:

    from basic import charts as plt
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(x, y, "s-", label="N_sheep = 100")
    plt.legend()
    plt.savefig("./figures/out.png")
    plt.show()

Figures and axes only record what was asked for. Everything is laid out and
drawn when a figure is saved or shown, so limits, ticks and labels set after
plotting are honoured. Sizes follow the usual convention: figsize is in inches,
font sizes, line widths and marker sizes are in points.
"""
import math
import os
import time
import warnings

import numpy as np

# canvas goes first: it silences pygame's import banner.
from . import canvas
import pygame

rcParams = {
    "figure.figsize": (6.4, 4.8),
    "figure.dpi": 100,
    "font.size": 10,
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
}

# Largest side of a rendered figure, in pixels. A higher dpi is scaled down to
# fit, which keeps the proportions of text and lines intact.
MAX_SIDE = 4096
# Figures up to this many pixels are drawn at two or three times the size and
# scaled down, which is what anti-aliases lines, markers and patches.
_SUPERSAMPLE_LIMIT = 6_000_000

_CYCLE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
          "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
_SINGLE = {"b": (0, 0, 255), "g": (0, 128, 0), "r": (255, 0, 0), "c": (0, 191, 191),
           "m": (191, 0, 191), "y": (191, 191, 0), "k": (0, 0, 0), "w": (255, 255, 255)}
_TAB = dict(zip(["blue", "orange", "green", "red", "purple", "brown", "pink", "gray", "olive", "cyan"],
                _CYCLE))
_TAB["grey"] = _TAB["gray"]
_NAMED = {
    "black": "#000000", "white": "#ffffff", "red": "#ff0000", "green": "#008000", "blue": "#0000ff",
    "cyan": "#00ffff", "magenta": "#ff00ff", "yellow": "#ffff00", "orange": "#ffa500",
    "purple": "#800080", "brown": "#a52a2a", "pink": "#ffc0cb", "gray": "#808080", "grey": "#808080",
    "olive": "#808000", "navy": "#000080", "teal": "#008080", "maroon": "#800000", "lime": "#00ff00",
    "aqua": "#00ffff", "silver": "#c0c0c0", "gold": "#ffd700", "salmon": "#fa8072",
    "skyblue": "#87ceeb", "lightblue": "#add8e6", "lightgreen": "#90ee90", "lightgray": "#d3d3d3",
    "lightgrey": "#d3d3d3", "darkgray": "#a9a9a9", "darkgrey": "#a9a9a9", "dimgray": "#696969",
    "darkblue": "#00008b", "darkgreen": "#006400", "darkred": "#8b0000", "darkorange": "#ff8c00",
    "violet": "#ee82ee", "indigo": "#4b0082", "crimson": "#dc143c", "coral": "#ff7f50",
    "tomato": "#ff6347", "khaki": "#f0e68c", "tan": "#d2b48c", "beige": "#f5f5dc",
    "turquoise": "#40e0d0", "orchid": "#da70d6", "plum": "#dda0dd", "lavender": "#e6e6fa",
    "royalblue": "#4169e1", "steelblue": "#4682b4", "dodgerblue": "#1e90ff",
    "deepskyblue": "#00bfff", "lightskyblue": "#87cefa", "cornflowerblue": "#6495ed",
    "slateblue": "#6a5acd", "slategray": "#708090", "slategrey": "#708090",
    "forestgreen": "#228b22", "seagreen": "#2e8b57", "limegreen": "#32cd32",
    "yellowgreen": "#9acd32", "springgreen": "#00ff7f", "darkcyan": "#008b8b",
    "firebrick": "#b22222", "indianred": "#cd5c5c", "lightcoral": "#f08080",
    "lightsalmon": "#ffa07a", "darksalmon": "#e9967a", "hotpink": "#ff69b4",
    "deeppink": "#ff1493", "lightpink": "#ffb6c1", "chocolate": "#d2691e", "sienna": "#a0522d",
    "peru": "#cd853f", "goldenrod": "#daa520", "darkgoldenrod": "#b8860b",
    "lightyellow": "#ffffe0", "wheat": "#f5deb3", "ivory": "#fffff0", "darkviolet": "#9400d3",
    "mediumpurple": "#9370db", "darkmagenta": "#8b008b", "fuchsia": "#ff00ff",
    "whitesmoke": "#f5f5f5", "gainsboro": "#dcdcdc", "aquamarine": "#7fffd4",
}
_VIRIDIS = np.array([(68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142), (38, 130, 142),
                     (31, 158, 137), (53, 183, 121), (109, 205, 89), (180, 222, 44), (253, 231, 37)],
                    dtype=float)

_LINESTYLES = {"-": None, "solid": None, "--": (3.7, 1.6), "dashed": (3.7, 1.6),
               "-.": (6.4, 1.6, 1.0, 1.6), "dashdot": (6.4, 1.6, 1.0, 1.6),
               ":": (1.0, 1.65), "dotted": (1.0, 1.65)}
_NO_LINE = ("none", "", " ", None)
_MARKERS = ".,ov^<>12348spP*hH+xXDd|_"
_ALIASES = {"c": "color", "ls": "linestyle", "lw": "linewidth", "ms": "markersize",
            "mfc": "markerfacecolor", "mec": "markeredgecolor", "mew": "markeredgewidth",
            "fc": "facecolor", "ec": "edgecolor", "size": "fontsize", "ha": "horizontalalignment",
            "va": "verticalalignment", "linewidths": "linewidth", "edgecolors": "edgecolor",
            "facecolors": "facecolor", "fontweight": "weight", "fontstyle": "style"}
_LEGEND_LOCS = {"best": 0, "upper right": 1, "upper left": 2, "lower left": 3, "lower right": 4,
                "right": 5, "center left": 6, "center right": 7, "lower center": 8,
                "upper center": 9, "center": 10}
# Fraction of the box (x, y with y up) that each legend location pins.
_LOC_ANCHOR = {1: (1, 1), 2: (0, 1), 3: (0, 0), 4: (1, 0), 5: (1, 0.5), 6: (0, 0.5), 7: (1, 0.5),
               8: (0.5, 0), 9: (0.5, 1), 10: (0.5, 0.5)}

_fonts = {}
_font_paths = {}


# ---------------------------------------------------------------- helpers

def _rgba(color, default=None):
    """Resolves any supported colour spec to (r, g, b, alpha); None means no colour."""
    if color is None:
        return default
    if isinstance(color, str):
        name = color.strip().lower()
        if name in ("none", ""):
            return None
        if name in _SINGLE:
            return _SINGLE[name] + (1.0,)
        if name.startswith("tab:") and name[4:] in _TAB:
            name = _TAB[name[4:]]
        elif len(name) >= 2 and name[0] == "c" and name[1:].isdigit():
            name = _CYCLE[int(name[1:]) % len(_CYCLE)]
        elif name in _NAMED:
            name = _NAMED[name]
        if name.startswith("#"):
            digits = name[1:]
            if len(digits) in (3, 4):
                digits = "".join(ch * 2 for ch in digits)
            if len(digits) in (6, 8):
                try:
                    values = [int(digits[i:i + 2], 16) for i in range(0, len(digits), 2)]
                except ValueError:
                    values = None
                if values:
                    alpha = values[3] / 255.0 if len(values) == 4 else 1.0
                    return (values[0], values[1], values[2], alpha)
        try:
            gray = float(name)
        except ValueError:
            raise ValueError(f"{color!r} is not a valid colour") from None
        level = int(round(min(max(gray, 0.0), 1.0) * 255))
        return (level, level, level, 1.0)
    values = np.asarray(color, dtype=float).ravel()
    if values.size not in (3, 4):
        raise ValueError(f"{color!r} is not a valid colour")
    alpha = 1.0
    if values.size == 4:
        alpha = float(values[3]) / (255.0 if values.max() > 1.0 else 1.0)
    rgb = values[:3] if values[:3].max() > 1.0 else values[:3] * 255.0
    rgb = [int(round(min(max(v, 0.0), 255.0))) for v in rgb]
    return (rgb[0], rgb[1], rgb[2], min(max(alpha, 0.0), 1.0))


def _is_color(value):
    try:
        return _rgba(value) is not None or isinstance(value, str)
    except (ValueError, TypeError):
        return False


def _values(data):
    """Any array-like (lists, scalars, masked arrays, Series) as a 1-D float array."""
    if isinstance(data, np.ma.MaskedArray):
        data = data.astype(float).filled(np.nan)
    try:
        return np.atleast_1d(np.asarray(data, dtype=float)).ravel()
    except (TypeError, ValueError):
        flat = np.atleast_1d(np.asarray(data, dtype=object)).ravel()
        out = np.full(flat.shape, np.nan)
        for index, item in enumerate(flat):
            try:
                out[index] = float(item)
            except (TypeError, ValueError):
                pass
        return out


def _span(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (np.nan, np.nan)
    return (float(values.min()), float(values.max()))


def _parse_fmt(fmt):
    """Splits a format string such as "r*" or "k--" into (linestyle, marker, color)."""
    linestyle = marker = color = None
    rest = fmt
    try:
        if len(fmt) > 1 and _rgba(fmt) is not None:
            return None, None, fmt
    except ValueError:
        pass
    index = 0
    while index < len(rest):
        two = rest[index:index + 2]
        ch = rest[index]
        if two in ("--", "-."):
            linestyle, index = two, index + 2
        elif ch in "-:":
            linestyle, index = ch, index + 1
        elif ch == "C" and rest[index + 1:index + 2].isdigit():
            color, index = two, index + 2
        elif ch in _SINGLE:
            color, index = ch, index + 1
        elif ch in _MARKERS:
            marker, index = ch, index + 1
        else:
            raise ValueError(f"{fmt!r} is not a valid format string")
    if marker is not None and linestyle is None:
        linestyle = "none"
    return linestyle, marker, color


def _font_path(bold, italic):
    key = (bold, italic)
    if key not in _font_paths:
        path = None
        for family in ("dejavusans", "liberationsans", "arial", "helvetica", "freesans"):
            try:
                path = pygame.font.match_font(family, bold=bold, italic=italic)
            except Exception:
                path = None
            if path:
                break
        _font_paths[key] = path
    return _font_paths[key]


def _font(px, bold=False, italic=False):
    canvas.ensure_init()
    px = max(6, int(round(px)))
    key = (px, bold, italic)
    if key not in _fonts:
        path = _font_path(bold, italic)
        try:
            face = pygame.font.Font(path, px)
        except Exception:
            face = pygame.font.Font(None, int(px * 1.3))
        if path is None:
            face.set_bold(bold)
            face.set_italic(italic)
        _fonts[key] = face
    return _fonts[key]


def _text_image(string, px, color=(0, 0, 0), bold=False, italic=False, rotation=0.0):
    """Renders (possibly multi-line) text to a surface with per-pixel alpha."""
    face = _font(px, bold, italic)
    string = str(string).replace("$", "").replace("\t", "    ")
    if "-" in string and face.metrics("\u2212")[0] is not None:
        # A real minus sign in front of numbers, as a hyphen is too short.
        out = []
        for index, ch in enumerate(string):
            follows = string[index + 1:index + 2]
            before = string[index - 1:index] if index else ""
            if ch == "-" and (follows.isdigit() or follows == ".") and not before.isalnum():
                ch = "\u2212"
            out.append(ch)
        string = "".join(out)
    lines = string.split("\n")
    images = [face.render(line if line else " ", True, color[:3]) for line in lines]
    if len(images) == 1:
        image = images[0]
    else:
        gap = face.get_linesize()
        width = max(img.get_width() for img in images)
        image = pygame.Surface((width, gap * (len(images) - 1) + images[-1].get_height()), pygame.SRCALPHA)
        for index, img in enumerate(images):
            image.blit(img, ((width - img.get_width()) // 2, index * gap))
    if rotation:
        rotation = float(rotation) % 360.0
        if rotation in (90.0, 180.0, 270.0):
            image = pygame.transform.rotate(image, rotation)
        else:
            image = pygame.transform.rotozoom(image, rotation, 1.0)
    return image


def _anchor(image, x, y, ha="left", va="bottom"):
    """Top-left pixel position that puts the image's (ha, va) point at (x, y)."""
    width, height = image.get_size()
    left = {"left": x, "center": x - width / 2.0, "right": x - width}.get(ha, x)
    top = {"top": y, "center": y - height / 2.0, "center_baseline": y - height / 2.0,
           "bottom": y - height, "baseline": y - height}.get(va, y - height)
    return left, top


def _nice_ticks(low, high, bins):
    """Round tick positions covering [low, high] with at most about `bins` intervals."""
    low, high = min(low, high), max(low, high)
    span = high - low
    if not np.isfinite(span) or span <= 0:
        return np.array([low]), 1.0
    raw = span / max(bins, 1)
    magnitude = 10.0 ** math.floor(math.log10(raw))
    step = 10.0 * magnitude
    for multiple in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = multiple * magnitude
        if span / step <= bins:
            break
    first = math.ceil(low / step - 1e-9)
    last = math.floor(high / step + 1e-9)
    return np.arange(first, last + 1) * step, step


def _format_ticks(values):
    """Labels for tick values plus a shared multiplier note ("" when not needed)."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return [], ""
    biggest = float(np.max(np.abs(values)))
    note, scaled = "", values
    if biggest > 0 and (biggest >= 1e7 or biggest < 1e-4):
        exponent = int(math.floor(math.log10(biggest)))
        scaled = values / 10.0 ** exponent
        note = f"\u00d71e{exponent}"
    spread = float(np.max(scaled) - np.min(scaled)) if scaled.size > 1 else abs(float(scaled[0]))
    tolerance = max(spread, 1e-12) * 1e-6
    decimals = 0
    while decimals < 10 and np.any(np.abs(np.round(scaled, decimals) - scaled) > tolerance):
        decimals += 1
    labels = []
    for value in scaled:
        label = f"{value:.{decimals}f}"
        if float(label) == 0:
            label = label.lstrip("-")
        labels.append(label)
    return labels, note


def _finite_runs(points):
    """Splits an (N, 2) array into the stretches without NaN/inf."""
    good = np.isfinite(points).all(axis=1)
    if good.all():
        return [points] if len(points) else []
    runs = []
    edges = np.flatnonzero(np.diff(np.concatenate(([0], good.view(np.int8), [0]))))
    for start, stop in zip(edges[::2], edges[1::2]):
        runs.append(points[start:stop])
    return runs


def _decimate(points):
    """Thins a long polyline without changing what its stroke covers.

    Points inside a straight horizontal or vertical run go first (step curves are
    mostly those). A series that advances in x is then cut to the first, lowest,
    highest and last point of every pixel column.
    """
    if len(points) < 1000:
        return points
    x, y = points[:, 0], points[:, 1]
    dx, dy = np.diff(x), np.diff(y)
    flat = (dy[:-1] == 0) & (dy[1:] == 0) & (dx[:-1] * dx[1:] >= 0)
    upright = (dx[:-1] == 0) & (dx[1:] == 0) & (dy[:-1] * dy[1:] >= 0)
    points = points[np.r_[True, ~(flat | upright), True]]
    x, y = points[:, 0], points[:, 1]
    if len(points) < 4000 or not np.isfinite(points).all():
        return points
    step = np.diff(x)
    if not ((step >= 0).all() or (step <= 0).all()):
        return points
    columns = np.floor(x)
    starts = np.flatnonzero(np.r_[True, columns[1:] != columns[:-1]])
    if len(starts) * 4 >= len(points):
        return points
    ends = np.r_[starts[1:], len(points)] - 1
    # reduceat cannot return positions, so the extremes are found by sorting within columns.
    group = np.repeat(np.arange(len(starts)), ends - starts + 1)
    ranked = np.lexsort((y, group))
    return points[np.unique(np.concatenate([starts, ends, ranked[starts], ranked[ends]]))]


def _dash(run, pattern):
    """Cuts a polyline into the "on" pieces of a dash pattern (pixel lengths)."""
    pieces = []
    index, remaining, on = 0, pattern[0], True
    current = [run[0]]
    for start, end in zip(run[:-1], run[1:]):
        length = float(np.hypot(*(end - start)))
        if length == 0:
            continue
        direction = (end - start) / length
        position = 0.0
        while length - position > remaining:
            position += remaining
            point = start + direction * position
            if on:
                current.append(point)
                pieces.append(np.array(current))
                current = []
            else:
                current = [point]
            on = not on
            index = (index + 1) % len(pattern)
            remaining = pattern[index]
        remaining -= length - position
        if on:
            current.append(end)
    if on and len(current) > 1:
        pieces.append(np.array(current))
    return pieces


def _clip_segment(x0, y0, x1, y1, left, top, right, bottom):
    """Liang-Barsky clip of a segment to a rectangle; None when it misses."""
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - left), (dx, right - x0), (-dy, y0 - top), (dy, bottom - y0)):
        if p == 0:
            if q < 0:
                return None
            continue
        t = q / p
        if p < 0:
            if t > t1:
                return None
            t0 = max(t0, t)
        else:
            if t < t0:
                return None
            t1 = min(t1, t)
    return x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy


def _marker_points(kind, size):
    """Polygon outline (pixel offsets, y down) for the polygonal markers."""
    half = size / 2.0
    if kind == "s":
        return [(-half, -half), (half, -half), (half, half), (-half, half)]
    if kind in ("D", "d"):
        wide = half * (1.2 if kind == "D" else 0.7)
        return [(0, -half * 1.2), (wide, 0), (0, half * 1.2), (-wide, 0)]
    if kind in "^v<>":
        base = [(0, -half), (half, half), (-half, half)]
        turn = {"^": 0, ">": 1, "v": 2, "<": 3}[kind]
        for _ in range(turn):
            base = [(-y, x) for x, y in base]
        return base
    if kind == "*":
        points = []
        for index in range(10):
            radius = half * 1.15 if index % 2 == 0 else half * 0.45
            theta = -math.pi / 2 + index * math.pi / 5
            points.append((radius * math.cos(theta), radius * math.sin(theta)))
        return points
    if kind in ("p", "h", "H", "8"):
        count = {"p": 5, "h": 6, "H": 6, "8": 8}[kind]
        start = -math.pi / 2 + (math.pi / count if kind in ("H", "8") else 0)
        return [(half * math.cos(start + 2 * math.pi * i / count),
                 half * math.sin(start + 2 * math.pi * i / count)) for i in range(count)]
    return None


class _Pen:
    """Draws pixel-space primitives on a surface, or only measures them.

    Translucent artists are painted twice: once with a measuring pen to find
    the pixels they touch, then onto a layer of just that size.
    """

    def __init__(self, surface=None, ox=0.0, oy=0.0):
        self.surface = surface
        self.offset = np.array([ox, oy], dtype=float)
        self.box = None
        if surface is not None:
            clip = surface.get_clip()
            self.bounds = (clip.left, clip.top, clip.right, clip.bottom)

    def _grow(self, points, pad=0.0):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            return
        low = np.clip(points.min(axis=0) - pad - 1, -1e6, 1e6)
        high = np.clip(points.max(axis=0) + pad + 1, -1e6, 1e6)
        if self.box is None:
            self.box = [low[0], low[1], high[0], high[1]]
        else:
            self.box = [min(self.box[0], low[0]), min(self.box[1], low[1]),
                        max(self.box[2], high[0]), max(self.box[3], high[1])]

    def rect(self):
        if self.box is None:
            return None
        left, top = math.floor(self.box[0]), math.floor(self.box[1])
        return pygame.Rect(left, top, math.ceil(self.box[2]) - left, math.ceil(self.box[3]) - top)

    def polyline(self, points, color, width, dashes=None, closed=False):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if closed and len(points) > 1:
            points = np.vstack([points, points[:1]])
        if self.surface is None:
            self._grow(points, width)
            return
        if color is None or width <= 0:
            return
        for run in _finite_runs(points):
            if len(run) < 2:
                continue
            run = run + self.offset
            if dashes:
                for piece in _dash(np.clip(run, -1e5, 1e5), dashes):
                    self._stroke(piece, color, width)
            else:
                self._stroke(run, color, width)

    def _stroke(self, run, color, width):
        color = color[:3]
        thickness = max(1, int(round(width)))
        pad = thickness + 2
        left, top, right, bottom = self.bounds
        left, top, right, bottom = left - pad, top - pad, right + pad, bottom + pad
        x0, y0, x1, y1 = run[:-1, 0], run[:-1, 1], run[1:, 0], run[1:, 1]
        visible = ~(((x0 < left) & (x1 < left)) | ((x0 > right) & (x1 > right))
                    | ((y0 < top) & (y1 < top)) | ((y0 > bottom) & (y1 > bottom)))
        if not visible.any():
            return
        far = np.abs(run).max() > 20000
        if thickness <= 2 and visible.all() and not far:
            pygame.draw.lines(self.surface, color, False, run.tolist(), thickness)
            return
        half = width / 2.0
        for index in np.flatnonzero(visible):
            segment = (x0[index], y0[index], x1[index], y1[index])
            if far:
                segment = _clip_segment(*segment, left - 4 * pad, top - 4 * pad,
                                        right + 4 * pad, bottom + 4 * pad)
                if segment is None:
                    continue
            ax, ay, bx, by = segment
            if thickness <= 2:
                pygame.draw.line(self.surface, color, (ax, ay), (bx, by), thickness)
                continue
            length = math.hypot(bx - ax, by - ay)
            if length < 1e-9:
                continue
            nx, ny = -(by - ay) / length * half, (bx - ax) / length * half
            pygame.draw.polygon(self.surface, color, [(ax + nx, ay + ny), (bx + nx, by + ny),
                                                      (bx - nx, by - ny), (ax - nx, ay - ny)])
            # Round joins hide the notch pygame leaves between thick segments.
            if thickness >= 4 and index + 1 < len(x0) and visible[index + 1]:
                pygame.draw.circle(self.surface, color, (bx, by), half)

    def polygon(self, points, fill, edge=None, width=1.0, dashes=None):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if self.surface is None:
            self._grow(points, width)
            return
        if len(points) < 3 or not np.isfinite(points).all():
            return
        if fill is not None:
            shifted = np.clip(points + self.offset, -1e5, 1e5)
            pygame.draw.polygon(self.surface, fill[:3], shifted.tolist())
        if edge is not None and width > 0:
            self.polyline(points, edge, width, dashes, closed=True)

    def circle(self, center, radius, fill, edge=None, width=1.0):
        if self.surface is None:
            self._grow([center], radius + width)
            return
        if not np.isfinite(center).all() or not np.isfinite(radius):
            return
        cx, cy = np.clip(np.asarray(center, dtype=float) + self.offset, -1e5, 1e5)
        radius = min(radius, 1e5)
        if fill is not None:
            pygame.draw.circle(self.surface, fill[:3], (cx, cy), max(radius, 0.5))
        if edge is not None and width > 0:
            thickness = max(1, int(round(width)))
            pygame.draw.circle(self.surface, edge[:3], (cx, cy), max(radius + width / 2.0, 1), thickness)

    def marker(self, kind, x, y, size, face, edge, edge_width):
        if self.surface is None:
            self._grow([(x, y)], size + edge_width)
            return
        if not (np.isfinite(x) and np.isfinite(y)):
            return
        half = size / 2.0
        stroke = edge if edge is not None else face
        if kind in ("o", "."):
            radius = half if kind == "o" else half * 0.5
            self.circle((x, y), radius - (edge_width / 2.0 if edge is not None else 0), face,
                        edge, edge_width)
        elif kind == ",":
            self.circle((x, y), 1.0, stroke)
        elif kind in ("+", "P", "|", "_", "x", "X", "1", "2", "3", "4"):
            width = max(edge_width, 1.0) * (2.5 if kind in "PX" else 1.0)
            lines = {"+": [(-half, 0, half, 0), (0, -half, 0, half)], "|": [(0, -half, 0, half)],
                     "_": [(-half, 0, half, 0)]}
            diag = half * 0.8
            cross = [(-diag, -diag, diag, diag), (-diag, diag, diag, -diag)]
            for ax, ay, bx, by in lines.get("+" if kind == "P" else kind, cross):
                self.polyline([(x + ax, y + ay), (x + bx, y + by)], stroke, width)
        else:
            outline = _marker_points(kind, size)
            if outline is None:
                self.circle((x, y), half, face, edge, edge_width)
                return
            self.polygon(np.asarray(outline) + (x, y), face, edge, edge_width)

    def blit(self, image, left, top):
        if self.surface is None:
            self._grow([(left, top), (left + image.get_width(), top + image.get_height())])
            return
        self.surface.blit(image, (int(round(left + self.offset[0])), int(round(top + self.offset[1]))))


class _Stub:
    """Stands in for objects we do not model (a legend's frame, say).

    Any method call is accepted and returns the stub, so styling chains written
    for another backend keep running.
    """

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: self


# ---------------------------------------------------------------- artists

class Artist:
    """Something drawn in an axes. Properties live in `p` and are read at draw time."""
    zorder = 2
    clip = True

    def __init__(self, **kwargs):
        self.p = {}
        self.axes = None
        self.set(**kwargs)

    def set(self, **kwargs):
        for key, value in kwargs.items():
            self.p[_ALIASES.get(key, key)] = value
        return self

    def __getattr__(self, name):
        # set_xxx(value) / get_xxx() for every property, known or not, so
        # styling written against another backend never raises.
        if name.startswith("set_") and "p" in self.__dict__:
            key = name[4:]
            return lambda value=None, *args, **kwargs: self.set(**{key: value})
        if name.startswith("get_") and "p" in self.__dict__:
            key = _ALIASES.get(name[4:], name[4:])
            return lambda *args, **kwargs: self.p.get(key)
        raise AttributeError(name)

    def remove(self):
        if self.axes is not None and self in self.axes.artists:
            self.axes.artists.remove(self)

    def get_label(self):
        return self.p.get("label")

    def order(self):
        value = self.p.get("zorder")
        return self.zorder if value is None else value

    def alpha(self):
        value = self.p.get("alpha")
        value = 1.0 if value is None else float(value)
        return min(max(value * self._color_alpha(), 0.0), 1.0)

    def _color_alpha(self):
        return 1.0

    def visible(self):
        return self.p.get("visible", True) is not False

    def extent(self):
        """Data bounds (xmin, xmax, ymin, ymax); NaN where the artist has none."""
        return None

    def sticky(self, axis):
        """Bounds that autoscaling should not pad beyond (bar bases)."""
        return ()

    def samples(self, ax):
        """Pixel points the artist covers, used to place a "best" legend."""
        return np.empty((0, 2))

    def paint(self, pen, ax):
        pass

    def legend_paint(self, pen, ax, x, y, width, height):
        pass


class Line(Artist):
    """A polyline with optional markers. `space` selects axvline/axhline behaviour."""

    def __init__(self, x, y, space="data", **kwargs):
        self.x, self.y, self.space = _values(x), _values(y), space
        super().__init__(**kwargs)

    def set_data(self, x, y):
        self.x, self.y = _values(x), _values(y)

    def set_xdata(self, x):
        self.x = _values(x)

    def set_ydata(self, y):
        self.y = _values(y)

    def get_xdata(self):
        return self.x

    def get_ydata(self):
        return self.y

    def get_data(self):
        return self.x, self.y

    def _color(self):
        return _rgba(self.p.get("color"), (0, 0, 0, 1.0))

    def _color_alpha(self):
        color = self._color()
        return color[3] if color else 1.0

    def extent(self):
        if self.space == "vline":
            return _span(self.x) + (np.nan, np.nan)
        if self.space == "hline":
            return (np.nan, np.nan) + _span(self.y)
        good = np.isfinite(self.x) & np.isfinite(self.y)
        return _span(self.x[good]) + _span(self.y[good])

    def _pixels(self, ax):
        if self.space == "vline":
            left, top, width, height = ax._rect
            px = ax._tx(self.x)
            return np.column_stack([px, top + height * (1.0 - self.y)])
        if self.space == "hline":
            left, top, width, height = ax._rect
            return np.column_stack([left + width * self.x, ax._ty(self.y)])
        return ax._px(self.x, self.y)

    def samples(self, ax):
        points = self._pixels(ax)
        if 1 < len(points) < 400 and self.p.get("linestyle", "-") not in _NO_LINE:
            steps = np.linspace(0.0, 1.0, max(9, 800 // len(points)))[:-1, None, None]
            dense = points[None, :-1] + steps * (points[None, 1:] - points[None, :-1])
            points = np.vstack([dense.reshape(-1, 2), points[-1:]])
        return points

    def _marker_style(self, ax):
        color = self._color()
        size = float(self.p.get("markersize", rcParams["lines.markersize"])) * ax._k
        face = _rgba(self.p.get("markerfacecolor"), color) if "markerfacecolor" in self.p else color
        edge = _rgba(self.p.get("markeredgecolor"), color) if "markeredgecolor" in self.p else color
        width = float(self.p.get("markeredgewidth", 1.0)) * ax._k
        return size, face, edge, width

    def _stroke_style(self, ax):
        style = self.p.get("linestyle", "-")
        if isinstance(style, str):
            style = style.lower() if len(style) > 2 else style
        width = float(self.p.get("linewidth", rcParams["lines.linewidth"])) * ax._k
        if style in _NO_LINE or width <= 0:
            return None, width
        pattern = _LINESTYLES.get(style) if isinstance(style, str) else None
        if isinstance(style, (tuple, list)) and len(style) == 2 and style[1]:
            pattern = tuple(style[1])
        scale = max(width, ax._k * 0.5)
        return (False if pattern is None else [max(1.0, v * scale) for v in pattern]), width

    def paint(self, pen, ax):
        color = self._color()
        if color is None:
            return
        points = self._pixels(ax)
        dashes, width = self._stroke_style(ax)
        if dashes is not None:
            pen.polyline(points if dashes else _decimate(points), color, width)
        marker = self.p.get("marker")
        if marker not in _NO_LINE:
            size, face, edge, edge_width = self._marker_style(ax)
            left, top, right, bottom = ax._clip_bounds(size)
            for x, y in points:
                if left <= x <= right and top <= y <= bottom:
                    pen.marker(marker, x, y, size, face, edge, edge_width)

    def legend_paint(self, pen, ax, x, y, width, height):
        color = self._color()
        if color is None:
            return
        middle = y + height / 2.0
        dashes, line_width = self._stroke_style(ax)
        if dashes is not None:
            pen.polyline([(x, middle), (x + width, middle)], color, line_width, dashes or None)
        marker = self.p.get("marker")
        if marker not in _NO_LINE:
            size, face, edge, edge_width = self._marker_style(ax)
            pen.marker(marker, x + width / 2.0, middle, min(size, height * 1.4), face, edge, edge_width)


class ErrorBar(Artist):
    """A data line with error bars; indexable like the usual (line, caps, bars) container."""

    def __init__(self, x, y, yerr=None, xerr=None, **kwargs):
        self.x, self.y = _values(x), _values(y)
        self.yerr, self.xerr = self._sides(yerr, len(self.y)), self._sides(xerr, len(self.x))
        self.line = Line(self.x, self.y)
        super().__init__(**kwargs)

    @staticmethod
    def _sides(err, count):
        if err is None:
            return None
        err = np.asarray(err, dtype=float)
        if err.ndim == 2 and err.shape[0] == 2:
            low, high = err[0], err[1]
        else:
            low = high = err.ravel()
        return (np.broadcast_to(np.abs(low), (count,)).astype(float),
                np.broadcast_to(np.abs(high), (count,)).astype(float))

    def set(self, **kwargs):
        super().set(**kwargs)
        if "line" in self.__dict__:
            passed = {k: v for k, v in self.p.items()
                      if k not in ("ecolor", "elinewidth", "capsize", "capthick", "label", "alpha", "zorder")}
            self.line.set(**passed)
        return self

    def __getitem__(self, index):
        return (self.line, (), ())[index]

    def __iter__(self):
        return iter((self.line, (), ()))

    def _color_alpha(self):
        return self.line._color_alpha()

    def _bounds(self):
        ylow = self.y - (self.yerr[0] if self.yerr else 0.0)
        yhigh = self.y + (self.yerr[1] if self.yerr else 0.0)
        xlow = self.x - (self.xerr[0] if self.xerr else 0.0)
        xhigh = self.x + (self.xerr[1] if self.xerr else 0.0)
        return xlow, xhigh, ylow, yhigh

    def extent(self):
        xlow, xhigh, ylow, yhigh = self._bounds()
        good = np.isfinite(self.x) & np.isfinite(self.y)
        # A NaN error should not hide the point it belongs to.
        xs = np.concatenate([self.x[good], xlow[good], xhigh[good]])
        ys = np.concatenate([self.y[good], ylow[good], yhigh[good]])
        return _span(xs) + _span(ys)

    def samples(self, ax):
        return self.line.samples(ax)

    def paint(self, pen, ax):
        color = _rgba(self.p.get("ecolor"), self.line._color())
        if color is not None:
            base = float(self.p.get("linewidth", rcParams["lines.linewidth"]))
            width = float(self.p.get("elinewidth") or base) * ax._k
            cap = float(self.p.get("capsize") or 0.0) * ax._k
            cap_width = float(self.p.get("capthick") or self.p.get("markeredgewidth", 1.0)) * ax._k
            xlow, xhigh, ylow, yhigh = self._bounds()
            px, py = ax._tx(self.x), ax._ty(self.y)
            if self.yerr:
                top, bottom = ax._ty(yhigh), ax._ty(ylow)
                for x, a, b in zip(px, top, bottom):
                    if not np.isfinite([x, a, b]).all():
                        continue
                    pen.polyline([(x, a), (x, b)], color, width)
                    if cap > 0:
                        pen.polyline([(x - cap, a), (x + cap, a)], color, cap_width)
                        pen.polyline([(x - cap, b), (x + cap, b)], color, cap_width)
            if self.xerr:
                left, right = ax._tx(xlow), ax._tx(xhigh)
                for y, a, b in zip(py, left, right):
                    if not np.isfinite([y, a, b]).all():
                        continue
                    pen.polyline([(a, y), (b, y)], color, width)
                    if cap > 0:
                        pen.polyline([(a, y - cap), (a, y + cap)], color, cap_width)
                        pen.polyline([(b, y - cap), (b, y + cap)], color, cap_width)
        self.line.paint(pen, ax)

    def legend_paint(self, pen, ax, x, y, width, height):
        color = _rgba(self.p.get("ecolor"), self.line._color())
        if color is not None and (self.yerr or self.xerr):
            line_width = float(self.p.get("elinewidth") or self.p.get("linewidth", rcParams["lines.linewidth"]))
            pen.polyline([(x + width / 2.0, y - height * 0.1), (x + width / 2.0, y + height * 1.1)],
                         color, line_width * ax._k)
        self.line.legend_paint(pen, ax, x, y, width, height)


class Scatter(Artist):
    zorder = 1

    def __init__(self, x, y, sizes, colors, **kwargs):
        self.x, self.y, self.sizes, self.colors = _values(x), _values(y), sizes, colors
        super().__init__(**kwargs)

    def _colors(self):
        if "facecolor" in self.p or "color" in self.p:
            single = self.p.get("facecolor", self.p.get("color"))
            try:
                return [_rgba(single)]
            except (ValueError, TypeError):
                return [_rgba(item) for item in single]
        return self.colors

    def _color_alpha(self):
        colors = self._colors()
        return colors[0][3] if len(colors) == 1 and colors[0] else 1.0

    def extent(self):
        good = np.isfinite(self.x) & np.isfinite(self.y)
        return _span(self.x[good]) + _span(self.y[good])

    def samples(self, ax):
        return ax._px(self.x, self.y)

    def _edge(self, face, ax):
        edge = self.p.get("edgecolor", "face")
        if isinstance(edge, str) and edge == "face":
            return face, float(self.p.get("linewidth", 1.0)) * ax._k
        try:
            return _rgba(edge), float(np.ravel(self.p.get("linewidth", 1.0))[0]) * ax._k
        except (ValueError, TypeError):
            return face, ax._k

    def paint(self, pen, ax):
        points = ax._px(self.x, self.y)
        marker = self.p.get("marker") or "o"
        colors = self._colors()
        sizes = np.sqrt(np.maximum(self.sizes, 0.0)) * ax._k
        margin = float(np.nanmax(sizes)) if sizes.size else 0.0
        left, top, right, bottom = ax._clip_bounds(margin)
        for index, (x, y) in enumerate(points):
            if not (left <= x <= right and top <= y <= bottom):
                continue
            face = colors[index % len(colors)]
            size = sizes[index % len(sizes)]
            if not np.isfinite(size):
                continue
            edge, edge_width = self._edge(face, ax)
            pen.marker(marker, x, y, size, face, edge, edge_width)

    def legend_paint(self, pen, ax, x, y, width, height):
        face = self._colors()[0]
        edge, edge_width = self._edge(face, ax)
        size = min(float(np.sqrt(np.nanmedian(self.sizes))) * ax._k if self.sizes.size else height, height * 1.4)
        pen.marker(self.p.get("marker") or "o", x + width / 2.0, y + height / 2.0, size, face, edge, edge_width)


class Patch(Artist):
    """A filled polygon in data coordinates. Subclasses provide `_outline`."""
    zorder = 1
    sticky_y = ()
    sticky_x = ()

    def __init__(self, points=None, **kwargs):
        self.points = None if points is None else np.asarray(points, dtype=float).reshape(-1, 2)
        super().__init__(**kwargs)

    def set(self, **kwargs):
        kwargs = {_ALIASES.get(key, key): value for key, value in kwargs.items()}
        if "color" in kwargs:
            color = kwargs.pop("color")
            kwargs.setdefault("facecolor", color)
            kwargs.setdefault("edgecolor", color)
        return super().set(**kwargs)

    def _outline(self):
        return self.points

    def _face(self):
        if self.p.get("fill", True) is False:
            return None
        return _rgba(self.p["facecolor"]) if "facecolor" in self.p else _rgba(_CYCLE[0])

    def _edge(self):
        if "edgecolor" in self.p:
            return _rgba(self.p["edgecolor"])
        return None if self._face() is not None else (0, 0, 0, 1.0)

    def _color_alpha(self):
        face = self._face() or self._edge()
        return face[3] if face else 1.0

    def _stroke(self, ax):
        width = self.p.get("linewidth")
        width = (1.0 if width is None else float(width)) * ax._k
        style = self.p.get("linestyle", "-")
        pattern = _LINESTYLES.get(style) if isinstance(style, str) else None
        return width, ([max(1.0, v * width) for v in pattern] if pattern else None)

    def extent(self):
        outline = self._outline()
        if outline is None or not len(outline):
            return None
        return _span(outline[:, 0]) + _span(outline[:, 1])

    def sticky(self, axis):
        return self.sticky_x if axis == "x" else self.sticky_y

    def samples(self, ax):
        points = ax._px(*self._outline().T)
        if self._face() is None or not len(points) or not np.isfinite(points).all():
            return points
        low, high = points.min(axis=0), points.max(axis=0)
        grid_x, grid_y = np.meshgrid(np.linspace(low[0], high[0], 7), np.linspace(low[1], high[1], 7))
        return np.column_stack([grid_x.ravel(), grid_y.ravel()])

    def paint(self, pen, ax):
        width, dashes = self._stroke(ax)
        pen.polygon(ax._px(*self._outline().T), self._face(), self._edge(), width, dashes)

    def legend_paint(self, pen, ax, x, y, width, height):
        line_width, dashes = self._stroke(ax)
        box = [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]
        pen.polygon(box, self._face(), self._edge(), min(line_width, height / 4.0), dashes)


class Rectangle(Patch):
    def __init__(self, xy, width, height, **kwargs):
        self.xy, self.width, self.height = (float(xy[0]), float(xy[1])), float(width), float(height)
        super().__init__(None, **kwargs)

    def _outline(self):
        x, y = self.xy
        return np.array([(x, y), (x + self.width, y), (x + self.width, y + self.height), (x, y + self.height)])

    def get_x(self):
        return self.xy[0]

    def get_y(self):
        return self.xy[1]

    def get_width(self):
        return self.width

    def get_height(self):
        return self.height


class Polygon(Patch):
    def __init__(self, xy, closed=True, **kwargs):
        super().__init__(xy, **kwargs)


class Circle(Patch):
    def __init__(self, xy, radius=5, **kwargs):
        self.center, self.radius = (float(xy[0]), float(xy[1])), float(radius)
        super().__init__(None, **kwargs)

    def _outline(self):
        theta = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
        return np.column_stack([self.center[0] + self.radius * np.cos(theta),
                                self.center[1] + self.radius * np.sin(theta)])

    def paint(self, pen, ax):
        sx, sy = ax._scale()
        width, dashes = self._stroke(ax)
        if dashes or abs(abs(sx) - abs(sy)) > 1e-6 * max(abs(sx), abs(sy)):
            super().paint(pen, ax)
            return
        center = ax._px([self.center[0]], [self.center[1]])[0]
        radius = self.radius * abs(sx)
        # Far outside the view there is nothing to draw, and pygame is slow on huge radii.
        left, top, right, bottom = ax._clip_bounds(radius + width)
        if not (left <= center[0] <= right and top <= center[1] <= bottom):
            return
        if radius > 20000:
            super().paint(pen, ax)
            return
        pen.circle(center, radius, self._face(), self._edge(), width)

    def legend_paint(self, pen, ax, x, y, width, height):
        line_width, _ = self._stroke(ax)
        pen.circle((x + width / 2.0, y + height / 2.0), height * 0.6, self._face(), self._edge(),
                   min(line_width, height / 4.0))


class FillBetween(Patch):
    def __init__(self, x, y1, y2, where=None, **kwargs):
        x = _values(x)
        y1 = np.broadcast_to(_values(y1), x.shape).astype(float)
        y2 = np.broadcast_to(_values(y2), x.shape).astype(float)
        good = np.isfinite(x) & np.isfinite(y1) & np.isfinite(y2)
        if where is not None:
            good &= np.broadcast_to(np.asarray(where, dtype=bool), x.shape)
        self.runs = []
        edges = np.flatnonzero(np.diff(np.concatenate(([0], good.view(np.int8), [0]))))
        for start, stop in zip(edges[::2], edges[1::2]):
            if stop - start < 2:
                continue
            xs = x[start:stop]
            self.runs.append(np.column_stack([np.concatenate([xs, xs[::-1]]),
                                              np.concatenate([y1[start:stop], y2[start:stop][::-1]])]))
        super().__init__(None, **kwargs)

    def _outline(self):
        return np.vstack(self.runs) if self.runs else np.empty((0, 2))

    def samples(self, ax):
        return ax._px(*self._outline().T)

    def paint(self, pen, ax):
        width, dashes = self._stroke(ax)
        for run in self.runs:
            pen.polygon(ax._px(*run.T), self._face(), self._edge(), width, dashes)


class Text(Artist):
    zorder = 3
    clip = False

    def __init__(self, x, y, string, **kwargs):
        self.x, self.y, self.string = x, y, str(string)
        super().__init__(**kwargs)

    def set_text(self, string):
        self.string = str(string)

    def get_text(self):
        return self.string

    def set_position(self, xy):
        self.x, self.y = xy

    def _color_alpha(self):
        color = _rgba(self.p.get("color"), (0, 0, 0, 1.0))
        return color[3] if color else 1.0

    def image(self, ax):
        color = _rgba(self.p.get("color"), (0, 0, 0, 1.0))
        if color is None or not self.string:
            return None
        size = self.p.get("fontsize")
        size = _font_size(size, rcParams["font.size"])
        rotation = self.p.get("rotation") or 0
        rotation = {"vertical": 90, "horizontal": 0}.get(rotation, rotation)
        return _text_image(self.string, size * ax._k, color, self.p.get("weight") in ("bold", "heavy", 700),
                           self.p.get("style") in ("italic", "oblique"), float(rotation))

    def paint(self, pen, ax):
        image = self.image(ax)
        if image is None:
            return
        transform = self.p.get("transform")
        if transform == "axes":
            left, top, width, height = ax._rect
            x, y = left + float(self.x) * width, top + (1.0 - float(self.y)) * height
        elif transform == "figure":
            x, y = float(self.x) * ax._fig_size[0], (1.0 - float(self.y)) * ax._fig_size[1]
        else:
            x, y = ax._px([ax._number(self.x, "x")], [ax._number(self.y, "y")])[0]
        if not (np.isfinite(x) and np.isfinite(y)) or abs(x) > 1e5 or abs(y) > 1e5:
            return
        ha = self.p.get("horizontalalignment", "left")
        va = self.p.get("verticalalignment", "baseline")
        left, top = _anchor(image, x, y, ha, va)
        if va == "baseline" and not self.p.get("rotation"):
            top -= _font(_font_size(self.p.get("fontsize"), rcParams["font.size"]) * ax._k).get_descent()
        pen.blit(image, left, top)


class Quiver(Artist):
    def __init__(self, x, y, u, v, **kwargs):
        self.x, self.y, self.u, self.v = x, y, u, v
        super().__init__(**kwargs)

    def _color_alpha(self):
        color = _rgba(self.p.get("color"), (0, 0, 0, 1.0))
        return color[3] if color else 1.0

    def extent(self):
        good = np.isfinite(self.x) & np.isfinite(self.y)
        return _span(self.x[good]) + _span(self.y[good])

    def samples(self, ax):
        return ax._px(self.x, self.y)

    def _vectors(self, ax):
        """Arrow vectors in pixels (y down) and the shaft width."""
        left, top, width, height = ax._rect
        magnitude = np.hypot(self.u, self.v)
        finite = magnitude[np.isfinite(magnitude)]
        mean = float(finite.mean()) if finite.size else 0.0
        units = self.p.get("scale_units")
        scale = self.p.get("scale")
        sx, sy = ax._scale()
        if self.p.get("angles") == "xy" and units == "xy":
            factor = 1.0 / (scale or 1.0)
            dx, dy = self.u * factor * sx, self.v * factor * sy
        else:
            if units == "inches":
                per_unit = ax._inch / (scale or 1.0)
            elif units in ("height",):
                per_unit = height / (scale or 1.0)
            elif units in ("dots",):
                per_unit = ax._inch / 72.0 / (scale or 1.0)
            elif scale:
                per_unit = width / scale
            else:
                # Automatic scale: an average arrow spans a small part of the axes.
                per_unit = width / (max(10.0, math.sqrt(len(magnitude))) * mean * 1.8) if mean > 0 else 0.0
            dx, dy = self.u * per_unit, -self.v * per_unit
            if self.p.get("angles") == "xy":
                angle = np.arctan2(self.v * sy, self.u * sx)
                length = np.hypot(dx, dy)
                dx, dy = length * np.cos(angle), length * np.sin(angle)
        shaft = float(self.p.get("width") or 0.005) * width
        return dx, dy, shaft

    def paint(self, pen, ax):
        color = _rgba(self.p.get("color"), (0, 0, 0, 1.0))
        if color is None:
            return
        points = ax._px(self.x, self.y)
        dx, dy, shaft = self._vectors(ax)
        head_width = float(self.p.get("headwidth") or 3.0) * shaft
        head_length = float(self.p.get("headlength") or 5.0) * shaft
        head_axis = float(self.p.get("headaxislength") or 4.5) * shaft
        pivot = {"tail": 0.0, "mid": 0.5, "middle": 0.5, "tip": 1.0}.get(self.p.get("pivot", "tail"), 0.0)
        left, top, right, bottom = ax._clip_bounds(float(np.nanmax(np.hypot(dx, dy), initial=0.0)) + head_width)
        for (x, y), ex, ey in zip(points, dx, dy):
            length = math.hypot(ex, ey)
            if not np.isfinite([x, y, length]).all() or length <= 0:
                continue
            if not (left <= x <= right and top <= y <= bottom):
                continue
            ux, uy = ex / length, ey / length
            x, y = x - ex * pivot, y - ey * pivot
            # Short arrows keep their shape by shrinking as a whole.
            shrink = min(1.0, length / head_length) if head_length > 0 else 1.0
            half, wing = shaft / 2 * shrink, head_width / 2 * shrink
            back, notch = head_length * shrink, head_axis * shrink
            shape = [(0, -half), (length - notch, -half), (length - back, -wing), (length, 0),
                     (length - back, wing), (length - notch, half), (0, half)]
            outline = [(x + a * ux - b * uy, y + a * uy + b * ux) for a, b in shape]
            pen.polygon(outline, color)

    def legend_paint(self, pen, ax, x, y, width, height):
        color = _rgba(self.p.get("color"), (0, 0, 0, 1.0))
        middle = y + height / 2.0
        pen.polyline([(x, middle), (x + width * 0.7, middle)], color, max(1.0, height * 0.2))
        pen.polygon([(x + width * 0.6, y), (x + width, middle), (x + width * 0.6, y + height)], color)


class BarContainer(list):
    """The rectangles of one bar()/hist() call. Indexing gives the single bars."""

    def get_label(self):
        return self[0].p.get("label") if self else None

    def set_label(self, label):
        if self:
            self[0].set(label=label)

    def remove(self):
        for patch in self:
            patch.remove()


def _font_size(value, default):
    names = {"xx-small": 0.579, "x-small": 0.694, "small": 0.833, "medium": 1.0, "large": 1.2,
             "x-large": 1.44, "xx-large": 1.728}
    if value is None:
        return float(default)
    if isinstance(value, str):
        return float(rcParams["font.size"]) * names.get(value, 1.0)
    return float(value)


# ---------------------------------------------------------------- axes

class Axes:
    def __init__(self, figure, spec):
        self.figure = figure
        self._spec = spec
        self._share = {"x": [self], "y": [self]}
        self._hide_labels = {"x": False, "y": False}
        self._facecolor = "white"
        self.spines = {side: Artist() for side in ("left", "right", "top", "bottom")}
        self.xaxis, self.yaxis = _AxisProxy(self, "x"), _AxisProxy(self, "y")
        self.transAxes, self.transData = "axes", "data"
        self.cla()

    def cla(self):
        self.artists = []
        self._title = self._labels_x = self._labels_y = None
        self._lim = {"x": [None, None], "y": [None, None]}
        self._inverted = {"x": False, "y": False}
        self._ticks = {"x": None, "y": None}
        self._tick_view = {"x": False, "y": False}
        self._tick_style = {"x": {}, "y": {}}
        self._categories = {"x": [], "y": []}
        self._margin = {"x": 0.05, "y": 0.05}
        self._aspect = None
        self._adjustable = "box"
        self._axis_on = True
        self._grid = None
        self._legend = None
        self._color_index = 0
        return self

    clear = cla

    # -- bookkeeping

    def _add(self, artist):
        artist.axes = self
        self.artists.append(artist)
        return artist

    def _next_color(self):
        color = _CYCLE[self._color_index % len(_CYCLE)]
        self._color_index += 1
        return color

    def _number(self, value, axis):
        """A scalar position; strings become category indices."""
        if isinstance(value, str):
            return float(self._category(value, axis))
        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan

    def _category(self, name, axis):
        names = self._categories[axis]
        if name not in names:
            names.append(name)
        return names.index(name)

    def _convert(self, data, axis):
        """Array-like to floats, mapping string categories onto 0, 1, 2, ..."""
        if isinstance(data, str):
            return np.array([float(self._category(data, axis))])
        flat = np.asarray(data, dtype=object).ravel() if not isinstance(data, np.ndarray) else data.ravel()
        if flat.size and (flat.dtype.kind in "US" or isinstance(flat[0], str)):
            return np.array([float(self._category(str(item), axis)) for item in flat])
        return _values(data)

    # -- plotting

    def plot(self, *args, **kwargs):
        kwargs = {_ALIASES.get(key, key): value for key, value in kwargs.items()}
        kwargs.pop("data", None)
        lines = []
        args = list(args)
        while args:
            group = [args.pop(0)]
            if args and not isinstance(args[0], str):
                group.append(args.pop(0))
            fmt = args.pop(0) if args and isinstance(args[0], str) else None
            y = group[-1]
            y_array = np.asarray(y) if not isinstance(y, str) else np.asarray([y])
            columns = [y_array[:, i] for i in range(y_array.shape[1])] if y_array.ndim == 2 else [y]
            for column in columns:
                yv = self._convert(column, "y")
                if len(group) == 2:
                    x_array = np.asarray(group[0]) if not isinstance(group[0], str) else np.asarray([group[0]])
                    xv = self._convert(x_array[:, 0] if x_array.ndim == 2 else group[0], "x")
                else:
                    xv = np.arange(len(yv), dtype=float)
                if len(xv) != len(yv):
                    if len(xv) == 1 or len(yv) == 1:
                        xv, yv = np.broadcast_arrays(xv, yv)
                    else:
                        raise ValueError(f"x and y must have same first dimension, but have shapes "
                                         f"{xv.shape} and {yv.shape}")
                style = {}
                if fmt:
                    linestyle, marker, color = _parse_fmt(fmt)
                    style = {k: v for k, v in (("linestyle", linestyle), ("marker", marker), ("color", color))
                             if v is not None}
                style.update(kwargs)
                if style.get("color") is None:
                    style["color"] = self._next_color()
                lines.append(self._add(Line(xv, yv, **style)))
        return lines

    def scatter(self, x, y, s=None, c=None, marker=None, cmap=None, vmin=None, vmax=None, **kwargs):
        kwargs = {_ALIASES.get(key, key): value for key, value in kwargs.items()}
        xv, yv = self._convert(x, "x"), self._convert(y, "y")
        if len(xv) != len(yv):
            raise ValueError("x and y must be the same size")
        sizes = _values(rcParams["lines.markersize"] ** 2 if s is None else s)
        if c is None:
            c = kwargs.pop("color", None)
        if c is None and "facecolor" not in kwargs:
            colors = [_rgba(self._next_color())]
        elif c is None:
            colors = [None]
        else:
            colors = None
            if not isinstance(c, str):
                numbers = np.asarray(c)
                if numbers.ndim == 1 and numbers.dtype.kind in "fiub" and len(numbers) == len(xv) \
                        and not (len(xv) in (3, 4) and cmap is None and vmin is None):
                    numbers = numbers.astype(float)
                    low = np.nanmin(numbers) if vmin is None else vmin
                    high = np.nanmax(numbers) if vmax is None else vmax
                    unit = np.clip((numbers - low) / (high - low), 0, 1) if high > low else np.zeros(len(numbers))
                    spot = np.nan_to_num(unit) * (len(_VIRIDIS) - 1)
                    base = np.minimum(spot.astype(int), len(_VIRIDIS) - 2)
                    mixed = _VIRIDIS[base] + (spot - base)[:, None] * (_VIRIDIS[base + 1] - _VIRIDIS[base])
                    colors = [tuple(int(v) for v in row) + (1.0,) for row in mixed]
            if colors is None:
                try:
                    colors = [_rgba(c)]
                except (ValueError, TypeError):
                    colors = [_rgba(item) for item in c]
        return self._add(Scatter(xv, yv, sizes, colors, marker=marker, **kwargs))

    def errorbar(self, x, y, yerr=None, xerr=None, fmt="", ecolor=None, elinewidth=None, capsize=None,
                 capthick=None, **kwargs):
        kwargs = {_ALIASES.get(key, key): value for key, value in kwargs.items()}
        style = {}
        if fmt and fmt.lower() != "none":
            linestyle, marker, color = _parse_fmt(fmt)
            style = {k: v for k, v in (("linestyle", linestyle), ("marker", marker), ("color", color))
                     if v is not None}
        elif fmt:
            style = {"linestyle": "none"}
        style.update(kwargs)
        if style.get("color") is None:
            style["color"] = self._next_color()
        return self._add(ErrorBar(self._convert(x, "x"), self._convert(y, "y"), yerr, xerr, ecolor=ecolor,
                                  elinewidth=elinewidth, capsize=capsize, capthick=capthick, **style))

    def _bars(self, lefts, rights, bottoms, tops, horizontal, label, kwargs):
        colors = kwargs.pop("facecolor", kwargs.pop("color", None))
        if colors is None:
            colors = self._next_color()
        single = isinstance(colors, str) or (np.ndim(colors) == 1 and len(colors) in (3, 4)
                                             and not isinstance(colors[0], str) and len(lefts) not in (3, 4))
        edge = kwargs.pop("edgecolor", "none")
        container = BarContainer()
        for index in range(len(lefts)):
            if not np.isfinite([lefts[index], rights[index], bottoms[index], tops[index]]).all():
                continue
            face = colors if single else colors[index % len(colors)]
            patch = Rectangle((lefts[index], bottoms[index]), rights[index] - lefts[index],
                              tops[index] - bottoms[index], facecolor=face, edgecolor=edge, **kwargs)
            if horizontal:
                patch.sticky_x = (lefts[index],)
            else:
                patch.sticky_y = (bottoms[index],)
            container.append(self._add(patch))
        if container and label is not None:
            container[0].set(label=label)
        return container

    def bar(self, x, height, width=0.8, bottom=None, align="center", yerr=None, tick_label=None, label=None,
            **kwargs):
        kwargs = {_ALIASES.get(key, key): value for key, value in kwargs.items()}
        capsize, ecolor = kwargs.pop("capsize", None), kwargs.pop("ecolor", "k")
        xv = self._convert(x, "x")
        heights = np.broadcast_to(_values(height), xv.shape).astype(float)
        widths = np.broadcast_to(_values(width), xv.shape)
        bottoms = np.broadcast_to(_values(0.0 if bottom is None else bottom), xv.shape)
        lefts = xv - widths / 2.0 if align == "center" else xv
        container = self._bars(lefts, lefts + widths, bottoms, bottoms + heights, False, label, kwargs)
        if yerr is not None:
            self.errorbar(lefts + widths / 2.0, bottoms + heights, yerr=yerr, fmt="none", ecolor=ecolor,
                          capsize=capsize, color=ecolor)
        if tick_label is not None:
            self.set_xticks(xv, tick_label)
        return container

    def barh(self, y, width, height=0.8, left=None, align="center", tick_label=None, label=None, **kwargs):
        kwargs = {_ALIASES.get(key, key): value for key, value in kwargs.items()}
        kwargs.pop("capsize", None), kwargs.pop("ecolor", None), kwargs.pop("xerr", None)
        yv = self._convert(y, "y")
        widths = np.broadcast_to(_values(width), yv.shape).astype(float)
        heights = np.broadcast_to(_values(height), yv.shape)
        lefts = np.broadcast_to(_values(0.0 if left is None else left), yv.shape)
        bottoms = yv - heights / 2.0 if align == "center" else yv
        container = self._bars(lefts, lefts + widths, bottoms, bottoms + heights, True, label, kwargs)
        if tick_label is not None:
            self.set_yticks(yv, tick_label)
        return container

    def hist(self, x, bins=10, range=None, density=False, weights=None, cumulative=False, histtype="bar",
             rwidth=None, label=None, **kwargs):
        kwargs = {_ALIASES.get(key, key): value for key, value in kwargs.items()}
        kwargs.pop("stacked", None), kwargs.pop("log", None), kwargs.pop("align", None)
        horizontal = kwargs.pop("orientation", "vertical") == "horizontal"
        array = np.asarray(x, dtype=object) if isinstance(x, (list, tuple)) and len(x) \
            and np.ndim(x[0]) > 0 else np.asarray(x)
        if array.dtype == object or (array.ndim == 2 and array.shape[1] > 1):
            datasets = [_values(col) for col in (array.T if array.ndim == 2 else list(x))]
        else:
            datasets = [_values(array)]
        datasets = [data[np.isfinite(data)] for data in datasets]
        if isinstance(bins, str):
            bins = 10
        if np.ndim(bins) == 0:
            everything = np.concatenate(datasets) if datasets else np.array([])
            low, high = range if range is not None else ((everything.min(), everything.max())
                                                         if everything.size else (0.0, 1.0))
            if low == high:
                low, high = low - 0.5, high + 0.5
            edges = np.linspace(low, high, int(bins) + 1)
        else:
            edges = np.asarray(bins, dtype=float)
        labels = label if isinstance(label, (list, tuple)) else [label] + [None] * (len(datasets) - 1)
        colors = kwargs.pop("color", None)
        if colors is not None and (isinstance(colors, str) or len(datasets) == 1):
            colors = [colors]
        counts, containers = [], []
        for index, data in enumerate(datasets):
            count, _ = np.histogram(data, bins=edges, weights=weights if len(datasets) == 1 else None,
                                    density=density)
            count = count.astype(float)
            if cumulative:
                count = np.cumsum(count * (np.diff(edges) if density else 1.0))
            counts.append(count)
            style = dict(kwargs)
            style["color"] = colors[index % len(colors)] if colors else self._next_color()
            name = labels[index] if index < len(labels) else None
            if histtype.startswith("step"):
                xs = np.repeat(edges, 2)
                ys = np.concatenate([[0.0], np.repeat(count, 2), [0.0]])
                if histtype == "stepfilled":
                    patch = Polygon(np.column_stack([ys, xs] if horizontal else [xs, ys]),
                                    facecolor=style.pop("color"), **style)
                    patch.sticky_y = () if horizontal else (0.0,)
                    patch.sticky_x = (0.0,) if horizontal else ()
                    patch.set(label=name)
                    containers.append([self._add(patch)])
                else:
                    containers.append(self.plot(*((ys, xs) if horizontal else (xs, ys)), label=name,
                                                **{k: v for k, v in style.items() if k != "facecolor"}))
                continue
            widths = np.diff(edges)
            share = (rwidth if rwidth is not None else (0.8 if len(datasets) > 1 else 1.0)) / len(datasets)
            lefts = edges[:-1] + widths * ((1.0 - share * len(datasets)) / 2.0 + share * index)
            zeros = np.zeros(len(count))
            if horizontal:
                containers.append(self._bars(zeros, count, lefts, lefts + widths * share, True, name, style))
            else:
                containers.append(self._bars(lefts, lefts + widths * share, zeros, count, False, name, style))
        if len(datasets) == 1:
            return counts[0], edges, containers[0]
        return counts, edges, containers

    def boxplot(self, x, notch=None, sym=None, vert=True, whis=1.5, positions=None, widths=None,
                patch_artist=False, showmeans=False, meanline=False, showfliers=True, showcaps=True,
                showbox=True, labels=None, tick_labels=None, boxprops=None, medianprops=None,
                whiskerprops=None, capprops=None, flierprops=None, meanprops=None, manage_ticks=True,
                orientation=None, **kwargs):
        if orientation is not None:
            vert = orientation != "horizontal"
        array = np.asarray(x, dtype=object) if isinstance(x, (list, tuple)) and len(x) \
            and np.ndim(x[0]) > 0 else np.asarray(x)
        if array.dtype == object:
            datasets = [_values(item) for item in x]
        elif array.ndim == 2:
            datasets = [_values(array[:, i]) for i in np.arange(array.shape[1])]
        else:
            datasets = [_values(array)]
        count = len(datasets)
        positions = np.arange(1, count + 1, dtype=float) if positions is None else _values(positions)
        if len(positions) != count:
            raise ValueError("positions should have the same length as the data")
        if widths is None:
            spread = float(positions.max() - positions.min()) if count > 1 else 1.0
            widths = min(0.15 * max(spread, 1.0), 0.5)
        widths = np.broadcast_to(_values(widths), positions.shape)
        labels = tick_labels if tick_labels is not None else labels
        result = {key: [] for key in ("boxes", "medians", "whiskers", "caps", "fliers", "means")}

        def line(along, across, **style):
            # `along` runs along the category axis, `across` along the value axis.
            return self._add(Line(along, across, **style) if vert else Line(across, along, **style))

        box_style = {"color": "k", "linewidth": 1.0}
        box_style.update(boxprops or {})
        for data, position, width in zip(datasets, positions, widths):
            data = data[np.isfinite(data)]
            if not data.size:
                continue
            q1, median, q3 = np.percentile(data, [25, 50, 75])
            if np.ndim(whis) == 0:
                reach = float(whis) * (q3 - q1)
                inside = data[(data >= q1 - reach) & (data <= q3 + reach)]
                low = inside.min() if inside.size else q1
                high = inside.max() if inside.size else q3
                low, high = min(low, q1), max(high, q3)
            else:
                low, high = np.percentile(data, list(whis))
            left, right = position - width / 2.0, position + width / 2.0
            corners = [(left, q1), (right, q1), (right, q3), (left, q3)]
            if showbox:
                if patch_artist:
                    style = {"facecolor": _CYCLE[0], "edgecolor": "k", "linewidth": 1.0}
                    style.update(boxprops or {})
                    patch = Polygon(corners if vert else [(b, a) for a, b in corners], **style)
                    result["boxes"].append(self._add(patch))
                else:
                    ring = corners + corners[:1]
                    result["boxes"].append(line([p[0] for p in ring], [p[1] for p in ring], **box_style))
            whisker = {"color": "k", "linewidth": 1.0}
            whisker.update(whiskerprops or {})
            result["whiskers"].append(line([position, position], [q1, low], **whisker))
            result["whiskers"].append(line([position, position], [q3, high], **whisker))
            if showcaps:
                cap = {"color": "k", "linewidth": 1.0}
                cap.update(capprops or {})
                quarter = width / 4.0
                result["caps"].append(line([position - quarter, position + quarter], [low, low], **cap))
                result["caps"].append(line([position - quarter, position + quarter], [high, high], **cap))
            middle = {"color": _CYCLE[1], "linewidth": 1.0, "zorder": 2.2}
            middle.update(medianprops or {})
            result["medians"].append(line([left, right], [median, median], **middle))
            if showmeans:
                mean = float(data.mean())
                if meanline:
                    style = {"color": _CYCLE[2], "linestyle": "--", "linewidth": 1.0, "zorder": 2.2}
                    style.update(meanprops or {})
                    result["means"].append(line([left, right], [mean, mean], **style))
                else:
                    style = {"color": _CYCLE[2], "linestyle": "none", "marker": "^", "zorder": 2.2}
                    style.update(meanprops or {})
                    result["means"].append(line([position], [mean], **style))
            if showfliers:
                outliers = data[(data < low) | (data > high)]
                style = {"color": "k", "linestyle": "none", "marker": "o", "markerfacecolor": "none",
                         "markersize": 6}
                if sym:
                    _, marker, color = _parse_fmt(sym)
                    style.update({k: v for k, v in (("marker", marker), ("color", color)) if v is not None})
                style.update(flierprops or {})
                result["fliers"].append(line(np.full(outliers.shape, position), outliers, **style))
        if manage_ticks:
            axis = "x" if vert else "y"
            names = [str(item) for item in labels] if labels is not None else _format_ticks(positions)[0]
            existing = self._ticks[axis]
            if existing and existing[1] is not None and getattr(self, "_box_ticks", None) is existing:
                # Several boxplot calls on one axes keep each other's ticks.
                merged = (list(existing[0]) + list(positions), list(existing[1]) + names)
            else:
                merged = (list(positions), names)
            self._ticks[axis] = self._box_ticks = merged
            pad = Line([positions.min() - 0.5, positions.max() + 0.5], [np.nan, np.nan], linestyle="none")
            pad.extent = lambda: ((positions.min() - 0.5, positions.max() + 0.5, np.nan, np.nan) if vert
                                  else (np.nan, np.nan, positions.min() - 0.5, positions.max() + 0.5))
            pad.sticky = lambda which: ((positions.min() - 0.5, positions.max() + 0.5)
                                        if which == axis else ())
            pad._legend_skip = True
            self._add(pad)
        return result

    def axvline(self, x=0, ymin=0, ymax=1, **kwargs):
        if "c" not in kwargs:
            kwargs.setdefault("color", _CYCLE[0])
        position = self._number(x, "x")
        return self._add(Line([position, position], [ymin, ymax], space="vline", **kwargs))

    def axhline(self, y=0, xmin=0, xmax=1, **kwargs):
        if "c" not in kwargs:
            kwargs.setdefault("color", _CYCLE[0])
        position = self._number(y, "y")
        return self._add(Line([xmin, xmax], [position, position], space="hline", **kwargs))

    def fill_between(self, x, y1, y2=0, where=None, **kwargs):
        kwargs = {_ALIASES.get(key, key): value for key, value in kwargs.items()}
        kwargs.pop("interpolate", None), kwargs.pop("step", None)
        if "color" not in kwargs and "facecolor" not in kwargs:
            kwargs["facecolor"] = self._next_color()
        return self._add(FillBetween(self._convert(x, "x"), y1, y2, where, **kwargs))

    def text(self, x, y, s, fontdict=None, **kwargs):
        style = dict(fontdict or {})
        style.update(kwargs)
        return self._add(Text(x, y, s, **style))

    def annotate(self, text, xy, xytext=None, arrowprops=None, **kwargs):
        kwargs.pop("xycoords", None), kwargs.pop("textcoords", None)
        spot = xy if xytext is None else xytext
        if arrowprops is not None and xytext is not None:
            color = arrowprops.get("color", arrowprops.get("facecolor", arrowprops.get("edgecolor", "k")))
            self.quiver([xytext[0]], [xytext[1]], [xy[0] - xytext[0]], [xy[1] - xytext[1]], angles="xy",
                        scale_units="xy", scale=1, color=color, width=0.003)
        return self.text(spot[0], spot[1], text, **kwargs)

    def quiver(self, *args, **kwargs):
        args = [np.asarray(arg, dtype=float) for arg in args[:4]]
        if len(args) >= 4:
            x, y, u, v = args
        elif len(args) >= 2:
            u, v = args
            grid = np.indices(np.atleast_2d(u).shape)
            x, y = (grid[1], grid[0]) if u.ndim == 2 else (np.arange(u.size), np.zeros(u.size))
        else:
            raise TypeError("quiver needs (u, v) or (x, y, u, v)")
        if x.ndim == 1 and y.ndim == 1 and u.ndim == 2:
            x, y = np.meshgrid(x, y)
        x, y, u, v = np.broadcast_arrays(np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(u), np.atleast_1d(v))
        return self._add(Quiver(x.ravel().astype(float), y.ravel().astype(float),
                                u.ravel().astype(float), v.ravel().astype(float), **kwargs))

    def add_patch(self, patch):
        return self._add(patch)

    add_artist = add_line = add_patch

    # -- labels, limits, ticks

    def set_title(self, label, fontdict=None, loc="center", pad=None, **kwargs):
        style = dict(fontdict or {})
        style.update(kwargs)
        self._title = Text(0, 0, label, **style)
        self._title.loc = loc
        return self._title

    def set_xlabel(self, label, fontdict=None, labelpad=None, **kwargs):
        style = dict(fontdict or {})
        style.update(kwargs)
        self._labels_x = Text(0, 0, label, **style)
        return self._labels_x

    def set_ylabel(self, label, fontdict=None, labelpad=None, **kwargs):
        style = dict(fontdict or {})
        style.update(kwargs)
        self._labels_y = Text(0, 0, label, **style)
        return self._labels_y

    def get_title(self):
        return self._title.string if self._title else ""

    def get_xlabel(self):
        return self._labels_x.string if self._labels_x else ""

    def get_ylabel(self):
        return self._labels_y.string if self._labels_y else ""

    def _set_lim(self, axis, low, high, kwargs):
        low = kwargs.get(axis + "min", kwargs.get("left" if axis == "x" else "bottom", low))
        high = kwargs.get(axis + "max", kwargs.get("right" if axis == "x" else "top", high))
        if low is not None and high is None and np.ndim(low) == 1:
            low, high = low
        for ax in self._share[axis]:
            if low is not None:
                ax._lim[axis][0] = float(low)
            if high is not None:
                ax._lim[axis][1] = float(high)
        return self._view(axis)

    def set_xlim(self, left=None, right=None, **kwargs):
        return self._set_lim("x", left, right, kwargs)

    def set_ylim(self, bottom=None, top=None, **kwargs):
        return self._set_lim("y", bottom, top, kwargs)

    def get_xlim(self):
        return self._view("x")

    def get_ylim(self):
        return self._view("y")

    def invert_xaxis(self):
        self._inverted["x"] = not self._inverted["x"]

    def invert_yaxis(self):
        self._inverted["y"] = not self._inverted["y"]

    def margins(self, *args, x=None, y=None, **kwargs):
        if len(args) == 1:
            x = y = args[0]
        elif len(args) == 2:
            x, y = args
        if x is not None:
            self._margin["x"] = float(x)
        if y is not None:
            self._margin["y"] = float(y)
        return self._margin["x"], self._margin["y"]

    def _view(self, axis):
        """Current (low, high) limits: what was set, completed by autoscaling."""
        low, high = self._lim[axis]
        if low is None or high is None:
            index = 0 if axis == "x" else 2
            lows, highs, sticky = [], [], []
            for ax in self._share[axis]:
                for artist in ax.artists:
                    if not artist.visible():
                        continue
                    extent = artist.extent()
                    if extent is None:
                        continue
                    if np.isfinite(extent[index]) and np.isfinite(extent[index + 1]):
                        lows.append(extent[index])
                        highs.append(extent[index + 1])
                    sticky.extend(artist.sticky(axis))
            if lows:
                data_low, data_high = min(lows), max(highs)
                if data_low == data_high:
                    delta = max(abs(data_low) * 0.05, 0.05)
                    auto_low, auto_high = data_low - delta, data_high + delta
                else:
                    pad = (data_high - data_low) * self._margin[axis]
                    auto_low = data_low if any(abs(s - data_low) < 1e-12 for s in sticky) else data_low - pad
                    auto_high = data_high if any(abs(s - data_high) < 1e-12 for s in sticky) else data_high + pad
            else:
                auto_low, auto_high = 0.0, 1.0
            # Explicit ticks only ever widen the automatic view, so none of them is dropped.
            for ax in self._share[axis]:
                fixed = [v for v in ax._ticks[axis][0] if np.isfinite(v)] if ax._ticks[axis] else []
                if fixed and ax._tick_view[axis]:
                    auto_low, auto_high = min(auto_low, min(fixed)), max(auto_high, max(fixed))
            low = auto_low if low is None else low
            high = auto_high if high is None else high
        if low == high:
            low, high = low - 0.5, high + 0.5
        if self._inverted[axis]:
            low, high = max(low, high), min(low, high)
        return (float(low), float(high))

    def _set_ticks(self, axis, ticks, labels, kwargs):
        style = {_ALIASES.get(key, key): value for key, value in kwargs.items()}
        self._tick_style[axis].update(style)
        if ticks is not None:
            positions = [self._number(v, axis) for v in np.asarray(ticks, dtype=object).ravel()]
            names = None if labels is None else [str(item) for item in labels]
            if names is not None and len(names) != len(positions):
                raise ValueError(f"The number of tick labels ({len(names)}) does not match "
                                 f"the number of ticks ({len(positions)})")
            self._ticks[axis] = (positions, names)
            self._tick_view[axis] = True
        elif labels is not None:
            self._set_tick_labels(axis, labels, {})
        return self._get_ticks(axis)

    def _set_tick_labels(self, axis, labels, kwargs):
        self._tick_style[axis].update({_ALIASES.get(key, key): value for key, value in kwargs.items()})
        names = [str(item) for item in labels]
        current = self._ticks[axis]
        if current is not None:
            positions = list(current[0])[:len(names)]
        else:
            # Without fixed positions the labels go on what is ticked now, or on 1..n for boxes.
            low, high = sorted(self._view(axis))
            positions = [v for v in _nice_ticks(low, high, 9)[0] if low <= v <= high][:len(names)]
        self._ticks[axis] = (positions, names[:len(positions)])
        return names

    def _get_ticks(self, axis):
        if self._ticks[axis] is not None:
            return np.asarray(self._ticks[axis][0], dtype=float)
        low, high = sorted(self._view(axis))
        return _nice_ticks(low, high, 9)[0]

    def set_xticks(self, ticks, labels=None, **kwargs):
        return self._set_ticks("x", ticks, labels, kwargs)

    def set_yticks(self, ticks, labels=None, **kwargs):
        return self._set_ticks("y", ticks, labels, kwargs)

    def set_xticklabels(self, labels, **kwargs):
        return self._set_tick_labels("x", labels, kwargs)

    def set_yticklabels(self, labels, **kwargs):
        return self._set_tick_labels("y", labels, kwargs)

    def get_xticks(self):
        return self._get_ticks("x")

    def get_yticks(self):
        return self._get_ticks("y")

    def get_xticklabels(self):
        return [Text(0, 0, s) for s in (self._ticks["x"][1] or [])] if self._ticks["x"] else []

    def get_yticklabels(self):
        return [Text(0, 0, s) for s in (self._ticks["y"][1] or [])] if self._ticks["y"] else []

    def tick_params(self, axis="both", **kwargs):
        style = {}
        if "labelsize" in kwargs:
            style["fontsize"] = kwargs["labelsize"]
        for key in ("labelrotation", "rotation"):
            if key in kwargs:
                style["rotation"] = kwargs[key]
        if "labelcolor" in kwargs:
            style["color"] = kwargs["labelcolor"]
        for which in ("x", "y"):
            if axis in (which, "both"):
                self._tick_style[which].update(style)
                if kwargs.get("label" + ("bottom" if which == "x" else "left")) is False:
                    self._hide_labels[which] = True

    def set_aspect(self, aspect, adjustable=None, **kwargs):
        self._aspect = None if aspect == "auto" else (1.0 if aspect == "equal" else float(aspect))
        if adjustable is not None:
            self._adjustable = adjustable

    def set_axis_off(self):
        self._axis_on = False

    def set_axis_on(self):
        self._axis_on = True

    def set_facecolor(self, color):
        self._facecolor = color

    def set_axisbelow(self, *args, **kwargs):
        pass

    def set_position(self, position, **kwargs):
        self._spec = ("rect",) + tuple(float(v) for v in position)

    def set(self, **kwargs):
        for key, value in kwargs.items():
            setter = getattr(self, "set_" + key, None)
            if setter is not None:
                setter(value)
        return self

    def axis(self, arg=None, **kwargs):
        if arg is None and kwargs:
            self._set_lim("x", None, None, kwargs)
            self._set_lim("y", None, None, kwargs)
        elif isinstance(arg, bool):
            self._axis_on = arg
        elif isinstance(arg, str):
            mode = arg.lower()
            if mode in ("off", "on"):
                self._axis_on = mode == "on"
            elif mode == "equal":
                self.set_aspect("equal", adjustable="datalim")
            elif mode in ("scaled", "image"):
                self.set_aspect("equal", adjustable="box")
                if mode == "image":
                    self._margin = {"x": 0.0, "y": 0.0}
            elif mode == "square":
                self.set_aspect("equal", adjustable="box")
                (x0, x1), (y0, y1) = self._view("x"), self._view("y")
                edge = max(abs(x1 - x0), abs(y1 - y0))
                self._set_lim("x", x0, x0 + math.copysign(edge, x1 - x0), {})
                self._set_lim("y", y0, y0 + math.copysign(edge, y1 - y0), {})
            elif mode == "tight":
                self._margin = {"x": 0.0, "y": 0.0}
                self._lim = {"x": [None, None], "y": [None, None]}
            elif mode == "auto":
                self._aspect = None
                self._lim = {"x": [None, None], "y": [None, None]}
            else:
                raise ValueError(f"Unrecognized string {arg!r} to axis")
        elif arg is not None:
            xmin, xmax, ymin, ymax = arg
            self._set_lim("x", xmin, xmax, {})
            self._set_lim("y", ymin, ymax, {})
        return self._view("x") + self._view("y")

    def grid(self, visible=None, which="major", axis="both", **kwargs):
        visible = kwargs.pop("b", visible)
        if visible is None:
            visible = True if kwargs else self._grid is None
        self._grid = {"axis": axis, "style": {_ALIASES.get(k, k): v for k, v in kwargs.items()}} if visible else None

    def legend(self, *args, **kwargs):
        handles, labels = kwargs.pop("handles", None), kwargs.pop("labels", None)
        if len(args) == 1:
            labels = args[0]
        elif len(args) >= 2:
            handles, labels = args[0], args[1]
        self._legend = {"handles": handles, "labels": labels, "options": kwargs}
        return _Stub()

    def get_legend_handles_labels(self):
        handles = [a for a in self.artists if a.get_label() is not None and not str(a.get_label()).startswith("_")]
        return handles, [str(a.get_label()) for a in handles]

    # -- geometry used while drawing

    def _tx(self, x):
        low, high = self._xl
        return self._rect[0] + (np.asarray(x, dtype=float) - low) / (high - low) * self._rect[2]

    def _ty(self, y):
        low, high = self._yl
        return self._rect[1] + self._rect[3] - (np.asarray(y, dtype=float) - low) / (high - low) * self._rect[3]

    def _px(self, x, y):
        return np.column_stack([self._tx(x), self._ty(y)])

    def _scale(self):
        """Pixels per data unit along x and y."""
        return (self._rect[2] / (self._xl[1] - self._xl[0]), self._rect[3] / (self._yl[1] - self._yl[0]))

    def _clip_bounds(self, pad=0.0):
        left, top, width, height = self._rect
        return left - pad, top - pad, left + width + pad, top + height + pad

    def _begin(self, k, inch, fig_size):
        self._k, self._inch, self._fig_size = k, inch, fig_size
        self._xl, self._yl = self._view("x"), self._view("y")

    def _tick_font(self, axis):
        return _font_size(self._tick_style[axis].get("fontsize"), rcParams["font.size"]) * self._k

    def _make_ticks(self, axis, length):
        """Tick positions and rendered labels for an axis `length` pixels long."""
        low, high = sorted(self._xl if axis == "x" else self._yl)
        style = self._tick_style[axis]
        size = self._tick_font(axis)
        color = _rgba(style.get("color"), (0, 0, 0, 1.0))
        rotation = style.get("rotation") or 0
        rotation = float({"vertical": 90, "horizontal": 0}.get(rotation, rotation))

        def render(names):
            if self._hide_labels[axis]:
                return [None] * len(names)
            return [_text_image(name, size, color, rotation=rotation) if name else None for name in names]

        fixed = self._ticks[axis]
        if fixed is None and self._categories[axis]:
            fixed = (list(range(len(self._categories[axis]))), list(self._categories[axis]))
        note = ""
        if fixed is not None:
            positions = np.asarray(fixed[0], dtype=float)
            names = fixed[1] if fixed[1] is not None else _format_ticks(positions)[0]
            images = render(names)
        else:
            bins = int(min(9, max(2, length / (size * (3.0 if axis == "x" else 2.0)))))
            while True:
                positions, step = _nice_ticks(low, high, bins)
                names, note = _format_ticks(positions)
                images = render(names)
                spacing = step / (high - low) * length
                sizes = [(img.get_width() if axis == "x" else img.get_height()) for img in images if img]
                need = (max(sizes) + size * 0.6) if sizes and axis == "x" else (max(sizes) * 1.1 if sizes else 0)
                if bins <= 2 or need <= spacing:
                    break
                bins -= 1
        slack = (high - low) * 1e-9
        keep = [i for i, v in enumerate(positions) if np.isfinite(v) and low - slack <= v <= high + slack]
        return [(float(positions[i]), images[i] if i < len(images) else None) for i in keep], note

    def _tick_offset(self, axis, image):
        """Offset of a tick label's top-left corner from its tick (before padding)."""
        ha = self._tick_style[axis].get("horizontalalignment")
        if axis == "x":
            return {"left": 0.0, "right": -image.get_width()}.get(ha, -image.get_width() / 2.0)
        return -image.get_height() / 2.0

    def _decorate(self, width, height):
        self._xt, self._xnote = self._make_ticks("x", width) if self._axis_on else ([], "")
        self._yt, self._ynote = self._make_ticks("y", height) if self._axis_on else ([], "")
        k = self._k
        if self._title:
            self._title.p.setdefault("fontsize", rcParams["font.size"] * 1.2)
        self._title_image = self._title.image(self) if self._title else None
        self._xlabel_image = self._labels_x.image(self) if self._labels_x and self._axis_on else None
        if self._labels_y and self._axis_on:
            self._labels_y.p.setdefault("rotation", 90)
            self._ylabel_image = self._labels_y.image(self)
        else:
            self._ylabel_image = None
        self._tick_length = 3.5 * k
        self._tick_pad = 3.5 * k

    def _margins(self, width, height):
        """Space (left, right, top, bottom) the decorations need around the plot area."""
        k = self._k
        self._decorate(width, height)
        left = right = top = bottom = 0.0
        xlow, xhigh = self._xl
        ylow, yhigh = self._yl
        if self._axis_on:
            reach = self._tick_length + self._tick_pad
            label_w = max([img.get_width() for _, img in self._yt if img], default=0)
            label_h = max([img.get_height() for _, img in self._xt if img], default=0)
            left = reach + label_w
            bottom = reach + label_h
            for value, image in self._xt:
                if image is None:
                    continue
                spot = (value - xlow) / (xhigh - xlow) * width + self._tick_offset("x", image)
                left = max(left, -spot)
                right = max(right, spot + image.get_width() - width)
            for value, image in self._yt:
                if image is None:
                    continue
                spot = (1.0 - (value - ylow) / (yhigh - ylow)) * height - image.get_height() / 2.0
                top = max(top, -spot)
                bottom = max(bottom, spot + image.get_height() - height)
            if self._ylabel_image:
                left += self._ylabel_image.get_width() + 4.0 * k
            if self._xlabel_image:
                bottom += self._xlabel_image.get_height() + 4.0 * k
            if self._ynote:
                top = max(top, self._tick_font("y") * 1.4)
        if self._title_image:
            top = max(top, self._title_image.get_height() + 6.0 * k)
        gap = 5.0 * k
        return [left + gap, right + gap, top + gap, bottom + gap]

    def _place(self, rect):
        """Fixes the plot area, applying the aspect ratio, and builds the final ticks."""
        left, top, width, height = rect
        width, height = max(width, 8.0), max(height, 8.0)
        if self._aspect:
            dx, dy = abs(self._xl[1] - self._xl[0]), abs(self._yl[1] - self._yl[0])
            wanted = self._aspect * dy / dx  # height over width of the plot area
            if self._adjustable == "datalim":
                if height / width > wanted:
                    middle, half = (self._yl[0] + self._yl[1]) / 2.0, dy * (height / width) / wanted / 2.0
                    sign = 1.0 if self._yl[1] >= self._yl[0] else -1.0
                    self._yl = (middle - sign * half, middle + sign * half)
                else:
                    middle, half = (self._xl[0] + self._xl[1]) / 2.0, dx * wanted / (height / width) / 2.0
                    sign = 1.0 if self._xl[1] >= self._xl[0] else -1.0
                    self._xl = (middle - sign * half, middle + sign * half)
            elif height / width > wanted:
                new_height = width * wanted
                top, height = top + (height - new_height) / 2.0, new_height
            else:
                new_width = height / wanted
                left, width = left + (width - new_width) / 2.0, new_width
        self._rect = (left, top, width, height)
        self._decorate(width, height)

    # -- legend

    def _legend_entries(self):
        spec = self._legend
        handles, labels = spec["handles"], spec["labels"]
        if handles is None:
            if labels is None:
                handles, labels = self.get_legend_handles_labels()
            else:
                handles = [a for a in self.artists
                           if not isinstance(a, Text) and not str(a.get_label() or "").startswith("_")
                           and getattr(a, "space", "data") is not None and a.extent() is not None
                           and not getattr(a, "_legend_skip", False)]
        elif labels is None:
            labels = [h.get_label() for h in handles]
        entries = []
        for handle, label in zip(handles, labels):
            while isinstance(handle, (list, tuple)) and len(handle):
                handle = handle[0]
            if isinstance(handle, Artist) and label is not None:
                entries.append((handle, str(label)))
        return entries

    def _legend_layout(self):
        """Measures the legend and decides where it goes. Returns None without entries."""
        if self._legend is None:
            return None
        entries = self._legend_entries()
        options = self._legend["options"]
        if not entries and not options.get("title"):
            return None
        k = self._k
        prop = options.get("prop") or {}
        size = _font_size(options.get("fontsize", prop.get("size")), rcParams["font.size"]) * k
        images = [_text_image(label, size) for _, label in entries]
        columns = max(1, min(int(options.get("ncol", options.get("ncols", 1)) or 1), max(len(entries), 1)))
        rows = int(math.ceil(len(entries) / columns)) if entries else 0
        handle_w = float(options.get("handlelength", 2.0)) * size
        gap = float(options.get("handletextpad", 0.8)) * size
        pad = float(options.get("borderpad", 0.4)) * size
        row_gap = float(options.get("labelspacing", 0.5)) * size
        column_gap = float(options.get("columnspacing", 2.0)) * size
        row_h = max([img.get_height() for img in images], default=size)
        widths = []
        for column in range(columns):
            members = images[column * rows:(column + 1) * rows]
            widths.append(handle_w + gap + max([img.get_width() for img in members], default=0))
        title = _text_image(options["title"], size) if options.get("title") else None
        inner_w = sum(widths) + column_gap * (columns - 1)
        inner_h = rows * row_h + max(rows - 1, 0) * row_gap
        if title:
            inner_w = max(inner_w, title.get_width())
            inner_h += title.get_height() + row_gap
        box_w, box_h = inner_w + 2 * pad, inner_h + 2 * pad

        left, top, width, height = self._rect
        edge = float(options.get("borderaxespad", 0.5)) * size
        loc = options.get("loc", "best")
        code = _LEGEND_LOCS.get(loc.lower(), 0) if isinstance(loc, str) else int(loc)
        anchor = options.get("bbox_to_anchor")

        def position(which, frame):
            fx, fy = _LOC_ANCHOR[which]
            frame_left, frame_top, frame_w, frame_h = frame
            x = frame_left + fx * frame_w - fx * box_w + (1 - 2 * fx) * edge
            y = frame_top + (1 - fy) * frame_h - (1 - fy) * box_h - (1 - 2 * fy) * edge
            return x, y

        if anchor is not None:
            anchor = tuple(float(v) for v in anchor)
            if len(anchor) == 2:
                frame = (left + anchor[0] * width, top + (1 - anchor[1]) * height, 0.0, 0.0)
            else:
                frame = (left + anchor[0] * width, top + (1 - anchor[1] - anchor[3]) * height,
                         anchor[2] * width, anchor[3] * height)
            x, y = position(code or 1, frame)
        elif code:
            x, y = position(code, self._rect)
        else:
            def inside(points, cx, cy):
                points = points[np.isfinite(points).all(axis=1)]
                return int(((points[:, 0] >= cx) & (points[:, 0] <= cx + box_w)
                            & (points[:, 1] >= cy) & (points[:, 1] <= cy + box_h)).sum())

            # A covered data point counts once and a line merely passing through counts once,
            # so a long crossing segment does not outweigh the markers a box would hide.
            clouds = []
            for artist in self.artists:
                if not artist.visible() or isinstance(artist, Text):
                    continue
                cloud = np.asarray(artist.samples(self), dtype=float).reshape(-1, 2)
                if isinstance(artist, Line):
                    clouds.append((np.asarray(artist._pixels(self), dtype=float).reshape(-1, 2), cloud))
                elif len(cloud):
                    clouds.append((cloud, None))
            best = None
            for which in (1, 2, 3, 4, 7, 6, 8, 9, 10):
                cx, cy = position(which, self._rect)
                hits = 0
                for points, path in clouds:
                    hits += inside(points, cx, cy)
                    if path is not None and inside(path, cx, cy):
                        hits += 1
                if best is None or hits < best[0]:
                    best = (hits, cx, cy)
                if hits == 0:
                    break
            x, y = best[1], best[2]
        return {"rect": [x, y, box_w, box_h], "entries": entries, "images": images, "title": title,
                "size": size, "rows": rows, "columns": columns, "widths": widths, "row_h": row_h,
                "handle_w": handle_w, "gap": gap, "pad": pad, "row_gap": row_gap, "column_gap": column_gap}

    def _draw_legend(self, surface, layout):
        k = self._k
        options = self._legend["options"]
        x, y, box_w, box_h = layout["rect"]
        # Keep the box on the figure whatever the anchor asked for.
        x = min(max(x, 2 * k), max(self._fig_size[0] - box_w - 2 * k, 2 * k))
        y = min(max(y, 2 * k), max(self._fig_size[1] - box_h - 2 * k, 2 * k))
        box = pygame.Rect(int(x), int(y), int(math.ceil(box_w)), int(math.ceil(box_h)))
        if options.get("frameon", True):
            radius = int(layout["size"] * 0.2)
            if options.get("shadow"):
                shade = pygame.Surface(box.size, pygame.SRCALPHA)
                pygame.draw.rect(shade, (0, 0, 0, 70), shade.get_rect(), border_radius=radius)
                surface.blit(shade, (box.x + int(2 * k), box.y + int(2 * k)))
            frame = pygame.Surface(box.size, pygame.SRCALPHA)
            face = _rgba(options.get("facecolor"), (255, 255, 255, 1.0)) or (255, 255, 255, 1.0)
            alpha = options.get("framealpha")
            alpha = 0.8 if alpha is None else float(alpha)
            pygame.draw.rect(frame, face[:3] + (int(255 * alpha),), frame.get_rect(), border_radius=radius)
            edge = _rgba(options.get("edgecolor"), (204, 204, 204, 1.0))
            if edge:
                pygame.draw.rect(frame, edge[:3] + (255,), frame.get_rect(), max(1, int(round(0.8 * k))),
                                 border_radius=radius)
            surface.blit(frame, box.topleft)
        pad, row_h, row_gap = layout["pad"], layout["row_h"], layout["row_gap"]
        cursor_y = y + pad
        if layout["title"]:
            surface.blit(layout["title"], (int(x + (box_w - layout["title"].get_width()) / 2.0), int(cursor_y)))
            cursor_y += layout["title"].get_height() + row_gap
        column_x = x + pad
        for column in range(layout["columns"]):
            for row in range(layout["rows"]):
                index = column * layout["rows"] + row
                if index >= len(layout["entries"]):
                    break
                handle, _ = layout["entries"][index]
                image = layout["images"][index]
                row_top = cursor_y + row * (row_h + row_gap)
                swatch_h = layout["size"] * 0.7
                swatch_top = row_top + (row_h - swatch_h) / 2.0
                self._draw_artist(surface, handle, lambda pen, h=handle, sx=column_x, st=swatch_top, sh=swatch_h:
                                  h.legend_paint(pen, self, sx, st, layout["handle_w"], sh))
                surface.blit(image, (int(column_x + layout["handle_w"] + layout["gap"]),
                                     int(row_top + (row_h - image.get_height()) / 2.0)))
            column_x += layout["widths"][column] + layout["column_gap"]

    # -- drawing

    def _draw_artist(self, surface, artist, paint=None):
        paint = paint or (lambda pen: artist.paint(pen, self))
        alpha = artist.alpha()
        if alpha <= 0:
            return
        if alpha >= 0.999:
            paint(_Pen(surface))
            return
        measure = _Pen()
        paint(measure)
        box = measure.rect()
        if box is None:
            return
        box = box.clip(surface.get_clip())
        if box.width <= 0 or box.height <= 0:
            return
        layer = pygame.Surface(box.size, pygame.SRCALPHA)
        paint(_Pen(layer, -box.x, -box.y))
        layer.set_alpha(int(round(alpha * 255)))
        surface.blit(layer, box.topleft)

    def _paint(self, surface):
        k = self._k
        left, top, width, height = self._rect
        area = pygame.Rect(int(round(left)), int(round(top)), int(round(width)) + 1, int(round(height)) + 1)
        if self._axis_on:
            face = _rgba(self._facecolor)
            if face:
                pygame.draw.rect(surface, face[:3], area)
        pen = _Pen(surface)
        if self._grid and self._axis_on:
            style = self._grid["style"]
            color = _rgba(style.get("color"), (176, 176, 176, 1.0))
            alpha = float(style.get("alpha", 1.0))
            # Blend towards white rather than layering: grid lines never overlap content.
            shade = tuple(int(255 - (255 - c) * alpha) for c in color[:3])
            line_width = float(style.get("linewidth", 0.8)) * k
            pattern = _LINESTYLES.get(style.get("linestyle", "-"))
            dashes = [max(1.0, v * line_width) for v in pattern] if pattern else None
            if self._grid["axis"] in ("both", "x"):
                for value, _ in self._xt:
                    x = float(self._tx(value))
                    pen.polyline([(x, top), (x, top + height)], shade, line_width, dashes)
            if self._grid["axis"] in ("both", "y"):
                for value, _ in self._yt:
                    y = float(self._ty(value))
                    pen.polyline([(left, y), (left + width, y)], shade, line_width, dashes)

        ordered = sorted(enumerate(self.artists), key=lambda item: (item[1].order(), item[0]))
        previous = surface.get_clip()
        for _, artist in ordered:
            if not artist.visible():
                continue
            surface.set_clip(area if artist.clip and artist.p.get("clip_on", True) else previous)
            self._draw_artist(surface, artist)
        surface.set_clip(previous)

        black = (0, 0, 0)
        if self._axis_on:
            frame = 0.8 * k
            right, bottom = left + width, top + height
            sides = {"left": [(left, top), (left, bottom)], "right": [(right, top), (right, bottom)],
                     "top": [(left, top), (right, top)], "bottom": [(left, bottom), (right, bottom)]}
            for side, ends in sides.items():
                spine = self.spines[side]
                if spine.visible():
                    color = _rgba(spine.p.get("color"), black + (1.0,))
                    if color:
                        pen.polyline(ends, color, float(spine.p.get("linewidth", 0.8)) * k)
            base_y = top + height
            for value, image in self._xt:
                x = float(self._tx(value))
                pen.polyline([(x, base_y), (x, base_y + self._tick_length)], black, frame)
                if image:
                    surface.blit(image, (int(round(x + self._tick_offset("x", image))),
                                         int(round(base_y + self._tick_length + self._tick_pad))))
            for value, image in self._yt:
                y = float(self._ty(value))
                pen.polyline([(left - self._tick_length, y), (left, y)], black, frame)
                if image:
                    surface.blit(image, (int(round(left - self._tick_length - self._tick_pad - image.get_width())),
                                         int(round(y - image.get_height() / 2.0))))
            label_w = max([img.get_width() for _, img in self._yt if img], default=0)
            label_h = max([img.get_height() for _, img in self._xt if img], default=0)
            reach = self._tick_length + self._tick_pad
            if self._xlabel_image:
                surface.blit(self._xlabel_image, (int(left + (width - self._xlabel_image.get_width()) / 2.0),
                                                  int(base_y + reach + label_h + 4.0 * k)))
            if self._ylabel_image:
                surface.blit(self._ylabel_image,
                             (int(left - reach - label_w - 4.0 * k - self._ylabel_image.get_width()),
                              int(top + (height - self._ylabel_image.get_height()) / 2.0)))
            size = self._tick_font("y")
            if self._ynote:
                surface.blit(_text_image(self._ynote, size), (int(left), int(top - size * 1.35)))
            if self._xnote:
                note = _text_image(self._xnote, size)
                surface.blit(note, (int(left + width - note.get_width()), int(base_y + reach + label_h)))
        if self._title_image:
            loc = getattr(self._title, "loc", "center")
            x = {"left": left, "right": left + width - self._title_image.get_width()}.get(
                loc, left + (width - self._title_image.get_width()) / 2.0)
            note_room = self._tick_font("y") * 1.4 if self._axis_on and self._ynote else 0.0
            surface.blit(self._title_image,
                         (int(x), int(top - max(6.0 * k, note_room) - self._title_image.get_height())))
        layout = self._legend_layout()
        if layout:
            self._draw_legend(surface, layout)


class _AxisProxy:
    """The small part of ax.xaxis / ax.yaxis that scripts tend to touch."""

    def __init__(self, axes, axis):
        self._axes, self._axis = axes, axis

    def set_visible(self, visible):
        if not visible:
            self._axes._ticks[self._axis] = ([], [])
            setattr(self._axes, "_labels_" + self._axis, None)

    def set_ticks(self, ticks, labels=None, **kwargs):
        return self._axes._set_ticks(self._axis, ticks, labels, kwargs)

    def set_ticklabels(self, labels, **kwargs):
        return self._axes._set_tick_labels(self._axis, labels, kwargs)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: None


# ---------------------------------------------------------------- figure

class Figure:
    def __init__(self, number, figsize=None, dpi=None, facecolor="white"):
        self.number = number
        self.figsize = tuple(float(v) for v in (figsize or rcParams["figure.figsize"]))
        self.dpi = float(dpi or rcParams["figure.dpi"])
        self.facecolor = facecolor
        self.axes = []
        self._current = None
        self._suptitle = None
        self.canvas = _Stub()

    def clf(self):
        self.axes = []
        self._current = None
        self._suptitle = None
        return self

    clear = clf

    def set_size_inches(self, width, height=None, **kwargs):
        self.figsize = tuple(float(v) for v in (width if height is None else (width, height)))

    def get_size_inches(self):
        return np.array(self.figsize)

    def set_dpi(self, dpi):
        self.dpi = float(dpi)

    def get_dpi(self):
        return self.dpi

    def set_facecolor(self, color):
        self.facecolor = color

    def gca(self):
        if self._current is None:
            return self.add_subplot(1, 1, 1)
        return self._current

    def sca(self, ax):
        self._current = ax

    def add_subplot(self, *args, **kwargs):
        if len(args) == 1 and isinstance(args[0], (int, np.integer)) and 111 <= args[0] <= 999:
            args = tuple(int(ch) for ch in str(int(args[0])))
        if not args:
            args = (1, 1, 1)
        if len(args) != 3:
            raise ValueError("subplot takes (rows, columns, index) or a three digit number")
        rows, columns = int(args[0]), int(args[1])
        first, last = (args[2] if isinstance(args[2], (tuple, list)) else (args[2], args[2]))
        first, last = int(first), int(last)
        if not (1 <= first <= rows * columns and 1 <= last <= rows * columns):
            raise ValueError(f"num must be an integer with 1 <= num <= {rows * columns}, not {args[2]!r}")
        r0, c0 = divmod(first - 1, columns)
        r1, c1 = divmod(last - 1, columns)
        spec = ("grid", rows, columns, min(r0, r1), max(r0, r1) + 1, min(c0, c1), max(c0, c1) + 1)
        for ax in self.axes:
            if ax._spec == spec:
                self._current = ax
                return ax
        if kwargs.get("projection") not in (None, "rectilinear"):
            warnings.warn(f"projection {kwargs['projection']!r} is not supported; using a plain axes")
        ax = Axes(self, spec)
        self.axes.append(ax)
        self._current = ax
        return ax

    def add_axes(self, rect, **kwargs):
        ax = Axes(self, ("rect",) + tuple(float(v) for v in rect))
        self.axes.append(ax)
        self._current = ax
        return ax

    def delaxes(self, ax):
        if ax in self.axes:
            self.axes.remove(ax)
        if self._current is ax:
            self._current = self.axes[-1] if self.axes else None

    def subplots(self, nrows=1, ncols=1, sharex=False, sharey=False, squeeze=True, **kwargs):
        grid = np.empty((nrows, ncols), dtype=object)
        for row in range(nrows):
            for column in range(ncols):
                grid[row, column] = self.add_subplot(nrows, ncols, row * ncols + column + 1)
        for axis, share in (("x", sharex), ("y", sharey)):
            if share in (False, "none"):
                continue
            groups = {True: [list(grid.ravel())], "all": [list(grid.ravel())],
                      "col": [list(grid[:, c]) for c in range(ncols)],
                      "row": [list(grid[r, :]) for r in range(nrows)]}.get(share, [])
            for group in groups:
                for ax in group:
                    ax._share[axis] = group
            # Shared axes only label the outer edge of the grid.
            if share in (True, "all", "col" if axis == "x" else "row"):
                for row in range(nrows):
                    for column in range(ncols):
                        inner = row < nrows - 1 if axis == "x" else column > 0
                        grid[row, column]._hide_labels[axis] = inner
        self._current = grid[0, 0]
        if squeeze:
            if nrows == 1 and ncols == 1:
                return grid[0, 0]
            if nrows == 1 or ncols == 1:
                return grid.ravel()
        return grid

    def suptitle(self, text, **kwargs):
        kwargs.setdefault("fontsize", rcParams["font.size"] * 1.2)
        self._suptitle = Text(0, 0, text, **kwargs)
        return self._suptitle

    def text(self, x, y, s, **kwargs):
        kwargs.setdefault("transform", "figure")
        return self.gca().text(x, y, s, **kwargs)

    def legend(self, *args, **kwargs):
        return self.gca().legend(*args, **kwargs)

    def tight_layout(self, *args, **kwargs):
        pass

    def subplots_adjust(self, *args, **kwargs):
        pass

    def set_tight_layout(self, *args, **kwargs):
        pass

    def autofmt_xdate(self, rotation=30, ha="right", **kwargs):
        for ax in self.axes:
            ax._tick_style["x"].update({"rotation": rotation, "horizontalalignment": ha})

    # -- rendering

    def pixel_size(self, dpi=None):
        """Output size in pixels and the dpi actually used after capping."""
        dpi = float(dpi or self.dpi)
        longest = max(self.figsize) * dpi
        if longest > MAX_SIDE:
            dpi *= MAX_SIDE / longest
        return max(16, int(round(self.figsize[0] * dpi))), max(16, int(round(self.figsize[1] * dpi))), dpi

    def render(self, dpi=None, size=None):
        """Draws the figure and returns it as a new surface.

        `size` (pixels) overrides dpi and is what the viewer uses to fit a window.
        """
        canvas.ensure_init()
        if size is not None:
            dpi = min(size[0] / self.figsize[0], size[1] / self.figsize[1])
            width, height = max(16, int(self.figsize[0] * dpi)), max(16, int(self.figsize[1] * dpi))
        else:
            width, height, dpi = self.pixel_size(dpi)
        factor = 3 if width * height <= 1_500_000 else 2 if width * height <= _SUPERSAMPLE_LIMIT else 1
        surface = pygame.Surface((width * factor, height * factor), 0, 32)
        self._draw(surface, dpi * factor)
        if factor > 1:
            surface = pygame.transform.smoothscale(surface, (width, height))
        return surface

    def _draw(self, surface, inch):
        width, height = surface.get_size()
        k = inch / 72.0
        face = _rgba(self.facecolor, (255, 255, 255, 1.0)) or (255, 255, 255, 1.0)
        surface.fill(face[:3])
        pad = 4.0 * k
        area_top = pad
        if self._suptitle:
            holder = Axes.__new__(Axes)
            holder._k = k
            image = self._suptitle.image(holder)
            if image:
                surface.blit(image, (int((width - image.get_width()) / 2.0), int(pad)))
                area_top += image.get_height() + 4.0 * k
        area = (pad, area_top, width - 2 * pad, height - area_top - pad)
        for ax in self.axes:
            ax._begin(k, inch, (width, height))
        extra = {}
        for attempt in range(2):
            self._layout(area, extra, width, height)
            if attempt:
                break
            # A legend anchored outside its axes gets room carved out of the cell.
            for ax in self.axes:
                if ax._spec[0] != "grid" or not ax._legend or "bbox_to_anchor" not in ax._legend["options"]:
                    continue
                layout = ax._legend_layout()
                if not layout:
                    continue
                x, y, box_w, box_h = layout["rect"]
                cell = ax._cell
                over = [cell[0] - x, x + box_w - (cell[0] + cell[2]), cell[1] - y, y + box_h - (cell[1] + cell[3])]
                if max(over) > 0:
                    # Only the part sticking out past the axes can be bought back with margin.
                    left, top, w, h = ax._rect
                    limits = [left - x, x + box_w - left - w, top - y, y + box_h - top - h]
                    extra[ax] = [max(0.0, min(o + 2 * k, max(l, 0.0) + 2 * k)) for o, l in zip(over, limits)]
            if not extra:
                break
        for ax in self.axes:
            ax._paint(surface)

    def _layout(self, area, extra, width, height):
        groups = {}
        for ax in self.axes:
            if ax._spec[0] == "rect":
                _, left, bottom, w, h = ax._spec
                ax._cell = (0.0, 0.0, float(width), float(height))
                ax._place((left * width, (1.0 - bottom - h) * height, w * width, h * height))
                continue
            _, rows, columns, r0, r1, c0, c1 = ax._spec
            guess = (area[2] / columns * (c1 - c0) * 0.8, area[3] / rows * (r1 - r0) * 0.8)
            margins = ax._margins(*guess)
            # Second estimate with the size the first one leaves, so tick counts settle.
            guess = (max(area[2] / columns * (c1 - c0) - margins[0] - margins[1], 8.0),
                     max(area[3] / rows * (r1 - r0) - margins[2] - margins[3], 8.0))
            margins = ax._margins(*guess)
            if ax in extra:
                margins = [m + e for m, e in zip(margins, extra[ax])]
            groups.setdefault((rows, columns), []).append((ax, margins))
        for (rows, columns), members in groups.items():
            lefts, rights = [0.0] * columns, [0.0] * columns
            tops, bottoms = [0.0] * rows, [0.0] * rows
            for ax, margins in members:
                _, _, _, r0, r1, c0, c1 = ax._spec
                lefts[c0] = max(lefts[c0], margins[0])
                rights[c1 - 1] = max(rights[c1 - 1], margins[1])
                tops[r0] = max(tops[r0], margins[2])
                bottoms[r1 - 1] = max(bottoms[r1 - 1], margins[3])
            # Every row (and column) gets the same plot size whatever its own decorations need,
            # so stacked axes of equal data end up with equal ticks.
            plot_w = max((area[2] - sum(lefts) - sum(rights)) / columns, 8.0)
            plot_h = max((area[3] - sum(tops) - sum(bottoms)) / rows, 8.0)
            xs, ys = [area[0]], [area[1]]
            for c in range(columns):
                xs.append(xs[-1] + lefts[c] + plot_w + rights[c])
            for r in range(rows):
                ys.append(ys[-1] + tops[r] + plot_h + bottoms[r])
            for ax, margins in members:
                _, _, _, r0, r1, c0, c1 = ax._spec
                ax._cell = (xs[c0], ys[r0], xs[c1] - xs[c0], ys[r1] - ys[r0])
                left, right = xs[c0] + lefts[c0], xs[c1] - rights[c1 - 1]
                top, bottom = ys[r0] + tops[r0], ys[r1] - bottoms[r1 - 1]
                ax._place((left, top, right - left, bottom - top))

    def savefig(self, fname=None, dpi=None, bbox_inches=None, pad_inches=0.1, **kwargs):
        if fname is None:
            raise TypeError("savefig needs a file name")
        if isinstance(dpi, str):
            dpi = None
        surface = self.render(dpi)
        if bbox_inches == "tight":
            surface = self._crop(surface, pad_inches * self.pixel_size(dpi)[2])
        if not isinstance(fname, (str, os.PathLike)):
            pygame.image.save(surface, fname, "figure.png")
            return
        path = os.fspath(fname)
        extension = os.path.splitext(path)[1].lower()
        if extension not in (".png", ".jpg", ".jpeg", ".bmp", ".tga"):
            if extension in (".pdf", ".svg", ".eps", ".ps", ".tif", ".tiff", ".webp"):
                warnings.warn(f"{extension} output is not supported; writing {path}.png instead")
            path += ".png"
        canvas.save(surface, path)

    def _crop(self, surface, pad):
        """Trims the background border, leaving `pad` pixels around the content."""
        pixels = pygame.surfarray.array3d(surface)
        face = _rgba(self.facecolor, (255, 255, 255, 1.0)) or (255, 255, 255, 1.0)
        used = (pixels != np.array(face[:3], dtype=pixels.dtype)).any(axis=2)
        columns, rows = np.flatnonzero(used.any(axis=1)), np.flatnonzero(used.any(axis=0))
        if not columns.size:
            return surface
        pad = int(round(pad))
        box = pygame.Rect(columns[0] - pad, rows[0] - pad, columns[-1] - columns[0] + 1 + 2 * pad,
                          rows[-1] - rows[0] + 1 + 2 * pad).clip(surface.get_rect())
        return surface.subsurface(box).copy()

    def show(self, *args, **kwargs):
        show()


# ---------------------------------------------------------------- viewer

class _Viewer:
    """The pygame window behind show() and pause()."""

    def __init__(self):
        self.screen = None
        self.index = 0
        self.closed = False
        self._shown = None
        self._restore = None

    def open(self, figure):
        if self.screen is not None:
            return
        existing = pygame.display.get_surface() if pygame.display.get_init() else None
        self._restore = (existing.get_size(), existing.get_flags(), pygame.display.get_caption()[0]) \
            if existing else None
        width, height, _ = figure.pixel_size(100)
        fit = min(1.0, 1280.0 / width, 860.0 / height)
        self.screen = canvas.open_window((max(320, int(width * fit)), max(240, int(height * fit))), "Figure")
        self._shown = None

    def close(self):
        if self.screen is None:
            return
        self.screen = None
        self._shown = None
        if self._restore:
            size, flags, caption = self._restore
            pygame.display.set_mode(size, flags)
            pygame.display.set_caption(caption)
        else:
            pygame.display.quit()

    def draw(self, figures, force=False, note=""):
        self.index %= len(figures)
        figure = figures[self.index]
        key = (figure, self.screen.get_size())
        if force or key != self._shown:
            image = figure.render(size=self.screen.get_size())
            self.screen.fill((70, 72, 78))
            self.screen.blit(image, image.get_rect(center=self.screen.get_rect().center))
            pygame.display.flip()
            self._shown = key
        hint = "  [Left/Right] switch" if len(figures) > 1 else ""
        pygame.display.set_caption(f"Figure {figure.number} ({self.index + 1}/{len(figures)})"
                                   f"{hint}  [S] save  [Esc] close{note}")

    def handle(self, figures):
        """Processes pending events. Returns False once the window should close."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return False
                if event.key in (pygame.K_RIGHT, pygame.K_LEFT) and len(figures) > 1:
                    self.index = (self.index + (1 if event.key == pygame.K_RIGHT else -1)) % len(figures)
                    self.draw(figures)
                elif event.key == pygame.K_s:
                    name = f"figure_{figures[self.index].number}.png"
                    figures[self.index].savefig(name)
                    self.draw(figures, note=f"  - saved {name}")
            elif event.type in (pygame.VIDEORESIZE, getattr(pygame, "WINDOWSIZECHANGED", -1)):
                self.screen = pygame.display.get_surface()
                self.draw(figures)
        return True

    def loop(self, figures, seconds=None):
        """Shows the figures until the window is closed, or for `seconds`."""
        self.open(figures[min(self.index, len(figures) - 1)])
        self.draw(figures, force=True)
        clock = pygame.time.Clock()
        deadline = None if seconds is None else time.time() + seconds
        while deadline is None or time.time() < deadline:
            if not self.handle(figures):
                self.close()
                return False
            clock.tick(30)
        self.handle(figures)
        return True


_figures = {}
_current = None
_interactive = False
_viewer = _Viewer()


def _headless():
    """True when there is no screen to open a window on."""
    if os.environ.get("SDL_VIDEODRIVER", "").lower() in ("dummy", "offscreen"):
        return True
    if pygame.display.get_init() and pygame.display.get_driver() in ("dummy", "offscreen"):
        return True
    if os.name == "posix" and os.uname().sysname not in ("Darwin",) \
            and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return True
    return False


# ---------------------------------------------------------------- pyplot-style interface

def figure(num=None, figsize=None, dpi=None, facecolor="white", clear=False, **kwargs):
    global _current
    if isinstance(num, Figure):
        num = num.number
    if num is None:
        num = max([n for n in _figures if isinstance(n, int)], default=0) + 1
    if num in _figures:
        fig = _figures[num]
        if figsize is not None:
            fig.set_size_inches(figsize)
        if dpi is not None:
            fig.dpi = float(dpi)
        if clear:
            fig.clf()
    else:
        fig = _figures[num] = Figure(num, figsize, dpi, facecolor)
    _current = fig
    return fig


def gcf():
    return _current if _current is not None else figure()


def gca(**kwargs):
    return gcf().gca()


def sca(ax):
    global _current
    _current = ax.figure
    ax.figure.sca(ax)


def get_fignums():
    return sorted(_figures, key=str)


def fignum_exists(num):
    return num in _figures


def subplot(*args, **kwargs):
    return gcf().add_subplot(*args, **kwargs)


def subplots(nrows=1, ncols=1, sharex=False, sharey=False, squeeze=True, figsize=None, dpi=None, num=None,
             **kwargs):
    fig = figure(num=num, figsize=figsize, dpi=dpi)
    return fig, fig.subplots(nrows, ncols, sharex=sharex, sharey=sharey, squeeze=squeeze)


def axes(arg=None, **kwargs):
    if arg is None:
        return gcf().add_subplot(1, 1, 1)
    return gcf().add_axes(arg, **kwargs)


def clf():
    gcf().clf()


def cla():
    gca().cla()


def close(fig=None):
    global _current
    if fig == "all":
        _figures.clear()
        _current = None
        return
    if fig is None:
        fig = _current
    number = fig.number if isinstance(fig, Figure) else fig
    removed = _figures.pop(number, None)
    if removed is not None and removed is _current:
        _current = list(_figures.values())[-1] if _figures else None


def ion():
    global _interactive
    _interactive = True
    _viewer.closed = False


def ioff():
    global _interactive
    _interactive = False


def isinteractive():
    return _interactive


def _refresh(seconds=0.0):
    """Brings the window up to date with the current figure (interactive mode)."""
    if _current is None or _headless() or _viewer.closed:
        return
    figures = list(_figures.values())
    _viewer.index = figures.index(_current)
    if not _viewer.loop(figures, seconds):
        _viewer.closed = True


def draw():
    if _interactive:
        _refresh()


def pause(interval):
    """Shows the current figure for `interval` seconds; a no-op without a screen."""
    _refresh(float(interval))


def show(*args, block=None, **kwargs):
    """Opens a window on the figures and waits until it is closed.

    Left/Right switch between figures, S saves a PNG, Esc or Q closes. Returns
    straight away when there is no screen, and in interactive mode.
    """
    if not _figures or _headless():
        return
    if block is False or (_interactive and block is not True):
        _viewer.closed = False
        _refresh()
        return
    figures = list(_figures.values())
    _viewer.index = figures.index(_current) if _current in figures else 0
    _viewer.loop(figures)
    _viewer.close()
    # As elsewhere, closing the window discards what it showed.
    close("all")


def savefig(*args, **kwargs):
    return gcf().savefig(*args, **kwargs)


def suptitle(text, **kwargs):
    return gcf().suptitle(text, **kwargs)


def tight_layout(*args, **kwargs):
    pass


def subplots_adjust(*args, **kwargs):
    pass


def title(label, *args, **kwargs):
    return gca().set_title(label, *args, **kwargs)


def xlabel(label, *args, **kwargs):
    return gca().set_xlabel(label, *args, **kwargs)


def ylabel(label, *args, **kwargs):
    return gca().set_ylabel(label, *args, **kwargs)


def xlim(*args, **kwargs):
    ax = gca()
    if not args and not kwargs:
        return ax.get_xlim()
    return ax.set_xlim(*args, **kwargs)


def ylim(*args, **kwargs):
    ax = gca()
    if not args and not kwargs:
        return ax.get_ylim()
    return ax.set_ylim(*args, **kwargs)


def _ticks(axis, ticks, labels, kwargs):
    ax = gca()
    locations = ax._set_ticks(axis, ticks, labels, kwargs)
    fixed = ax._ticks[axis]
    names = fixed[1] if fixed and fixed[1] is not None else _format_ticks(locations)[0]
    return locations, [Text(0, 0, name) for name in names]


def xticks(ticks=None, labels=None, **kwargs):
    return _ticks("x", ticks, labels, kwargs)


def yticks(ticks=None, labels=None, **kwargs):
    return _ticks("y", ticks, labels, kwargs)


def setp(obj, *args, **kwargs):
    """Sets properties on an artist or on any (nested) list of them."""
    for key, value in zip(args[::2], args[1::2]):
        kwargs[key] = value
    targets = [obj]
    while targets:
        target = targets.pop()
        if isinstance(target, dict):
            targets.extend(target.values())
        elif isinstance(target, (list, tuple, np.ndarray)):
            targets.extend(target)
        elif target is not None and hasattr(target, "set"):
            try:
                target.set(**kwargs)
            except Exception:
                pass


def _delegate(name):
    def call(*args, **kwargs):
        return getattr(gca(), name)(*args, **kwargs)
    call.__name__ = call.__qualname__ = name
    call.__doc__ = f"Calls {name}() on the current axes."
    return call


for _name in ("plot", "scatter", "errorbar", "boxplot", "hist", "bar", "barh", "axvline", "axhline",
              "fill_between", "text", "annotate", "quiver", "legend", "grid", "axis", "margins",
              "tick_params"):
    globals()[_name] = _delegate(_name)
del _name
