import math
import os

import numba as nb
import numpy as np
from scipy.spatial import ConvexHull

# canvas goes first: it silences pygame's import banner.
from basic import canvas
import pygame

# Alpha values for the translucent elements, matching the old figure styling.
SHEPHERD_ALPHA = 110
SIGHT_ALPHA = 64
TARGET_ALPHA = 128

LEGEND_WIDTH = 210

# One scratch layer per surface size, so the viewer does not allocate a
# full-window alpha surface on every frame.
_layers = {}


@nb.jit(nopython=True)
def calculate_mass_center(agents):
    sum_x = 0
    sum_y = 0
    n = 0
    for index in range(agents.shape[0]):
        # agent state: staying -> 1; moving -> 0;
        if agents[index][21] == 0:
            n = n + 1
            sum_x = sum_x + agents[index][0]
            sum_y = sum_y + agents[index][1]
    if n != 0:
        sum_x = sum_x / n
        sum_y = sum_y / n
    return sum_x, sum_y


def default_camera(Boundary_x, Boundary_y, rect):
    return canvas.Camera(-Boundary_x // 4, Boundary_x, -Boundary_y // 4, Boundary_y, rect)


def _scratch_layer(surface):
    size = surface.get_size()
    layer = _layers.get(size)
    if layer is None:
        _layers.clear()
        layer = _layers[size] = canvas.alpha_layer(surface)
    layer.fill((0, 0, 0, 0))
    return layer


def _hull_points(points):
    """Convex hull vertices of an (N, 2) array, or the points themselves when degenerate."""
    if points.shape[0] > 2:
        try:
            return points[ConvexHull(points).vertices]
        except Exception:  # collinear or coincident points
            return points
    return points


def _visible_sheep(swarm, i):
    return swarm[(np.ascontiguousarray(swarm[:, 23]).view('uint64') & np.uint64(1 << i)) != 0]


def _draw_sight_lines(layer, camera, swarm, shepherd):
    """Lines from each shepherd to the sheep it can see; returns the centres of those sheep."""
    centers = []
    # The sight bitmask has one bit per shepherd, so only the first 64 can be told apart.
    for i in range(min(shepherd.shape[0], 64)):
        relevant_swarm = _visible_sheep(swarm, i)
        # A shepherd that sees nothing has no centre to mark.
        if relevant_swarm.shape[0] == 0:
            continue
        origin = camera.to_screen(shepherd[i, 0], shepherd[i, 1])
        for point in camera.to_screen_array(relevant_swarm[:, :2]).tolist():
            pygame.draw.line(layer, canvas.SIGHT + (SIGHT_ALPHA,), origin, point, 1)
        centers.append((np.mean(relevant_swarm[:, 0]), np.mean(relevant_swarm[:, 1])))
    return centers


def _draw_sheep(surface, camera, swarm):
    N = swarm.shape[0]
    if N == 0:
        return
    centers = camera.to_screen_array(swarm[:, :2])
    radii = np.maximum(np.rint(swarm[:, 7] * camera.scale), 2).astype(int)
    staying = swarm[:, 21] == 1
    on_hull = swarm[:, 22] != 0
    # Heading arrows are sized in pixels so they stay readable at any zoom.
    arrow_px = np.clip(radii * 3.0, 7, 16)
    dx, dy = np.cos(swarm[:, 2]), -np.sin(swarm[:, 2])
    tips_x = centers[:, 0] + dx * arrow_px
    tips_y = centers[:, 1] + dy * arrow_px
    head = 3.5
    view = surface.get_clip()
    for index in range(N):
        cx, cy = int(centers[index, 0]), int(centers[index, 1])
        r = int(radii[index])
        # Skips a sheep only when its whole circle and arrow are outside the view.
        reach = max(r, 20) + 2
        if not (view.left - reach <= cx < view.right + reach and view.top - reach <= cy < view.bottom + reach):
            continue
        if staying[index]:
            pygame.draw.circle(surface, canvas.SHEEP_STAYING, (cx, cy), r, 1)
        elif on_hull[index]:
            pygame.draw.circle(surface, canvas.SHEEP_MOVING, (cx, cy), r)
        else:
            pygame.draw.circle(surface, canvas.SHEEP_MOVING, (cx, cy), r, 1)
        tx, ty = tips_x[index], tips_y[index]
        ux, uy = dx[index], dy[index]
        pygame.draw.line(surface, canvas.SHEEP_MOVING, (cx, cy), (tx, ty), 1)
        pygame.draw.polygon(surface, canvas.SHEEP_MOVING, [
            (tx, ty),
            (tx - ux * head - uy * head * 0.6, ty - uy * head + ux * head * 0.6),
            (tx - ux * head + uy * head * 0.6, ty - uy * head - ux * head * 0.6)])


def draw_single(surface, camera, swarm, shepherd, Target_place_x, Target_place_y, Target_size, MODE,
                labels=False, overlays=True):
    N = swarm.shape[0]
    N_shepherd = shepherd.shape[0]
    Agent_size = swarm[0][7] if N > 0 else 1.0

    old_clip = surface.get_clip()
    surface.set_clip(old_clip.clip(camera.rect))
    layer = _scratch_layer(surface)

    # Translucent underlay. pygame.draw overwrites alpha-layer pixels instead of blending, so the
    # target ring gets its own blit; on a shared layer the sight lines would erase it.
    canvas.circle(layer, camera, Target_place_x, Target_place_y, Target_size,
                  edge=canvas.TARGET + (TARGET_ALPHA,), width=2)
    clip = surface.get_clip()
    surface.blit(layer, clip.topleft, clip)
    layer.fill((0, 0, 0, 0), clip)
    sight_centers = []
    if overlays and MODE in (3, 4):
        sight_centers = _draw_sight_lines(layer, camera, swarm, shepherd)
    for i in range(N_shepherd):
        # drive mode -> red; collect mode -> blue
        color = canvas.SHEPHERD_DRIVE if shepherd[i][13] == 1 else canvas.SHEPHERD_COLLECT
        canvas.circle(layer, camera, shepherd[i, 0], shepherd[i, 1], Agent_size,
                      edge=color + (220,), fill=color + (SHEPHERD_ALPHA,), min_px=6)
    surface.blit(layer, clip.topleft, clip)
    for x, y in sight_centers:
        canvas.star(surface, camera, x, y, canvas.SIGHT, size_px=7)

    if overlays:
        # Shepherd to collect_x/drive_x collect_y/drive_y
        for i in range(N_shepherd):
            canvas.line(surface, camera, (shepherd[i][14], shepherd[i][15]), (shepherd[i][0], shepherd[i][1]),
                        canvas.TETHER, 2)
        # Links each collecting shepherd to the agent being collected.
        for i in range(N_shepherd):
            if shepherd[i][13] == 0 and 0 <= int(shepherd[i][16]) < N:
                collecting_agent = swarm[int(shepherd[i][16])]
                canvas.dashed_line(surface, camera, (shepherd[i][0], shepherd[i][1]),
                                   (collecting_agent[0], collecting_agent[1]),
                                   canvas.COLLECT_LINK, 2, dash_px=2, gap_px=4)

        if MODE == 2:
            hull = swarm[swarm[:, 22] != 0]
            if hull.shape[0] > 0:
                # Sorts hull by CCW order for plotting.
                hull = hull[np.argsort(hull[:, 22])]
                canvas.polygon(surface, camera, hull[:, :2], canvas.HULL, 2, dashed=True)
                canvas.star(surface, camera, np.mean(hull[:, 0]), np.mean(hull[:, 1]), canvas.HULL_CENTER,
                            size_px=7)
        if MODE == 3:
            # Manually calculates entire hull.
            moving_swarm = swarm[swarm[:, 21] == 0]
            canvas.polygon(surface, camera, _hull_points(moving_swarm[:, :2]), canvas.HULL, 2, dashed=True)
        if MODE == 4 and N > 0:
            # Goes through each flock and plots the hull.
            for i in range(1, int(np.max(swarm[:, 24])) + 1):
                flock = swarm[swarm[:, 24] == i]
                canvas.polygon(surface, camera, _hull_points(flock[:, :2]), canvas.HULL, 2, dashed=True)

    _draw_sheep(surface, camera, swarm)

    for i in range(N_shepherd):
        canvas.arrow(surface, camera, shepherd[i, 0], shepherd[i, 1], shepherd[i, 2], canvas.SHEPHERD_DRIVE,
                     length_px=18, width=2, head_px=6)

    # draw center of mass
    if N > 0:
        center_of_mass_x, center_of_mass_y = calculate_mass_center(swarm)
        canvas.star(surface, camera, center_of_mass_x, center_of_mass_y, canvas.MASS_CENTER, size_px=7)

    # draw target center
    canvas.star(surface, camera, Target_place_x, Target_place_y, canvas.TARGET, size_px=8)

    if labels:
        for index in range(N):
            canvas.world_text(surface, camera, index, swarm[index, 0], swarm[index, 1], size=13,
                              color=canvas.TEXT_MUTED, offset_px=(4, -4))
        for i in range(N_shepherd):
            canvas.world_text(surface, camera, f"S{i}", shepherd[i, 0], shepherd[i, 1], size=16,
                              color=canvas.TEXT, offset_px=(8, -8))

    surface.set_clip(old_clip)


def _legend_entries(MODE):
    entries = [("staying", "sheep, arrived"), ("moving", "sheep, moving")]
    if MODE == 2:
        entries.append(("hull_sheep", "sheep on convex hull"))
    entries += [("drive", "shepherd, driving"), ("collect", "shepherd, collecting"),
                ("tether", "drive / collect point"), ("link", "sheep being collected"),
                ("mass", "centre of moving sheep")]
    if MODE == 2:
        entries += [("hull", "convex hull"), ("hull_center", "hull centre")]
    if MODE == 3:
        entries.append(("hull", "convex hull"))
    if MODE == 4:
        entries.append(("hull", "flock hulls"))
    if MODE in (3, 4):
        entries += [("sight", "shepherd sight line"), ("sight_center", "centre of visible sheep")]
    entries.append(("target", "target"))
    return entries


def _legend_star(surface, center, color, size_px=6):
    points = []
    for index in range(10):
        radius = size_px if index % 2 == 0 else size_px * 0.42
        theta = -math.pi / 2 + index * math.pi / 5
        points.append((center[0] + radius * math.cos(theta), center[1] + radius * math.sin(theta)))
    pygame.draw.polygon(surface, color, points)


def _legend_icon(layer, kind, cx, cy):
    left, right = (cx - 11, cy), (cx + 11, cy)
    if kind == "staying":
        pygame.draw.circle(layer, canvas.SHEEP_STAYING, (cx, cy), 5, 1)
    elif kind == "moving":
        pygame.draw.circle(layer, canvas.SHEEP_MOVING, (cx, cy), 5, 1)
    elif kind == "hull_sheep":
        pygame.draw.circle(layer, canvas.SHEEP_MOVING, (cx, cy), 5)
    elif kind in ("drive", "collect"):
        color = canvas.SHEPHERD_DRIVE if kind == "drive" else canvas.SHEPHERD_COLLECT
        pygame.draw.circle(layer, color + (SHEPHERD_ALPHA,), (cx, cy), 7)
        pygame.draw.circle(layer, color + (220,), (cx, cy), 7, 1)
    elif kind == "tether":
        pygame.draw.line(layer, canvas.TETHER, left, right, 2)
    elif kind in ("link", "hull"):
        color, dash = (canvas.COLLECT_LINK, 2) if kind == "link" else (canvas.HULL, 3)
        for x in range(left[0], right[0], dash + 4):
            pygame.draw.line(layer, color, (x, cy), (min(x + dash, right[0]), cy), 2)
    elif kind == "sight":
        pygame.draw.line(layer, canvas.SIGHT + (SIGHT_ALPHA * 2,), left, right, 1)
    elif kind == "mass":
        _legend_star(layer, (cx, cy), canvas.MASS_CENTER)
    elif kind == "hull_center":
        _legend_star(layer, (cx, cy), canvas.HULL_CENTER)
    elif kind == "sight_center":
        _legend_star(layer, (cx, cy), canvas.SIGHT)
    elif kind == "target":
        pygame.draw.circle(layer, canvas.TARGET + (TARGET_ALPHA,), (cx, cy), 9, 2)
        _legend_star(layer, (cx, cy), canvas.TARGET, 5)


def draw_legend(surface, topleft, MODE):
    entries = _legend_entries(MODE)
    row, pad, icon_width, size = 20, 8, 30, 17
    width = pad * 2 + icon_width + max(canvas.font(size).size(label)[0] for _, label in entries)
    rect = pygame.Rect(topleft[0], topleft[1], width, pad * 2 + row * len(entries))
    pygame.draw.rect(surface, canvas.PANEL, rect, border_radius=4)
    pygame.draw.rect(surface, canvas.GRID, rect, 1, border_radius=4)
    # Icons go on their own alpha layer so the translucent ones blend with the panel.
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    for index, (kind, label) in enumerate(entries):
        cy = pad + row * index + row // 2
        _legend_icon(layer, kind, pad + icon_width // 2, cy)
        canvas.text(surface, label, (rect.left + pad + icon_width, rect.top + cy), size, canvas.TEXT,
                    anchor="midleft")
    surface.blit(layer, rect.topleft)
    return rect


def _tick_step(span, target=8):
    raw = span / target
    magnitude = 10 ** math.floor(math.log10(raw))
    for multiple in (1, 2, 5, 10):
        if raw <= multiple * magnitude:
            return multiple * magnitude
    return 10 * magnitude


def _draw_axes(surface, camera):
    """Grid, frame and tick labels around the camera rect, in world units."""
    rect = camera.rect
    pygame.draw.rect(surface, (255, 255, 255), rect)
    xmin, ymax = camera.to_world(rect.left, rect.top)
    xmax, ymin = camera.to_world(rect.right, rect.bottom)
    step = _tick_step(max(xmax - xmin, ymax - ymin))
    for value in np.arange(math.ceil(xmin / step) * step, xmax + 1e-9, step):
        px = camera.to_screen(value, 0)[0]
        pygame.draw.line(surface, canvas.GRID, (px, rect.top), (px, rect.bottom - 1))
        canvas.text(surface, f"{value:g}", (px, rect.bottom + 6), 18, canvas.TEXT_MUTED, anchor="midtop")
    for value in np.arange(math.ceil(ymin / step) * step, ymax + 1e-9, step):
        py = camera.to_screen(0, value)[1]
        pygame.draw.line(surface, canvas.GRID, (rect.left, py), (rect.right - 1, py))
        canvas.text(surface, f"{value:g}", (rect.left - 8, py), 18, canvas.TEXT_MUTED, anchor="midright")
    pygame.draw.rect(surface, canvas.TEXT_MUTED, rect, 1)


def render_frame(swarm, shepherd, Boundary_x, Boundary_y, Target_place_x, Target_place_y, Target_size, MODE,
                 title=None, size=(1200, 900)):
    surface = canvas.new_surface(size)
    surface.fill(canvas.BACKGROUND)
    left, top, right, bottom = 60, 50, LEGEND_WIDTH + 30, 40
    area = pygame.Rect(left, top, size[0] - left - right, size[1] - top - bottom)

    # Shrinks the plot rect to the world's aspect so the frame hugs the old axis limits.
    world_w = Boundary_x - (-Boundary_x // 4)
    world_h = Boundary_y - (-Boundary_y // 4)
    scale = min(area.width / world_w, area.height / world_h)
    plot = pygame.Rect(0, 0, int(world_w * scale), int(world_h * scale))
    plot.midtop = area.midtop
    camera = default_camera(Boundary_x, Boundary_y, plot)

    _draw_axes(surface, camera)
    draw_single(surface, camera, swarm, shepherd, Target_place_x, Target_place_y, Target_size, MODE)
    pygame.draw.rect(surface, canvas.TEXT_MUTED, plot, 1)
    if title is not None:
        canvas.text(surface, title, (plot.centerx, top // 2), 26, canvas.TEXT, anchor="center")
    draw_legend(surface, (plot.right + 16, plot.top), MODE)
    return surface


def draw_dynamic(Iterations, Data_agents, Data_shepherds, Space_x, Space_y, Target_place_x, Target_place_y,
                 Target_size, L3, MODE, folder_path=None, title=None, interval=100):
    N_sheep = Data_agents[:, :, 0].shape[0]

    if folder_path is None:
        folder_path = f"{os.getcwd()}/images"

    # If the folder does not exist, create it.
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    file_list = os.listdir(folder_path)
    for file_name in file_list:
        file_path = os.path.join(folder_path, file_name)
        if os.path.isfile(file_path):
            file_ext = os.path.splitext(file_path)[1]
            if file_ext.lower() in ['.png', '.mp4']:
                os.remove(file_path)

    for index in range(0, Iterations, interval):
        frame_title = f"N_sheep = {N_sheep} | L3 = {L3:.4g} | Tick = {index}"
        if title is not None:
            frame_title = f"{title} | {frame_title}"
        frame = render_frame(Data_agents[:, :, index], Data_shepherds[:, :, index], Space_x, Space_y,
                             Target_place_x, Target_place_y, Target_size, MODE, title=frame_title)
        canvas.save(frame, f"{folder_path}/{int(index / interval)}.png")

    return


def plot_snapshot(Final_tick, swarm, shepherd, repetition, Boundary_x, Boundary_y,
                  Target_place_x, Target_place_y, Target_size, title=None, filepath=None, MODE=1):
    N_sheep = swarm.shape[0]
    N_shepherd = shepherd.shape[0]

    if title is None:
        title = f"Ns = {N_sheep} | N = {N_shepherd} | tick = {Final_tick} | R = {repetition}"
    frame = render_frame(swarm, shepherd, Boundary_x, Boundary_y, Target_place_x, Target_place_y, Target_size,
                         MODE, title=title)

    if filepath is None:
        filepath = f'{os.getcwd()}/snapshot/N_sheep={N_sheep}_N_shepherd={N_shepherd}_repetition={repetition}.png'
    canvas.save(frame, filepath)

    return

# ffmpeg -framerate 10 -start_number 0 -i %d.png -c:v libx264 -r 30 -pix_fmt yuv420p output.mp4
## ffplay output.mp4
