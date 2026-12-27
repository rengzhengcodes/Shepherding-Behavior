import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numba as nb
import numpy as np
import pygame
from scipy.spatial import ConvexHull

SIZE = (900, 900)
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
GREEN, BLUE, RED = (46, 139, 87), (52, 101, 196), (214, 48, 49)
CYAN, YELLOW, MAGENTA = (0, 172, 193), (214, 170, 0), (186, 85, 211)
# Stand-ins for the translucent fills of the old figures.
LIGHT_RED, LIGHT_BLUE, LIGHT_MAGENTA = (244, 190, 190), (190, 208, 240), (236, 208, 244)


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


def default_view(Boundary_x, Boundary_y, size=SIZE):
    """(center_x, center_y, pixels per unit) showing -Boundary/4 .. Boundary on both axes."""
    return [Boundary_x * 3 / 8, Boundary_y * 3 / 8, min(size[0] / (Boundary_x * 1.25), size[1] / (Boundary_y * 1.25))]


def _hull(points):
    # Orders points along their convex hull; too few (or collinear) points are used as they are.
    if points.shape[0] > 2:
        try:
            return points[ConvexHull(points).vertices]
        except Exception:
            pass
    return points


def draw_single(surface, swarm, shepherd, Boundary_x, Boundary_y, Target_place_x, Target_place_y, Target_size, MODE,
                view=None):
    width, height = surface.get_size()
    center_x, center_y, scale = view or default_view(Boundary_x, Boundary_y, (width, height))

    def px(x, y):
        # World y points up, screen y points down.
        return width / 2 + (x - center_x) * scale, height / 2 - (y - center_y) * scale

    def heading(agent, color, length):
        x, y = px(agent[0], agent[1])
        pygame.draw.line(surface, color, (x, y), (x + np.cos(agent[2]) * length, y - np.sin(agent[2]) * length), 2)

    def star(x, y, color):
        x, y = px(x, y)
        pygame.draw.polygon(surface, color, [(x + (7 if i % 2 == 0 else 3) * np.sin(i * np.pi / 5),
                                              y - (7 if i % 2 == 0 else 3) * np.cos(i * np.pi / 5)) for i in range(10)])

    def outline(points):
        if points.shape[0] > 1:
            pygame.draw.lines(surface, GREEN, True, [px(x, y) for x, y in points[:, :2]], 2)

    surface.fill(WHITE)
    N_shepherd = shepherd.shape[0]
    radius = max(2, swarm[0][7] * scale)

    # draw target
    pygame.draw.circle(surface, LIGHT_BLUE, px(Target_place_x, Target_place_y), max(1, Target_size * scale), 2)
    star(Target_place_x, Target_place_y, BLUE)

    # draw the direct line between each shepherd and the sheep it can see, and the center of those sheep.
    if MODE in (3, 4):
        seen = np.ascontiguousarray(swarm[:, 23]).view(np.uint64)
        for i in range(min(N_shepherd, 64)):
            visible = swarm[(seen & np.uint64(1 << i)) != 0]
            for sheep in visible:
                pygame.draw.line(surface, LIGHT_MAGENTA, px(shepherd[i, 0], shepherd[i, 1]), px(sheep[0], sheep[1]))
            if visible.shape[0] > 0:
                star(np.mean(visible[:, 0]), np.mean(visible[:, 1]), MAGENTA)

    # draw convex hulls
    if MODE == 2:
        hull = swarm[swarm[:, 22] != 0]
        if hull.shape[0] > 0:
            # Sorts hull by CCW order for plotting.
            outline(hull[np.argsort(hull[:, 22])])
            star(np.mean(hull[:, 0]), np.mean(hull[:, 1]), BLACK)
    elif MODE == 3:
        outline(_hull(swarm[swarm[:, 21] == 0][:, :2]))
    elif MODE == 4:
        for i in range(1, int(np.max(swarm[:, 24])) + 1):
            outline(_hull(swarm[swarm[:, 24] == i][:, :2]))

    # draw sheep: blue when staying, green when moving, filled when on the hull.
    for sheep in swarm:
        staying = sheep[21] == 1
        filled = not staying and sheep[22] != 0
        pygame.draw.circle(surface, BLUE if staying else GREEN, px(sheep[0], sheep[1]), radius, 0 if filled else 1)
        heading(sheep, GREEN, radius * 1.8)

    # draw shepherds: red when driving, blue when collecting.
    for agent in shepherd:
        driving = agent[13] == 1
        # Shepherd to collect_x/drive_x collect_y/drive_y
        pygame.draw.line(surface, CYAN, px(agent[0], agent[1]), px(agent[14], agent[15]), 2)
        if not driving and 0 <= int(agent[16]) < swarm.shape[0]:
            # The agent being collected.
            collecting = swarm[int(agent[16])]
            pygame.draw.line(surface, YELLOW, px(agent[0], agent[1]), px(collecting[0], collecting[1]), 2)
        pygame.draw.circle(surface, LIGHT_RED if driving else LIGHT_BLUE, px(agent[0], agent[1]), max(6, radius * 1.5))
        heading(agent, RED, max(12, radius * 3))

    # draw center of mass
    star(*calculate_mass_center(swarm), RED)


def _label(surface, text):
    pygame.font.init()
    surface.blit(pygame.font.Font(None, 24).render(text, True, BLACK, WHITE), (8, 8))


def _save_frame(path, title, *state):
    surface = pygame.Surface(SIZE)
    draw_single(surface, *state)
    _label(surface, title)
    pygame.image.save(surface, path)


def draw_dynamic(Iterations, Data_agents, Data_shepherds, Space_x, Space_y, Target_place_x, Target_place_y,
                 Target_size, L3, MODE, folder_path=None, title=None):
    N_sheep = Data_agents.shape[0]

    if folder_path is None:
        folder_path = f"{os.getcwd()}/images"
    os.makedirs(folder_path, exist_ok=True)

    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        if os.path.isfile(file_path) and os.path.splitext(file_path)[1].lower() in ['.png', '.mp4']:
            os.remove(file_path)

    for index in range(0, Iterations, 100):
        _save_frame(f"{folder_path}/{int(index / 100)}.png", f"N_sheep = {N_sheep} | L3 = {L3} | Tick = {index}",
                    Data_agents[:, :, index], Data_shepherds[:, :, index], Space_x, Space_y, Target_place_x,
                    Target_place_y, Target_size, MODE)


def plot_snapshot(Final_tick, swarm, shepherd, repetition, Boundary_x, Boundary_y,
                  Target_place_x, Target_place_y, Target_size, title=None, filepath=None, MODE=1):
    N_sheep = swarm.shape[0]
    N_shepherd = shepherd.shape[0]
    if title is None:
        title = f"Ns = {N_sheep} | N = {N_shepherd} | tick = {Final_tick} | R = {repetition}"
    if filepath is None:
        os.makedirs(os.getcwd() + "/snapshot", exist_ok=True)
        filepath = f'{os.getcwd()}/snapshot/N_sheep={N_sheep}_N_shepherd={N_shepherd}_repetition={repetition}.png'
    _save_frame(filepath, title, swarm, shepherd, Boundary_x, Boundary_y, Target_place_x, Target_place_y,
                Target_size, MODE)


def run_window(states, Boundary_x, Boundary_y, MODE, speed=10):
    """Shows a simulation as it runs.

    `states` yields (swarm, shepherd, Target_place_x, Target_place_y, Target_size, caption) once per tick.
    Space pauses, Right steps one tick, Up/Down change the ticks per frame, the mouse wheel zooms,
    dragging pans, Escape quits.
    """
    pygame.display.init()
    screen = pygame.display.set_mode(SIZE, pygame.RESIZABLE)
    pygame.display.set_caption("Shepherding Behavior")
    clock = pygame.time.Clock()
    view = default_view(Boundary_x, Boundary_y)
    paused, state = False, next(states)

    while True:
        steps = 0 if paused else speed
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_RIGHT:
                    paused, steps = True, 1
                elif event.key == pygame.K_UP:
                    speed *= 2
                elif event.key == pygame.K_DOWN:
                    speed = max(1, speed // 2)
            elif event.type == pygame.MOUSEWHEEL:
                view[2] *= 1.1 ** event.y
            elif event.type == pygame.MOUSEMOTION and event.buttons[0]:
                view[0] -= event.rel[0] / view[2]
                view[1] += event.rel[1] / view[2]

        for _ in range(steps):
            state = next(states, state)

        draw_single(screen, *state[:2], Boundary_x, Boundary_y, *state[2:5], MODE, view)
        _label(screen, f"{state[5]} | {speed} ticks/frame{' | paused' if paused else ''}")
        pygame.display.flip()
        clock.tick(60)

# ffmpeg -framerate 10 -start_number 0 -i %d.png -c:v libx264 -r 30 -pix_fmt yuv420p output.mp4
## ffplay output.mp4
