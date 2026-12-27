import os, sys
from timeit import default_timer as timer
from datetime import timedelta
import numba as nb
import numpy as np
# canvas goes first: it silences pygame's import banner.
from basic import canvas
import pygame
from basic import charts as plt


###############################--vision based model--##########################################
@nb.jit(nopython=True)
def calculate_relative_distance_angle(target_x, target_y, focal_agent_x, focal_agent_y):
    r_x = target_x - focal_agent_x
    r_y = target_y - focal_agent_y
    r_length = np.sqrt(r_x ** 2 + r_y ** 2)
    r_angle = np.arctan2(r_y, r_x)  # range[-pi, pi]
    return r_length, r_angle


@nb.jit(nopython=True)
def calculate_projection(agents, shepherd_x, shepherd_y):
    num_agents = agents.shape[0]
    projection = np.zeros(shape=(num_agents, 2))  # 0: projection_pos, 1: projection_half_wid;
    # find the projection angle of all the agents;
    for agent_index in range(num_agents):
        # calculate angle_Shepherd_Sheep;
        agent_x = agents[agent_index][0]
        agent_y = agents[agent_index][1]
        radius = agents[agent_index][7]  # could be extended to heterogeneous;
        # get the distance between the shepherd and the agent; also returns with the relative direction: projection_pos.
        distance_ss, projection_pos = calculate_relative_distance_angle(agent_x, agent_y, shepherd_x, shepherd_y)
        # calculate the *HALF* projection angle of sheep_i from the view of shepherd
        projection_half_wid = np.arctan2(radius, distance_ss)  # radis >0, projection_wid:[0, pi/2)
        projection[agent_index][0] = projection_pos
        projection[agent_index][1] = projection_half_wid
        # print("agent_index:", agent_index, "projection_pos:", projection_pos * 180 / np.pi,
        #       "projection_half_wid:", projection_half_wid * 180 / np.pi)
    return projection


# @nb.jit(nopython=True)
def step_function(x, pos, wid):
    # return np.where(((pos + wid) >= x >= (pos - wid)).any(), 1, 0) # x: [-pi, pi]
    return np.where(np.logical_and((pos + wid) >= x, x >= (pos - wid)), 1, 0)


def get_xy_axes(agent_index, projection_agents):
    x = np.linspace(-np.pi, np.pi, 10000)
    y = step_function(x, projection_agents[agent_index][0],
                      projection_agents[agent_index][1])  # 0: projection_pos, 1: projection_half_wid;
    return x, y


def plot_projection(projection_agents, tick):
    plt.figure(figsize=(8, 6), dpi=300)
    x = np.linspace(-np.pi, np.pi, 10000)

    num_gents = projection_agents.shape[0]
    for agent_index in range(num_gents):
        # print("agent_index:", agent_index, "projection_pos:", projection_agents[agent_index][0] * 180 / np.pi,
        #       "projection_half_wid:", projection_agents[agent_index][1] * 180 / np.pi)
        y = step_function(x, projection_agents[agent_index][0],
                          projection_agents[agent_index][1])  # 0: projection_pos, 1: projection_half_wid;
        plt.plot(x, y)
    plt.title("N_sheep=" + str(num_gents) + "tick = " + str(tick))
    plt.xlim(xmin=-np.pi, xmax=np.pi)
    plt.ylim(ymin=0, ymax=1)
    plt.show()
    plt.clf()
    plt.close()
    return


FRAME_SIZE = (1200, 900)
INSET_SIZE = (400, 230)
COLLECT_AGENT = (135, 206, 235)  # skyblue
DRIVE_AGENT = (250, 128, 114)  # salmon


def _tick_step(span, target=6):
    raw = span / target
    magnitude = 10 ** np.floor(np.log10(raw))
    for multiple in (1, 2, 5, 10):
        if raw <= multiple * magnitude:
            return multiple * magnitude
    return 10 * magnitude


def _scene_limits(xy, Target_place_x, Target_place_y, Target_size):
    """The old axis limits (0 .. target + target size), widened to hold the given (N, 2) positions."""
    xmin, ymin = 0.0, 0.0
    xmax, ymax = float(Target_place_x + Target_size), float(Target_place_y + Target_size)
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(axis=1)]
    if xy.shape[0] > 0:
        pad = 10.0
        xmin, ymin = min(xmin, xy[:, 0].min() - pad), min(ymin, xy[:, 1].min() - pad)
        xmax, ymax = max(xmax, xy[:, 0].max() + pad), max(ymax, xy[:, 1].max() + pad)
    return xmin, xmax, ymin, ymax


def _new_scene(xmin, xmax, ymin, ymax, size=FRAME_SIZE):
    """A blank frame with world axes, and the camera that maps onto it."""
    surface = canvas.new_surface(size)
    surface.fill(canvas.BACKGROUND)
    left, top, bottom = 70, 50, 40
    scale = min((size[0] - 2 * left) / (xmax - xmin), (size[1] - top - bottom) / (ymax - ymin))
    rect = pygame.Rect(0, top, int((xmax - xmin) * scale), int((ymax - ymin) * scale))
    rect.centerx = size[0] // 2
    camera = canvas.Camera(xmin, xmax, ymin, ymax, rect)
    pygame.draw.rect(surface, (255, 255, 255), rect)
    step = _tick_step(max(xmax - xmin, ymax - ymin))
    for value in np.arange(np.ceil(xmin / step) * step, xmax + 1e-9, step):
        px = camera.to_screen(value, 0)[0]
        pygame.draw.line(surface, canvas.GRID, (px, rect.top), (px, rect.bottom - 1))
        canvas.text(surface, f"{value + 0.0:g}", (px, rect.bottom + 6), 18, canvas.TEXT_MUTED, anchor="midtop")
    for value in np.arange(np.ceil(ymin / step) * step, ymax + 1e-9, step):
        py = camera.to_screen(0, value)[1]
        pygame.draw.line(surface, canvas.GRID, (rect.left, py), (rect.right - 1, py))
        canvas.text(surface, f"{value + 0.0:g}", (rect.left - 8, py), 18, canvas.TEXT_MUTED, anchor="midright")
    pygame.draw.rect(surface, canvas.TEXT_MUTED, rect, 1)
    return surface, camera


def plot_snapshot_of_vision_field_single(agents, shepherd_x, shepherd_y, shepherd_angle,
                                         shepherd_state, drive_agent_id, collect_agent_id,
                                         Target_place_x, Target_place_y, Target_size, tick,
                                         surface=None, camera=None):
    """Draws the scene as seen around one shepherd and returns the surface.

    Without `surface`/`camera` a new frame is made, showing x, y in [0, target + target size] or
    as much more as the agents need.
    """
    N_sheep = agents.shape[0]
    if surface is None or camera is None:
        positions = np.vstack((agents[:, :2], [[shepherd_x, shepherd_y]]))
        surface, camera = _new_scene(*_scene_limits(positions, Target_place_x, Target_place_y, Target_size))
    agent_size = agents[0, 7] if N_sheep > 0 else 1.0
    collect_agent_id = int(collect_agent_id)
    drive_agent_id = int(drive_agent_id)

    old_clip = surface.get_clip()
    surface.set_clip(old_clip.clip(camera.rect))
    layer = canvas.alpha_layer(surface)
    # plot target;
    canvas.circle(layer, camera, Target_place_x, Target_place_y, Target_size, edge=canvas.TARGET + (128,), width=2)
    # plot shepherd; drive mode -> red; collect mode -> blue
    shepherd_color = canvas.SHEPHERD_DRIVE if shepherd_state == 1.0 else canvas.SHEPHERD_COLLECT
    canvas.circle(layer, camera, shepherd_x, shepherd_y, agent_size, edge=shepherd_color + (220,),
                  fill=shepherd_color + (90,), min_px=7)
    surface.blit(layer, (0, 0))
    canvas.star(surface, camera, Target_place_x, Target_place_y, canvas.TARGET, size_px=8)

    # plot sheep
    for index in range(N_sheep):
        x, y, radius = agents[index, 0], agents[index, 1], agents[index, 7]
        if agents[index, 21] == 1:
            # staying state
            canvas.circle(surface, camera, x, y, radius, edge=canvas.SHEEP_STAYING, min_px=2)
        else:
            # moving state
            fill = None
            if index == collect_agent_id:
                fill = COLLECT_AGENT
            elif index == drive_agent_id:
                fill = DRIVE_AGENT
            canvas.circle(surface, camera, x, y, radius, edge=canvas.SHEEP_MOVING, fill=fill,
                          min_px=2 if fill is None else 4)
        # add arrow
        canvas.arrow(surface, camera, x, y, agents[index, 2], canvas.SHEEP_MOVING, length_px=10, head_px=4)
    # mark the agent;
    for index in {collect_agent_id, drive_agent_id}:
        if 0 <= index < N_sheep:
            canvas.world_text(surface, camera, index, agents[index, 0], agents[index, 1], size=18)

    canvas.arrow(surface, camera, shepherd_x, shepherd_y, shepherd_angle, shepherd_color, length_px=20, width=2,
                 head_px=6)
    if shepherd_state == 1.0:  # drive mode:
        comment = "Drive agent:" + str(drive_agent_id)
    else:
        comment = "Collect agent:" + str(collect_agent_id)
    canvas.world_text(surface, camera, comment, shepherd_x, shepherd_y, size=22, offset_px=(10, 30))
    surface.set_clip(old_clip)

    # plot comments;
    canvas.text(surface, "N_sheep=" + str(N_sheep) + "_tick = " + str(tick),
                (camera.rect.centerx, camera.rect.top - 25), 26, canvas.TEXT, anchor="center")
    return surface


def plot_vision_field_inset(agents_projection, target_projection, collect_agent_id, drive_agent_id,
                            size=INSET_SIZE):
    """The shepherd's vision field (projection against angle) as a small chart surface."""
    fig = plt.Figure(0, figsize=(size[0] / 100, size[1] / 100), dpi=100)
    ax2 = fig.add_subplot(1, 1, 1)
    # plot agents' projection;
    x, y1 = get_xy_axes(int(collect_agent_id), agents_projection)
    ax2.plot(x, y1, color="skyblue")
    x, y2 = get_xy_axes(int(drive_agent_id), agents_projection)
    ax2.plot(x, y2, color="salmon")
    ax2.set_title("Vision field of shepherd", fontsize=10)
    ax2.set_xlim(xmin=-np.pi, xmax=np.pi)
    ax2.set_ylim(ymin=0, ymax=1.3)
    ## plot pos of the center of the mass projection
    ax2.plot(np.mean(agents_projection[:, 0]), 1.25, "r^")
    ax2.axvline(np.mean(agents_projection[:, 0]), color='r')
    # plot target projection, here the value of targe projection is an absolute value;
    # not relevant to agent heading direction;
    ax2.plot(target_projection, 1.25, "b*")
    ax2.axvline(target_projection, color='b')
    ax2.legend(["C:" + str(int(collect_agent_id)), "D:" + str(int(drive_agent_id))], loc='center left',
               bbox_to_anchor=(1, 0.5), fontsize=10)
    return fig.render(size=size)


def plot_snapshot_of_vision_field_dynamic(Iterations, Data_agents, Data_shepherds, Target_place_x, Target_place_y,
                                          Target_size, interval):
    folder_path = os.getcwd() + "/images/"
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    file_list = os.listdir(folder_path)
    for file_name in file_list:
        file_path = os.path.join(folder_path, file_name)
        if os.path.isfile(file_path):
            file_ext = os.path.splitext(file_path)[1]
            if file_ext.lower() in ['.png', '.mp4']:
                os.remove(file_path)

    # One view for the whole sequence, so the frames line up as a video.
    ticks = np.arange(0, Iterations, interval)
    positions = np.vstack((Data_agents[:, :2, ticks].transpose(0, 2, 1).reshape(-1, 2),
                           Data_shepherds[:1, :2, ticks].transpose(0, 2, 1).reshape(-1, 2)))
    limits = _scene_limits(positions, Target_place_x, Target_place_y, Target_size)

    for index in range(0, Iterations, interval):
        agents = Data_agents[:, :, index]
        shepherd = Data_shepherds[:, :, index]
        frame, camera = _new_scene(*limits)
        shepherd_x = shepherd[0][0]
        shepherd_y = shepherd[0][1]
        shepherd_angle = shepherd[0][2]
        shepherd_state = shepherd[0][13]  # shepherd state = 1: drive_mode = true
        collect_agent_id = shepherd[0][16]  # default value: 0;
        drive_agent_id = shepherd[0][20]  # default value: 0;
        # calculate the projection angle of all the agents;
        agents_projection = calculate_projection(agents, shepherd_x,
                                                 shepherd_y)  # 0: projection_pos, 1: projection_half_wid;
        # get the relative angle between shepherd and target;
        target_distance, target_projection = calculate_relative_distance_angle(Target_place_x, Target_place_y,
                                                                               shepherd_x,
                                                                               shepherd_y)

        plot_snapshot_of_vision_field_single(agents, shepherd_x, shepherd_y, shepherd_angle, shepherd_state,
                                             drive_agent_id, collect_agent_id,
                                             Target_place_x, Target_place_y, Target_size, index,
                                             surface=frame, camera=camera)
        # add subplot of vision projection in the lower right corner, where the old inset axes sat;
        inset = plot_vision_field_inset(agents_projection, target_projection, collect_agent_id, drive_agent_id)
        scene = frame.get_rect()
        corner = inset.get_rect(bottomright=(scene.right - 20, scene.bottom - 60))
        frame.blit(inset, corner)
        pygame.draw.rect(frame, canvas.TEXT_MUTED, corner, 1)
        canvas.save(frame, folder_path + str(int(index / interval)) + ".png")
    return


@nb.jit(nopython=True)
def drive_the_herd_using_vision(agents, shepherd_x, shepherd_y, target_place_x, target_place_y):
    # drive_mode: attract by the mass center and the target, repulsion from other shepherd;
    # calculate the projection angle of all the agents;
    agents_projection = calculate_projection(agents, shepherd_x, shepherd_y)  # 0: projection_pos, 1: projection_half_wid;
    # get the relative angle between shepherd and target;
    target_distance, target_projection = calculate_relative_distance_angle(target_place_x, target_place_y, shepherd_x,
                                                                           shepherd_y)
    # find the drive point and calculate the force attraction from the drive point;
    #
    # a. find the closest agent---> maximum agent_project;
    max_agent_id = np.argmax(agents_projection[:, 1], axis=0)
    # print("agent_id:", agent_id)
    # shepherd[0][20] = max_agent_id  # try to save the id
    x = agents[max_agent_id][0]
    y = agents[max_agent_id][1]
    L0 = 20  # safe distance from agent

    # calculate the distance, angle between the center of the mass and the shepherd;
    distance_agent_target, angle_agent_target = calculate_relative_distance_angle(x, y, target_place_x, target_place_y)
    # angle_mass_target: from the target place to the mass
    drive_point_x = x + L0 * np.cos(angle_agent_target)
    drive_point_y = y + L0 * np.sin(angle_agent_target)
    # the shepherd should be attracted by the drive point
    distance_drive_herd, angle_drive_herd = calculate_relative_distance_angle(drive_point_x, drive_point_y, shepherd_x,
                                                                              shepherd_y)

    # the drive force is linear to the distance between the shepherd and the drive point;
    force_x = distance_drive_herd * np.cos(angle_drive_herd)  # angle_drive_herd: from shepherd to drive point;
    force_y = distance_drive_herd * np.sin(angle_drive_herd)  #

    # b. find the closest agent from the target projection;
    # max_agent_id
    return drive_point_x, drive_point_y, force_x, force_y, max_agent_id



@nb.jit(nopython=True)
def collect_the_herd_using_vision(collect_agent_id, agents, shepherd_x, shepherd_y):
    # collect mode: collect the agent until the agent is moving toward the group;
    # calculate the projection angle of all the agents;
    agents_projection = calculate_projection(agents, shepherd_x, shepherd_y)  # 0: projection_pos, 1: projection_half_wid;
    center_of_mass_projection = np.mean(agents_projection[:, 0])
    # careful: collect_agent_id is a float type
    angle_difference_agent_mass = np.abs(agents_projection[int(collect_agent_id), 0] - center_of_mass_projection)

    return angle_difference_agent_mass

##########################################################################################
# ffmpeg -framerate 10 -start_number 0 -i %d.png -c:v libx264 -r 30 -pix_fmt yuv420p output.mp4
## ffplay output.mp4
