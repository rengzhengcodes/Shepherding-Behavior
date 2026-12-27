import argparse
import os, sys
from timeit import default_timer as timer
from datetime import timedelta
import numba as nb
import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# canvas goes first: it silences pygame's import banner.
from basic import canvas
import pygame

# Opacity of one shepherd echo; overlapping echoes build up like stacked translucent markers.
ECHO_ALPHA = 0.01
_ECHO_LOOKUP = 1.0 - (1.0 - ECHO_ALPHA) ** np.arange(256)


@nb.jit(nopython=True)
def calculate_mass_center(agents, agents_state):
    sum_x = 0
    sum_y = 0
    n = 0
    for index in range(agents.shape[0]):
        # agent state: staying -> 1; moving -> 0;
        if agents_state[index] == 0:
            n = n + 1
            sum_x = sum_x + agents[index][0]
            sum_y = sum_y + agents[index][1]
    if n != 0:
        sum_x = sum_x / n
        sum_y = sum_y / n
    return sum_x, sum_y


def draw_network(surface, camera, swarm, network):
    # draw_network
    N = swarm.shape[0]
    layer = canvas.alpha_layer(surface)
    for i in range(N):
        for j in range(N):
            if network[i, j] == 1:
                canvas.line(layer, camera, (swarm[i][0], swarm[i][1]), (swarm[j][0], swarm[j][1]),
                            canvas.SHEEP_MOVING + (102,), 1)  # '#e6e6fa'
    surface.blit(layer, (0, 0))
    return


def scene_camera(surface, Space_x, Space_y, margin=20):
    # world x in [0, Space_x], y in [0, Space_y], square aspect, no axes
    return canvas.Camera(0, Space_x, 0, Space_y, surface.get_rect().inflate(-2 * margin, -2 * margin))


def draw_single(surface, camera, swarm, agents_state, shepherd, shepherd_state,
                    Space_x, Space_y, Target_place_x, Target_place_y, Target_size):
    old_clip = surface.get_clip()
    surface.set_clip(old_clip.clip(camera.rect))
    # draw sheep
    N = swarm.shape[0]
    Agent_size = 5
    for index in range(N):
        if agents_state[index] == 1:  # staying state radius=2.5
            color = canvas.SHEEP_STAYING
        else:  # moving state radius=2.5
            color = canvas.SHEEP_MOVING
        canvas.circle(surface, camera, swarm[index, 0], swarm[index, 1], Agent_size, edge=color, min_px=2)
        canvas.arrow(surface, camera, swarm[index, 0], swarm[index, 1], swarm[index, 2], canvas.SHEEP_MOVING,
                     length_px=max(7, camera.length(Agent_size * 3)), head_px=3.5)
    # draw shepherd and its collect point
    N_shepherd = shepherd.shape[0]
    layer = canvas.alpha_layer(surface)
    for i in range(N_shepherd):
        if shepherd_state[i] == 1:  # drive mode
            color = canvas.SHEPHERD_DRIVE
        else:
            color = canvas.SHEPHERD_COLLECT
        canvas.circle(layer, camera, shepherd[i, 0], shepherd[i, 1], Agent_size, edge=color + (220,),
                      fill=color + (110,), min_px=6)
    # draw target area
    canvas.circle(layer, camera, Target_place_x, Target_place_y, Target_size, edge=canvas.TARGET + (128,), width=2)
    surface.blit(layer, (0, 0))
    for i in range(N_shepherd):
        canvas.arrow(surface, camera, shepherd[i, 0], shepherd[i, 1], shepherd[i, 2], canvas.SHEPHERD_DRIVE,
                     length_px=18, width=2, head_px=6)
    # draw center of mass
    center_of_mass_x, center_of_mass_y = calculate_mass_center(swarm, agents_state)
    canvas.star(surface, camera, center_of_mass_x, center_of_mass_y, canvas.MASS_CENTER, size_px=7)
    # draw target center
    canvas.star(surface, camera, Target_place_x, Target_place_y, canvas.TARGET, size_px=8)
    surface.set_clip(old_clip)


def _echo_stamp(color, radius_px):
    stamp = pygame.Surface((2 * radius_px + 1, 2 * radius_px + 1))
    pygame.draw.circle(stamp, color, (radius_px, radius_px), radius_px)
    return stamp


def plot_trajectory(surface, camera, shepherd, shepherd_states, memory_volume, current_tick, Agent_size):
    N_shepherd = shepherd.shape[0]
    # Echo radius in pixels: Agent_size was a marker radius in points on a 6 inch high figure.
    radius_px = max(2, int(round(Agent_size * surface.get_height() / 432)))
    # Echoes are counted per pixel (red channel: drive, blue channel: collect) and blended once,
    # because a single 1 % layer is below what 8-bit alpha blending can resolve.
    counts = pygame.Surface(surface.get_size())
    drive_stamp = _echo_stamp((1, 0, 0), radius_px)
    collect_stamp = _echo_stamp((0, 0, 1), radius_px)
    for mem_tick in range(memory_volume):
        absolute_tick = current_tick - mem_tick
        if absolute_tick >= 0:
            for index in range(N_shepherd):
                px, py = camera.to_screen(shepherd[index, 0, absolute_tick], shepherd[index, 1, absolute_tick])
                if shepherd_states[index, absolute_tick] == 1:  # drive mode
                    stamp = drive_stamp
                else:
                    stamp = collect_stamp
                counts.blit(stamp, (px - radius_px, py - radius_px), special_flags=pygame.BLEND_RGB_ADD)
    count = pygame.surfarray.pixels3d(counts)
    touched = np.nonzero(np.any(count[:, :, 0::2] != 0, axis=(1, 2)))[0]
    if touched.size == 0:
        return
    columns = slice(touched[0], touched[-1] + 1)
    pixels = pygame.surfarray.pixels3d(surface)
    blended = pixels[columns].astype(float)
    for channel, color in ((2, canvas.SHEPHERD_COLLECT), (0, canvas.SHEPHERD_DRIVE)):
        alpha = _ECHO_LOOKUP[count[columns, :, channel]][:, :, None]
        blended = blended * (1.0 - alpha) + np.array(color, dtype=float) * alpha
    pixels[columns] = np.rint(blended).astype(np.uint8)
    return


def render_frame(tick, agents_pos, agents_state, shepherd_pos, shepherd_state, Space_x, Space_y,
                 Target_place_x, Target_place_y, Target_size, Mem_Volume, Echo_size, size=(1200, 900)):
    surface = canvas.new_surface(size)
    surface.fill((255, 255, 255))
    camera = scene_camera(surface, Space_x, Space_y)
    # The echoes go underneath so the agents of the current tick stay crisp.
    plot_trajectory(surface, camera, shepherd_pos, shepherd_state, Mem_Volume, tick, Echo_size)
    draw_single(surface, camera, agents_pos[:, :, tick], agents_state[:, tick], shepherd_pos[:, :, tick],
                shepherd_state[:, tick], Space_x, Space_y, Target_place_x, Target_place_y, Target_size)
    canvas.text(surface, "N_sheep = " + str(agents_pos.shape[0]) + " | tick = " + str(tick), (12, 10), 22,
                canvas.TEXT_MUTED)
    return surface


def Visualize_dynamic(Iterations, agents_pos, agents_state, shepherd_pos, shepherd_state, repetition, Space_x, Space_y, Target_place_x, Target_place_y, Target_size, Interval, Mem_Volume, Echo_size, folder_path=None):
    if folder_path is None:
        folder_path = os.getcwd() + "/images/"
    # print(folder_path)
    os.makedirs(folder_path, exist_ok=True)
    file_list = os.listdir(folder_path)
    for file in file_list:
        file_path = os.path.join(folder_path, file)
        if os.path.isfile(file_path):
            file_ext = os.path.splitext(file_path)[1]
            if file_ext.lower() in ['.png', '.mp4']:
                os.remove(file_path)

    for tick in range(0, Iterations, Interval):
        frame = render_frame(tick, agents_pos, agents_state, shepherd_pos, shepherd_state, Space_x, Space_y,
                             Target_place_x, Target_place_y, Target_size, Mem_Volume, Echo_size)
        # print("shepherd_pos_0:", shepherd_pos[0, :, tick])
        canvas.save(frame, os.path.join(folder_path, str(int(tick / Interval)) + ".png"))
    return


def Visualize_interactive(file_path, Target_place_x, Target_place_y, Target_size, speed=20):
    # Plays the recording back in the interactive viewer (pause, scrub, zoom) instead of writing frames.
    from basic.viewer import Replay, Viewer
    source = Replay.from_hdf5(file_path, Target_place_x=Target_place_x, Target_place_y=Target_place_y,
                              Target_size=Target_size, morphology=False)
    viewer = Viewer(source, speed=speed)
    viewer.run()
    return viewer


def read_hdf5_data(file_path):
    with h5py.File(file_path, "r") as f:
        # print(f.keys())
        agents = f.get("agent_data")[:]
        shepherd = f.get("shepherd_data")[:]
        agents_pos = agents[:, 0:3, :]
        # agents_angle = agents[:, 2, :]
        agents_state = agents[:, 3, :]
        shepherd_pos = shepherd[:, 0:3, :]
        shepherd_state = shepherd[:, 3, :]
        # print(agents_pos, agents_pos.shape)
        # print(agents_pos[0,0,0])
        # print(shepherd_pos, shepherd_pos.shape)
        # print(shepherd_state, shepherd_state.shape)
        f.close()
    return agents_pos, agents_state, shepherd_pos, shepherd_state


def Get_final_tick(file_name):
    file_name_string = os.path.splitext(file_name)[0].split("_")
    for item in file_name_string:
        if "tick" in item:
            tick = int(item.split("=")[1])
    return tick


def get_mode(file_name):
    file_name_string = os.path.splitext(file_name)[0].split("_")
    for item in file_name_string:
        if "MODE" in item:
            mode = int(item.split("=")[1])
    return mode
    

def visualize_from_all(file_path):
    with h5py.File(file_path, "r") as f:
        # print(f.keys())
        agents = f.get("agent_data")[:]
        shepherd = f.get("shepherd_data")[:]


###############show shepherd states in one single_data########
Space_x = 150
Space_y = 150

Target_place_x = 450  # x:400
Target_place_y = 450  # y: 400
Target_size = 120  # radius 100

Boundary_x = Target_place_x + Target_size
Boundary_y = Target_place_y + Target_size

### get directory for the path
directory = "/home/yateng/Workspace/Shepherd_Behavior/Data_Metric_Model/L3=0/"
file_name = "N_sheep=200_N_shepherd=2_L3=0_Final_tick=105073_Repetition=22" + ".hdf5"
n_sheep = 200
# directory = "/media/yateng/Extreme SSD/L3=20/"
# file_name = "N_sheep=300_N_shepherd=3_L3=20_Final_tick=105701_Repetition=18" + ".hdf5"
# n_sheep = 300

path = directory + "N_sheep=" + str(n_sheep) + "/" + file_name
n_sheep = 200
repetition = 22
repetition = 3
Interval = 200
Mem_Volume = 500
Agent_size = 1.5

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Renders a recorded run (basic.save_data hdf5) with PyGame.")
    parser.add_argument("file", nargs="?", default=path, help="recording to visualize (default: %(default)s)")
    parser.add_argument("--interactive", action="store_true",
                        help="open the interactive replay viewer instead of writing frames to ./images/")
    parser.add_argument("--interval", type=int, default=Interval, help="ticks between saved frames")
    parser.add_argument("--memory", type=int, default=Mem_Volume, help="ticks of shepherd trajectory to echo")
    args = parser.parse_args()
    if args.interactive:
        Visualize_interactive(args.file, Target_place_x, Target_place_y, Target_size)
    else:
        agents_pos, agents_state, shepherd_pos, shepherd_state = read_hdf5_data(args.file)
        Final_tick = Get_final_tick(os.path.basename(args.file))
        Visualize_dynamic(Final_tick, agents_pos, agents_state, shepherd_pos, shepherd_state, repetition, Boundary_x, Boundary_y, Target_place_x, Target_place_y, Target_size, args.interval, args.memory, Agent_size)
        print("Draw Fertig!")

#### test data in folder data ##########
# directory = "/home/yateng/Workspace/Shepherd_Behavior/data/"
# file_name = "N_sheep=10_N_shepherd=2_L3=0_Final_tick=1000_Repetition=3" + ".hdf5"
# path = directory + file_name
# agents_pos, agents_state, shepherd_pos, shepherd_state = read_hdf5_data(path)
# Final_tick = Get_final_tick(file_name)
# print(Final_tick)
# Interval = 100
# repetition = 3
# Mem_Volume = 100
# Agent_size = 2.5
# Visualize_dynamic(Final_tick, agents_pos, agents_state, shepherd_pos, shepherd_state, repetition, Boundary_x, Boundary_y, Target_place_x, Target_place_y, Target_size, Interval, Mem_Volume, Agent_size)

# print(shepherd_pos[0, :, 1])