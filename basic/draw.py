import numba as nb
import numpy as np
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
import os, sys

# import shutil
from turtle import *
from basic.columns import (
    AGENT_X,
    AGENT_Y,
    AGENT_ANGLE,
    AGENT_SIZE,
    AGENT_STATE,
    AGENT_HULL_ORDER,
    AGENT_SEEN_BY,
    AGENT_FLOCK,
    SHEPHERD_X,
    SHEPHERD_Y,
    SHEPHERD_ANGLE,
    SHEPHERD_STATE,
    SHEPHERD_POINT_X,
    SHEPHERD_POINT_Y,
    SHEPHERD_COLLECT_AGENT,
)


@nb.jit(nopython=True)
def calculate_mass_center(agents):
    sum_x = 0
    sum_y = 0
    n = 0
    for index in range(agents.shape[0]):
        # agent state: staying -> 1; moving -> 0;
        if agents[index][AGENT_STATE] == 0:
            n = n + 1
            sum_x = sum_x + agents[index][AGENT_X]
            sum_y = sum_y + agents[index][AGENT_Y]
    if n != 0:
        sum_x = sum_x / n
        sum_y = sum_y / n
    return sum_x, sum_y


def draw_network(swarm):
    # draw_network
    N = swarm.shape[0]
    for i in range(N):
        for j in range(N):
            if map[i, j] == 1:
                plt.plot(
                    [swarm[i][AGENT_X], swarm[j][AGENT_X]],
                    [swarm[i][AGENT_Y], swarm[j][AGENT_Y]],
                    linewidth=1,
                    color="g",
                    alpha=0.4,
                )  # '#e6e6fa'

    return


# @nb.jit(nopython=True)
def draw_single(
    swarm,
    shepherd,
    Boundary_x,
    Boundary_y,
    Target_place_x,
    Target_place_y,
    Target_size,
    MODE,
):
    # draw sheep
    N = swarm.shape[0]
    Agent_size = swarm[0][AGENT_SIZE]
    for index in range(N):
        if swarm[index, AGENT_STATE] == 1:  # staying state radius=2.5
            circles = plt.Circle(
                (swarm[index, AGENT_X], swarm[index, AGENT_Y]),
                radius=Agent_size,
                facecolor="none",
                edgecolor="b",
                alpha=0.8,
                lw=0.5,
            )
        else:  # moving state radius=2.5
            # Determines edge color based on if the sheep is in the hull or not.
            facecolor = "g" if swarm[index, AGENT_HULL_ORDER] != 0 else "none"
            circles = plt.Circle(
                (swarm[index, AGENT_X], swarm[index, AGENT_Y]),
                radius=Agent_size,
                facecolor=facecolor,
                edgecolor="g",
                alpha=0.8,
                lw=0.5,
            )
            # if index == 0:
            #     plt.text(swarm[index, 0] * 1.05, swarm[index, 1] * 1.05, "agent_0", fontsize = 10)
        plt.gca().add_patch(circles)
    plt.quiver(
        swarm[:, AGENT_X],
        swarm[:, AGENT_Y],
        np.cos(swarm[:, AGENT_ANGLE]),
        np.sin(swarm[:, AGENT_ANGLE]),
        headwidth=3,
        headlength=4,
        headaxislength=3.5,
        minshaft=4,
        minlength=1,
        color="g",
        scale_units="inches",
        scale=10,
    )

    # draw shepherd
    # plt.plot(shepherd[:, 0], shepherd[:, 1], marker='o', color='r', markersize=Agent_size * 2, alpha=0.2)
    # plt.quiver(shepherd[:, 0], shepherd[:, 1], np.cos(shepherd[:, 2]), np.sin(shepherd[:, 2]), headwidth=3,
    #            headlength=3, headaxislength=3.5, minshaft=4, minlength=1, color='r', scale_units='inches', scale=10)
    # draw shepherd and its collect point
    N_shepherd = shepherd.shape[0]
    for i in range(N_shepherd):
        # Shepherd to collect_x/drive_x collect_y/drive_y
        plt.plot(
            [shepherd[i][SHEPHERD_POINT_X], shepherd[i][SHEPHERD_X]],
            [shepherd[i][SHEPHERD_POINT_Y], shepherd[i][SHEPHERD_Y]],
            color="cyan",
        )
        shepherd_state = shepherd[i][SHEPHERD_STATE]
        if shepherd_state == 1:  # drive mode
            plt.plot(
                shepherd[i, SHEPHERD_X],
                shepherd[i, SHEPHERD_Y],
                marker="o",
                color="r",
                markersize=Agent_size,
                alpha=0.2,
            )
            plt.quiver(
                shepherd[i, SHEPHERD_X],
                shepherd[i, SHEPHERD_Y],
                np.cos(shepherd[i, SHEPHERD_ANGLE]),
                np.sin(shepherd[i, SHEPHERD_ANGLE]),
                headwidth=3,
                headlength=3,
                headaxislength=3.5,
                minshaft=4,
                minlength=1,
                color="r",
                scale_units="inches",
                scale=10,
            )
        else:
            plt.plot(
                shepherd[i, SHEPHERD_X],
                shepherd[i, SHEPHERD_Y],
                marker="o",
                color="b",
                markersize=Agent_size,
                alpha=0.2,
            )
            plt.quiver(
                shepherd[i, SHEPHERD_X],
                shepherd[i, SHEPHERD_Y],
                np.cos(shepherd[i, SHEPHERD_ANGLE]),
                np.sin(shepherd[i, SHEPHERD_ANGLE]),
                headwidth=3,
                headlength=3,
                headaxislength=3.5,
                minshaft=4,
                minlength=1,
                color="r",
                scale_units="inches",
                scale=10,
            )

    # draw center of mass
    center_of_mass_x, center_of_mass_y = calculate_mass_center(swarm)
    plt.plot(center_of_mass_x, center_of_mass_y, "r*", markersize=5)

    # Plots the agent being collected.
    collecting_shepherds = shepherd[shepherd[:, SHEPHERD_STATE] == 0]
    for agent in collecting_shepherds:
        collecting_agent = swarm[int(agent[SHEPHERD_COLLECT_AGENT])]
        plt.plot(
            (agent[SHEPHERD_X], collecting_agent[AGENT_X]),
            (agent[SHEPHERD_Y], collecting_agent[AGENT_Y]),
            color="y",
            linestyle=":",
            lw=2,
        )

    # draw center of convex hull.
    if MODE == 2:
        hull = swarm[swarm[:, AGENT_HULL_ORDER] != 0]
        if np.any(hull):
            # Sorts hull by CCW order for plotting.
            hull = hull[np.argsort(hull[:, AGENT_HULL_ORDER])]

            # Calculates and plots the center of the hull.
            center_of_hull_x, center_of_hull_y = np.mean(
                hull[:, AGENT_X]
            ), np.mean(hull[:, AGENT_Y])
            plt.plot(center_of_hull_x, center_of_hull_y, "k*", markersize=5)

            # Draws the convex hull.
            plt.fill(
                hull[:, AGENT_X],
                hull[:, AGENT_Y],
                color="g",
                linestyle=":",
                lw=2,
                fill=False,
            )
    # Draw the direct line between shepherd and agent it can see.
    if MODE == 3:
        # Manually calculates entire hull.
        moving_swarm = swarm[swarm[:, AGENT_STATE] == 0]
        if moving_swarm.shape[0] > 2:
            hull = ConvexHull(moving_swarm[:, AGENT_X : AGENT_Y + 1]).vertices
        else:
            hull = np.arange(moving_swarm.shape[0])
        plt.fill(
            moving_swarm[hull, AGENT_X],
            moving_swarm[hull, AGENT_Y],
            color="g",
            linestyle=":",
            lw=2,
            fill=False,
        )

        for i in range(N_shepherd):
            relevant_swarm = swarm[
                (swarm[:, AGENT_SEEN_BY].view("uint64") & (0b01 << i)) != 0b0
            ]
            plt.plot(
                [
                    np.repeat(shepherd[i, SHEPHERD_X], relevant_swarm.shape[0]),
                    relevant_swarm[:, AGENT_X],
                ],
                [
                    np.repeat(shepherd[i, SHEPHERD_Y], relevant_swarm.shape[0]),
                    relevant_swarm[:, AGENT_Y],
                ],
                color="m",
                lw=1,
                alpha=0.25,
            )
            # draw center of visible sheep. If no visible sheep it assumes self as CoM.
            center_of_visible_sheep_x = np.mean(relevant_swarm[:, AGENT_X])
            center_of_visible_sheep_y = np.mean(relevant_swarm[:, AGENT_Y])
            plt.plot(
                center_of_visible_sheep_x,
                center_of_visible_sheep_y,
                "m*",
                markersize=5,
            )
    if MODE == 4:
        # Goes through each flock and plots the hull.
        for i in range(1, int(np.max(swarm[:, AGENT_FLOCK])) + 1):
            flock = swarm[swarm[:, AGENT_FLOCK] == i]
            if flock.shape[0] > 2:
                hull = ConvexHull(flock[:, AGENT_X : AGENT_Y + 1]).vertices
            else:
                hull = np.arange(flock.shape[0])
            plt.fill(
                flock[hull, AGENT_X],
                flock[hull, AGENT_Y],
                color="g",
                linestyle=":",
                lw=2,
                fill=False,
            )

        for i in range(N_shepherd):
            relevant_swarm = swarm[
                (swarm[:, AGENT_SEEN_BY].view("uint64") & (0b01 << i)) != 0b0
            ]
            plt.plot(
                [
                    np.repeat(shepherd[i, SHEPHERD_X], relevant_swarm.shape[0]),
                    relevant_swarm[:, AGENT_X],
                ],
                [
                    np.repeat(shepherd[i, SHEPHERD_Y], relevant_swarm.shape[0]),
                    relevant_swarm[:, AGENT_Y],
                ],
                color="m",
                lw=1,
                alpha=0.25,
            )
            # draw center of visible sheep. If no visible sheep it assumes self as CoM.
            center_of_visible_sheep_x = np.mean(relevant_swarm[:, AGENT_X])
            center_of_visible_sheep_y = np.mean(relevant_swarm[:, AGENT_Y])
            plt.plot(
                center_of_visible_sheep_x,
                center_of_visible_sheep_y,
                "m*",
                markersize=5,
            )

    # draw target center
    plt.plot(Target_place_x, Target_place_y, "b*")
    target_circle = plt.Circle(
        (Target_place_x, Target_place_y),
        radius=Target_size,
        facecolor="none",
        edgecolor="b",
        alpha=0.5,
    )
    plt.gca().add_patch(target_circle)
    plt.xlim(xmin=-Boundary_x // 4, xmax=Boundary_x)
    plt.ylim(ymin=-Boundary_y // 4, ymax=Boundary_y)
    # plt.axis('equal')
    # plt.axis('square')


def draw_dynamic(
    Iterations,
    Data_agents,
    Data_shepherds,
    Space_x,
    Space_y,
    Target_place_x,
    Target_place_y,
    Target_size,
    L3,
    MODE,
    folder_path=None,
    title=None,
):
    N_sheep = Data_agents[:, :, 0].shape[0]
    plt.figure(figsize=(8, 6), dpi=300)
    plt.ion()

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
            if file_ext.lower() in [".png", ".mp4"]:
                os.remove(file_path)

    for index in range(0, Iterations, 100):
        plt.cla()
        draw_single(
            Data_agents[:, :, index],
            Data_shepherds[:, :, index],
            Space_x,
            Space_y,
            Target_place_x,
            Target_place_y,
            Target_size,
            MODE,
        )

        plt.title(f"N_sheep = {N_sheep} | L3 = {L3} | Tick = {index}")
        plt.savefig(f"{folder_path}/{int(index / 100)}.png")

    plt.ioff()
    return


def plot_snapshot(
    Final_tick,
    swarm,
    shepherd,
    repetition,
    Boundary_x,
    Boundary_y,
    Target_place_x,
    Target_place_y,
    Target_size,
    title=None,
    filepath=None,
):
    # create folder
    folder_path = os.getcwd() + "/snapshot"
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    # create figure
    plt.figure(figsize=(8, 6), dpi=300)
    N_sheep = swarm.shape[0]
    N_shepherd = shepherd.shape[0]
    # plot sheep
    for index in range(N_sheep):
        if swarm[index, AGENT_STATE] == 1:
            # staying state
            circles = plt.Circle(
                (swarm[index, AGENT_X], swarm[index, AGENT_Y]),
                radius=2.5,
                facecolor="none",
                edgecolor="b",
                alpha=0.8,
            )
        else:
            # moving state
            circles = plt.Circle(
                (swarm[index, AGENT_X], swarm[index, AGENT_Y]),
                radius=2.5,
                facecolor="none",
                edgecolor="g",
                alpha=0.8,
            )
        plt.gca().add_patch(circles)
    # add arrow
    plt.quiver(
        swarm[:, AGENT_X],
        swarm[:, AGENT_Y],
        np.cos(swarm[:, AGENT_ANGLE]),
        np.sin(swarm[:, AGENT_ANGLE]),
        headwidth=3,
        headlength=4,
        headaxislength=3.5,
        minshaft=4,
        minlength=1,
        color="g",
        scale_units="inches",
        scale=10,
    )
    # plot shepherd
    plt.plot(
        shepherd[:, SHEPHERD_X],
        shepherd[:, SHEPHERD_Y],
        marker="o",
        color="r",
        markersize=5,
        alpha=0.2,
    )
    plt.quiver(
        shepherd[:, SHEPHERD_X],
        shepherd[:, SHEPHERD_Y],
        np.cos(shepherd[:, SHEPHERD_ANGLE]),
        np.sin(shepherd[:, SHEPHERD_ANGLE]),
        headwidth=3,
        headlength=3,
        headaxislength=3.5,
        minshaft=4,
        minlength=1,
        color="r",
        scale_units="inches",
        scale=10,
    )
    # draw direct line between shepherd
    for i in range(N_shepherd):
        plt.plot(
            [shepherd[i][SHEPHERD_POINT_X], shepherd[i][SHEPHERD_X]],
            [shepherd[i][SHEPHERD_POINT_Y], shepherd[i][SHEPHERD_Y]],
            color="cyan",
        )

    center_of_mass_x, center_of_mass_y = calculate_mass_center(swarm)

    plt.plot(center_of_mass_x, center_of_mass_y, "r*", markersize=5)
    plt.plot(Target_place_x, Target_place_y, "b*")
    target_circle = plt.Circle(
        (Target_place_x, Target_place_y),
        radius=Target_size,
        facecolor="none",
        edgecolor="b",
        alpha=0.5,
    )
    plt.gca().add_patch(target_circle)

    plt.xlim(xmin=-100, xmax=Boundary_x)
    plt.ylim(ymin=-100, ymax=Boundary_y)

    if title is None:
        title = f"Ns = {N_sheep} | N = {N_shepherd} | tick = {Final_tick} | R = {repetition}"
    plt.title(title)

    if filepath is None:
        filepath = f"{folder_path}/N_sheep={N_sheep}_N_shepherd={N_shepherd}_repetition={repetition}.png"
    plt.savefig(filepath)

    return


# ffmpeg -framerate 10 -start_number 0 -i %d.png -c:v libx264 -r 30 -pix_fmt yuv420p output.mp4
## ffplay output.mp4
