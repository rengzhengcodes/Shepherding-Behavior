import numba as nb
import numpy as np
from basic.columns import (
    AGENT_X,
    AGENT_Y,
    AGENT_SIZE,
)


###############################--vision based model--##########################################
@nb.jit(nopython=True)
def get_relative_distance_angle(
    target_x, target_y, focal_agent_x, focal_agent_y
):
    r_x = target_x - focal_agent_x
    r_y = target_y - focal_agent_y
    r_length = np.sqrt(r_x**2 + r_y**2)
    r_angle = np.arctan2(r_y, r_x)  # range[-pi, pi]
    return r_length, r_angle


@nb.jit(nopython=True)
def calculate_projection(agents, shepherd_x, shepherd_y):
    num_agents = agents.shape[0]
    projection = np.zeros(
        shape=(num_agents, 2)
    )  # 0: projection_pos, 1: projection_half_wid;
    # find the projection angle of all the agents;
    for agent_index in range(num_agents):
        # calculate angle_Shepherd_Sheep;
        agent_x = agents[agent_index][AGENT_X]
        agent_y = agents[agent_index][AGENT_Y]
        radius = agents[agent_index][
            AGENT_SIZE
        ]  # could be extended to heterogeneous;
        # get the distance between the shepherd and the agent; also returns with the relative direction: projection_pos.
        distance_ss, projection_pos = get_relative_distance_angle(
            agent_x, agent_y, shepherd_x, shepherd_y
        )
        # calculate the *HALF* projection angle of sheep_i from the view of shepherd
        projection_half_wid = np.arctan2(
            radius, distance_ss
        )  # radis >0, projection_wid:[0, pi/2)
        projection[agent_index][0] = projection_pos
        projection[agent_index][1] = projection_half_wid
        # print("agent_index:", agent_index, "projection_pos:", projection_pos * 180 / np.pi,
        #       "projection_half_wid:", projection_half_wid * 180 / np.pi)
    return projection


@nb.jit(nopython=True)
def drive_the_herd_using_vision(
    agents, shepherd_x, shepherd_y, target_place_x, target_place_y
):
    # drive_mode: attract by the mass center and the target, repulsion from other shepherd;
    # calculate the projection angle of all the agents;
    agents_projection = calculate_projection(
        agents, shepherd_x, shepherd_y
    )  # 0: projection_pos, 1: projection_half_wid;
    # find the drive point and calculate the force attraction from the drive point;
    #
    # a. find the closest agent---> maximum agent_project;
    max_agent_id = np.argmax(agents_projection[:, 1], axis=0)
    # print("agent_id:", agent_id)
    # shepherd[0][20] = max_agent_id  # try to save the id
    x = agents[max_agent_id][AGENT_X]
    y = agents[max_agent_id][AGENT_Y]
    L0 = 20  # safe distance from agent

    # calculate the distance, angle between the center of the mass and the shepherd;
    _, angle_agent_target = get_relative_distance_angle(
        x, y, target_place_x, target_place_y
    )
    # angle_mass_target: from the target place to the mass
    drive_point_x = x + L0 * np.cos(angle_agent_target)
    drive_point_y = y + L0 * np.sin(angle_agent_target)
    # the shepherd should be attracted by the drive point
    distance_drive_herd, angle_drive_herd = get_relative_distance_angle(
        drive_point_x, drive_point_y, shepherd_x, shepherd_y
    )

    # the drive force is linear to the distance between the shepherd and the drive point;
    force_x = distance_drive_herd * np.cos(
        angle_drive_herd
    )  # angle_drive_herd: from shepherd to drive point;
    force_y = distance_drive_herd * np.sin(angle_drive_herd)  #

    # b. find the closest agent from the target projection;
    # max_agent_id
    return drive_point_x, drive_point_y, force_x, force_y, max_agent_id


@nb.jit(nopython=True)
def collect_the_herd_using_vision(
    collect_agent_id, agents, shepherd_x, shepherd_y
):
    # collect mode: collect the agent until the agent is moving toward the group;
    # calculate the projection angle of all the agents;
    agents_projection = calculate_projection(
        agents, shepherd_x, shepherd_y
    )  # 0: projection_pos, 1: projection_half_wid;
    center_of_mass_projection = np.mean(agents_projection[:, 0])
    # careful: collect_agent_id is a float type
    angle_difference_agent_mass = np.abs(
        agents_projection[int(collect_agent_id), 0] - center_of_mass_projection
    )

    return angle_difference_agent_mass


##########################################################################################
