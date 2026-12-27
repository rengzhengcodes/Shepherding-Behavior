from . import *
import numba as nb
import numpy as np
from basic.columns import (
    AGENT_X,
    AGENT_Y,
    AGENT_ANGLE,
    AGENT_REPULSION_DISTANCE,
    AGENT_ALIGNMENT_DISTANCE,
    AGENT_ATTRACTION_DISTANCE,
    AGENT_V0,
    AGENT_SIZE,
    AGENT_UNUSED_8,
    AGENT_UNUSED_9,
    AGENT_K_REPULSION_AGENT,
    AGENT_K_ATTRACTION,
    AGENT_K_REPULSION_SHEPHERD,
    AGENT_K_DR,
    AGENT_TICK_TIME,
    AGENT_ALPHA,
    AGENT_BETA,
    AGENT_SAFE_DISTANCE,
    AGENT_MAX_TURNING_RATE,
    AGENT_FOV,
    AGENT_TARGET_SIZE,
    AGENT_STATE,
    AGENT_HULL_ORDER,
    AGENT_SEEN_BY,
    AGENT_FLOCK,
    AGENT_COLUMNS,
    SHEPHERD_X,
    SHEPHERD_Y,
    SHEPHERD_ANGLE,
    SHEPHERD_L0,
    SHEPHERD_K,
    SHEPHERD_L1,
    SHEPHERD_V0,
    SHEPHERD_ALPHA,
    SHEPHERD_BETA,
    SHEPHERD_DR,
    SHEPHERD_TICK_TIME,
    SHEPHERD_MAX_TURNING_RATE,
    SHEPHERD_L2,
    SHEPHERD_STATE,
    SHEPHERD_POINT_X,
    SHEPHERD_POINT_Y,
    SHEPHERD_COLLECT_AGENT,
    SHEPHERD_COLLECT_ANGLE,
    SHEPHERD_DRIVE_ANGLE,
    SHEPHERD_L3,
    SHEPHERD_DRIVE_AGENT,
    SHEPHERD_DRIVE_SAFE_DISTANCE,
    SHEPHERD_COLUMNS,
)


@nb.jit(nopython=True)
def initiate(N_sheep, N_shepherd, space_x, space_y, Target_size):

    swarm = np.zeros(shape=(N_sheep, AGENT_COLUMNS), dtype="float64")
    swarm[:, AGENT_X] = (
        np.random.uniform(-space_x, space_x, N_sheep)
        if MORPHOLOGY
        else np.random.uniform(50, space_x, N_sheep)
    )
    swarm[:, AGENT_Y] = (
        np.random.uniform(-space_y, space_y, N_sheep)
        if MORPHOLOGY
        else np.random.uniform(50, space_y, N_sheep)
    )
    swarm[:, AGENT_ANGLE] = np.random.uniform(-np.pi, np.pi, N_sheep)
    swarm[:, AGENT_REPULSION_DISTANCE] = (
        10  # repulsion_distance 10  #12.5  #10 #7 #6.5 #7.5
    )
    swarm[:, AGENT_ALIGNMENT_DISTANCE] = 0  # alignment_distance no use
    swarm[:, AGENT_ATTRACTION_DISTANCE] = 25  # attraction_distance #25  #30
    swarm[:, AGENT_V0] = 0.75  # 1!!!! # v0 # 0.4 # 0.1 # 1 # 1.5
    swarm[:, AGENT_SIZE] = 5  # agent_size # 2.5
    swarm[:, AGENT_UNUSED_8] = 0
    swarm[:, AGENT_UNUSED_9] = 0
    swarm[:, AGENT_K_REPULSION_AGENT] = 2  # K_repulsion_agent  0.4 1 0.6 1 #2
    swarm[:, AGENT_K_ATTRACTION] = (
        0.8  # 0.8 ##!!!!!!! # K_attraction  0.04 0.08 0.7 0.6 #0.8
    )
    swarm[:, AGENT_K_REPULSION_SHEPHERD] = (
        1.5  # K_repulsion avoid shepherd  5 #1.8 #2.5
    )
    swarm[:, AGENT_K_DR] = 0.1  # K_Dr: noise strength
    swarm[:, AGENT_TICK_TIME] = 0.01  # tick_time 0.001
    swarm[:, AGENT_ALPHA] = 1  # alpha: acceleration 1   1
    swarm[:, AGENT_BETA] = 1  # beta: turning rate  1
    swarm[:, AGENT_SAFE_DISTANCE] = 65  # safe_distance from shepherd # 45
    swarm[:, AGENT_MAX_TURNING_RATE] = np.pi * 2 / 3  # maximum turning rate
    swarm[:, AGENT_FOV] = np.pi  # FOV field of view np.pi * 4 / 3  #240 degree
    swarm[:, AGENT_TARGET_SIZE] = Target_size
    swarm[:, AGENT_STATE] = 0.0  ### agent state: moving -> 0; staying -> 1.
    swarm[:, AGENT_HULL_ORDER] = (
        0.0  ### hull membership: hull -> 1+ designating CCW order; non-hull -> 0.
    )
    swarm[:, AGENT_SEEN_BY] = (
        0.0  ### Tracks which shepherd sees the agent using little endian binary encoding. 1 if shepherd sees agent, 0 otherwise.
    )
    swarm[:, AGENT_FLOCK] = 0.0  ### Tracks which flock the sheep is in.

    return swarm


@nb.jit(nopython=True)
def initiate_shepherds(N_shepherd, agent_num, L3):
    shepherd_swarm = np.zeros(shape=(N_shepherd, SHEPHERD_COLUMNS), dtype=float)
    # parameter
    shepherd_swarm[:, SHEPHERD_X] = np.random.uniform(
        0, 50, N_shepherd
    )  # 0, 50
    shepherd_swarm[:, SHEPHERD_Y] = np.random.uniform(0, 50, N_shepherd)
    shepherd_swarm[:, SHEPHERD_ANGLE] = np.random.uniform(
        -np.pi, np.pi, N_shepherd
    )
    shepherd_swarm[:, SHEPHERD_L0] = (
        15  # L0: collect point: from shepherd to the collect agent
    )
    shepherd_swarm[:, SHEPHERD_K] = 5  # K: elastic force # 2
    shepherd_swarm[:, SHEPHERD_L1] = (
        10 * (np.sqrt(agent_num)) * 2 / 3
    )  # [1/2, 100]=50 [3/4, 100]=75 [4/5, 100]=80  #7.5*(np.sqrt(agent_num))*2/3  7.5: repulsion_distance  # L1: drive point: from shepherd to mass center(66.6 Ns = 100)
    shepherd_swarm[:, SHEPHERD_V0] = (
        1  # v0    #4 #2 2 is too small to catch up the sheep
    )
    shepherd_swarm[:, SHEPHERD_ALPHA] = (
        1  # 1               # alpha # acceleration rate #4 #3 #1 #2  ##3.5
    )
    shepherd_swarm[:, SHEPHERD_BETA] = (
        0.1  # 0.1             # beta  # turning rate #2 #0.5 #1        ##0.5
    )
    shepherd_swarm[:, SHEPHERD_DR] = 0.1  # Dr: noise
    shepherd_swarm[:, SHEPHERD_TICK_TIME] = 0.01  # tick_time/ seconds
    shepherd_swarm[:, SHEPHERD_MAX_TURNING_RATE] = (
        np.pi * 1 / 3
    )  # maximum turning rate
    shepherd_swarm[:, SHEPHERD_L2] = (
        10 * (np.sqrt(agent_num)) * 2 / 3
    )  # *2/3 #*3/4 #7.5*(np.sqrt(agent_num))*2/3 # 7.5 = 2.5*3 # L2: d_furthest in collect mode:(35 Ns = 50)(50 Ns=100)(70.7 Ns = 200)
    shepherd_swarm[:, SHEPHERD_STATE] = (
        1.0  # shepherd state: 1.0 --> drive_mode = true
    )
    shepherd_swarm[:, SHEPHERD_POINT_X] = 0  # collect_x/drive_x
    shepherd_swarm[:, SHEPHERD_POINT_Y] = 0  # collect_y/drive_y
    shepherd_swarm[:, SHEPHERD_COLLECT_AGENT] = 0  # collect_agent_index
    shepherd_swarm[:, SHEPHERD_COLLECT_ANGLE] = (
        np.pi / 2
    )  # HALF FOV threshold for collect mode;
    shepherd_swarm[:, SHEPHERD_DRIVE_ANGLE] = (
        np.pi / 3
    )  # Relative FOV threshold for drive mode;   # K_attraction_target   0.01
    shepherd_swarm[:, SHEPHERD_L3] = (
        L3  # L3: distance to avoid other shepherd #10 ((np.sqrt(agent_num))*7.5)/3/(N_shepherd+1)
    )
    shepherd_swarm[:, SHEPHERD_DRIVE_AGENT] = (
        0  # drive_agent_id: max_agent_index
    )
    shepherd_swarm[:, SHEPHERD_DRIVE_SAFE_DISTANCE] = (
        15  # drive mode: safe distance from agent
    )

    return shepherd_swarm
