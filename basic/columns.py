"""Column indices of the sheep and shepherd arrays.

Every sheep and every shepherd is one row of a float array. These names say
what each column of those rows holds, so that code can write
agents[i][AGENT_X] instead of agents[i][0]. They are plain integers, which
numba compiles in as constants.
"""

# Sheep ("agents"), as built by basic.initiation.initiate.
AGENT_X = 0
AGENT_Y = 1
AGENT_ANGLE = 2  # heading, in radians
AGENT_REPULSION_DISTANCE = 3
AGENT_ALIGNMENT_DISTANCE = 4  # not used
AGENT_ATTRACTION_DISTANCE = 5
AGENT_V0 = 6  # speed
AGENT_SIZE = 7  # radius
AGENT_UNUSED_8 = 8
AGENT_UNUSED_9 = 9
AGENT_K_REPULSION_AGENT = 10
AGENT_K_ATTRACTION = 11
AGENT_K_REPULSION_SHEPHERD = 12
AGENT_K_DR = 13  # noise strength
AGENT_TICK_TIME = 14
AGENT_ALPHA = 15  # acceleration rate
AGENT_BETA = 16  # turning rate
AGENT_SAFE_DISTANCE = 17  # from a shepherd
AGENT_MAX_TURNING_RATE = 18
AGENT_FOV = 19  # field of view
AGENT_TARGET_SIZE = 20
AGENT_STATE = 21  # 0 while moving, 1 once staying
AGENT_HULL_ORDER = 22  # 0 off the hull, else its counter-clockwise position
AGENT_SEEN_BY = 23  # bit i is set when shepherd i sees the sheep
AGENT_FLOCK = 24  # index of the sub-flock the sheep belongs to
AGENT_COLUMNS = 25

# Shepherds, as built by basic.initiation.initiate_shepherds.
SHEPHERD_X = 0
SHEPHERD_Y = 1
SHEPHERD_ANGLE = 2  # heading, in radians
SHEPHERD_L0 = 3  # distance kept from the sheep being collected
SHEPHERD_K = 4  # elastic force
SHEPHERD_L1 = 5  # distance from the flock's center to the drive point
SHEPHERD_V0 = 6  # speed
SHEPHERD_ALPHA = 7  # acceleration rate
SHEPHERD_BETA = 8  # turning rate
SHEPHERD_DR = 9  # noise strength
SHEPHERD_TICK_TIME = 10
SHEPHERD_MAX_TURNING_RATE = 11
SHEPHERD_L2 = 12  # how far a sheep may stray before it is collected
SHEPHERD_STATE = 13  # 1 while driving, 0 while collecting
SHEPHERD_POINT_X = 14  # the drive or collect point it is heading for
SHEPHERD_POINT_Y = 15
SHEPHERD_COLLECT_AGENT = 16  # index of the sheep being collected
SHEPHERD_COLLECT_ANGLE = 17  # half field of view that triggers collecting
SHEPHERD_DRIVE_ANGLE = 18  # relative field of view for driving
SHEPHERD_L3 = 19  # distance kept from other shepherds
SHEPHERD_DRIVE_AGENT = 20  # index of the sheep being driven
SHEPHERD_DRIVE_SAFE_DISTANCE = 21  # distance kept from sheep while driving
SHEPHERD_COLUMNS = 22
