"""Shared tolerances for tabletop observations, vertical grasps and transfers."""

# The model can finish early. These are ceilings, not requested repetitions.
BEHAVIOR_SCALE = 10
TURN_STEPS = 12 * BEHAVIOR_SCALE
TCP_WAYPOINTS = 8 * BEHAVIOR_SCALE  # offline path geometry only
LONG_HORIZON_FAILURES = 3 * BEHAVIOR_SCALE
LONG_HORIZON_REOBSERVATIONS = 2 * BEHAVIOR_SCALE
PLACEMENT_CANDIDATES = 16 * BEHAVIOR_SCALE
BLOCK_SEARCH_STATES = 4096 * BEHAVIOR_SCALE

# Millimetres.
JAW_CLEARANCE_MM = 3.0
HIGH_VIEW_MM = 75.0
STEREO_GAP_MM = 5.0
OPEN_STEREO_GAP_MM = 10.0
XY_SPREAD_MM = 5.0
Z_SPAN_MM = 8.0
TARGET_SHIFT_MM = 5.0

# Degrees. The planner already insets the calibrated joint limits by 3 degrees.
JOINT_MARGIN_DEG = 6.0 / BEHAVIOR_SCALE  # Lower bound on extra planning margin
