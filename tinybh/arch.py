"""Blackhole Tensix geometry. Dst capacities are per ping-pong half."""
FACE_COLS = 16
FACE_ROWS = (1, 2, 4, 8, 16)
SRCA_MAX_FACES = SRCB_MAX_FACES = 4
DST_F32_FACES, DST_BF16_FACES = 16, 32
SFPU_LREGS, SFPU_LANE_WIDTH = 8, 32
GRID_COLS, GRID_ROWS = 14, 10
