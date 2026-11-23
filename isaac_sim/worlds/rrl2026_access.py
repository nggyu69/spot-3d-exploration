#!/usr/bin/env python3
# rrl2026_access.py — RoboCup Rescue Robot League 2026 "Dwelling Access" apparatus (static).
#
# Builds the three Dwelling Access elements of the 2026 Incheon arena where the SketchUp model has
# them: PushPullDoor, StairsPalletClimb (stairs + elevated landing + pallets-and-pipes climb) and
# Avoid (palletized path with gate posts). One course module of rrl2026_course.py.
#
# SOURCES:
#   * SketchUp "RoboCup2026v5" STL export (inches; hall_xy = stl_xy*0.0254 - (191.42, 0.74),
#     hall_z = stl_z*0.0254 - 0.2889). Every number below was measured on that mesh: connected
#     components, axis-aligned box decomposition (generalised winding number on the vertex grid),
#     horizontal-face levels and plane sections. Values are hall-frame metres, rounded to 1 mm.
#   * Arena Fabrication Guide 2026C-Korea p.49-62 (stair assembly, landing, railings + belay
#     arches, door element + removable steps, Avoid pallets + posts) for interpretation only.
#   * Rules 2026D p.2: Avoid = palletized path, gates 90 cm wide; doors 90 cm, lever handle;
#     stairs 20 cm risers, pallets & pipes 30 cm steps, "crouch tasks under landing".
#
# FRAME: hall frame — x east, y north, z up, metres; origin = hall SW floor corner, z = 0 = hall
# floor top. All prims live under /World/Access/<Element>/... . No hall floor, walls or spawn.
#
# CONVENTIONS (rrl_common): every prim is a STATIC collider (box / obox / cyl / closed mesh), no
# rigid bodies, no joints. Multi-board pallets are ONE closed mesh of disjoint board boxes each
# (triangle-mesh collider, real slat gaps) to keep the prim count low.
#
# MODELLING CHOICES (measured model -> simulation):
#   * Door: the model draws the leaf ajar (30.2 deg). There is no articulation, so the leaf is a
#     static box swung DOOR_OPEN_ANGLE = 90 deg (north, the side it opens to in the model) about
#     its measured hinge when DOOR_OPEN, else closed in the opening. Floor = the 2.4 x 2.4 m
#     square of removable steps + door base, one solid 0.115 m block (2x4 frames all round).
#   * Landing: the model leaves the under-landing space open as the crouch / drive-through task
#     (guide p.53 "one back panel removed ... tasks underneath"): the south half is open to the
#     west and east (0.919 m clear under the joists, a knee brace across the east opening), the
#     north half is an alcove open only to that tunnel. Kept open as modelled. Every OSB wall the
#     model shows is extended down to the floor (the model stops them 0.11 m up, over skids), so
#     no free floor is visible through them.
#   * Pallet stacks (climb): every stacked pallet layer is real boards (bottom boards, stringers,
#     slats) in one mesh per stack, so the slat gaps run down through the stack as in the model;
#     the full-height end boards close both stack ends. 10 cm pipes are cylinders exactly where
#     the model stacks them.
#   * Avoid: the model's pallets sit 0.0235 m above the hall floor (their bottom boards are drawn
#     at the maze-tile level); bottom boards and posts are extended to z = 0, deck tops kept.
#     The model's path runs into the maze footprint (MAZE_KEEPOUT); parts inside it are dropped
#     and pallets crossing its edge are trimmed at the edge (see AVOID notes printed by build()).
#   * Skipped as non-structural: 1 cm floor/step labels, belay pulleys and eye bolts.
#
# USAGE:
#   python3 rrl2026_access.py                       # -> /tmp/rrl2026_access.usd + validation
#   python3 rrl2026_access.py --preview /tmp/access.png
#   python3 rrl2026_access.py --print-plan          # prim listing only (no pxr)
#
# Deterministic: no randomness; same parameters -> same prim graph.

import argparse
import math
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rrl_common import (author_usd, basic_checks, box, cyl, import_pxr_or_kit,  # noqa: E402
                        mesh, obox, print_plan, world_bboxes)

# ======================================================================================
# PARAMETERS  (hall frame, metres; boxes are (x0, x1, y0, y1, z0, z1), rects (x0, x1, y0, y1))
# ======================================================================================

ROOT = "/World/Access"
OUT_USD = "/tmp/rrl2026_access.usd"
# Maze rectangle grown by the maze wall half thickness (6 mm) + 4 mm clearance, so trimmed
# pallets stop short of the maze's outline walls instead of touching them.
MAZE_KEEPOUT = (24.67, 38.10, 30.16, 35.06)   # nothing of this module inside
MIN_BOARD = 0.005                              # boards trimmed thinner than this are dropped

COL_OSB = (0.80, 0.68, 0.45)
COL_LUMBER = (0.60, 0.42, 0.22)
COL_FLOOR = (0.72, 0.60, 0.38)
COL_PALLET = (0.70, 0.55, 0.33)
COL_PIPE = (0.92, 0.92, 0.90)
COL_LEAF = (0.50, 0.32, 0.18)
COL_METAL = (0.55, 0.55, 0.60)
COL_POST = (0.95, 0.80, 0.20)
COL_DEBRIS = (0.90, 0.35, 0.10)

# ---- Push/Pull door (guide p.57-59: 2.4 x 2.4 m U-turn square, door wall 1.2 x 2.4 m) ------
DOOR_OPEN = True
DOOR_FOOTPRINT = (33.16, 35.74, 21.58, 24.15)
DOOR_FLOOR = (33.249, 35.649, 21.665, 24.065)  # 2 half steps + door base (W), 2 square steps (E)
DOOR_FLOOR_TOP = 0.115                         # 2x4 frame 0.100 + OSB 0.015 (stoop height)
DOOR_THRESHOLD = (33.249, 34.449, 22.880, 22.980, 0.115, 0.165)   # 2x4 sill, +0.05 over floor
DOOR_JAMB_W = (33.249, 33.327, 22.880, 22.995, 0.165, 2.184)      # hinge side stud + frame
DOOR_JAMB_E = (34.216, 34.449, 22.865, 22.995, 0.165, 2.184)      # latch side studs + OSB
DOOR_HEADER = (33.249, 34.449, 22.865, 22.995, 2.184, 2.465)      # frame top .. top plate
DOOR_SIDE_PANEL = (33.234, 33.249, 22.265, 23.465, 0.0, 2.400)    # perpendicular OSB stiffener
DOOR_HINGE = (33.3267, 22.9474)               # leaf pivot (south-west leaf corner when closed)
DOOR_LEAF_W = 0.914                            # 36 in leaf (clear opening 0.889)
DOOR_LEAF_T = 0.0254
DOOR_LEAF_Z = (0.203, 2.184)
DOOR_MODEL_ANGLE = 30.2                        # deg, leaf as drawn in the model (not used)
DOOR_OPEN_ANGLE = 90.0                         # deg, +z rotation from closed (swings north)
DOOR_HANDLE_U = (0.736, 0.867)                 # along the leaf from the hinge edge
DOOR_HANDLE_V = ((DOOR_LEAF_T, 0.090), (-0.065, 0.0))   # north / south lever, from the leaf face
DOOR_HANDLE_Z = (1.004, 1.050)
DOOR_RAIL_Z = ((0.298, 0.387), (0.724, 0.813))  # two 2x4 rails on edge
DOOR_RAILS = {                                  # rect of each railing run
    "West_S": (33.172, 33.210, 21.589, 22.707),
    "West_N": (33.172, 33.210, 22.948, 24.142),
    "South": (33.172, 34.366, 21.589, 21.627),
    "North": (33.172, 34.290, 24.104, 24.142),
    "East": (35.687, 35.725, 21.773, 22.890),
    "Middle": (34.531, 35.649, 22.890, 22.929),
}
DOOR_POST_TOP = 0.813
DOOR_POSTS = [
    (33.210, 33.249, 21.589, 21.678), (33.249, 33.337, 21.627, 21.665),
    (34.277, 34.366, 21.627, 21.665), (33.210, 33.234, 22.618, 22.707),
    (33.210, 33.234, 22.948, 23.037), (33.210, 33.249, 23.977, 24.065),
    (33.172, 33.261, 24.065, 24.104), (34.201, 34.290, 24.065, 24.104),
    (34.531, 34.620, 22.852, 22.890), (35.560, 35.687, 22.852, 22.890),
    (35.649, 35.687, 21.773, 21.862), (35.649, 35.687, 22.802, 22.852),
]
DOOR_ZONE_S = (35.049, 22.265)                 # centres of the two 1.2 m square steps (E half)
DOOR_ZONE_N = (35.049, 23.465)

# ---- Stairs + elevated landing (guide p.51-55) -------------------------------------------
STAIRS_FOOTPRINT = (33.14, 36.89, 24.41, 28.30)
LANDING_X = (33.197, 34.416)
LANDING_Y = (24.472, 26.920)
LANDING_TOP = 1.027                            # guide: 100 cm
LANDING_DECK_T = 0.019
LANDING_JOIST_Z = (0.919, 1.008)               # 2x4 joists; tunnel clearance = 0.919
LANDING_RIMS = [                               # rim joists (x0, x1, y0, y1)
    (33.197, 34.416, 24.472, 24.510), (33.197, 33.235, 24.510, 26.920),
    (33.235, 34.416, 26.872, 26.920), (34.378, 34.416, 24.510, 26.872),
]
LANDING_JOISTS_Y0 = (24.878, 25.285, 25.691, 26.059, 26.466)   # inner joists, 0.038 wide
LANDING_JOIST_X = (33.235, 34.378)
LANDING_WALLS = {                              # OSB walls, extended to the floor (see header)
    "South": (33.197, 34.416, 24.462, 24.472, 0.0, LANDING_TOP),
    "WestN": (33.188, 33.197, 25.691, 26.910, 0.0, LANDING_TOP),
    "North": (33.197, 34.416, 26.910, 26.920, 0.0, LANDING_JOIST_Z[0]),
    "StairBack": (34.416, 34.426, 25.681, 26.901, 0.0, LANDING_TOP),
}
LANDING_LEGS = [                               # z 0 .. joist bottom
    (33.197, 33.273, 24.472, 24.561), (34.340, 34.416, 24.472, 24.561),
    (34.328, 34.416, 24.561, 24.611), (33.197, 33.273, 26.821, 26.910),
    (34.340, 34.416, 26.821, 26.910), (33.197, 33.235, 25.666, 25.755),
    (34.378, 34.416, 25.666, 25.755),
]
LANDING_HEADER_E = (34.328, 34.416, 24.611, 25.578, 0.868, 0.918)
LANDING_BRACE = ((34.3776, 24.9188, 0.5603), (0.05, 0.9144, 0.05), (45.0, 0.0, 0.0))  # obox
TUNNEL_WEST = (33.188, 24.561, 25.666)         # open west face x, y0, y1 (crouch entrance)
TUNNEL_EAST = (34.416, 24.611, 25.666)         # open east face (knee brace inside)
LANDING_RAILING = [                            # posts + rails around the landing, 2x4
    (33.188, 33.277, 24.421, 24.459, 0.925, 1.840), (34.318, 34.407, 24.421, 24.459, 0.925, 1.840),
    (33.188, 34.407, 24.421, 24.459, 1.751, 1.840), (33.277, 34.318, 24.421, 24.459, 1.167, 1.255),
    (33.277, 34.318, 24.421, 24.459, 1.459, 1.548),
    (33.150, 33.188, 24.472, 24.561, 0.925, 1.840), (33.150, 33.188, 25.602, 25.780, 0.925, 1.840),
    (33.150, 33.188, 26.821, 26.910, 0.925, 1.840), (33.150, 33.188, 24.561, 26.910, 1.751, 1.840),
    (33.150, 33.188, 24.561, 25.602, 1.167, 1.255), (33.150, 33.188, 24.561, 25.602, 1.459, 1.548),
    (33.150, 33.188, 25.780, 26.821, 1.167, 1.255), (33.150, 33.188, 25.780, 26.821, 1.459, 1.548),
    (33.188, 33.277, 26.910, 26.948, 0.925, 1.840), (34.318, 34.407, 26.910, 26.948, 0.925, 1.840),
    (33.277, 34.318, 26.910, 26.948, 1.751, 1.840), (33.277, 34.318, 26.910, 26.948, 1.167, 1.255),
    (33.277, 34.318, 26.910, 26.948, 1.459, 1.548),
    (34.419, 34.457, 24.474, 24.563, 0.932, 1.847), (34.419, 34.457, 25.604, 25.693, 0.932, 1.847),
    (34.419, 34.457, 24.563, 25.604, 1.758, 1.847), (34.419, 34.457, 24.563, 25.604, 1.174, 1.263),
    (34.419, 34.457, 24.563, 25.604, 1.466, 1.555),
]
NEGOTIATE_FRAME = [                            # crossbar frame on the landing
    (34.381, 34.419, 25.701, 25.790, LANDING_TOP, 1.958),
    (33.289, 34.508, 25.701, 25.790, 1.958, 1.996),
    (34.419, 34.508, 25.485, 25.790, 1.920, 1.958),
]
NEGOTIATE_BAR = ((34.0352, 25.7406, 1.6138), (1.016, 0.0381, 0.0381), (0.0, 45.0, 0.0))  # 45 deg

STAIR_N_TREADS = 5
STAIR_FIRST_TOP = 0.214                        # first tread top over the hall floor
STAIR_RISE = (LANDING_TOP - STAIR_FIRST_TOP) / (STAIR_N_TREADS - 1)   # 0.203 (guide: 20 cm)
STAIR_RUN = 0.165                              # tread top boards overlap (open risers)
STAIR_TOP_X0 = 34.426                          # top tread (= landing level) leading x
STAIR_TREAD_Y = (25.834, 26.748)               # 0.914 m (36 in) wide treads
STAIR_TOP_BOARDS = (0.267, 0.038)              # 3 x 2x4 flat: depth, thickness
STAIR_BOTTOM_BOARDS = (0.044, 0.222, 25.910, 26.672)   # 2 x 2x4: x offsets, y range
STAIR_SIDES = [                                # OSB side walls 1.2 x 1.0 m (to the floor)
    (34.426, 35.645, 25.824, 25.834, 0.0, LANDING_TOP),
    (34.426, 35.645, 26.748, 26.758, 0.0, LANDING_TOP),
]
STAIR_SLIDE_RAIL_X = (34.477, 35.645)
STAIR_SLIDE_RAIL_Y = ((25.834, 25.872), (26.710, 26.748))
STAIR_SLIDE_RAIL_Z0 = (0.087, 0.290, 0.493, 0.697, 0.900)   # 2x4 on edge, 0.089 tall
STAIR_POSTS = [(35.409, 35.498, 25.786, 25.824, 0.0, LANDING_TOP),
               (35.409, 35.498, 26.758, 26.796, 0.0, LANDING_TOP)]
STAIR_DIAG_RAILS = [((34.9784, y, z), (1.219, 0.0381, 0.0889), (0.0, 45.3, 0.0))
                    for y in (25.8054, 26.7832) for z in (0.7982, 1.2288)]
STAIR_DEBRIS = [                               # hinged 2x4 debris rails lying on the treads
    ((34.9784, 26.1925, 0.7945), (0.0889, 0.762, 0.0393), (-29.9, 0.0, 0.0)),
    ((35.3085, 26.3897, 0.3877), (0.0889, 0.762, 0.0393), (29.9, 0.0, 0.0)),
    ((34.5028, 26.4437, 1.2009), (0.0889, 0.762, 0.0393), (29.9, 0.0, 0.0)),
]
BELAY_ARCHES = {                               # 2x4 safety belay arches, top 3.056
    "Stair": [(34.458, 34.547, 25.786, 25.824, 0.579, 3.056),
              (34.458, 34.547, 25.824, 26.802, 3.018, 3.056),
              (34.458, 34.547, 26.764, 26.802, 0.579, 3.018)],
    "Pallet": [(33.159, 33.197, 26.802, 26.891, 0.579, 3.056),
               (33.197, 34.503, 26.802, 26.891, 3.018, 3.056),
               (34.465, 34.503, 26.802, 26.891, 0.579, 3.018)],
}

# ---- Pallets & pipes climb: 0 -> 0.107 -> 0.411 -> 0.716 -> landing 1.027 -----------------
CLIMB_PALLET_T = 0.1016                        # thin stacking pallets, 4 in per layer
CLIMB_BOTTOM_T, CLIMB_SLAT_T = 0.0143, 0.0145   # stringers fill the rest (0.0728)
CLIMB_BOTTOM_Y = ((27.011, 27.115), (27.674, 27.770), (28.129, 28.233))   # 3 bottom boards / layer
CLIMB_Y = (26.989, 28.255)                     # stack end boards (outer y)
CLIMB_SLAT_Y0, CLIMB_SLAT_W, CLIMB_SLAT_PITCH, CLIMB_N_SLATS = 27.011, 0.104, 0.18633, 7
CLIMB_STRINGER_Y = (27.011, 28.233)
CLIMB_END_BOARD_W = 0.022
CLIMB_STACKS = {                               # x0 (slats start), slat x1, end-board x1, layers
    "West": dict(x0=33.198, x1=34.211, xe=34.416, layers=7),   # top 0.716
    "East": dict(x0=34.416, x1=35.429, xe=35.635, layers=4),   # top 0.411
}
CLIMB_STACK_Z0 = 0.0048                        # model stack bottom (first layer starts at z = 0)
CLIMB_STRINGER_DX = ((0.0, 0.078), (0.468, 0.545), (0.935, 1.013))
CLIMB_LOW_PALLET = [                           # single pallet, rotated 90 deg (top 0.107)
    (35.577, 35.637, 26.989, 27.078, 0.0, 0.106), (35.577, 35.599, 27.078, 28.208, 0.0, 0.106),
    (36.820, 36.843, 26.989, 27.195, 0.0, 0.107), (36.782, 36.820, 26.989, 27.078, 0.0, 0.106),
    (36.820, 36.843, 27.272, 27.662, 0.019, 0.092), (36.820, 36.843, 27.740, 28.130, 0.019, 0.092),
    (35.599, 35.702, 27.195, 28.208, 0.0, 0.019), (36.261, 36.358, 27.195, 28.208, 0.0, 0.019),
    (36.717, 36.843, 27.195, 28.208, 0.0, 0.019),
    (35.599, 36.843, 27.195, 27.272, 0.019, 0.092), (35.599, 36.843, 27.662, 27.740, 0.019, 0.092),
    (35.599, 36.843, 28.130, 28.208, 0.019, 0.092),
] + [(x, x + 0.104, 27.195, 28.208, 0.092, 0.107) for x in (35.599, 35.785, 35.971, 36.158, 36.344, 36.530)] \
  + [(36.717, 36.843, 27.195, 28.208, 0.092, 0.107)]
PIPE_R, PIPE_L = 0.050, 1.206                  # 10 cm PVC
PIPES_Y = {"West": (34.267, 7), "East": (35.486, 4)}   # stacked along y on the stack east faces
PIPES_Y_SPAN = (27.019, 28.225)
PIPE_Z0, PIPE_DZ = 0.008, 0.1017               # bottom of the lowest pipe, stacking pitch
PIPES_X = [(33.8235, 26.948, 0.772), (33.820, 26.937, 0.870), (33.820, 26.949, 0.972),  # landing face
           (36.2095, 27.138, 0.058)]                                                   # floor, low pallet
PIPE_HOLDERS = [
    (33.207, 34.439, 26.912, 27.001, 0.671, 0.709), (34.388, 34.439, 27.001, 27.039, 0.671, 1.027),
    (34.426, 34.439, 26.836, 26.912, 0.671, 1.027), (33.205, 33.217, 26.834, 27.037, 0.665, 1.020),
    (33.217, 33.256, 26.999, 27.037, 0.665, 1.020),
    (34.328, 34.416, 27.011, 27.049, 0.0, 0.716), (35.546, 35.635, 27.011, 27.049, 0.0, 0.411),
]
CLIMB_RAILING = [
    (33.160, 33.198, 27.036, 27.125, 0.609, 1.524), (33.160, 33.198, 27.125, 28.255, 1.435, 1.524),
    (33.160, 33.198, 28.166, 28.255, 0.609, 1.435), (33.198, 33.287, 28.255, 28.293, 0.609, 1.524),
    (33.287, 34.417, 28.255, 28.293, 1.435, 1.524), (34.328, 34.417, 28.255, 28.293, 0.609, 1.435),
    (33.160, 33.198, 27.125, 28.166, 0.851, 0.940), (33.160, 33.198, 27.125, 28.166, 1.143, 1.232),
    (33.287, 34.328, 28.255, 28.293, 0.851, 0.940), (33.287, 34.328, 28.255, 28.293, 1.143, 1.232),
    (34.416, 34.505, 28.255, 28.293, 0.305, 1.219), (34.505, 35.635, 28.255, 28.293, 1.130, 1.219),
    (35.546, 35.635, 28.255, 28.293, 0.305, 1.130), (34.505, 35.546, 28.255, 28.293, 0.546, 0.635),
    (34.505, 35.546, 28.255, 28.293, 0.838, 0.927),
    (34.328, 34.416, 28.195, 28.233, 0.0, 0.716), (35.546, 35.635, 28.195, 28.233, 0.0, 0.411),
]
LANE_RAILING = [                               # 0.914 m lane railing round the stair-bottom area
    (34.442, 34.531, 24.550, 24.588, 0.0, 0.914), (34.531, 36.881, 24.550, 24.588, 0.826, 0.914),
    (35.573, 35.750, 24.550, 24.588, 0.0, 0.826), (36.792, 36.881, 24.550, 24.588, 0.0, 0.826),
    (34.531, 35.573, 24.550, 24.588, 0.241, 0.330), (34.531, 35.573, 24.550, 24.588, 0.533, 0.622),
    (35.750, 36.792, 24.550, 24.588, 0.241, 0.330), (35.750, 36.792, 24.550, 24.588, 0.533, 0.622),
    (36.843, 36.881, 24.588, 24.677, 0.0, 0.914), (36.843, 36.881, 24.677, 28.208, 0.826, 0.914),
    (36.843, 36.881, 25.718, 25.896, 0.0, 0.826), (36.843, 36.881, 26.938, 27.115, 0.0, 0.826),
    (36.843, 36.881, 28.157, 28.208, 0.0, 0.826),
    (36.843, 36.881, 24.677, 25.718, 0.241, 0.330), (36.843, 36.881, 24.677, 25.718, 0.533, 0.622),
    (36.843, 36.881, 25.896, 26.938, 0.241, 0.330), (36.843, 36.881, 25.896, 26.938, 0.533, 0.622),
    (36.843, 36.881, 27.115, 28.157, 0.241, 0.330), (36.843, 36.881, 27.115, 28.157, 0.533, 0.622),
    (35.623, 35.712, 28.208, 28.246, 0.0, 0.914), (35.712, 36.881, 28.208, 28.246, 0.826, 0.914),
    (36.754, 36.881, 28.208, 28.246, 0.0, 0.826),
    (35.712, 36.754, 28.208, 28.246, 0.241, 0.330), (35.712, 36.754, 28.208, 28.246, 0.533, 0.622),
]
STAIRS_ZONE_BOTTOM = (36.17, 26.29, 0.0, math.pi)       # floor east of the stairs, facing them
STAIRS_ZONE_LANDING = (33.807, 26.33, LANDING_TOP, 0.0)  # landing north half, facing the stairs

# ---- Avoid (guide p.61-62: 1.0 x 1.2 m pallets, posts) ------------------------------------
AVOID_FOOTPRINT = (24.83, 35.41, 24.02, MAZE_KEEPOUT[2])
AVOID_PALLET_X, AVOID_PALLET_Y = 1.203, 1.002  # 7 slats run along y (1.0 m), 3 stringers along x
AVOID_DECK_TOP = 0.1635
AVOID_SLAT_T, AVOID_STRINGER_Z0 = 0.020, 0.0435
AVOID_MODEL_Z0 = 0.0235                        # model bottom-board underside (we use 0)
AVOID_SLAT_W, AVOID_SLAT_PITCH, AVOID_N_SLATS = 0.102, 0.1835, 7
AVOID_STRINGERS_DY = ((0.0, 0.077), (0.463, 0.540), (0.925, 1.002))
AVOID_BOTTOMS_DX = ((0.0, 0.102), (0.455, 0.551), (1.101, 1.203))
AVOID_PALLETS = [                              # SW corners, south -> north
    (29.415, 24.034), (28.864, 25.036), (30.068, 25.036), (28.461, 26.038), (30.472, 26.038),
    (28.057, 27.040), (30.875, 27.040), (26.450, 28.042), (27.654, 28.042), (28.975, 28.042),
    (31.279, 28.042), (32.482, 28.242), (24.843, 29.044), (26.046, 29.044), (31.564, 29.244),
    (32.886, 29.244), (34.090, 29.444), (34.493, 30.446), (35.697, 30.446),
]
AVOID_POST = (0.100, 0.6235)                   # 10 x 10 cm, top 0.46 m over the deck
AVOID_GATES = [                                # post SW corners, 0.90 m centre spacing
    ((26.350, 28.944), (27.250, 29.044)), ((27.957, 27.942), (28.857, 28.042)),
    ((28.764, 25.938), (29.664, 26.038)), ((30.372, 26.038), (31.272, 25.938)),
    ((31.179, 28.042), (32.079, 27.942)), ((32.786, 29.244), (33.686, 29.144)),
    ((34.090, 29.344), (33.990, 30.246)), ((34.393, 30.446), (35.293, 30.346)),
]
AVOID_ZONE_W = (24.843 + AVOID_PALLET_X / 2, 29.044 + AVOID_PALLET_Y / 2, AVOID_DECK_TOP, 0.0)
AVOID_ZONE_E = (34.090 + AVOID_PALLET_X / 2, (29.444 + MAZE_KEEPOUT[2]) / 2, AVOID_DECK_TOP, math.pi)

# ---- validation targets (task brief / rules, tolerance) -----------------------------------
TARGET_DOOR_STOOP = (0.12, 0.02)
TARGET_LANDING = (1.02, 0.02)
TARGET_RISER = (0.20, 0.02)
TARGET_CLIMB_STEP = (0.30, 0.02)
TARGET_AVOID_DECK = (0.16, 0.02)
TARGET_GATE = (0.90, 0.02)
TARGET_DOOR_CLEAR = (0.90, 0.03)

# ======================================================================================
# PLAN HELPERS  (pure python)
# ======================================================================================

_BOX_QUADS = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))


def bx(path, b, color):
    return box(path, *b, color)


def boxes_mesh(path, boxes, color):
    """Disjoint axis-aligned boards -> one closed mesh prim (outward CCW quads)."""
    pts, faces = [], []
    for x0, x1, y0, y1, z0, z1 in boxes:
        n = len(pts)
        pts += [((x0, x1)[i & 1], (y0, y1)[(i >> 1) & 1], (z0, z1)[(i >> 2) & 1]) for i in range(8)]
        faces += [tuple(n + k for k in q) for q in _BOX_QUADS]
    return mesh(path, pts, faces, color)


def _rot2(u, v, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c * u - s * v, s * u + c * v)


def _leaf_part(path, u0, u1, v0, v1, z0, z1, deg, color):
    """Box given in door-leaf coordinates (u along the leaf from the hinge, v its normal)."""
    du, dv = _rot2((u0 + u1) / 2, (v0 + v1) / 2, deg)
    c = (DOOR_HINGE[0] + du, DOOR_HINGE[1] + dv, (z0 + z1) / 2)
    return obox(path, c, (u1 - u0, v1 - v0, z1 - z0), (0.0, 0.0, deg), color)


def clip_keepout(b):
    """Trim a box against MAZE_KEEPOUT (the module only meets its south edge). None = dropped."""
    kx0, kx1, ky0, ky1 = MAZE_KEEPOUT
    x0, x1, y0, y1, z0, z1 = b
    if x1 <= kx0 or x0 >= kx1 or y1 <= ky0 or y0 >= ky1:
        return b
    if y0 >= ky0:
        return None
    return None if ky0 - y0 < MIN_BOARD else (x0, x1, y0, ky0, z0, z1)


# ======================================================================================
# ELEMENTS
# ======================================================================================

def build_door(open_=None):
    open_ = DOOR_OPEN if open_ is None else open_
    r = f"{ROOT}/PushPullDoor"
    fx0, fx1, fy0, fy1 = DOOR_FLOOR
    p = [box(f"{r}/Floor", fx0, fx1, fy0, fy1, 0.0, DOOR_FLOOR_TOP, COL_FLOOR),
         bx(f"{r}/Wall/Threshold", DOOR_THRESHOLD, COL_LUMBER),
         bx(f"{r}/Wall/JambWest", DOOR_JAMB_W, COL_OSB),
         bx(f"{r}/Wall/JambEast", DOOR_JAMB_E, COL_OSB),
         bx(f"{r}/Wall/Header", DOOR_HEADER, COL_OSB),
         bx(f"{r}/Wall/SidePanel", DOOR_SIDE_PANEL, COL_OSB)]
    deg = DOOR_OPEN_ANGLE if open_ else 0.0
    p.append(_leaf_part(f"{r}/Leaf", 0.0, DOOR_LEAF_W, 0.0, DOOR_LEAF_T, *DOOR_LEAF_Z, deg, COL_LEAF))
    for tag, (v0, v1) in zip(("North", "South"), DOOR_HANDLE_V):
        p.append(_leaf_part(f"{r}/Handle{tag}", *DOOR_HANDLE_U, v0, v1, *DOOR_HANDLE_Z, deg, COL_METAL))
    for name, (x0, x1, y0, y1) in DOOR_RAILS.items():
        for k, (z0, z1) in enumerate(DOOR_RAIL_Z):
            p.append(box(f"{r}/Railing/{name}_{k}", x0, x1, y0, y1, z0, z1, COL_LUMBER))
    for k, (x0, x1, y0, y1) in enumerate(DOOR_POSTS):
        p.append(box(f"{r}/Railing/Post_{k:02d}", x0, x1, y0, y1, 0.0, DOOR_POST_TOP, COL_LUMBER))
    zones = [[*DOOR_ZONE_S, DOOR_FLOOR_TOP, math.pi], [*DOOR_ZONE_N, DOOR_FLOOR_TOP, math.pi]]
    clear = DOOR_JAMB_E[0] - DOOR_JAMB_W[1]
    notes = (f"2.4 x 2.4 m U-turn square, floor top {DOOR_FLOOR_TOP} m; door wall on the west half "
             f"(y {DOOR_THRESHOLD[2]}-{DOOR_THRESHOLD[3]}), clear opening {clear:.3f} x "
             f"{DOOR_JAMB_W[5] - DOOR_THRESHOLD[5]:.3f} m over a {DOOR_THRESHOLD[5] - DOOR_FLOOR_TOP:.2f} m sill; "
             f"leaf {'OPEN 90 deg north' if open_ else 'CLOSED'} (DOOR_OPEN={open_}); enter/exit "
             f"over the open south edge / north+east edges of the east squares; zones = the two "
             f"1.2 m east squares (push side south, pull side north)")
    return p, zones, notes


def build_stairs():
    r = f"{ROOT}/StairsPalletClimb"
    x0, x1 = LANDING_X
    y0, y1 = LANDING_Y
    jz0, jz1 = LANDING_JOIST_Z
    p = [box(f"{r}/Landing/Deck", x0, x1, y0, y1, LANDING_TOP - LANDING_DECK_T, LANDING_TOP, COL_OSB)]
    for k, (a, b, c, d) in enumerate(LANDING_RIMS):
        p.append(box(f"{r}/Landing/Rim_{k}", a, b, c, d, jz0, jz1, COL_LUMBER))
    for k, jy in enumerate(LANDING_JOISTS_Y0):
        p.append(box(f"{r}/Landing/Joist_{k}", *LANDING_JOIST_X, jy, jy + 0.038, jz0, jz1, COL_LUMBER))
    for name, b in LANDING_WALLS.items():
        p.append(bx(f"{r}/Landing/Wall{name}", b, COL_OSB))
    for k, (a, b, c, d) in enumerate(LANDING_LEGS):
        p.append(box(f"{r}/Landing/Leg_{k}", a, b, c, d, 0.0, jz0, COL_LUMBER))
    p.append(bx(f"{r}/Landing/HeaderEast", LANDING_HEADER_E, COL_LUMBER))
    p.append(obox(f"{r}/Landing/KneeBrace", *LANDING_BRACE, COL_LUMBER))
    for k, b in enumerate(LANDING_RAILING):
        p.append(bx(f"{r}/LandingRailing/Board_{k:02d}", b, COL_LUMBER))
    for k, b in enumerate(NEGOTIATE_FRAME):
        p.append(bx(f"{r}/Negotiate/Frame_{k}", b, COL_LUMBER))
    p.append(obox(f"{r}/Negotiate/Bar", *NEGOTIATE_BAR, COL_DEBRIS))

    # stairs: tread k=0 is the top tread (flush with the landing)
    ty0, ty1 = STAIR_TREAD_Y
    bdx0, bdx1, by0, by1 = STAIR_BOTTOM_BOARDS
    for k in range(STAIR_N_TREADS):
        zt = STAIR_FIRST_TOP + (STAIR_N_TREADS - 1 - k) * STAIR_RISE
        xs = STAIR_TOP_X0 + k * STAIR_RUN
        dep, th = STAIR_TOP_BOARDS
        p.append(box(f"{r}/Stairs/Tread_{k}", xs, xs + dep, ty0, ty1, zt - th, zt, COL_LUMBER))
        p.append(box(f"{r}/Stairs/TreadBottom_{k}", xs + bdx0, xs + bdx1, by0, by1, zt - 2 * th, zt - th,
                     COL_LUMBER))
    for k, b in enumerate(STAIR_SIDES):
        p.append(bx(f"{r}/Stairs/Side_{k}", b, COL_OSB))
    for s, (ry0, ry1) in enumerate(STAIR_SLIDE_RAIL_Y):
        for k, z0 in enumerate(STAIR_SLIDE_RAIL_Z0):
            p.append(box(f"{r}/Stairs/SlideRail_{s}_{k}", *STAIR_SLIDE_RAIL_X, ry0, ry1, z0, z0 + 0.089,
                         COL_LUMBER))
    for k, b in enumerate(STAIR_POSTS):
        p.append(bx(f"{r}/Stairs/Post_{k}", b, COL_LUMBER))
    for k, (c, size, rot) in enumerate(STAIR_DIAG_RAILS):
        p.append(obox(f"{r}/Stairs/DiagRail_{k}", c, size, rot, COL_LUMBER))
    for k, (c, size, rot) in enumerate(STAIR_DEBRIS):
        p.append(obox(f"{r}/Stairs/Debris_{k}", c, size, rot, COL_DEBRIS))
    for name, boards in BELAY_ARCHES.items():
        for k, b in enumerate(boards):
            p.append(bx(f"{r}/Belay{name}/Board_{k}", b, COL_LUMBER))

    # pallets & pipes climb
    cy0, cy1 = CLIMB_Y
    for name, s in CLIMB_STACKS.items():
        top = CLIMB_STACK_Z0 + s["layers"] * CLIMB_PALLET_T
        boards = [(s["x0"], s["xe"], cy0, cy0 + CLIMB_END_BOARD_W, 0.0, top),     # full-height end
                  (s["x0"], s["xe"], cy1 - CLIMB_END_BOARD_W, cy1, 0.0, top)]     # boards, all layers
        for layer in range(s["layers"]):
            zb = CLIMB_STACK_Z0 + layer * CLIMB_PALLET_T
            z0, z1, z2, z3 = (0.0 if layer == 0 else zb), zb + CLIMB_BOTTOM_T, \
                zb + CLIMB_PALLET_T - CLIMB_SLAT_T, zb + CLIMB_PALLET_T
            boards += [(s["x0"], s["x1"], a, b, z0, z1) for a, b in CLIMB_BOTTOM_Y]
            boards += [(s["x0"] + a, s["x0"] + b, *CLIMB_STRINGER_Y, z1, z2) for a, b in CLIMB_STRINGER_DX]
            for k in range(CLIMB_N_SLATS):
                sy = CLIMB_SLAT_Y0 + k * CLIMB_SLAT_PITCH
                boards.append((s["x0"], s["x1"], sy, min(sy + CLIMB_SLAT_W, cy1 - CLIMB_END_BOARD_W), z2, z3))
        p.append(boxes_mesh(f"{r}/Climb/{name}Stack", boards, COL_PALLET))
    p.append(boxes_mesh(f"{r}/Climb/LowPallet", CLIMB_LOW_PALLET, COL_PALLET))
    py0, py1 = PIPES_Y_SPAN
    for name, (px, n) in PIPES_Y.items():
        for k in range(n):
            p.append(cyl(f"{r}/Climb/Pipe{name}_{k}", (px, (py0 + py1) / 2, PIPE_Z0 + PIPE_R + k * PIPE_DZ),
                         PIPE_R, PIPE_L, COL_PIPE, axis="Y"))
    for k, c in enumerate(PIPES_X):
        p.append(cyl(f"{r}/Climb/PipeX_{k}", c, PIPE_R, PIPE_L, COL_PIPE, axis="X"))
    for k, b in enumerate(PIPE_HOLDERS):
        p.append(bx(f"{r}/Climb/PipeHolder_{k}", b, COL_LUMBER))
    for k, b in enumerate(CLIMB_RAILING):
        p.append(bx(f"{r}/ClimbRailing/Board_{k:02d}", b, COL_LUMBER))
    for k, b in enumerate(LANE_RAILING):
        p.append(bx(f"{r}/LaneRailing/Board_{k:02d}", b, COL_LUMBER))

    zones = [list(STAIRS_ZONE_BOTTOM), list(STAIRS_ZONE_LANDING)]
    tops = [round(STAIR_FIRST_TOP + i * STAIR_RISE, 3) for i in range(STAIR_N_TREADS)]
    tiers = [CLIMB_LOW_PALLET[-1][5]] + sorted(round(CLIMB_STACK_Z0 + s["layers"] * CLIMB_PALLET_T, 3)
                                               for s in CLIMB_STACKS.values())
    notes = (f"landing {LANDING_X[1] - LANDING_X[0]:.2f} x {LANDING_Y[1] - LANDING_Y[0]:.2f} m top {LANDING_TOP}; "
             f"stairs descend east, tread tops {tops} (run {STAIR_RUN}, 0.914 wide, open risers, 3 debris "
             f"rails); pallet climb tiers {tiers} -> landing (pipes on each riser face); under-landing "
             f"crouch tunnel open west+east, clearance {LANDING_JOIST_Z[0]} m (kept open as modelled, walls "
             f"to the floor); the stair-bottom area is enclosed by the 0.914 m lane railing and is reached "
             f"through that tunnel; zones: stair bottom (floor) and landing north half")
    return p, zones, notes


def build_avoid():
    r = f"{ROOT}/Avoid"
    p, dropped, trimmed = [], [], []
    deck0 = AVOID_DECK_TOP - AVOID_SLAT_T
    for k, (x0, y0) in enumerate(AVOID_PALLETS):
        boards = [(x0 + k2 * AVOID_SLAT_PITCH, x0 + k2 * AVOID_SLAT_PITCH + AVOID_SLAT_W,
                   y0, y0 + AVOID_PALLET_Y, deck0, AVOID_DECK_TOP) for k2 in range(AVOID_N_SLATS)]
        boards += [(x0, x0 + AVOID_PALLET_X, y0 + a, y0 + b, AVOID_STRINGER_Z0, deck0)
                   for a, b in AVOID_STRINGERS_DY]
        boards += [(x0 + a, x0 + b, y0, y0 + AVOID_PALLET_Y, 0.0, AVOID_STRINGER_Z0)
                   for a, b in AVOID_BOTTOMS_DX]
        kept = [c for c in map(clip_keepout, boards) if c is not None]
        if not kept:
            dropped.append(f"pallet {k}")
            continue
        if kept != boards:
            trimmed.append(f"pallet {k}")
        p.append(boxes_mesh(f"{r}/Pallet_{k:02d}", kept, COL_PALLET))
    w, h = AVOID_POST
    for g, posts in enumerate(AVOID_GATES):
        for s, (x0, y0) in enumerate(posts):
            b = (x0, x0 + w, y0, y0 + w, 0.0, h)
            if clip_keepout(b) != b:
                dropped.append(f"gate {g} post {s}")
                continue
            p.append(bx(f"{r}/Gate_{g}_Post_{s}", b, COL_POST))
    zones = [list(AVOID_ZONE_W), list(AVOID_ZONE_E)]
    notes = (f"{len(AVOID_PALLETS)} pallets 1.2 x 1.0 m (7 slats, deck {AVOID_DECK_TOP} m) in a V path, "
             f"{len(AVOID_GATES)} gates of 0.1 m posts {AVOID_POST[1]} m tall, 0.90 m apart; inside the maze "
             f"rectangle dropped: {', '.join(dropped) or 'none'}; trimmed at its edge: {', '.join(trimmed) or 'none'}; "
             f"zones: west end pallet (facing east) and the trimmed NE end pallet (facing west)")
    return p, zones, notes


# ======================================================================================
# GEOMETRY  (_rot_xyz/_corners pure python for the plan; numpy for preview + validation)
# ======================================================================================

def _rot_xyz(rx, ry, rz):
    """USD rotateXYZ matrix (X first, then Y, then Z): Rz @ Ry @ Rx, nested lists."""
    a, b, c = (math.radians(v) for v in (rx, ry, rz))
    Rx = [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    Ry = [[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]]
    Rz = [[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]]

    def mul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return mul(Rz, mul(Ry, Rx))


def _corners(p):
    """World corners of an obox, or of a cylinder's local bounding box."""
    if p["kind"] == "obox":
        hs = [v / 2 for v in p["size"]]
    else:
        hs = {"Z": (p["r"], p["r"], p["h"] / 2), "X": (p["h"] / 2, p["r"], p["r"]),
              "Y": (p["r"], p["h"] / 2, p["r"])}[p["axis"]]
    R = _rot_xyz(*p.get("rot", (0.0, 0.0, 0.0)))
    out = []
    for i in range(8):
        loc = [hs[0] * (-1, 1)[i & 1], hs[1] * (-1, 1)[(i >> 1) & 1], hs[2] * (-1, 1)[(i >> 2) & 1]]
        out.append(tuple(p["c"][r] + sum(R[r][k] * loc[k] for k in range(3)) for r in range(3)))
    return out


def prim_triangles(p, n_cyl=24):
    """(N,3,3) triangles of a plan prim (same transform convention as author_usd)."""
    import numpy as np
    k = p["kind"]
    if k in ("box", "obox"):
        if k == "box":
            lo = np.array([p["xmin"], p["ymin"], p["zmin"]])
            hi = np.array([p["xmax"], p["ymax"], p["zmax"]])
            pts = np.array([[(lo[0], hi[0])[i & 1], (lo[1], hi[1])[(i >> 1) & 1], (lo[2], hi[2])[(i >> 2) & 1]]
                            for i in range(8)])
        else:
            hs = np.array(p["size"]) / 2
            loc = np.array([[(-1, 1)[i & 1], (-1, 1)[(i >> 1) & 1], (-1, 1)[(i >> 2) & 1]] for i in range(8)]) * hs
            pts = loc @ np.array(_rot_xyz(*p["rot"])).T + np.array(p["c"])
        quads = _BOX_QUADS
    elif k == "cyl":
        ang = np.linspace(0, 2 * math.pi, n_cyl, endpoint=False)
        ring = np.stack([p["r"] * np.cos(ang), p["r"] * np.sin(ang)], 1)
        h = p["h"] / 2
        loc = np.concatenate([np.c_[ring, -h * np.ones(n_cyl)], np.c_[ring, h * np.ones(n_cyl)]])
        perm = {"Z": [0, 1, 2], "X": [2, 0, 1], "Y": [1, 2, 0]}[p["axis"]]
        loc = loc[:, perm]
        pts = loc @ np.array(_rot_xyz(*p.get("rot", (0, 0, 0)))).T + np.array(p["c"])
        quads = [(i, (i + 1) % n_cyl, n_cyl + (i + 1) % n_cyl, n_cyl + i) for i in range(n_cyl)]
        quads += [tuple(range(n_cyl)), tuple(range(n_cyl, 2 * n_cyl))]
    elif k == "mesh":
        pts, quads = np.array(p["points"]), p["faces"]
    else:
        return np.zeros((0, 3, 3))
    tris = [(f[0], f[i], f[i + 1]) for f in quads for i in range(1, len(f) - 1)]
    return pts[np.array(tris)]


def height_map(tris, x0, x1, y0, y1, res):
    """Max surface height on a res grid by dense sampling of every triangle (-inf = empty)."""
    import numpy as np
    nx, ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    H = np.full((ny, nx), -np.inf)
    for a, b, c in tris:
        L = max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b))
        n = int(np.ceil(L / (res * 0.5))) + 1
        u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
        m = u + v <= 1
        P = a + np.outer(u[m], b - a) + np.outer(v[m], c - a)
        ix = ((P[:, 0] - x0) / res).astype(int)
        iy = ((P[:, 1] - y0) / res).astype(int)
        k = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        np.maximum.at(H, (iy[k], ix[k]), P[k, 2])
    return H


# ======================================================================================
# BUILD
# ======================================================================================

ELEMENTS = (("PushPullDoor", build_door, DOOR_FOOTPRINT),
            ("StairsPalletClimb", build_stairs, STAIRS_FOOTPRINT),
            ("Avoid", build_avoid, AVOID_FOOTPRINT))


def _plan_bbox(prims):
    """xy bbox + top z of a plan (exact for boxes/meshes/oboxes and unrotated cylinders)."""
    xs, ys, zs = [], [], []
    for p in prims:
        if p["kind"] == "box":
            xs += [p["xmin"], p["xmax"]]
            ys += [p["ymin"], p["ymax"]]
            zs.append(p["zmax"])
        elif p["kind"] == "mesh":
            xs += [q[0] for q in p["points"]]
            ys += [q[1] for q in p["points"]]
            zs += [q[2] for q in p["points"]]
        else:
            cs = _corners(p)
            xs += [q[0] for q in cs]
            ys += [q[1] for q in cs]
            zs += [q[2] for q in cs]
    return [round(min(xs), 3), round(max(xs), 3), round(min(ys), 3), round(max(ys), 3)], round(max(zs), 3)


def build():
    prims, elements = [], {}
    for name, fn, _ in ELEMENTS:
        p, zones, notes = fn()
        bbox, top = _plan_bbox(p)
        elements[name] = {"bbox": bbox, "top_z": top,
                          "end_zones": [[round(v, 4) for v in z] for z in zones], "notes": notes}
        prims += p
    return prims, {"elements": elements}


# ======================================================================================
# VALIDATION  (pxr required)
# ======================================================================================

def validate_usd(out_path, prims, floor, info):
    boxes = world_bboxes(out_path)
    checks = []

    def check(name, ok, detail=""):
        checks.append(bool(ok))
        print(f"  {'OK  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")

    def near(v, target):
        return abs(v - target[0]) <= target[1]

    print(f"VALIDATION {out_path}")
    basic_checks(out_path, prims + [floor], check)
    col = {p: b for p, b in boxes.items() if p.startswith(ROOT + "/")}
    names = tuple(f"{ROOT}/{n}/" for n, _, _ in ELEMENTS)
    check("paths under " + ROOT, len(col) == len(prims) and all(p["path"].startswith(names) for p in prims),
          f"{len(col)} module gprims under {ROOT}/<Element>/, + {floor['path']}")

    for name, _, fp in ELEMENTS:
        pre = f"{ROOT}/{name}/"
        bad = [p for p, (mn, mx) in col.items() if p.startswith(pre) and
               (mn[0] < fp[0] - 0.01 or mx[0] > fp[1] + 0.01 or mn[1] < fp[2] - 0.01 or mx[1] > fp[3] + 0.01
                or mn[2] < -1e-6)]
        n = sum(p.startswith(pre) for p in col)
        check(f"{name} inside footprint", not bad and n > 0,
              f"{n} prims in x[{fp[0]},{fp[1]}] y[{fp[2]},{fp[3]}], z>=0" + (f" bad={bad[:3]}" if bad else ""))

    kx0, kx1, ky0, ky1 = MAZE_KEEPOUT
    inside = [p for p, (mn, mx) in col.items()
              if mx[0] > kx0 + 1e-6 and mn[0] < kx1 - 1e-6 and mx[1] > ky0 + 1e-6 and mn[1] < ky1 - 1e-6]
    check("maze rectangle empty", not inside, str(inside[:4]) if inside else f"x[{kx0},{kx1}] y[{ky0},{ky1}]")

    # door
    d = f"{ROOT}/PushPullDoor"
    fl = col[f"{d}/Floor"][1][2]
    sill = col[f"{d}/Wall/Threshold"][1][2]
    clear = col[f"{d}/Wall/JambEast"][0][0] - col[f"{d}/Wall/JambWest"][1][0]
    check("door stoop + opening", near(fl, TARGET_DOOR_STOOP) and near(clear, TARGET_DOOR_CLEAR)
          and col[f"{d}/Wall/Header"][0][2] - sill > 2.0,
          f"floor top {fl:.3f}, sill {sill:.3f}, clear {clear:.3f} x {col[f'{d}/Wall/Header'][0][2] - sill:.3f} m")
    lmn, lmx = col[f"{d}/Leaf"]
    if DOOR_OPEN:
        ok = (lmx[1] - lmn[1] > DOOR_LEAF_W - 0.01 and lmx[0] - lmn[0] < 0.05 and lmx[0] <= DOOR_JAMB_W[1] + 1e-3)
        detail = f"open: leaf x[{lmn[0]:.3f},{lmx[0]:.3f}] y[{lmn[1]:.3f},{lmx[1]:.3f}], opening clear"
    else:
        ok = lmx[1] < DOOR_JAMB_W[3] + 0.01 and lmx[0] - lmn[0] > DOOR_LEAF_W - 0.01
        detail = f"closed: leaf x[{lmn[0]:.3f},{lmx[0]:.3f}] y[{lmn[1]:.3f},{lmx[1]:.3f}]"
    check("door leaf", ok, detail)

    # stairs + landing
    s = f"{ROOT}/StairsPalletClimb"
    top = col[f"{s}/Landing/Deck"][1][2]
    treads = sorted(col[f"{s}/Stairs/Tread_{k}"][1][2] for k in range(STAIR_N_TREADS))
    rises = [b - a for a, b in zip([0.0] + treads, treads)]
    check("landing height", near(top, TARGET_LANDING) and abs(treads[-1] - top) < 1e-6,
          f"landing {top:.3f}, top tread flush")
    check("stair risers", all(near(v, TARGET_RISER) for v in rises),
          "rises " + ", ".join(f"{v:.3f}" for v in rises))
    climb = [col[f"{s}/Climb/LowPallet"][1][2]] + sorted(col[f"{s}/Climb/{n}Stack"][1][2] for n in CLIMB_STACKS)
    steps = [b - a for a, b in zip(climb, climb[1:] + [top])]
    check("pallet climb steps", near(climb[0], (0.10, 0.02)) and all(near(v, TARGET_CLIMB_STEP) for v in steps),
          f"tiers {[round(v, 3) for v in climb]}, steps " + ", ".join(f"{v:.3f}" for v in steps))
    walls = [n for n in LANDING_WALLS if col[f"{s}/Landing/Wall{n}"][0][2] > 1e-6]
    check("landing walls reach floor", not walls, "all OSB walls z0 = 0" if not walls else str(walls))

    def hits(lo, hi, skip=()):
        return [p for p, (mn, mx) in col.items() if p not in skip and all(mx[i] > lo[i] and mn[i] < hi[i] for i in range(3))]

    tw = hits((TUNNEL_WEST[0] - 0.2, TUNNEL_WEST[1] + 0.02, 0.02), (TUNNEL_WEST[0] + 0.5, TUNNEL_WEST[2] - 0.02, 0.85))
    te = hits((TUNNEL_EAST[0] - 0.5, TUNNEL_EAST[1] + 0.02, 0.02), (TUNNEL_EAST[0] + 0.02, TUNNEL_EAST[2] - 0.02, 0.85),
              skip=(f"{s}/Landing/KneeBrace",))
    check("crouch tunnel under landing open", not tw and not te,
          f"west face y[{TUNNEL_WEST[1]},{TUNNEL_WEST[2]}] + east face clear to z 0.85 (knee brace excepted)"
          + (f" hits {tw + te}" if tw or te else ""))

    # avoid
    a = f"{ROOT}/Avoid"
    decks = [mx[2] for p, (mn, mx) in col.items() if p.startswith(f"{a}/Pallet_")]
    check("avoid deck heights", decks and all(near(v, TARGET_AVOID_DECK) for v in decks),
          f"{len(decks)} pallets, deck top {min(decks):.4f}-{max(decks):.4f}")
    spans = []
    for g in range(len(AVOID_GATES)):
        pp = [col.get(f"{a}/Gate_{g}_Post_{k}") for k in (0, 1)]
        if all(pp):
            c = [((b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2) for b in pp]
            spans.append(math.dist(*c))
    check("avoid gates", spans and all(near(v, TARGET_GATE) for v in spans),
          f"{len(spans)} intact gates, post spacing {min(spans):.3f}-{max(spans):.3f} m")

    # end zones: a supporting surface at z under the zone, a Spot-sized column above it free
    for name, el in info["elements"].items():
        for zx, zy, zz, yaw in el["end_zones"]:
            hx = abs(0.55 * math.cos(yaw)) + abs(0.25 * math.sin(yaw))
            hy = abs(0.55 * math.sin(yaw)) + abs(0.25 * math.cos(yaw))
            blk = hits((zx - hx, zy - hy, zz + 0.03), (zx + hx, zy + hy, zz + 0.6))
            sup = [p for p, (mn, mx) in col.items() if abs(mx[2] - zz) < 0.005
                   and mn[0] < zx - 0.15 and mx[0] > zx + 0.15 and mn[1] < zy - 0.15 and mx[1] > zy + 0.15] \
                if zz > 0 else ["hall floor"]
            check(f"end zone {name} ({zx:.2f},{zy:.2f},{zz:.3f})", not blk and sup,
                  f"support {sup[0].rsplit('/', 1)[-1] if sup else 'NONE'}, 1.1 x 0.5 m column "
                  + (f"blocked by {blk[:3]}" if blk else "free"))
    passed = all(checks)
    print(f"  RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


# ======================================================================================
# OUTPUTS
# ======================================================================================

def write_preview(path, prims, info, res=0.02):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle
    tris = np.concatenate([prim_triangles(p) for p in prims])
    x0, x1, y0, y1 = 24.0, 38.2, 21.0, 31.5
    H = height_map(tris, x0, x1, y0, y1, res)
    fig, ax = plt.subplots(figsize=(14.2, 10.5), dpi=110)
    im = ax.imshow(np.where(np.isfinite(H), H, np.nan), origin="lower", extent=(x0, x1, y0, y1),
                   cmap="turbo", vmin=0.0, vmax=1.2, interpolation="nearest")
    ax.set_facecolor("#1b1030")
    kx0, kx1, ky0, ky1 = MAZE_KEEPOUT
    ax.add_patch(Rectangle((kx0, ky0), kx1 - kx0, ky1 - ky0, fill=False, ec="w", ls="--", lw=1.2))
    ax.text(31.0, 31.1, "maze rectangle (keep-out)", color="w", fontsize=8)
    for name, el in info["elements"].items():
        bx0, bx1, by0, by1 = el["bbox"]
        ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec="w", lw=0.6))
        ax.text(bx0, by0 - 0.25, f"{name} (top {el['top_z']:.2f} m)", color="w", fontsize=8,
                bbox=dict(fc="k", alpha=0.5, lw=0))
        for zx, zy, zz, yaw in el["end_zones"]:
            ax.add_patch(Rectangle((zx - 0.6, zy - 0.6), 1.2, 1.2, fill=False, ec="lime", lw=1.2))
            ax.annotate("", xy=(zx + 0.45 * math.cos(yaw), zy + 0.45 * math.sin(yaw)), xytext=(zx, zy),
                        arrowprops=dict(arrowstyle="-|>", color="lime", lw=1.5))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("hall x [m] (east)")
    ax.set_ylabel("hall y [m] (north)")
    ax.grid(alpha=0.25)
    plt.colorbar(im, ax=ax, label="top surface height [m]", shrink=0.8)
    ax.set_title(f"rrl2026_access: Dwelling Access (door {'open' if DOOR_OPEN else 'closed'}), "
                 f"{len(prims)} prims; green = end zones (1.2 m squares, spawn yaw)", fontsize=10)
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Author the RRL 2026 Dwelling Access module (static).")
    ap.add_argument("--out", default=OUT_USD, help=f"module-only USD (default {OUT_USD})")
    ap.add_argument("--preview", metavar="PNG", help="also write a top-down height render")
    ap.add_argument("--print-plan", action="store_true", help="prim listing only (no pxr)")
    args = ap.parse_args()

    prims, info = build()
    counts = {}
    for p in prims:
        counts[p["path"].split("/")[3]] = counts.get(p["path"].split("/")[3], 0) + 1
    for name, el in info["elements"].items():
        print(f"{name}: {counts[name]} prims, bbox {el['bbox']}, top {el['top_z']} m, "
              f"zones {el['end_zones']}\n  {el['notes']}")
    if args.print_plan:
        print_plan(prims, title="rrl2026_access: ")
        return 0

    simulation_app = None
    result = 0
    try:
        simulation_app = import_pxr_or_kit()
        floor = box("/World/TestFloor", 23.5, 38.5, 20.5, 32.0, -0.10, 0.0, (0.45, 0.45, 0.48))
        author_usd(prims + [floor], args.out)
        print(f"wrote {args.out} ({len(prims)} module prims + TestFloor)")
        if args.preview:
            write_preview(args.preview, prims, info)
            print(f"wrote {args.preview}")
        if not validate_usd(args.out, prims, floor, info):
            result = 1
    except Exception:
        traceback.print_exc()
        result = 1
    finally:
        if simulation_app is not None:
            sys.stdout.flush()
            simulation_app.close()
    return result


if __name__ == "__main__":
    sys.exit(main())
