#!/usr/bin/env python3
# rrl2026_lanes.py — the six RoboCup Rescue Robot League 2026 terrain lanes (Incheon) as static
# colliders for the full-course world (rrl2026_course.py composes this module).
#
# SOURCES (all measured, nothing invented):
#   * SketchUp "RoboCup2026v5" STL export (1,684,414 triangles, inches). Hall frame:
#     hall_xy = stl_xy*0.0254 - (191.42, 0.74), hall_z = stl_z*0.0254 - 0.2889. Every constant
#     below marked [STL] was read from that mesh: per-component bounding boxes (each 2x4 / panel /
#     disk is a separate closed SketchUp component), plane fits of the tilted floors, and a 1 cm
#     max-height raster (strip profiles, rail line fits, cell sampling).
#   * Arena Fabrication Guide 2026C-Korea [FAB]: p.6 lane set-up (2 tilt-up + 2 flat floors,
#     2 hinge beams, 14 railings, door railing hinged at a flat-floor corner), p.22-25 railings /
#     floors / 15 deg tilt-up legs, p.27-48 terrains, p.86-88 pinch points + negotiate bars,
#     p.90-93 belays. The guide supplies semantics; dimensions come from the STL wherever the
#     model has the part.
#
# WHAT IS BUILT (configuration exactly as the model shows it):
#   South row (driving +x, door at the NW corner), east column (driving -y, door at the NW corner).
#   ShiftyGravel, DiagonalKRails, HalfCubicStepfields, PitchRollRamps share ONE SketchUp lane
#   assembly (placed 5.787 m apart; the east lane is its mirror image): flat start floor, two
#   middle floors tilted 15 deg in opposite directions side by side, flat far floor, 10x10 hinge
#   beams at the low ends, 90 cm railings, the hinged door railing standing open at 45 deg, 60 cm
#   "pinch point" V panels on both end railings and on both tilted side railings, and one
#   "negotiate" bracket (post + 1.22 m arm + hanging 45 deg bar) on each end railing.
#   CenterInAlleys: two flat floors at the door end, both tilt-up floors rising 15 deg toward the
#   far end (side slope for the alleys), three dividers with sliding 0.6 m OSB doorway panels.
#   PalletsAndPipes: four flat floors, 16 grid pallets stacked 1 or 3 high, 10 cm PVC pipes on the
#   step edges. Rolling gantry belays stand over ShiftyGravel and PalletsAndPipes.
#
# MODEL vs GUIDE (the model wins everywhere): gravel lies ~5 cm below the border tops (guide:
#   "fill to top"); K-rails on the slopes are one 10 cm layer (guide allows stacking); alley
#   doorway panels are 1.2 x 0.6 m (guide: 0.8 x 1.2 m) with no divider frame (only floor
#   strips); pallets are stacked 1 or 3 high (no 2-high tier; steps 0.10 / 0.175 m instead of
#   20 cm); slip disks are 53 cm (guide 50 cm); pinch V panels reach 0.437 m (bbox of the
#   model, ~0.62 m panels vs 0.6 m); no pinch points / negotiate bars in the alley and pallet
#   lanes; the alley far end is the slope top (no flat far floor).
#
# SIMULATION SIMPLIFICATIONS: every part is a static collider (no rigid bodies, no joints): slip
#   disks cannot rotate, pipes cannot roll, gravel is a seeded rough triangle mesh (few-cm relief)
#   at the measured gravel level instead of loose stones. Tilted floors are solid wedges down to
#   the hall floor (no open under-space). Ropes, trolleys, casters' wheels, painted arrows, people
#   and fastener details are omitted.
#
# FRAME: hall frame of rrl_common: x east, y north, z up, meters; origin = hall SW floor corner,
#   z = 0 hall floor top. Each lane has a local frame (u along the driving direction from the door
#   end, v across, z up); "x" lanes map u->+x, v->+y; "yr" lanes map u->-y, v->-x (a reflection:
#   the east lane is the mirror image of the south-row assembly, so the same local constants hold).
#   Floors carry their own frame (s along the floor from its start-side edge, along the slope for
#   tilted floors; t across; h normal to the floor top).
#
# USAGE:
#   python3 rrl2026_lanes.py                        # /tmp/rrl2026_lanes.usd + checks
#   python3 rrl2026_lanes.py --preview /tmp/lanes.png
#   python3 rrl2026_lanes.py --preview /tmp/lanes.png --stl ~/Downloads/RoboCup2026v5.stl
#   python3 rrl2026_lanes.py --print-plan           # no pxr needed
# Composition: from rrl2026_lanes import build; prims, info = build()  (paths under /World/Lanes).
#
# Deterministic: gravel relief uses random.Random(GRAVEL_SEED + lane index).

import argparse
import math
import os
import random
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rrl_common import (author_usd, basic_checks, box, cyl, import_pxr_or_kit,  # noqa: E402
                        mesh, obox, print_plan, world_bboxes)

# ======================================================================================
# PARAMETERS
# ======================================================================================

ROOT = "/World/Lanes"
DEFAULT_OUT = "/tmp/rrl2026_lanes.usd"

TILT_DEG = 15.0          # tilt-up floors and ramps [FAB p.25, STL plane normals 0.259/0.966]
PANEL = 1.2192           # 4 ft: floor width, railing panel length, pallet / K-rail square
FLOOR_L = 2.4384         # 8 ft floor length (also slope length of a tilted floor)
FLOOR_T = 0.089          # floor frame thickness (2x4 on edge) = tilted-floor slab [STL]
HINGE = 0.089            # 4x4 hinge-beam spacer section [STL u 27.173-27.262, top 0.089]

# Railing panel [STL K-rails lane components]: 2 posts + 3 horizontals, 2x4 = 0.038 x 0.089.
RAIL_T = 0.038
RAIL_W = 0.089
RAIL_H = 0.914                                         # post height (top rail top)
RAIL_BANDS = ((0.241, 0.330), (0.533, 0.622), (0.825, 0.914))  # horizontals above the post foot
DOOR_YAW = 45.0          # hinged door railing stands open 45 deg outward [STL K x 25.93-26.82]

# Shared lane assembly (gravel / K-rails / stepfields / ramps), lane-local, measured in the
# K-rails lane (origin hall (25.954, 1.303)) and identical in the other three [STL]:
#   name: (u0, length, v0, width, dir, z0)  u0 = start-side top edge, dir 0 flat / +1 rising
#   along u / -1 falling, z0 = top height at the start-side edge (low end for +1, high for -1).
OPPOSING_FLOORS = {
    "Start": (0.0, PANEL, 0.038, FLOOR_L, 0, 0.089),
    "MidA": (1.311, FLOOR_L, 0.000, PANEL, +1, 0.077),
    "MidB": (1.439, FLOOR_L, 1.252, PANEL, -1, 0.720),
    "Far": (3.882, PANEL, -0.007, FLOOR_L, 0, 0.084),
}
OPPOSING_HINGES = ((1.219, 1.308, 0.000, 1.219), (3.794, 3.882, 1.252, 2.471))  # u0,u1,v0,v1
# railings per floor: side -> panels ("start"/"far" ends, "vlo"/"vhi" long sides)
OPPOSING_RAILS = {"Start": ("start", "vlo", "door"), "MidA": ("vlo", "far"),
                  "MidB": ("vhi", "start"), "Far": ("far", "vlo", "vhi")}
# 2x4 tilt-up legs [FAB p.25, STL K x 27.262-27.477]: normal to the floor from its underside to
# the hall floor, under the high end; s from the high edge, two t bands.
TILT_LEG_S = (0.065, 0.103)
TILT_LEG_T = ((0.068, 0.157), (1.103, 1.192))
TILT_LEG_PANEL = (-0.50, -0.19, 0.012)   # OSB 30 x 100 cm between the legs: h band, thickness

# Center in alleys [STL], lane origin hall (36.840, 14.960), axes "yr". Floor tops include the
# 12 mm OSB cover (flat 0.101; slope 1.2 cm above the fitted floor plane). The railings of the
# tilted floors stand on the slab: post foot 0.052 m below the top [STL rails at h 0.245 /
# 0.537 / 0.83 over the slope].
ALLEY_FLOORS = {
    "Start": (0.0, PANEL, 0.0, 2.439, 0, 0.101),
    "Mid": (PANEL, PANEL, 0.0, 2.439, 0, 0.101),
    "TiltA": (2.467, FLOOR_L, 0.061, PANEL, +1, 0.002),
    "TiltB": (2.467, FLOOR_L, 0.061 + PANEL, PANEL, +1, 0.002),
}
ALLEY_RAILS = {"Start": ("start", "vlo", "door"), "Mid": ("vlo", "vhi"),
               "TiltA": ("vlo", "far"), "TiltB": ("vhi", "far")}
ALLEY_TILT_FOOT = -0.052

# Pallets & pipes [STL], lane origin hall (36.807, 20.893), axes "yr"; floors flat, hinge beams
# in the two floor gaps as in the shared assembly.
PALLET_FLOORS = {
    "Start": (0.0, PANEL, 0.038, FLOOR_L, 0, 0.089),
    "MidA": (1.308, FLOOR_L, 0.003, PANEL, 0, 0.089),
    "MidB": (1.384, FLOOR_L, 1.222, PANEL, 0, 0.089),
    "Far": (3.911, PANEL, -0.035, FLOOR_L, 0, 0.089),
}
PALLET_HINGES = ((1.219, 1.308, 0.003, 1.222), (3.822, 3.911, 1.222, 2.441))

# Pinch point V panels [FAB p.87, STL]: two OSB panels at +-45 deg meeting PINCH_REACH inside
# the railing face (model bbox 0.454 deep x 0.874 wide -> ~0.6 m panels + spine), 2x2 spine at
# the apex, a hanging block over the railing at each end. Sites (floor, railing side, position):
# end sites give lane-local v of the apex, side sites give s (from the floor's start edge).
PINCH_SITES = (("Start", "start", 1.223), ("Far", "far", 1.1815),
               ("MidA", "vlo", 1.174), ("MidB", "vhi", 1.297))
PINCH_REACH = 0.437
PINCH_H = 0.60           # panel height
PINCH_T = 0.012
PINCH_H0 = 0.295         # panel bottom above the floor top (K-rails lane)
SPINE = 0.038
PINCH_HANGER = (0.10, 0.411, 0.611)   # block side (turned 45 deg), h0 offset of bottom / top

# Negotiate bracket [FAB p.88, STL]: post on the floor against the end railing, arm over the
# floor, cap block over the railing, 45 deg bar hanging from the post top into the lane.
#   (floor, post centre v, bar centre v, cap direction in v, base dz over floor top)
NEGOTIATE_SITES = (("Start", 1.1815, 1.186, -1, 0.000), ("Far", 1.2075, 1.203, +1, 0.013))
NEG_POST = (0.038, 0.089, 0.914)      # along u, along v, height
NEG_ARM = (1.219, 0.089, 0.038)       # from 0.089 outside the floor edge inward
NEG_CAP = (0.089, 0.305, 0.038)
NEG_BAR = (0.977, 0.038, 0.038)       # length, section
NEG_BAR_U = 0.397                     # bar centre inward from the floor edge
NEG_BAR_H = 0.5565                    # bar centre above the post foot

# Shifty gravel [FAB p.28, STL]: OSB subfloor, 2x4 border frame per floor, X-rails (corner to
# corner per 1.22 m square) on the tilted floors only, gravel ~5.7 cm above the floor top.
OSB_T = 0.013
GRAVEL_BORDER_T = 0.038
GRAVEL_BORDER_TOP = 0.114     # above floor top (0.203 on the 0.089 end floors)
GRAVEL_TOP = 0.057            # mean gravel surface above the floor top (median 0.050-0.063)
GRAVEL_RELIEF = 0.015         # +- uniform per grid vertex (IQR ~2 cm in the STL)
GRAVEL_GRID = 0.045           # ~ stone size (3-5 cm stones in the model)
GRAVEL_SEED = 2026

# Diagonal K-rails [FAB p.31-32, STL]: 10x10 rails, one diagonal per 1.22 m square, the rail's
# outer edge on the square diagonal, offset toward the floor centre; 13 mm OSB under the rails on
# every floor (slope surface measured 1.2-1.4 cm above the fitted floor plane).
KRAIL_W = 0.10
KRAIL_TOP = 0.114             # above floor top (0.203 on the 0.089 start floor)
# per floor: (squares along "s" or "t", diagonal per square) ; "/" joins (lo,lo)-(hi,hi)
KRAIL_PATTERN = {"Start": ("t", "/\\"), "Far": ("t", "\\/"), "MidA": ("s", "/\\"),
                 "MidB": ("s", "\\/")}

# Half-cubic stepfields [FAB p.35, STL cell sampling]: 0.3048 m grid, 0.297 m steps.
STEP_PITCH = PANEL / 4.0
STEP_SIZE = 0.297
STEP_LEVELS = {1: 0.025, 2: 0.171, 3: 0.324}  # top above floor top
# per floor: two 4x4 quads along the floor's long side; "d": ridge on i == j, "a": i == 3 - j
STEP_PATTERN = {"Start": ("t", "da"), "Far": ("t", "ad"), "MidA": ("s", "da"),
                "MidB": ("s", "ad")}

# Pitch/roll ramps [FAB p.38-40, STL disks]: 4 ramps per 1.22 m panel in a clockwise pinwheel
# (each ramp's high edge on a panel centre line), 53 cm slip disk centred on each ramp.
RAMP_BASE = 0.024             # cover + panel OSB above floor top
RAMP_ALONG = 0.574            # plan length along the rise (0.594 board at 15 deg)
RAMP_ACROSS = 0.594
RAMP_LOW = 0.012              # top of the low edge above the panel
RAMP_OFFSET = 0.30            # ramp centre from the panel centre (each axis)
# lane-local up-slope direction per quadrant (sign of s offset, sign of t offset)
RAMP_UP = {(-1, +1): (0, -1), (-1, -1): (+1, 0), (+1, -1): (0, +1), (+1, +1): (-1, 0)}
DISK_R = 0.265
DISK_T = 0.006

# Center in alleys dividers [STL]: two 2x2 floor strips + sliding OSB doorway panels; on the
# tilted floors everything stands normal to the slope. (floor, s of divider centre,
# panels [(v0, v1)], post (v0, v1) or None). Strips span the full lane width.
ALLEY_DIVIDERS = (
    ("Mid", 0.003, ((0.633, 1.833), (1.154, 2.354)), None),
    ("TiltA", 0.070, ((0.040, 1.240), (0.420, 1.620)), (2.340, 2.440)),
    ("TiltA", 1.188, ((1.240, 2.440), (0.926, 2.126)), (0.040, 0.140)),
)
ALLEY_STRIP = 0.05            # strip section
ALLEY_STRIP_GAP = 0.088       # strip centre spacing (panels between)
ALLEY_PANEL_H = 0.60
ALLEY_PANEL_T = 0.015
ALLEY_PANEL_FOOT = 0.015      # panel bottom above the floor top
ALLEY_POST = (0.20, 0.59)     # end bracket: length along the lane, height

# Grid pallets [FAB p.47, STL]: OSB bottom + 5 boards + 5 boards crossing, 2x4 laid flat.
PALLET_OSB = 0.011
BOARD_W = 0.089
BOARD_T = 0.038
BOARD_N = 5
BOARD_SPAN = 1.206            # outer edge to outer edge of the 5 boards
# stacks (hall x0,x1,y0,y1, base z of the lowest pallet OSB, [(bottom dir, top dir) per pallet])
PALLET_STACKS = (
    ((34.404, 35.623, 15.762, 16.982), 0.102, (("x", "y"), ("y", "x"), ("y", "x"))),
    ((35.623, 36.842, 15.762, 16.982), 0.102, (("y", "x"),)),
    ((34.366, 35.585, 17.109, 18.328), 0.102, (("y", "x"),)),
    ((35.585, 36.804, 17.109, 18.328), 0.102, (("x", "y"), ("y", "x"), ("y", "x"))),
    ((34.366, 35.585, 18.328, 19.547), 0.102, (("y", "x"), ("x", "y"), ("x", "y"))),
    ((35.585, 36.804, 18.328, 19.547), 0.114, (("y", "x"),)),
    ((34.330, 35.549, 19.674, 20.893), 0.102, (("y", "x"),)),
    ((35.549, 36.769, 19.674, 20.893), 0.089, (("y", "x"), ("x", "y"), ("x", "y"))),
)
PIPE_R = 0.051
PIPE_L = PANEL
# (axis, centre x, y, lower z centre); every pipe position holds two pipes 0.087 apart
PIPES = (("X", 35.0135, 17.0325, 0.240), ("Y", 35.636, 18.9375, 0.240),
         ("X", 36.1945, 18.3785, 0.240), ("Y", 35.4985, 20.2835, 0.227))
PIPE_STACK_DZ = 0.087

# Rolling gantry belay [FAB p.93, STL]: two side frames (base beam on casters, post, 45 deg
# legs, corner braces) joined by a 3 m top beam. Local: a along the top beam, b across.
GANTRY_SIDE_A = 1.475         # side-frame centre plane from the gantry centre
GANTRY_T = 0.05               # side-frame member thickness (in a)
GANTRY_BASE = (-1.223, 1.177, 0.17, 0.27)        # b0, b1, z0, z1
GANTRY_CASTER = 0.178         # caster block length at both base ends (z 0 .. base z0)
GANTRY_POST = (0.10, 0.27, 2.67)                  # width in b, z0, z1
GANTRY_LEG = (1.101, 0.10, 0.4745, 0.694)         # length, section, |b| of centre, z of centre
GANTRY_TOP = (0.10, 3.00, 2.67, 2.77)             # width in b, length in a, z0, z1
GANTRY_BRACE = (0.544, 0.05, 0.10, 1.236, 2.46)   # length, section, thickness, |a|, z centre
GANTRIES = {"ShiftyGravel": ((20.889, 2.404), "y", 0.000),      # centre, top-beam axis, dz
            "PalletsAndPipes": ((35.562, 19.878), "x", 0.015)}

# Lanes: frame origin + axes, layout, terrain, add-on height offset (the gravel and ramp lanes
# hang their pinch points / negotiate brackets higher than the K-rails lane) [STL].
LANES = {
    "ShiftyGravel": dict(origin=(20.167, 1.348), axes="x", layout="opposing", terrain="gravel",
                         addons=True, add_dz=0.060),
    "DiagonalKRails": dict(origin=(25.954, 1.303), axes="x", layout="opposing", terrain="krails",
                           addons=True, add_dz=0.0),
    "HalfCubicStepfields": dict(origin=(31.741, 1.258), axes="x", layout="opposing",
                                terrain="steps", addons=True, add_dz=0.0),
    "PitchRollRamps": dict(origin=(36.835, 9.476), axes="yr", layout="opposing", terrain="ramps",
                           addons=True, add_dz=0.025),
    "CenterInAlleys": dict(origin=(36.840, 14.960), axes="yr", layout="alley", terrain="alley",
                           addons=False, add_dz=0.0),
    "PalletsAndPipes": dict(origin=(36.807, 20.893), axes="yr", layout="pallet",
                            terrain="pallets", addons=False, add_dz=0.0),
}
# Lane footprints incl. railings, open door, hangers and gantry: union of the lane's SketchUp
# component bounds (people, ropes, floor decals excluded) [STL]; geometry checks use them.
LANE_BBOX = {
    "ShiftyGravel": (19.666, 25.359, 0.904, 4.714),
    "DiagonalKRails": (25.865, 31.146, 1.223, 4.669),
    "HalfCubicStepfields": (31.652, 36.933, 1.178, 4.624),
    "PitchRollRamps": (33.470, 36.915, 4.285, 9.566),
    "CenterInAlleys": (33.550, 36.878, 10.089, 14.998),
    "PalletsAndPipes": (33.441, 37.062, 15.724, 21.078),
}
FOOTPRINT_TOL = 0.05     # acceptance: positions within ~5 cm of the model
MAZE_KEEPOUT = (24.68, 38.09, 30.17, 35.05)

COL_FLOOR = (0.72, 0.60, 0.40)
COL_OSB = (0.80, 0.68, 0.45)
COL_RAIL = (0.85, 0.70, 0.45)
COL_HINGE = (0.55, 0.40, 0.25)
COL_PINCH = (0.85, 0.20, 0.15)
COL_NEG = (0.90, 0.15, 0.15)
COL_GRAVEL = (0.50, 0.50, 0.48)
COL_KRAIL = (0.60, 0.45, 0.25)
COL_STEP = (0.78, 0.62, 0.38)
COL_RAMP = (0.75, 0.62, 0.40)
COL_DISK = (0.25, 0.25, 0.28)
COL_PANEL = (0.82, 0.18, 0.15)
COL_BOARD = (0.70, 0.55, 0.32)
COL_PIPE = (0.92, 0.92, 0.92)
COL_GANTRY = (0.62, 0.48, 0.30)

# ======================================================================================
# GEOMETRY  (pure python)
# ======================================================================================

C15 = math.cos(math.radians(TILT_DEG))
S15 = math.sin(math.radians(TILT_DEG))
T15 = math.tan(math.radians(TILT_DEG))


def _mm(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _mv(a, v):
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]


def _det(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _ry(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def _cols(x, y, z):
    return [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]


def _euler_xyz(r):
    """Degrees (rx, ry, rz) with r = Rz @ Ry @ Rx (USD rotateXYZ)."""
    ry = math.asin(max(-1.0, min(1.0, -r[2][0])))
    rx = math.atan2(r[2][1], r[2][2])
    rz = math.atan2(r[1][0], r[0][0])
    return tuple(round(math.degrees(a), 6) for a in (rx, ry, rz))


def _proper(r, flip_col=1):
    """Reflections (mirrored lanes) -> proper rotation by flipping one symmetric box axis."""
    if _det(r) < 0:
        r = [row[:] for row in r]
        for i in range(3):
            r[i][flip_col] = -r[i][flip_col]
    return r


class LaneFrame:
    """Lane-local (u, v, z) -> hall (x, y, z)."""

    def __init__(self, origin, axes):
        self.ox, self.oy = origin
        self.eu, self.ev = {"x": ((1.0, 0.0), (0.0, 1.0)), "yr": ((0.0, -1.0), (-1.0, 0.0))}[axes]
        self.m = _cols((self.eu[0], self.eu[1], 0.0), (self.ev[0], self.ev[1], 0.0), (0.0, 0.0, 1.0))
        self.mirror = _det(self.m) < 0

    def pt(self, u, v, z):
        return (self.ox + u * self.eu[0] + v * self.ev[0], self.oy + u * self.eu[1] + v * self.ev[1], z)

    def yaw(self, du):
        """Hall yaw [rad] of the lane-local direction (du, 0)."""
        return math.atan2(du * self.eu[1], du * self.eu[0])


class Floor:
    """A lane floor: s along u from the start-side top edge (along the slope if tilted), t
    across from v0, h normal to the top. dir 0 flat, +1 rising along u, -1 falling."""

    def __init__(self, lane, name, u0, length, v0, width, direction, z0):
        self.lane, self.name = lane, name
        self.u0, self.L, self.v0, self.W, self.d, self.z0 = u0, length, v0, width, direction, z0
        self.c, self.sn = (C15, S15) if direction else (1.0, 0.0)
        d = direction
        self.f = _cols((self.c, 0.0, d * self.sn), (0.0, 1.0, 0.0), (-d * self.sn, 0.0, self.c))
        self.r = _mm(lane.m, self.f)

    @property
    def flat(self):
        return self.d == 0

    def u_end(self):
        return self.u0 + self.L * self.c

    def z_at(self, s):
        return self.z0 + self.d * s * self.sn

    def local(self, s, t, h):
        return (self.u0 + s * self.c - self.d * h * self.sn, self.v0 + t, self.z_at(s) + h * self.c)

    def pt(self, s, t, h):
        return self.lane.pt(*self.local(s, t, h))

    def box(self, path, s0, s1, t0, t1, h0, h1, color, yaw=0.0):
        """Block given in floor coordinates (yaw about h, around the block centre)."""
        c = self.pt((s0 + s1) / 2, (t0 + t1) / 2, (h0 + h1) / 2)
        r = _proper(_mm(self.r, _rz(yaw)))
        return obox(path, c, (s1 - s0, t1 - t0, h1 - h0), _euler_xyz(r), color)

    def obox_at(self, path, s, t, h, size, rot_local, color):
        r = _proper(_mm(self.r, rot_local))
        return obox(path, self.pt(s, t, h), size, _euler_xyz(r), color)

    def prism(self, path, poly, h0, h1, color):
        """Closed prism over a CCW (s, t) polygon, from h0 to h1 (floor normal)."""
        n = len(poly)
        pts = [self.pt(s, t, h0) for s, t in poly] + [self.pt(s, t, h1) for s, t in poly]
        faces = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
        faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        return lane_mesh(self.lane, path, pts, faces, color)


def lane_mesh(lane, path, pts, faces, color):
    if lane.mirror:
        faces = [tuple(reversed(f)) for f in faces]
    return mesh(path, pts, faces, color)


def clip_poly(poly, a, b, c):
    """Keep the part of a convex polygon with a*x + b*y <= c (Sutherland-Hodgman)."""
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            k = fp / (fp - fq)
            out.append((p[0] + k * (q[0] - p[0]), p[1] + k * (q[1] - p[1])))
    return out


def diagonal_band(sq, kind, off0, off1, toward):
    """Footprint of a rail along one diagonal of the square sq=(s0, t0, side): the band
    off0 <= n.(p - p0) <= off1 around the diagonal, n pointing toward `toward`, clipped to
    the square ("/" joins (lo,lo)-(hi,hi), "\\" joins (lo,hi)-(hi,lo))."""
    s0, t0, a = sq
    p0, p1 = ((s0, t0), (s0 + a, t0 + a)) if kind == "/" else ((s0, t0 + a), (s0 + a, t0))
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ln = math.hypot(dx, dy)
    nx, ny = -dy / ln, dx / ln
    if nx * (toward[0] - p0[0]) + ny * (toward[1] - p0[1]) < 0:
        nx, ny = -nx, -ny
    poly = [(s0, t0), (s0 + a, t0), (s0 + a, t0 + a), (s0, t0 + a)]
    k0 = nx * p0[0] + ny * p0[1]
    poly = clip_poly(poly, -nx, -ny, -(k0 + off0))     # n.p >= k0 + off0
    poly = clip_poly(poly, nx, ny, k0 + off1)          # n.p <= k0 + off1
    return poly


def make_floors(lane, table):
    return {name: Floor(lane, name, *spec) for name, spec in table.items()}


# --------------------------------------------------------------------------------------
# lane frame: floors, hinge beams, railings, door
# --------------------------------------------------------------------------------------

def floor_solid(fl, path):
    """Flat: block from the hall floor to the top. Tilted: closed wedge under the top plane
    down to the hall floor (vertical end faces), so nothing can get under the slope."""
    lane = fl.lane
    if fl.flat:
        a = lane.pt(fl.u0, fl.v0, 0.0)
        b = lane.pt(fl.u0 + fl.L, fl.v0 + fl.W, fl.z0)
        return box(path, min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1]),
                   0.0, fl.z0, COL_FLOOR)
    ua, ub = fl.u0, fl.u_end()
    za, zb = fl.z0, fl.z_at(fl.L)
    if min(za, zb) < 0.0:            # low edge rests below the hall floor top: start at z = 0
        if za < zb:
            ua, za = ua + (-za) / T15, 0.0
        else:
            ub, zb = ub - (-zb) / T15, 0.0
    prof = [(ua, 0.0), (ub, 0.0), (ub, zb), (ua, za)]
    if za == 0.0:
        prof = [(ua, 0.0), (ub, 0.0), (ub, zb)]
    elif zb == 0.0:
        prof = [(ua, 0.0), (ub, 0.0), (ua, za)]
    n = len(prof)
    v0, v1 = fl.v0, fl.v0 + fl.W
    pts = [lane.pt(u, v0, z) for u, z in prof] + [lane.pt(u, v1, z) for u, z in prof]
    faces = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
    faces += [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)]
    return lane_mesh(lane, path, pts, faces, COL_FLOOR)


def railing_panel(fl, path, side, a0, a1, foot):
    """One railing panel along a floor side between along-coordinates a0..a1 (s for long
    sides, t for ends). foot = post foot h (floor frame)."""
    prims = []
    t_out = {"vlo": (-RAIL_T, 0.0), "vhi": (fl.W, fl.W + RAIL_T)}
    s_out = {"start": (-RAIL_T, 0.0), "far": (fl.L, fl.L + RAIL_T)}
    pieces = [("PostA", a0, a0 + RAIL_W, foot, foot + RAIL_H), ("PostB", a1 - RAIL_W, a1, foot, foot + RAIL_H)]
    pieces += [(f"Rail{k}", a0 + RAIL_W, a1 - RAIL_W, foot + lo, foot + hi) for k, (lo, hi) in enumerate(RAIL_BANDS)]
    for nm, b0, b1, h0, h1 in pieces:
        if side in t_out:
            t0, t1 = t_out[side]
            prims.append(fl.box(f"{path}/{nm}", b0, b1, t0, t1, h0, h1, COL_RAIL))
        else:
            s0, s1 = s_out[side]
            prims.append(fl.box(f"{path}/{nm}", s0, s1, b0, b1, h0, h1, COL_RAIL))
    return prims


def door_leaf(fl, path, foot):
    """The hinged corner railing of the start floor, standing open DOOR_YAW outward."""
    prims = []
    hs, ht = 0.0, fl.W + RAIL_T / 2.0
    ca, sa = math.cos(math.radians(DOOR_YAW)), math.sin(math.radians(DOOR_YAW))
    pieces = [("PostA", 0.0, RAIL_W, foot, foot + RAIL_H), ("PostB", PANEL - RAIL_W, PANEL, foot, foot + RAIL_H)]
    pieces += [(f"Rail{k}", RAIL_W, PANEL - RAIL_W, foot + lo, foot + hi) for k, (lo, hi) in enumerate(RAIL_BANDS)]
    for nm, b0, b1, h0, h1 in pieces:
        m = (b0 + b1) / 2.0
        prims.append(fl.obox_at(f"{path}/{nm}", hs + m * ca, ht + m * sa, (h0 + h1) / 2.0,
                                (b1 - b0, RAIL_T, h1 - h0), _rz(DOOR_YAW), COL_RAIL))
    return prims


def lane_railings(floors, rails, path, tilt_foot):
    prims = []
    for name, sides in rails.items():
        fl = floors[name]
        foot = -fl.z0 if fl.flat else tilt_foot
        for side in sides:
            if side == "door":
                prims += door_leaf(fl, f"{path}/{name}Door", foot)
                continue
            if side in ("vlo", "vhi"):
                n = int(round(fl.L / PANEL))
                spans = [(k * PANEL, (k + 1) * PANEL) for k in range(n)]
            else:
                n = int(round(fl.W / PANEL))
                w = (fl.W + 2 * RAIL_T) / n
                spans = [(-RAIL_T + k * w, -RAIL_T + (k + 1) * w) for k in range(n)]
            for k, (a0, a1) in enumerate(spans):
                prims += railing_panel(fl, f"{path}/{name}_{side}{k}", side, a0, a1, foot)
    return prims


# --------------------------------------------------------------------------------------
# add-ons: pinch points, negotiate brackets, gantry
# --------------------------------------------------------------------------------------

def pinch_point(fl, path, side, pos, h0):
    """V of two panels hanging on the railing `side`, apex PINCH_REACH inside the railing."""
    if side in ("vlo", "vhi"):
        face, inward = (0.0, 1.0) if side == "vlo" else (fl.W, -1.0)
        origin, al, inw = (pos, face), (1.0, 0.0), (0.0, inward)
    else:
        face, inward = (0.0, 1.0) if side == "start" else (fl.L, -1.0)
        origin, al, inw = (face, pos - fl.v0), (0.0, 1.0), (inward, 0.0)

    def at(a, i):
        return (origin[0] + a * al[0] + i * inw[0], origin[1] + a * al[1] + i * inw[1])

    r = PINCH_REACH
    length = r * math.sqrt(2.0)
    hc = h0 + PINCH_H / 2.0
    prims = []
    for k, sgn in (("A", -1.0), ("B", 1.0)):
        s, t = at(sgn * r / 2, r / 2)
        ds, dt = at(0.0, r)[0] - at(sgn * r, 0.0)[0], at(0.0, r)[1] - at(sgn * r, 0.0)[1]
        yaw = math.degrees(math.atan2(dt, ds))
        prims.append(fl.obox_at(f"{path}/Panel{k}", s, t, hc, (length, PINCH_T, PINCH_H), _rz(yaw), COL_PINCH))
    s, t = at(0.0, r)
    prims.append(fl.box(f"{path}/Spine", s - SPINE / 2, s + SPINE / 2, t - SPINE / 2, t + SPINE / 2,
                        h0, h0 + PINCH_H, COL_PINCH))
    hw, hb, ht = PINCH_HANGER
    for k, sgn in (("A", -1.0), ("B", 1.0)):
        s, t = at(sgn * r, 0.0)
        prims.append(fl.obox_at(f"{path}/Hanger{k}", s, t, h0 + (hb + ht) / 2, (hw, hw, ht - hb),
                                _rz(45.0), COL_PINCH))
    return prims


def negotiate(fl, path, end, post_v, bar_v, cap_dir, base_dz):
    """Post + arm + cap over the end railing + 45 deg bar hanging into the lane (flat floors)."""
    face, inward = (0.0, 1.0) if end == "Start" else (fl.L, -1.0)
    pu, pv, ph = NEG_POST
    tp = post_v - fl.v0
    foot = base_dz

    def span(a, b):
        return (min(face + inward * a, face + inward * b), max(face + inward * a, face + inward * b))

    s0, s1 = span(0.0, pu)
    prims = [fl.box(f"{path}/Post", s0, s1, tp - pv / 2, tp + pv / 2, foot, foot + ph, COL_NEG)]
    s0, s1 = span(-NEG_CAP[0], NEG_ARM[0] - NEG_CAP[0])
    prims.append(fl.box(f"{path}/Arm", s0, s1, tp - pv / 2, tp + pv / 2, foot + ph, foot + ph + NEG_ARM[2], COL_NEG))
    s0, s1 = span(-NEG_CAP[0], 0.0)
    c0 = tp + pv / 2 - NEG_CAP[1] if cap_dir < 0 else tp - pv / 2
    prims.append(fl.box(f"{path}/Cap", s0, s1, c0, c0 + NEG_CAP[1], foot + ph - NEG_CAP[2], foot + ph, COL_NEG))
    # bar descends inward: local x axis along the bar, pitched 45 deg (top end at the post)
    pitch = 45.0 if inward > 0 else -45.0
    prims.append(fl.obox_at(f"{path}/Bar", face + inward * NEG_BAR_U, bar_v - fl.v0, foot + NEG_BAR_H,
                            NEG_BAR, _ry(pitch), COL_NEG))
    return prims


def gantry(path, centre, axis, dz):
    """Rolling gantry belay; local (b, a, z) -> hall with a along the top beam."""
    cx, cy = centre

    def hall(b, a):
        return (cx + b, cy + a) if axis == "y" else (cx + a, cy + b)

    def blk(name, b0, b1, a0, a1, z0, z1):
        (x0, y0), (x1, y1) = hall(b0, a0), hall(b1, a1)
        return box(f"{path}/{name}", min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1), z0 + dz, z1 + dz, COL_GANTRY)

    def bar(name, plane, b, a, z, length, section, thick, ang):
        """Bar in the b-z plane (legs) or the a-z plane (braces), `ang` deg from the plane's
        horizontal axis (+b or +a) toward +z; section in-plane, thick out of plane."""
        x, y = hall(b, a)
        along_x = (plane == "b") == (axis == "y")      # the bar's horizontal axis is hall x
        if along_x:
            size, rot = (length, thick, section), (0.0, -ang, 0.0)
        else:
            size, rot = (thick, length, section), (ang, 0.0, 0.0)
        return obox(f"{path}/{name}", (x, y, z + dz), size, rot, COL_GANTRY)

    prims = []
    b0, b1, bz0, bz1 = GANTRY_BASE
    pw, pz0, pz1 = GANTRY_POST
    ll, lw, lb, lz = GANTRY_LEG
    for tag, sa in (("N", 1.0), ("S", -1.0)):
        a0, a1 = sa * GANTRY_SIDE_A - GANTRY_T / 2, sa * GANTRY_SIDE_A + GANTRY_T / 2
        prims.append(blk(f"Base{tag}", b0, b1, a0, a1, bz0, bz1))
        prims.append(blk(f"Caster{tag}0", b0, b0 + GANTRY_CASTER, a0, a1, 0.0, bz0))
        prims.append(blk(f"Caster{tag}1", b1 - GANTRY_CASTER, b1, a0, a1, 0.0, bz0))
        prims.append(blk(f"Post{tag}", -pw / 2, pw / 2, a0, a1, pz0, pz1))
        prims.append(bar(f"Leg{tag}0", "b", -lb, sa * GANTRY_SIDE_A, lz, ll, lw, GANTRY_T, 45.0))
        prims.append(bar(f"Leg{tag}1", "b", lb, sa * GANTRY_SIDE_A, lz, ll, lw, GANTRY_T, -45.0))
        bl, bw, bt, ba, bzc = GANTRY_BRACE
        prims.append(bar(f"Brace{tag}", "a", 0.0, sa * ba, bzc, bl, bw, bt, -sa * 45.0))
    tw, tl, tz0, tz1 = GANTRY_TOP
    prims.append(blk("TopBeam", -tw / 2, tw / 2, -tl / 2, tl / 2, tz0, tz1))
    return prims


# --------------------------------------------------------------------------------------
# terrains
# --------------------------------------------------------------------------------------

def _squares(fl, along):
    """1.22 m squares tiling the floor along its long side ('s' or 't')."""
    if along == "s":
        return [(k * PANEL, 0.0, PANEL) for k in range(int(round(fl.L / PANEL)))]
    return [(0.0, k * PANEL, PANEL) for k in range(int(round(fl.W / PANEL)))]


def terrain_gravel(floors, path, lane_index):
    rng = random.Random(GRAVEL_SEED + lane_index)
    prims = []
    for name, fl in floors.items():
        p = f"{path}/{name}"
        b = GRAVEL_BORDER_T
        prims.append(fl.box(f"{p}/Subfloor", 0.0, fl.L, 0.0, fl.W, 0.0, OSB_T, COL_OSB))
        top = GRAVEL_BORDER_TOP
        prims += [fl.box(f"{p}/BorderS0", 0.0, b, 0.0, fl.W, OSB_T, top, COL_KRAIL),
                  fl.box(f"{p}/BorderS1", fl.L - b, fl.L, 0.0, fl.W, OSB_T, top, COL_KRAIL),
                  fl.box(f"{p}/BorderT0", b, fl.L - b, 0.0, b, OSB_T, top, COL_KRAIL),
                  fl.box(f"{p}/BorderT1", b, fl.L - b, fl.W - b, fl.W, OSB_T, top, COL_KRAIL)]
        if not fl.flat:                       # X-rails on the sloped boxes only
            for k, sq in enumerate(_squares(fl, "s")):
                s0, t0, a = sq
                for kind, tag in (("/", "a"), ("\\", "b")):
                    band = diagonal_band(sq, kind, -b / 2, b / 2, (s0 + a, t0 + a / 2))
                    prims.append(fl.prism(f"{p}/XRail{k}{tag}", band, OSB_T, top, COL_KRAIL))
        prims.append(gravel_mesh(fl, f"{p}/Gravel", rng))
    return prims


def gravel_mesh(fl, path, rng):
    """Closed rough slab inside the border: seeded heights GRAVEL_TOP +- GRAVEL_RELIEF on a
    ~GRAVEL_GRID grid, walls down to the subfloor."""
    b = GRAVEL_BORDER_T
    s0, s1, t0, t1 = b, fl.L - b, b, fl.W - b
    ns = max(2, int(round((s1 - s0) / GRAVEL_GRID)))
    nt = max(2, int(round((t1 - t0) / GRAVEL_GRID)))
    pts, idx = [], {}
    for i in range(ns + 1):
        for j in range(nt + 1):
            edge = i in (0, ns) or j in (0, nt)
            h = GRAVEL_TOP + (0.0 if edge else rng.uniform(-GRAVEL_RELIEF, GRAVEL_RELIEF))
            idx[(i, j)] = len(pts)
            pts.append(fl.pt(s0 + (s1 - s0) * i / ns, t0 + (t1 - t0) * j / nt, h))
    faces = [(idx[(i, j)], idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)])
             for i in range(ns) for j in range(nt)]
    ring = ([(i, 0) for i in range(ns)] + [(ns, j) for j in range(nt)]
            + [(i, nt) for i in range(ns, 0, -1)] + [(0, j) for j in range(nt, 0, -1)])
    base = len(pts)
    for i, j in ring:
        pts.append(fl.pt(s0 + (s1 - s0) * i / ns, t0 + (t1 - t0) * j / nt, OSB_T))
    n = len(ring)
    for k in range(n):
        a, c = ring[k], ring[(k + 1) % n]
        faces.append((idx[c], idx[a], base + k, base + (k + 1) % n))
    faces.append(tuple(range(base + n - 1, base - 1, -1)))
    return lane_mesh(fl.lane, path, pts, faces, COL_GRAVEL)


def terrain_krails(floors, path):
    prims = []
    for name, fl in floors.items():
        p = f"{path}/{name}"
        along, kinds = KRAIL_PATTERN[name]
        prims.append(fl.box(f"{p}/Panel", 0.0, fl.L, 0.0, fl.W, 0.0, OSB_T, COL_OSB))
        h0 = OSB_T
        centre = (fl.L / 2, fl.W / 2)
        for k, (sq, kind) in enumerate(zip(_squares(fl, along), kinds)):
            s0, t0, a = sq
            # rails sit beside the diagonal, toward the floor centre along the long side
            toward = (centre[0], t0 + a / 2) if along == "s" else (s0 + a / 2, centre[1])
            poly = diagonal_band(sq, kind, 0.0, KRAIL_W, toward)
            prims.append(fl.prism(f"{p}/Rail{k}", poly, h0, KRAIL_TOP, COL_KRAIL))
    return prims


def _step_level(quad, i, j):
    return max(1, 3 - abs(i - j)) if quad == "d" else max(1, 3 - abs(i - (3 - j)))


def terrain_steps(floors, path):
    prims = []
    g = (STEP_PITCH - STEP_SIZE) / 2.0
    for name, fl in floors.items():
        p = f"{path}/{name}"
        along, quads = STEP_PATTERN[name]
        prims.append(fl.box(f"{p}/Base", 0.0, fl.L, 0.0, fl.W, 0.0, STEP_LEVELS[1], COL_OSB))
        for q, quad in enumerate(quads):
            for i in range(4):
                for j in range(4):
                    lvl = _step_level(quad, i, j)
                    if lvl == 1:
                        continue
                    # i runs along s, j along t inside the quad
                    si, tj = (q * 4 + i, j) if along == "s" else (i, q * 4 + j)
                    s0, t0 = si * STEP_PITCH + g, tj * STEP_PITCH + g
                    prims.append(fl.box(f"{p}/Step_{si}_{tj}", s0, s0 + STEP_SIZE, t0, t0 + STEP_SIZE,
                                        STEP_LEVELS[1], STEP_LEVELS[lvl], COL_STEP))
    return prims


def ramp_mesh(fl, path, sc, tc, up):
    """Wedge ramp centred at (sc, tc) rising along the floor-local unit direction up=(es, et)."""
    es, et = up
    xs, xt = -et, es                           # across direction
    a, w = RAMP_ALONG / 2, RAMP_ACROSS / 2
    base = RAMP_BASE
    corners = [(-a, -w), (a, -w), (a, w), (-a, w)]   # (along, across), CCW in (s, t)
    pts = []
    for along, across in corners:
        pts.append(fl.pt(sc + along * es + across * xs, tc + along * et + across * xt, base))
    for along, across in corners:
        h = base + RAMP_LOW + (along + a) * T15
        pts.append(fl.pt(sc + along * es + across * xs, tc + along * et + across * xt, h))
    # orientation of (es,et),(xs,xt) is CCW (xs,xt = 90 deg left of up) -> faces as in prism()
    faces = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return lane_mesh(fl.lane, path, pts, faces, COL_RAMP)


def terrain_ramps(floors, path):
    prims = []
    for name, fl in floors.items():
        p = f"{path}/{name}"
        prims.append(fl.box(f"{p}/Panel", 0.0, fl.L, 0.0, fl.W, 0.0, RAMP_BASE, COL_OSB))
        along = "s" if fl.L > fl.W else "t"
        for g, (s0, t0, a) in enumerate(_squares(fl, along)):
            gc = (s0 + a / 2, t0 + a / 2)
            for (qs, qt), up in sorted(RAMP_UP.items()):
                sc, tc = gc[0] + qs * RAMP_OFFSET, gc[1] + qt * RAMP_OFFSET
                tag = f"{g}{'N' if qs < 0 else 'F'}{'L' if qt < 0 else 'H'}"
                prims.append(ramp_mesh(fl, f"{p}/Ramp{tag}", sc, tc, up))
                # slip disk on the ramp top, axis = ramp normal
                n = (-up[0] * S15, -up[1] * S15, C15)
                x = (up[0] * C15, up[1] * C15, S15)
                y = (n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0])
                rot = _proper(_mm(fl.r, _cols(x, y, n)), flip_col=0)
                hc = RAMP_BASE + RAMP_LOW + RAMP_ALONG / 2 * T15
                c = fl.pt(sc + n[0] * DISK_T / 2, tc + n[1] * DISK_T / 2, hc + n[2] * DISK_T / 2)
                prims.append(cyl(f"{p}/Disk{tag}", c, DISK_R, DISK_T, COL_DISK, axis="Z", rot=_euler_xyz(rot)))
    return prims


def terrain_alley(floors, path):
    prims = []
    for k, (name, s, panels, post) in enumerate(ALLEY_DIVIDERS):
        fl = floors[name]
        p = f"{path}/Divider{k}"
        vlo, vhi = 0.0 - fl.v0, 2.440 - fl.v0       # full lane width (t coordinates)
        for j, sgn in enumerate((-1.0, 1.0)):
            sc = s + sgn * ALLEY_STRIP_GAP / 2
            prims.append(fl.box(f"{p}/Strip{j}", sc - ALLEY_STRIP / 2, sc + ALLEY_STRIP / 2,
                                vlo, vhi, 0.0, ALLEY_STRIP, COL_OSB))
        for j, (v0, v1) in enumerate(panels):
            ds = (j - 0.5) * ALLEY_PANEL_T
            prims.append(fl.box(f"{p}/Panel{j}", s + ds - ALLEY_PANEL_T / 2, s + ds + ALLEY_PANEL_T / 2,
                                v0 - fl.v0, v1 - fl.v0, ALLEY_PANEL_FOOT, ALLEY_PANEL_FOOT + ALLEY_PANEL_H, COL_PANEL))
        if post:
            ps, ph = ALLEY_POST
            prims.append(fl.box(f"{p}/Post", s - ps / 2, s + ps / 2, post[0] - fl.v0, post[1] - fl.v0,
                                0.0, ph, COL_OSB))
    return prims


def terrain_pallets(path):
    prims = []
    pitch = (BOARD_SPAN - BOARD_W) / (BOARD_N - 1)
    for k, ((x0, x1, y0, y1), z, layers) in enumerate(PALLET_STACKS):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for n, (bottom, top) in enumerate(layers):
            p = f"{path}/Stack{k}/Pallet{n}"
            zb = 0.089 if n == 0 else z      # lowest OSB rests on the floor top
            prims.append(box(f"{p}/Bottom", x0, x1, y0, y1, zb, z + PALLET_OSB, COL_OSB))
            zl = z + PALLET_OSB
            for li, d in enumerate((bottom, top)):
                for b in range(BOARD_N):
                    off = -BOARD_SPAN / 2 + BOARD_W / 2 + b * pitch
                    if d == "x":       # board runs along x
                        prims.append(box(f"{p}/L{li}B{b}", x0, x1, cy + off - BOARD_W / 2, cy + off + BOARD_W / 2,
                                         zl, zl + BOARD_T, COL_BOARD))
                    else:
                        prims.append(box(f"{p}/L{li}B{b}", cx + off - BOARD_W / 2, cx + off + BOARD_W / 2, y0, y1,
                                         zl, zl + BOARD_T, COL_BOARD))
                zl += BOARD_T
            z = zl
    for k, (axis, x, y, z) in enumerate(PIPES):
        for j in range(2):
            prims.append(cyl(f"{path}/Pipe{k}_{j}", (x, y, z + j * PIPE_STACK_DZ), PIPE_R, PIPE_L, COL_PIPE, axis=axis))
    return prims


# --------------------------------------------------------------------------------------
# lanes
# --------------------------------------------------------------------------------------

# layout: floors, railings, hinge beams, tilt-up legs?, railing post foot on tilted floors
LAYOUTS = {"opposing": (OPPOSING_FLOORS, OPPOSING_RAILS, OPPOSING_HINGES, True, -FLOOR_T),
           "alley": (ALLEY_FLOORS, ALLEY_RAILS, (), False, ALLEY_TILT_FOOT),
           "pallet": (PALLET_FLOORS, OPPOSING_RAILS, PALLET_HINGES, False, -FLOOR_T)}


def tilt_legs(fl, path):
    """Tilt-up leg assembly under the high end of a tilted floor: two 2x4 legs normal to the
    floor down to the hall floor, OSB panel across them on the outer face."""
    prims = []
    s0, s1 = TILT_LEG_S if fl.d < 0 else (fl.L - TILT_LEG_S[1], fl.L - TILT_LEG_S[0])
    hb = -fl.z_at((s0 + s1) / 2) / C15
    for k, (t0, t1) in enumerate(TILT_LEG_T):
        prims.append(fl.box(f"{path}/Leg{k}", s0, s1, t0, t1, hb, -FLOOR_T, COL_HINGE))
    p0, p1, pt = TILT_LEG_PANEL
    ps = (s0 - pt, s0) if fl.d < 0 else (s1, s1 + pt)
    prims.append(fl.box(f"{path}/Panel", ps[0], ps[1], TILT_LEG_T[0][0], TILT_LEG_T[1][1], p0, p1, COL_OSB))
    return prims


def build_lane(name, index):
    spec = LANES[name]
    lane = LaneFrame(spec["origin"], spec["axes"])
    table, rails, hinges, legs, tilt_foot = LAYOUTS[spec["layout"]]
    floors = make_floors(lane, table)
    path = f"{ROOT}/{name}"
    prims = [floor_solid(fl, f"{path}/Floors/{fn}") for fn, fl in floors.items()]
    for k, (u0, u1, v0, v1) in enumerate(hinges):
        a, b = lane.pt(u0, v0, 0.0), lane.pt(u1, v1, HINGE)
        prims.append(box(f"{path}/Floors/Hinge{k}", min(a[0], b[0]), max(a[0], b[0]),
                         min(a[1], b[1]), max(a[1], b[1]), 0.0, HINGE, COL_HINGE))
    if legs:
        for fn, fl in floors.items():
            if not fl.flat:
                prims += tilt_legs(fl, f"{path}/Floors/{fn}Legs")
    prims += lane_railings(floors, rails, f"{path}/Railings", tilt_foot)
    t = spec["terrain"]
    if t == "gravel":
        prims += terrain_gravel(floors, f"{path}/Terrain", index)
    elif t == "krails":
        prims += terrain_krails(floors, f"{path}/Terrain")
    elif t == "steps":
        prims += terrain_steps(floors, f"{path}/Terrain")
    elif t == "ramps":
        prims += terrain_ramps(floors, f"{path}/Terrain")
    elif t == "alley":
        prims += terrain_alley(floors, f"{path}/Terrain")
    elif t == "pallets":
        prims += terrain_pallets(f"{path}/Terrain")
    if spec["addons"]:
        dz = spec["add_dz"]
        for k, (fn, side, pos) in enumerate(PINCH_SITES):
            prims += pinch_point(floors[fn], f"{path}/Pinch{k}", side, pos, PINCH_H0 + dz)
        for fn, post_v, bar_v, cap_dir, base_dz in NEGOTIATE_SITES:
            prims += negotiate(floors[fn], f"{path}/Negotiate{fn}", fn, post_v, bar_v, cap_dir, base_dz + dz)
    if name in GANTRIES:
        centre, axis, dz = GANTRIES[name]
        prims += gantry(f"{path}/Gantry", centre, axis, dz)
    return prims, lane, floors


def end_zone_points(lane, floors):
    """Centres of the 1.22 m end-zone squares with the yaw that faces along the lane: start
    floor on the door side, far floor on the opposite side (the guide's blue / green zones).
    The alley has no flat far floor: its far zone is the top square of the rising floor."""
    st = floors["Start"]
    fa = floors.get("Far", floors.get("TiltA"))
    zones = []
    for fl, s, t, du in ((st, PANEL / 2, st.W - PANEL / 2, +1.0), (fa, fa.L - PANEL / 2, PANEL / 2, -1.0)):
        u, v, _ = fl.local(s, t, 0.0)
        x, y, _ = lane.pt(u, v, 0.0)
        zones.append((x, y, lane.yaw(du)))
    return zones


def build():
    """All six lanes. Returns (prims, info) in the hall frame under /World/Lanes.
    info["elements"][lane] = bbox [x0,x1,y0,y1], top_z, end_zones [[x, y, z, yaw]], notes;
    end-zone z is the highest ground-supported surface within END_ZONE_R of the centre."""
    prims, elements = [], {}
    for index, name in enumerate(LANES):
        lp, lane, floors = build_lane(name, index)
        prims += lp
        tris = [tri for p in lp for tri in prim_triangles(p)]
        ground = ground_triangles(lp)
        zones = [[round(x, 3), round(y, 3), round(surface_z(ground, x, y, END_ZONE_R), 3), round(yaw, 4)]
                 for x, y, yaw in end_zone_points(lane, floors)]
        elements[name] = {"bbox": list(LANE_BBOX[name]),
                          "top_z": round(max(v[2] for tri in tris for v in tri), 3),
                          "end_zones": zones, "notes": LANE_NOTES[name]}
    return prims, {"elements": elements}


END_ZONE_R = 0.25
GROUND_MAX_Z0 = 0.5      # prims starting higher (gantry beam, negotiate arm) are overhead


def ground_triangles(prims):
    """Triangles of the prims that stand on the hall floor region (lowest point < GROUND_MAX_Z0)."""
    out = []
    for p in prims:
        tris = prim_triangles(p)
        if tris and min(v[2] for tri in tris for v in tri) < GROUND_MAX_Z0:
            out += tris
    return out


LANE_NOTES = {
    "ShiftyGravel": "opposing 15 deg slopes; gravel boxes (static rough mesh ~0.057 m over floor top, "
                    "X-rails on slopes); 4 pinch points, 2 negotiate brackets; rolling gantry belay",
    "DiagonalKRails": "opposing 15 deg slopes; 10x10 cm diagonal K-rails (one layer); 4 pinch points, "
                      "2 negotiate brackets",
    "HalfCubicStepfields": "opposing 15 deg slopes; 0.297 m steps at +0.171/+0.324 m over a 0.025 m base "
                           "in diagonal ridges; 4 pinch points, 2 negotiate brackets",
    "PitchRollRamps": "opposing 15 deg slopes; 32 ramps 15 deg (peak 0.166 m) in clockwise pinwheels, "
                      "53 cm slip disks (static); 4 pinch points, 2 negotiate brackets",
    "CenterInAlleys": "2 flat floors (door end) + 2 floors rising 15 deg to the far end; 3 dividers "
                      "with 0.6 m doorway panels, openings 0.63 / 0.72 / 0.79 m alternating sides",
    "PalletsAndPipes": "4 flat floors; 16 grid pallets stacked 1 or 3 high (tops 0.189 / 0.364 m), "
                       "8 static PVC pipes on step edges; rolling gantry belay",
}


# ======================================================================================
# SURFACE QUERIES  (pure python: triangles of every prim kind, point heights)
# ======================================================================================

def _rx(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def _rot_xyz(rot):
    return _mm(_mm(_rz(rot[2]), _ry(rot[1])), _rx(rot[0]))


def prim_triangles(p):
    """Surface triangles ((x,y,z),(x,y,z),(x,y,z)) of a prim in the hall frame (cylinders as
    16-gons); same transforms as rrl_common.author_usd."""
    k = p["kind"]
    if k == "mesh":
        pts = p["points"]
        return [(pts[f[0]], pts[f[i]], pts[f[i + 1]]) for f in p["faces"] for i in range(1, len(f) - 1)]
    if k == "box":
        c = ((p["xmin"] + p["xmax"]) / 2, (p["ymin"] + p["ymax"]) / 2, (p["zmin"] + p["zmax"]) / 2)
        size = (p["xmax"] - p["xmin"], p["ymax"] - p["ymin"], p["zmax"] - p["zmin"])
        rot = _rz(0.0)
    elif k == "obox":
        c, size, rot = p["c"], p["size"], _rot_xyz(p["rot"])
    elif k == "cyl":
        n, r, h = 16, p["r"], p["h"]
        ax = {"X": _cols((0, 0, -1), (0, 1, 0), (1, 0, 0)), "Y": _cols((1, 0, 0), (0, 0, -1), (0, 1, 0)),
              "Z": _rz(0.0)}[p.get("axis", "Z")]
        rot = _mm(_rot_xyz(p.get("rot", (0.0, 0.0, 0.0))), ax)

        def w(v):
            q = _mv(rot, v)
            return (p["c"][0] + q[0], p["c"][1] + q[1], p["c"][2] + q[2])
        ring = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]
        lo = [w((x, y, -h / 2)) for x, y in ring]
        hi = [w((x, y, h / 2)) for x, y in ring]
        ctop, cbot = w((0.0, 0.0, h / 2)), w((0.0, 0.0, -h / 2))
        tris = []
        for i in range(n):
            j = (i + 1) % n
            tris += [(lo[i], lo[j], hi[j]), (lo[i], hi[j], hi[i]), (hi[i], hi[j], ctop), (lo[j], lo[i], cbot)]
        return tris
    else:
        return []
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                q = _mv(rot, (sx * size[0] / 2, sy * size[1] / 2, sz * size[2] / 2))
                pts.append((c[0] + q[0], c[1] + q[1], c[2] + q[2]))
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return [tri for a, b, cc, d in quads for tri in ((pts[a], pts[b], pts[cc]), (pts[a], pts[cc], pts[d]))]


def surface_z(tris, x, y, r):
    """Highest triangle surface over a 9x9 sample grid within radius r of (x, y); 0 = hall."""
    samples = [(x + i * r / 4, y + j * r / 4) for i in range(-4, 5) for j in range(-4, 5)
               if i * i + j * j <= 16]
    best = 0.0
    for a, b, c in tris:
        if (max(a[0], b[0], c[0]) < x - r or min(a[0], b[0], c[0]) > x + r
                or max(a[1], b[1], c[1]) < y - r or min(a[1], b[1], c[1]) > y + r):
            continue
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-12:
            continue
        for px, py in samples:
            l1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / det
            l2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / det
            l3 = 1.0 - l1 - l2
            if min(l1, l2, l3) >= -1e-9:
                best = max(best, l1 * a[2] + l2 * b[2] + l3 * c[2])
    return best


# ======================================================================================
# HEIGHT RASTER  (numpy; preview, checks, optional STL comparison)
# ======================================================================================

def raster_triangles(tris, x0, y0, nx, ny, res):
    """Max-height raster (NaN = empty) by dense barycentric sampling of every triangle."""
    import numpy as np
    hm = np.full(ny * nx, -np.inf)
    t = np.asarray(tris, dtype=float).reshape(-1, 3, 3)
    if len(t) == 0:
        return hm.reshape(ny, nx)
    e = np.max(np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2), axis=1)
    nn_all = np.ceil(e / (res * 0.5)).astype(int) + 1
    for nn in np.unique(nn_all):
        sel = t[nn_all == nn]
        ii, jj = np.meshgrid(np.arange(nn + 1), np.arange(nn + 1), indexing="ij")
        m = (ii + jj) <= nn
        a, b = ii[m] / nn, jj[m] / nn
        cc = 1 - a - b
        chunk = max(1, int(4e6 / len(a)))
        for s in range(0, len(sel), chunk):
            tt = sel[s:s + chunk]
            pts = (a[None, :, None] * tt[:, None, 0] + b[None, :, None] * tt[:, None, 1]
                   + cc[None, :, None] * tt[:, None, 2]).reshape(-1, 3)
            ix = np.floor((pts[:, 0] - x0) / res).astype(np.int64)
            iy = np.floor((pts[:, 1] - y0) / res).astype(np.int64)
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            li, z = iy[ok] * nx + ix[ok], pts[ok, 2]
            o = np.argsort(z, kind="stable")
            hm[li[o]] = np.maximum(hm[li[o]], z[o])
    hm[~np.isfinite(hm)] = np.nan
    return hm.reshape(ny, nx)


class HeightMap:
    """Top-surface raster of a plan (hall frame); ground_only skips overhead prims."""

    def __init__(self, prims, res=0.02, extent=(19.4, 37.6, 0.6, 21.4), ground_only=False):
        tris = ground_triangles(prims) if ground_only else [tri for p in prims for tri in prim_triangles(p)]
        self.x0, x1, self.y0, y1 = extent
        self.res = res
        self.nx, self.ny = int(round((x1 - self.x0) / res)), int(round((y1 - self.y0) / res))
        self.h = raster_triangles(tris, self.x0, self.y0, self.nx, self.ny, res)

    def max_near(self, x, y, r):
        """Highest cell whose centre lies within radius r of (x, y); 0 = hall floor."""
        import numpy as np
        yy, xx = np.mgrid[0:self.ny, 0:self.nx]
        cx, cy = self.x0 + (xx + 0.5) * self.res, self.y0 + (yy + 0.5) * self.res
        w = self.h[(cx - x) ** 2 + (cy - y) ** 2 <= r * r]
        return 0.0 if np.all(np.isnan(w)) else max(0.0, float(np.nanmax(w)))

    def median_box(self, x0, x1, y0, y1):
        import numpy as np
        w = self.h[int((y0 - self.y0) / self.res):int((y1 - self.y0) / self.res),
                   int((x0 - self.x0) / self.res):int((x1 - self.x0) / self.res)]
        return float(np.nanmedian(w))


def _near(p, x, y, r):
    (lo, hi) = prim_aabb(p)
    return lo[0] < x + r and hi[0] > x - r and lo[1] < y + r and hi[1] > y - r


def stl_heightmap(stl_path, extent, res):
    """Reference raster from the SketchUp STL (hall frame), same grid as HeightMap."""
    import numpy as np
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    tri = np.fromfile(os.path.expanduser(stl_path), dtype=dt, offset=84)["v"].astype(np.float64) * 0.0254
    tri[:, :, 0] -= 191.42
    tri[:, :, 1] -= 0.74
    tri[:, :, 2] -= 0.2889
    x0, x1, y0, y1 = extent
    mn, mx = tri.min(1), tri.max(1)
    keep = (mx[:, 0] > x0) & (mn[:, 0] < x1) & (mx[:, 1] > y0) & (mn[:, 1] < y1) & (mx[:, 2] > 0.003)
    nx, ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    return raster_triangles(tri[keep], x0, y0, nx, ny, res)


# ======================================================================================
# VALIDATION  (pxr + numpy)
# ======================================================================================

TEST_FLOOR = (19.0, 38.0, 0.4, 21.5, -0.10, 0.0)   # module-only USD: temporary flat floor
PREVIEW_EXTENT = (19.4, 37.6, 0.6, 21.4)

# Spot heights read from the SketchUp STL (median of a 3x3 cm window, gravel: area median)
# that the authored geometry must reproduce: (lane, label, x, y, z_stl) or area (x0,x1,y0,y1).
HEIGHT_TARGETS = (
    ("ShiftyGravel", "start gravel (area median)", (20.3, 20.8, 1.5, 2.4), 0.152),
    ("ShiftyGravel", "far gravel (area median)", (24.3, 25.1, 2.6, 3.6), 0.136),
    ("ShiftyGravel", "MidA border at high end", 23.8, 2.0, 0.947),
    ("ShiftyGravel", "MidB gravel on slope", 22.2, 3.0, 0.627),
    ("ShiftyGravel", "gantry top beam", 20.889, 2.4, 2.770),
    ("ShiftyGravel", "railing top", 20.15, 1.8, 0.914),
    ("DiagonalKRails", "start OSB", 26.3, 1.5, 0.102),
    ("DiagonalKRails", "start K-rail top", 26.3, 1.77, 0.203),
    ("DiagonalKRails", "far OSB", 30.3, 1.6, 0.097),
    ("DiagonalKRails", "MidA slope", 28.5, 1.95, 0.421),
    ("DiagonalKRails", "MidB high-end railing top", 27.6, 3.0, 1.521),
    ("DiagonalKRails", "MidB low end", 29.5, 3.0, 0.170),
    ("HalfCubicStepfields", "start step level 3", 31.894, 1.448, 0.413),
    ("HalfCubicStepfields", "start step level 2", 32.199, 1.448, 0.260),
    ("HalfCubicStepfields", "start step level 1", 32.808, 1.448, 0.114),
    ("HalfCubicStepfields", "far step level 1", 35.775, 1.403, 0.110),
    ("HalfCubicStepfields", "MidA step on slope", 34.0, 1.85, 0.358),
    ("PitchRollRamps", "north slip disk centre", 34.654, 9.159, 0.208),
    ("PitchRollRamps", "north ramp high edge", 34.95, 9.0, 0.279),
    ("PitchRollRamps", "south slip disk centre", 35.315, 4.689, 0.207),
    ("PitchRollRamps", "MidB level slip disk", 35.268, 7.711, 0.757),
    ("CenterInAlleys", "start floor", 35.0, 14.3, 0.101),
    ("CenterInAlleys", "slope middle", 35.3, 11.0, 0.402),
    ("CenterInAlleys", "slope high", 35.3, 10.5, 0.536),
    ("CenterInAlleys", "divider 0 panel top", 35.6, 13.74, 0.716),
    ("PalletsAndPipes", "1-pallet top board", 36.2, 16.1, 0.189),
    ("PalletsAndPipes", "3-pallet top board", 35.0, 16.1, 0.364),
    ("PalletsAndPipes", "start 3-pallet top board", 36.153, 20.0, 0.351),
    ("PalletsAndPipes", "pallet hole (bottom OSB)", 35.8, 16.0, 0.113),
    ("PalletsAndPipes", "upper pipe top", 35.0, 17.03, 0.377),
)
HEIGHT_TOL = 0.02


def prim_aabb(p):
    """Axis-aligned bounds as USD computes them (cylinders: transformed extent box)."""
    if p["kind"] == "cyl":
        r, h = p["r"], p["h"]
        ext = {"X": (h / 2, r, r), "Y": (r, h / 2, r), "Z": (r, r, h / 2)}[p.get("axis", "Z")]
        rot = _rot_xyz(p.get("rot", (0.0, 0.0, 0.0)))
        pts = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    q = _mv(rot, (sx * ext[0], sy * ext[1], sz * ext[2]))
                    pts.append((p["c"][0] + q[0], p["c"][1] + q[1], p["c"][2] + q[2]))
    else:
        pts = [v for tri in prim_triangles(p) for v in tri]
    return (tuple(min(v[i] for v in pts) for i in range(3)), tuple(max(v[i] for v in pts) for i in range(3)))


def validate_usd(out_path, prims, info, hm):
    checks = []

    def check(name, ok, detail=""):
        checks.append(bool(ok))
        print(f"  {'OK  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")

    print(f"VALIDATION {out_path}")
    lane_prims = [p for p in prims if p["path"].startswith(ROOT + "/")]
    basic_checks(out_path, prims, check)
    boxes = world_bboxes(out_path)

    bad = [p["path"] for p in lane_prims if p["path"].split("/")[3] not in LANES]
    check("paths", not bad and len(lane_prims) == len(prims) - 1,
          f"{len(lane_prims)} prims under {ROOT}/<lane>/" + (f", stray {bad[:3]}" if bad else ""))
    counts = {name: sum(1 for p in lane_prims if p["path"].split("/")[3] == name) for name in LANES}
    check("prim count", len(lane_prims) < 2000, ", ".join(f"{k} {v}" for k, v in counts.items()))

    worst = max((max(abs(a - b) for a, b in zip(boxes[p["path"]][0] + boxes[p["path"]][1],
                                                   prim_aabb(p)[0] + prim_aabb(p)[1])), p["path"])
                for p in lane_prims)
    check("transforms", worst[0] < 1e-3, f"USD bounds vs plan geometry, worst {worst[0]:.2e} m ({worst[1]})")

    tol = FOOTPRINT_TOL
    for name, (x0, x1, y0, y1) in LANE_BBOX.items():
        mine = [boxes[p["path"]] for p in lane_prims if p["path"].split("/")[3] == name]
        lo = [min(b[0][i] for b in mine) for i in range(3)]
        hi = [max(b[1][i] for b in mine) for i in range(3)]
        ok = lo[0] >= x0 - tol and hi[0] <= x1 + tol and lo[1] >= y0 - tol and hi[1] <= y1 + tol and lo[2] > -0.06
        check(f"footprint {name}", ok, f"x[{lo[0]:.2f},{hi[0]:.2f}] y[{lo[1]:.2f},{hi[1]:.2f}] z[{lo[2]:.2f},"
              f"{hi[2]:.2f}] vs model x[{x0},{x1}] y[{y0},{y1}] +-{tol}")
    kx0, kx1, ky0, ky1 = MAZE_KEEPOUT
    clash = [p for p, (mn, mx) in boxes.items() if p.startswith(ROOT) and mx[0] > kx0 and mn[0] < kx1
             and mx[1] > ky0 and mn[1] < ky1]
    check("maze keep-out", not clash, f"nothing in x[{kx0},{kx1}] y[{ky0},{ky1}]")

    errs = []
    for lane, label, *where, z_stl in HEIGHT_TARGETS:
        if len(where) == 1:
            z = hm.median_box(*where[0])
        else:
            x, y = where
            z = hm.median_box(x - 0.015, x + 0.015, y - 0.015, y + 0.015)
        errs.append(abs(z - z_stl))
        if abs(z - z_stl) > HEIGHT_TOL:
            check(f"height {lane} {label}", False, f"model {z:.3f} vs STL {z_stl:.3f}")
    check("heights vs STL spots", max(errs) <= HEIGHT_TOL,
          f"{len(errs)} spots, worst |dz| {max(errs):.3f} m (tol {HEIGHT_TOL})")

    zone_bad = []
    for name, e in info["elements"].items():
        x0, x1, y0, y1 = e["bbox"]
        lane_ground = [p for p in prims if p["path"].startswith(f"{ROOT}/{name}/")]
        for x, y, z, yaw in e["end_zones"]:
            local = HeightMap([p for p in lane_ground if _near(p, x, y, 0.4)], res=0.01,
                              extent=(x - 0.3, x + 0.3, y - 0.3, y + 0.3), ground_only=True)
            zr = local.max_near(x, y, END_ZONE_R)
            if not (x0 <= x <= x1 and y0 <= y <= y1) or abs(zr - z) > 0.02:
                zone_bad.append((name, x, y, z, round(zr, 3)))
    check("end zones", not zone_bad, "2 per lane, inside the footprint, z = ground surface (1 cm raster)"
          + (f" bad {zone_bad}" if zone_bad else ""))
    passed = all(checks)
    print(f"  RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


def compare_stl(hm, ref):
    """Per-lane |model - STL| statistics over each footprint (cells covered by both)."""
    import numpy as np
    print("STL COMPARISON (2 cm raster, cells where both have geometry)")
    for name, (x0, x1, y0, y1) in LANE_BBOX.items():
        sl = (slice(int((y0 - hm.y0) / hm.res), int((y1 - hm.y0) / hm.res)),
              slice(int((x0 - hm.x0) / hm.res), int((x1 - hm.x0) / hm.res)))
        d = np.abs(hm.h[sl] - ref[sl])
        d = d[np.isfinite(d)]
        print(f"  {name:20s} median {np.median(d):.3f}  p75 {np.percentile(d, 75):.3f}  "
              f"within 2 cm {np.mean(d <= 0.02) * 100:.1f}%")


def write_preview(path, hm, info, ref=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    panels = [("rrl2026_lanes: top surface height above hall floor [m]", hm.h, "turbo", 0.0, 1.2)]
    if ref is not None:
        panels += [("SketchUp STL", ref, "turbo", 0.0, 1.2),
                   ("model - STL [m]", np.nan_to_num(hm.h) - np.nan_to_num(ref), "RdBu_r", -0.1, 0.1)]
    x0, x1, y0, y1 = PREVIEW_EXTENT
    fig, axs = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 9.5), dpi=110, squeeze=False)
    for ax, (title, img, cmap, vmin, vmax) in zip(axs[0], panels):
        im = ax.imshow(img, origin="lower", extent=(x0, x1, y0, y1), cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        for name, e in info["elements"].items():
            bx0, bx1, by0, by1 = e["bbox"]
            if LANES[name]["axes"] == "x":      # south row: label below, east column: left
                ax.text((bx0 + bx1) / 2, by0 - 0.15, name, ha="center", va="top", fontsize=7,
                        bbox=dict(fc="white", alpha=0.7, lw=0))
            else:
                ax.text(bx0 - 0.15, (by0 + by1) / 2, name, ha="right", va="center", fontsize=7,
                        bbox=dict(fc="white", alpha=0.7, lw=0))
            for x, y, z, yaw in e["end_zones"]:
                ax.annotate("", xy=(x + 0.45 * math.cos(yaw), y + 0.45 * math.sin(yaw)), xytext=(x, y),
                            arrowprops=dict(arrowstyle="-|>", color="magenta", lw=1.5))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xticks(range(int(x0) + 1, int(x1) + 1))
        ax.set_yticks(range(int(y0) + 1, int(y1) + 1))
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("hall x [m] (east)", fontsize=8)
        ax.set_ylabel("hall y [m] (north)", fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.035)
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


# ======================================================================================
# MAIN
# ======================================================================================

def main():
    ap = argparse.ArgumentParser(description="Author the six RRL 2026 terrain lanes (module-only USD).")
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"USD path (default {DEFAULT_OUT})")
    ap.add_argument("--preview", metavar="PNG", help="write a top-down height render")
    ap.add_argument("--stl", metavar="STL", help="also compare against the SketchUp STL export")
    ap.add_argument("--print-plan", action="store_true", help="prim listing only (no pxr)")
    args = ap.parse_args()

    prims, info = build()
    for name, e in info["elements"].items():
        zones = "; ".join(f"({x:.2f},{y:.2f},{z:.3f}) yaw {math.degrees(yaw):.0f}" for x, y, z, yaw in e["end_zones"])
        print(f"{name:20s} top {e['top_z']:.3f} m  end zones {zones}")
    if args.print_plan:
        print_plan(prims, title="rrl2026_lanes: ")
        return 0

    simulation_app = None
    result = 0
    try:
        simulation_app = import_pxr_or_kit()
        x0, x1, y0, y1, z0, z1 = TEST_FLOOR
        staged = prims + [box("/World/TestFloor", x0, x1, y0, y1, z0, z1, (0.35, 0.35, 0.37))]
        author_usd(staged, args.out)
        hm = HeightMap(prims, res=0.02, extent=PREVIEW_EXTENT)
        ref = None
        if args.stl:
            ref = stl_heightmap(args.stl, PREVIEW_EXTENT, 0.02)
            compare_stl(hm, ref)
        if args.preview:
            write_preview(args.preview, hm, info, ref)
            print(f"preview -> {args.preview}")
        if not validate_usd(args.out, staged, info, hm):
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
