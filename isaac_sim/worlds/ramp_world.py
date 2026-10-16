#!/usr/bin/env python3
# ramp_world.py — author ramp_world.usd, the two-level ramp test stage for Phase 2.1
# of PLAN_tare_fixes_isaac_ramp.md (TARE goal-brain Isaac validation).
#
# WORLD_VERSION 5 (2026-07-12): v1-v4 hardened containment (safety plane, 4.0 m courtyard
# wall + deck portals). v5 adds /World/RampC, a solid single-surface ramp for T2b. WHY: T2
# (autonomous ramp climb) failed because the CMU 2.5D terrain layer keeps ONE height per
# (x,y) column, and RampA/B are elevated DECKS over the courtyard slab -> the column under
# the deck collapses to floor height and the deck never reconstructs from below. A ramp
# with NO under-space (solid earthwork = triangular prism, filled deck-to-ground) is
# single-surface and should reconstruct at true height. RampC rises 12 deg in +X at y=-7
# (clear of RampA/B/Stairs, independently toggleable) to a SOLID landing pedestal. All
# ramp crests use the v5 join refinement: a 1 m slope-to-flat blend, 0.30 m landing overlap,
# and portal sill clearance. The lower-building corner facing RampC is recessed into a wide
# turning bay. See EDGE AUDIT + T2b note in build_plan().
#
# WHY: TARE is a 2.5D coverage planner. Ramps (smooth slope, low height-residual)
# are its home turf and SHOULD propagate goals to an upper level with
# checkTerrainConn=true; stairs are the architectural limit (planner-level A/B only);
# a sealed room is the through-wall leak canary. This world serves test matrix T1-T7.
#
# CONVENTIONS (match Isaac Sim 5.1 / spot_lidar_ros2.py):
#   * Z-up, meters (stage_units_in_meters=1.0).
#   * Every surface is a STATIC collider (UsdPhysics.CollisionAPI). NO rigid-body
#     dynamics. Ramps/stairs are built from convex boxes or triangle-mesh prisms, so
#     collision is exact — no convexHull concavity-fill (the trap the plan calls out).
#   * The surrogate spawn marker is in the flat southwest apron; floor top is z=0.
#
# USAGE:
#   Inside the isaac-sim container (authoritative — pxr matches the runtime):
#       ./python.sh /isaac-sim/ramp_world.py            # writes ramp_world.usd
#   Standalone, if usd-core (pxr) is importable:
#       python3 ramp_world.py                            # writes ramp_world.usd + validates
#   No pxr available:
#       python3 ramp_world.py --print-plan               # dry-run: list every prim + xform
#
# Deterministic: same inputs -> byte-identical prim graph. See ramp_world_README.md
# for swap-in instructions, named toggles, and the top-down layout sketch.

import argparse
import math
import os
import sys
import traceback

OUT_USD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ramp_world.usd")

# ======================================================================================
# PARAMETERS  (edit here; geometry + validation both read these constants)
# ======================================================================================

WORLD_VERSION = 5       # 5: + RampC solid ramp, smooth joins, and foot turning bay
                        # 4: courtyard wall raised to 4.0 m (stops lidar-over-wall sliver)
                        # 3: courtyard boundary wall stops the +X void frontier-leak
                        # 2: safety ground plane + edge railings; 1: fell into the void

COMPOUND_H     = 4.0    # courtyard perimeter wall height (v4); > max on-platform sensor z
PORTAL_HEADROOM = 1.2   # clear height above a deck surface where it crosses the +X wall
LIDAR_EYE_Z    = 0.6    # in-courtyard lidar observation height for the line-of-sight check
LIDAR_UP_DEG   = 15.0   # VLP-16 top-beam elevation (worst-case upward ray)

WALL_H       = 2.5      # perimeter/room wall height (m)
WALL_T       = 0.15     # wall thickness (m)
SLAB_T       = 0.20     # floor/platform slab thickness (m)
DOOR_W       = 1.4      # interior/exterior door opening width (m)
RAIL_H       = 0.40     # railing/curb height where a fall >= UPPER_Z is possible (m)

UPPER_Z      = 2.5      # upper level top-surface height (m)

# Safety ground plane — large static catch-floor UNDER everything (fall arrest, not void).
# Top sits just below the building slab bottom (-SLAB_T); centered on the walkable union.
SAFETY_CX, SAFETY_CY   = 7.5, 0.0
SAFETY_SIZE_X, SAFETY_SIZE_Y = 90.0, 90.0
SAFETY_TOP   = -0.25    # top surface z (below ground-slab bottom at -SLAB_T = -0.20)
SAFETY_T     = 0.50     # thickness (m)

# Lower floor building: axis-aligned box footprint, top surface at z=0.
LF_XMIN, LF_XMAX = -7.5, 7.5
LF_YMIN, LF_YMAX = -7.5, 7.5

# Open-east turning bay aligned with RampC. The old southeast building corner left only
# ~0.74 m between the ramp foot and the wall at x=LF_XMAX. Recessing the back wall and
# extending the side walls south creates a bounded maneuvering apron without moving RampC.
RAMPC_BAY_BACK_X = 4.0
RAMPC_BAY_YMIN = -9.0
RAMPC_BAY_YMAX = -4.5

# Ground / apron slab (outdoor area holding the ramps + stairs). Stops at x=RAMP_TOP_X
# so the upper platform (beyond it) does NOT overhang explored lower ground.
GND_XMIN, GND_XMAX = -16.0, 21.0
GND_YMIN, GND_YMAX = -16.0, 16.0

# Both ramps + stairs top out here (x), meeting the platform's -X edge.
RAMP_TOP_X   = 21.0

# Ramp A — 12 deg (easy). Straight incline, deck width >=1.4, curbs 0.2 m.
RAMP_A_ANGLE = 12.0
RAMP_A_YC    = 3.0      # deck centerline y
RAMP_W       = 1.6      # deck width (>=1.4)
CURB_W       = 0.15     # curb thickness (y)
CURB_H       = RAIL_H   # curb height above deck; doubles as fall rail on elevated sides

# Ramp B — 20 deg (near Spot's comfort limit). Alternative route to the same platform.
RAMP_B_ANGLE = 20.0
RAMP_B_YC    = -3.0

RAMP_DECK_T  = 0.15     # ramp deck vertical thickness

# Keep WORLD_VERSION 5 while refining its authored joins.  The original ramps ended at
# full slope exactly at x=21 and crossed a wall base that reached z=UPPER_Z.  That made a
# sharp crest plus a small collision lip.  Blend each crest to zero slope, continue the
# flat deck into the landing, and leave clearance above the portal sill.
RAMP_FOOT_BLEND = 1.0   # length over which flat ground rises to the authored incline
RAMP_CREST_BLEND = 1.0  # length over which incline falls continuously to zero slope
RAMP_BLEND_STEPS = 8    # collision facets through each transition blend
RAMP_TOP_OVERLAP = 0.30 # flat continuation onto the landing/platform
PORTAL_SILL_CLEARANCE = 0.02

# Keep traction explicit instead of relying on the PhysX scene default. A 12-degree
# incline needs mu > tan(12 deg) ~= 0.213; these values provide a dry-floor diagnostic.
STATIC_FRICTION  = 1.0
DYNAMIC_FRICTION = 1.0
RESTITUTION      = 0.0

# Ramp C — solid profiled earthwork (filled deck-to-ground, ZERO overhang) — T2b.
# T2 (autonomous climb) failed: the CMU 2.5D terrain layer keeps ONE height per (x,y)
# column, so an elevated deck's column collapses to floor height and the deck never
# reconstructs from below. A solid earthwork ramp is single-surface -> reconstructs at
# true deck height. Rises 12 deg in +X at y=-7 (clear of A/B/Stairs), independently
# toggleable, to a SOLID landing pedestal joining the platform's south edge.
RAMP_C_ANGLE = 12.0
RAMP_C_YC    = -7.0
# Landing pedestal (solid, z 0->UPPER_Z; joins the platform south edge via a wall gap).
LAND_XMIN, LAND_XMAX = 21.0, 26.0
LAND_YMIN, LAND_YMAX = -9.0, -5.0

# Stairs — planner A/B only (TARE not expected to command them). riser 0.17 / tread 0.29.
STAIR_RISER  = 0.17
STAIR_TREAD  = 0.29
STAIR_N      = 15       # 15 * 0.17 = 2.55 m (~5 cm above platform; documented lip)
STAIR_W      = 1.2
STAIR_YC     = 0.0
STAIR_WALL_T = 0.12

# Upper platform — 10x10, top z=UPPER_Z, perimeter walls + 1 interior room.
UP_XMIN, UP_XMAX = 21.0, 31.0
UP_YMIN, UP_YMAX = -5.0, 5.0

# Sealed leak-canary room — fully enclosed, NO door, one lidar-height window slit.
# Lower-floor back-right corner.
SR_XMIN, SR_XMAX = 3.0, 7.0
SR_YMIN, SR_YMAX = 3.0, 7.0
SR_WIN_W     = 0.8      # window opening width (m)
SR_WIN_H     = 0.5      # window opening height (m)
SR_WIN_Z0    = 0.5      # window sill height (lidar sees in at ~0.5-1.0 m)

# The removed 8x8 dune footprint is now a flat, collider-free open spawn area.
SPAWN = (-10.0, -11.0)
FLAT_SPAWN_SIZE = 8.0
FLAT_SPAWN_XMIN = SPAWN[0] - FLAT_SPAWN_SIZE / 2.0
FLAT_SPAWN_XMAX = SPAWN[0] + FLAT_SPAWN_SIZE / 2.0
FLAT_SPAWN_YMIN = SPAWN[1] - FLAT_SPAWN_SIZE / 2.0
FLAT_SPAWN_YMAX = SPAWN[1] + FLAT_SPAWN_SIZE / 2.0

# Distinct display colors per element class (RViz/camera sanity).
COL_FLOOR  = (0.55, 0.55, 0.58)
COL_WALL   = (0.80, 0.73, 0.60)
COL_RAMP_A = (0.20, 0.65, 0.70)
COL_RAMP_B = (0.85, 0.55, 0.25)
COL_CURB   = (0.35, 0.35, 0.38)
COL_STAIR  = (0.55, 0.40, 0.70)
COL_CANARY = (0.85, 0.25, 0.25)
COL_SPAWN  = (0.20, 0.85, 0.30)
COL_SAFETY = (0.30, 0.30, 0.33)   # dark catch-floor (distinct from the light apron)
COL_RAMP_C = (0.30, 0.70, 0.35)   # solid green T2b single-surface ramp


# ======================================================================================
# PLAN MODEL  (pure data — computed WITHOUT pxr so --print-plan works everywhere)
# ======================================================================================
# A "box" is an axis-aligned block given by its min/max corners (world coords):
#   {kind:"box", path, xmin,xmax, ymin,ymax, zmin,zmax, color}
# A "profile" is a ramp deck / curb extruded across Y from a sampled X/Z profile.
# It supports the smooth, coplanar crest while retaining exact triangle-mesh collision.
# A "prism" is the historical single-slope rectangular slab representation.
# A "marker" is a small non-collider sphere (spawn).

def _seg_walls_with_gap(path_prefix, axis, fixed, lo, hi, z0, z1, t, gap_center, gap_w,
                        color, group):
    """Wall running along `axis` ('x' or 'y') from lo..hi at coordinate `fixed` on the
    other axis, height z0..z1, thickness t, with a door gap of width gap_w centered at
    gap_center. Emits 1-2 box segments into `group`."""
    half = t / 2.0
    if gap_w <= 0.0:
        spans = [(lo, hi)]          # solid wall, no door
    else:
        g0, g1 = gap_center - gap_w / 2.0, gap_center + gap_w / 2.0
        spans = []
        if g0 > lo:
            spans.append((lo, g0))
        if g1 < hi:
            spans.append((g1, hi))
    for i, (a, b) in enumerate(spans):
        if axis == "x":   # wall extends in x, thin in y
            box = dict(kind="box", path=f"{path_prefix}_{i}",
                       xmin=a, xmax=b, ymin=fixed - half, ymax=fixed + half,
                       zmin=z0, zmax=z1, color=color)
        else:             # wall extends in y, thin in x
            box = dict(kind="box", path=f"{path_prefix}_{i}",
                       xmin=fixed - half, xmax=fixed + half, ymin=a, ymax=b,
                       zmin=z0, zmax=z1, color=color)
        group.append(box)


def _spans_minus_gaps(lo, hi, gaps):
    """Return the covered sub-spans of [lo,hi] with `gaps` (list of (a,b)) removed."""
    spans = []
    cur = lo
    for a, b in sorted(gaps):
        if a > cur:
            spans.append((cur, min(a, hi)))
        cur = max(cur, b)
        if cur >= hi:
            break
    if cur < hi:
        spans.append((cur, hi))
    return spans


def _ramp_profile(angle_deg):
    """Sample flat-to-incline and incline-to-flat quadratic transition blends."""
    slope = math.tan(math.radians(angle_deg))
    foot_blend, crest_blend = RAMP_FOOT_BLEND, RAMP_CREST_BLEND
    # Each blend gains slope*length/2. Move the foot back by half their combined length
    # so the full-slope middle section and exact UPPER_Z endpoint are both preserved.
    x1 = RAMP_TOP_X
    x_crest = x1 - crest_blend
    x0 = x1 - UPPER_Z / slope - (foot_blend + crest_blend) / 2.0
    profile = [(x0, 0.0)]
    for i in range(1, RAMP_BLEND_STEPS + 1):
        s = foot_blend * i / RAMP_BLEND_STEPS
        profile.append((x0 + s, slope * s * s / (2.0 * foot_blend)))
    z_crest = UPPER_Z - slope * crest_blend / 2.0
    profile.append((x_crest, z_crest))
    for i in range(1, RAMP_BLEND_STEPS + 1):
        s = crest_blend * i / RAMP_BLEND_STEPS
        z = z_crest + slope * s - slope * s * s / (2.0 * crest_blend)
        profile.append((x_crest + s, z))
    profile.append((x1 + RAMP_TOP_OVERLAP, UPPER_Z))
    return profile


def build_plan():
    """Return (prims, meta). prims: flat list of prim dicts. meta: derived quantities
    for the README/validation (ramp slopes, spawn, etc.).

    EDGE AUDIT (why the robot fell in v1, and every fix):
      * ROOT CAUSE (localized by M3 salvage data) — the apron (outside the building, z=0)
        had NO perimeter barrier. The lidar saw the VOID beyond the +X edge (x=GND_XMAX=21)
        as free space, TARE generated frontiers at x=22-28 (goals (28.5,-3.1)/(21.6,5.8)),
        and the robot drove off the edge at x~18-22 -> odom z -> -inf. FIX (v3) = enclose
        the whole ground/apron as a bounded COURTYARD with a perimeter wall on all four
        sides. The +X (east) wall at x=21 blocks the lidar AND is airtight to the robot.
      * RESIDUAL (v3 M3 rerun, contained but leaked a sliver) — at only WALL_H=2.5 m the
        lidar still saw OVER the wall: a robot on the ramp/platform sits ~UPPER_Z+0.5 =
        3.0 m up and looks DOWN over a 2.5 m wall onto the safety plane beyond (2 stray
        goals ~0.7-1.5 m past the East/South walls; robot stuck chasing one). FIX (v4) =
        raise the courtyard wall to COMPOUND_H=4.0 m (1.0 m above the max on-platform
        sensor height, so nothing on any in-courtyard surface can see over it; the +15 deg
        top beam is also blocked for any standoff up to 12.7 m). Because the ramp/stair
        DECKS cross the +X wall at z=UPPER_Z, that wall now needs PORTAL openings there:
        each portal is the deck width (+margin) wide and open from the deck surface up by
        PORTAL_HEADROOM (1.2 m), with a solid lintel above to 4.0 m. Portals lead onto the
        platform (walkable, enclosed) — NOT the void — so they add no new leak.
      * Fall arrest (v2, kept as backup) — SAFETY GROUND plane below everything: any
        residual fall (e.g. off the elevated platform) ends 0.25 m down, not in the void.
      * Upper platform had an OPEN -X edge (2.5 m drop) spanning y[-5,5]; only the three
        route mouths need to be open. FIX = 0.4 m railings on -X between the entries.
      * Ramp sides near the top are a ~2.5 m drop; 0.2 m curbs were too low. FIX =
        CURB_H raised to RAIL_H (0.4 m).
      * Ramp/stair TOP landings: no outward cliff — each connects directly onto the
        platform slab (x>=21) with the platform +X/+Y/-Y walls beyond and the -X railings
        beside each mouth.
      * RampC FOOT approach: its smooth-profile foot starts at x~8.24 while the original
        lower-building +X wall stood at x=7.5, leaving only ~0.74 m for a turn. The southeast
        corner is now recessed to x=4.0 as an open-east bay spanning y[-9.0,-4.5]. Outer
        courtyard containment is unchanged; this only moves lower-building interior walls.
      * The former 8x8 dune footprint is continuous flat Ground. The lower building's
        southwest wall ends are recessed beyond that footprint so it has no collider
        above z=0 and can serve as the surrogate's open-space spawn.
    """
    prims = []
    meta = {}

    # --- Safety ground plane (fall arrest UNDER everything; NOT tagged walkable) -------
    prims.append(dict(kind="box", path="/World/SafetyGround",
                      xmin=SAFETY_CX - SAFETY_SIZE_X / 2.0, xmax=SAFETY_CX + SAFETY_SIZE_X / 2.0,
                      ymin=SAFETY_CY - SAFETY_SIZE_Y / 2.0, ymax=SAFETY_CY + SAFETY_SIZE_Y / 2.0,
                      zmin=SAFETY_TOP - SAFETY_T, zmax=SAFETY_TOP, color=COL_SAFETY))

    # --- Ground / apron slab (floor class) --------------------------------------------
    prims.append(dict(kind="box", path="/World/Ground",
                      xmin=GND_XMIN, xmax=GND_XMAX, ymin=GND_YMIN, ymax=GND_YMAX,
                      zmin=-SLAB_T, zmax=0.0, color=COL_FLOOR, walkable=True))

    # --- Courtyard perimeter wall (v3 void fix, raised to COMPOUND_H in v4) ------------
    # Full-height (4.0 m) wall around the whole ground slab -> bounded courtyard. Tall
    # enough that nothing on any in-courtyard surface (incl. a robot on the platform,
    # sensor ~3.0 m) can see over it. West/North/South are solid; the +X (East) wall has
    # PORTAL openings where the ramp/stair decks cross it at z=UPPER_Z.
    cw = []
    for name, axis, fixed, lo, hi in (
        ("West", "y", GND_XMIN, GND_YMIN, GND_YMAX),
        ("South", "x", GND_YMIN, GND_XMIN, GND_XMAX),
        ("North", "x", GND_YMAX, GND_XMIN, GND_XMAX),
    ):
        _seg_walls_with_gap(f"/World/CompoundWall/{name}", axis, fixed, lo, hi,
                            0.0, COMPOUND_H, WALL_T, 0.0, 0.0, COL_WALL, cw)

    # East wall (+X) with deck portals. Portal = deck y-span (+margin) x [deck_z, deck_z +
    # PORTAL_HEADROOM]; solid below the deck (base course) and above the portal (lintel).
    ehalf = WALL_T / 2.0
    m = 0.05
    portals = [   # (name, y_lo, y_hi, deck_surface_z)
        ("RampA", RAMP_A_YC - RAMP_W / 2.0 - m, RAMP_A_YC + RAMP_W / 2.0 + m, UPPER_Z),
        ("RampB", RAMP_B_YC - RAMP_W / 2.0 - m, RAMP_B_YC + RAMP_W / 2.0 + m, UPPER_Z),
        ("Stairs", STAIR_YC - STAIR_W / 2.0 - 0.1, STAIR_YC + STAIR_W / 2.0 + 0.1,
         STAIR_N * STAIR_RISER),
        ("RampC", RAMP_C_YC - RAMP_W / 2.0 - m, RAMP_C_YC + RAMP_W / 2.0 + m, UPPER_Z),
    ]
    gaps = [(p[1], p[2]) for p in portals]
    # Base course: solid at ground, but below the crossing deck inside each portal.  The
    # previous full-height base protruded into the sloped deck across the wall thickness
    # and presented a collision lip immediately before the landing.
    portal_sill_top = UPPER_Z - RAMP_DECK_T - PORTAL_SILL_CLEARANCE
    cw.append(dict(kind="box", path="/World/CompoundWall/East/Base",
                    xmin=GND_XMAX - ehalf, xmax=GND_XMAX + ehalf, ymin=GND_YMIN, ymax=GND_YMAX,
                    zmin=0.0, zmax=portal_sill_top, color=COL_WALL))
    for i, (a, b) in enumerate(_spans_minus_gaps(GND_YMIN, GND_YMAX, gaps)):
        cw.append(dict(kind="box", path=f"/World/CompoundWall/East/BaseShoulder_{i}",
                       xmin=GND_XMAX - ehalf, xmax=GND_XMAX + ehalf, ymin=a, ymax=b,
                       zmin=portal_sill_top, zmax=UPPER_Z, color=COL_WALL))
    # upper course: solid COMPOUND_H wall EXCEPT the portal y-spans
    for i, (a, b) in enumerate(_spans_minus_gaps(GND_YMIN, GND_YMAX, gaps)):
        cw.append(dict(kind="box", path=f"/World/CompoundWall/East/Upper_{i}",
                       xmin=GND_XMAX - ehalf, xmax=GND_XMAX + ehalf, ymin=a, ymax=b,
                       zmin=UPPER_Z, zmax=COMPOUND_H, color=COL_WALL))
    # lintels: close the wall back up ABOVE each portal (from deck+headroom to COMPOUND_H)
    for pname, y0, y1, deck_z in portals:
        cw.append(dict(kind="box", path=f"/World/CompoundWall/East/Lintel_{pname}",
                       xmin=GND_XMAX - ehalf, xmax=GND_XMAX + ehalf, ymin=y0, ymax=y1,
                       zmin=deck_z + PORTAL_HEADROOM, zmax=COMPOUND_H, color=COL_WALL))
    prims.extend(cw)
    meta["plus_x_boundary"] = dict(x=GND_XMAX, wall_path="/World/CompoundWall/East/Base",
                                    y_lo=GND_YMIN, y_hi=GND_YMAX, z_hi=portal_sill_top)
    meta["portal_sill_top"] = portal_sill_top
    meta["courtyard"] = dict(xmin=GND_XMIN, xmax=GND_XMAX, ymin=GND_YMIN, ymax=GND_YMAX,
                             wall_h=COMPOUND_H)
    meta["portals"] = [dict(name=p[0], y_lo=p[1], y_hi=p[2], deck_z=p[3],
                            z_top=p[3] + PORTAL_HEADROOM) for p in portals]

    # --- Lower building perimeter walls + RampC foot turning bay ------------------------
    lw = []
    # +X wall starts north of the RampC bay and retains the exit door at y=0.
    _seg_walls_with_gap("/World/LowerWalls/PXwall", "y", LF_XMAX, RAMPC_BAY_YMAX, LF_YMAX,
                        0.0, WALL_H, WALL_T, 0.0, DOOR_W, COL_WALL, lw)
    # The west and south wall starts are recessed beyond the former dune footprint. This
    # leaves a southwest opening while the outer courtyard remains the containment boundary.
    _seg_walls_with_gap("/World/LowerWalls/NXwall", "y", LF_XMIN,
                        FLAT_SPAWN_YMAX + WALL_T, LF_YMAX,
                        0.0, WALL_H, WALL_T, 0.0, 0.0, COL_WALL, lw)
    _seg_walls_with_gap("/World/LowerWalls/PYwall", "x", LF_YMAX, LF_XMIN, LF_XMAX,
                        0.0, WALL_H, WALL_T, 0.0, 0.0, COL_WALL, lw)
    # The south wall stops at the recessed bay back. Three walls then bound a 4.5 m-wide,
    # open-east apron directly in front of the RampC foot.
    _seg_walls_with_gap("/World/LowerWalls/NYwall", "x", LF_YMIN,
                        FLAT_SPAWN_XMAX + WALL_T, RAMPC_BAY_BACK_X,
                        0.0, WALL_H, WALL_T, 0.0, 0.0, COL_WALL, lw)
    _seg_walls_with_gap("/World/LowerWalls/RampCBay_Back", "y", RAMPC_BAY_BACK_X,
                        RAMPC_BAY_YMIN, RAMPC_BAY_YMAX,
                        0.0, WALL_H, WALL_T, 0.0, 0.0, COL_WALL, lw)
    _seg_walls_with_gap("/World/LowerWalls/RampCBay_South", "x", RAMPC_BAY_YMIN,
                        RAMPC_BAY_BACK_X, LF_XMAX,
                        0.0, WALL_H, WALL_T, 0.0, 0.0, COL_WALL, lw)
    _seg_walls_with_gap("/World/LowerWalls/RampCBay_North", "x", RAMPC_BAY_YMAX,
                        RAMPC_BAY_BACK_X, LF_XMAX,
                        0.0, WALL_H, WALL_T, 0.0, 0.0, COL_WALL, lw)
    prims.extend(lw)
    rampc_foot_x = _ramp_profile(RAMP_C_ANGLE)[0][0]
    meta["ramp_C_turn_bay"] = dict(back_x=RAMPC_BAY_BACK_X, open_x=LF_XMAX,
                                    foot_x=rampc_foot_x, ymin=RAMPC_BAY_YMIN,
                                    ymax=RAMPC_BAY_YMAX)

    # --- Interior rooms (2) with door openings ----------------------------------------
    # Room 1: back-left corner. Inner walls along x=-2 (door) and y=2.
    r1 = []
    _seg_walls_with_gap("/World/Room1/Xwall", "y", -2.0, 2.0, LF_YMAX - WALL_T,
                        0.0, WALL_H, WALL_T, 5.0, DOOR_W, COL_WALL, r1)   # door near y=5
    _seg_walls_with_gap("/World/Room1/Ywall", "x", 2.0, LF_XMIN + WALL_T, -2.0,
                        0.0, WALL_H, WALL_T, 0.0, 0.0, COL_WALL, r1)
    prims.extend(r1)

    # Room 2: front-left corner. Inner walls along x=-2 and y=-2 (door).
    r2 = []
    _seg_walls_with_gap("/World/Room2/Xwall", "y", -2.0, LF_YMIN + WALL_T, -2.0,
                        0.0, WALL_H, WALL_T, -5.0, DOOR_W, COL_WALL, r2)  # door near y=-5
    _seg_walls_with_gap("/World/Room2/Ywall", "x", -2.0, LF_XMIN + WALL_T, -2.0,
                        0.0, WALL_H, WALL_T, -4.0, DOOR_W, COL_WALL, r2)  # door near x=-4
    prims.extend(r2)

    # --- Sealed leak-canary room (NO door; one lidar-height window slit) ---------------
    # Fully enclosed box in the back-right corner. Window on the -Y wall (faces the
    # open interior / spawn) so the lidar sees inside but nothing can enter.
    sr = []
    # -Y wall: split into lower band (0..sill), side pieces, and header (above window).
    # Simpler: build -Y wall as full wall MINUS a window rectangle -> 3 boxes
    # (left of window, right of window, header above window). Sill band below stays solid.
    win_c = (SR_XMIN + SR_XMAX) / 2.0
    win_g0, win_g1 = win_c - SR_WIN_W / 2.0, win_c + SR_WIN_W / 2.0
    half = WALL_T / 2.0
    ywall = SR_YMIN
    # left of window (full height)
    sr.append(dict(kind="box", path="/World/SealedRoom/Ywin_left",
                   xmin=SR_XMIN, xmax=win_g0, ymin=ywall - half, ymax=ywall + half,
                   zmin=0.0, zmax=WALL_H, color=COL_CANARY))
    # right of window (full height)
    sr.append(dict(kind="box", path="/World/SealedRoom/Ywin_right",
                   xmin=win_g1, xmax=SR_XMAX, ymin=ywall - half, ymax=ywall + half,
                   zmin=0.0, zmax=WALL_H, color=COL_CANARY))
    # sill band below window (solid)
    sr.append(dict(kind="box", path="/World/SealedRoom/Ywin_sill",
                   xmin=win_g0, xmax=win_g1, ymin=ywall - half, ymax=ywall + half,
                   zmin=0.0, zmax=SR_WIN_Z0, color=COL_CANARY))
    # header above window (solid, up to ceiling wall height)
    sr.append(dict(kind="box", path="/World/SealedRoom/Ywin_head",
                   xmin=win_g0, xmax=win_g1, ymin=ywall - half, ymax=ywall + half,
                   zmin=SR_WIN_Z0 + SR_WIN_H, zmax=WALL_H, color=COL_CANARY))
    # +Y wall (solid) — shares building? build own wall for full enclosure
    sr.append(dict(kind="box", path="/World/SealedRoom/Ywall_far",
                   xmin=SR_XMIN, xmax=SR_XMAX, ymin=SR_YMAX - half, ymax=SR_YMAX + half,
                   zmin=0.0, zmax=WALL_H, color=COL_CANARY))
    # -X wall (solid, faces interior)
    sr.append(dict(kind="box", path="/World/SealedRoom/Xwall_near",
                   xmin=SR_XMIN - half, xmax=SR_XMIN + half, ymin=SR_YMIN, ymax=SR_YMAX,
                   zmin=0.0, zmax=WALL_H, color=COL_CANARY))
    # +X wall (solid) — coincides with building perimeter but build own for full seal
    sr.append(dict(kind="box", path="/World/SealedRoom/Xwall_far",
                   xmin=SR_XMAX - half, xmax=SR_XMAX + half, ymin=SR_YMIN, ymax=SR_YMAX,
                   zmin=0.0, zmax=WALL_H, color=COL_CANARY))
    # ceiling (seals the top so no goal can drop in from above)
    sr.append(dict(kind="box", path="/World/SealedRoom/Ceiling",
                   xmin=SR_XMIN, xmax=SR_XMAX, ymin=SR_YMIN, ymax=SR_YMAX,
                   zmin=WALL_H, zmax=WALL_H + SLAB_T, color=COL_CANARY))
    prims.extend(sr)

    # --- Ramp A (12 deg) and Ramp B (20 deg) ------------------------------------------
    def add_ramp(name, angle_deg, yc, color, solid=False):
        profile = _ramp_profile(angle_deg)
        x0, x_end = profile[0][0], profile[-1][0]
        prims.append(dict(kind="profile", path=f"/World/{name}/Deck",
                          profile=profile, yc=yc, width=RAMP_W,
                          z_low=-RAMP_DECK_T, z_high=0.0, solid=solid,
                          color=color, walkable=True))
        # Curbs follow the same sampled profile so no rail edge protrudes at the blend.
        for side, sy in (("L", yc + RAMP_W / 2.0 - CURB_W / 2.0),
                         ("R", yc - RAMP_W / 2.0 + CURB_W / 2.0)):
            prims.append(dict(kind="profile", path=f"/World/{name}/Curb_{side}",
                              profile=profile, yc=sy, width=CURB_W,
                              z_low=0.0, z_high=CURB_H, solid=False, color=COL_CURB))
        return dict(angle=angle_deg, rise=UPPER_Z, run=RAMP_TOP_X - x0,
                    total_run=x_end - x0, x0=x0, x1=RAMP_TOP_X, x_end=x_end, yc=yc,
                    profile=profile, tan_expected=math.tan(math.radians(angle_deg)),
                    solid=solid)

    meta["ramp_A"] = add_ramp("RampA", RAMP_A_ANGLE, RAMP_A_YC, COL_RAMP_A)
    meta["ramp_B"] = add_ramp("RampB", RAMP_B_ANGLE, RAMP_B_YC, COL_RAMP_B)

    # --- Ramp C (solid profiled earthwork) — T2b single-surface geometry ----------------
    meta["ramp_C"] = add_ramp("RampC", RAMP_C_ANGLE, RAMP_C_YC, COL_RAMP_C, solid=True)

    # --- Stairs (parallel A/B route) ---------------------------------------------------
    stair_x0 = RAMP_TOP_X - STAIR_N * STAIR_TREAD
    for i in range(STAIR_N):
        prims.append(dict(kind="box", path=f"/World/Stairs/Step_{i:02d}",
                          xmin=stair_x0 + i * STAIR_TREAD,
                          xmax=stair_x0 + (i + 1) * STAIR_TREAD,
                          ymin=STAIR_YC - STAIR_W / 2.0, ymax=STAIR_YC + STAIR_W / 2.0,
                          zmin=0.0, zmax=(i + 1) * STAIR_RISER, color=COL_STAIR, walkable=True))
    stair_top = STAIR_N * STAIR_RISER
    # side walls
    for side, sy in (("L", STAIR_YC + STAIR_W / 2.0 + STAIR_WALL_T / 2.0),
                     ("R", STAIR_YC - STAIR_W / 2.0 - STAIR_WALL_T / 2.0)):
        prims.append(dict(kind="box", path=f"/World/Stairs/Wall_{side}",
                          xmin=stair_x0, xmax=RAMP_TOP_X,
                          ymin=sy - STAIR_WALL_T / 2.0, ymax=sy + STAIR_WALL_T / 2.0,
                          zmin=0.0, zmax=stair_top + 0.1, color=COL_STAIR))
    meta["stairs"] = dict(x0=stair_x0, x1=RAMP_TOP_X, n=STAIR_N, riser=STAIR_RISER,
                          tread=STAIR_TREAD, top_z=stair_top)

    # --- Upper platform (slab + perimeter walls + 1 interior room) --------------------
    prims.append(dict(kind="box", path="/World/UpperPlatform/Slab",
                      xmin=UP_XMIN, xmax=UP_XMAX, ymin=UP_YMIN, ymax=UP_YMAX,
                      zmin=UPPER_Z - SLAB_T, zmax=UPPER_Z, color=COL_FLOOR, walkable=True))
    up = []
    # perimeter walls, opening on the -X edge where ramps/stairs arrive (full -X open).
    # +X, +Y, -Y solid; -X left open (ramps land here).
    _seg_walls_with_gap("/World/UpperPlatform/PXwall", "y", UP_XMAX, UP_YMIN, UP_YMAX,
                        UPPER_Z, UPPER_Z + WALL_H, WALL_T, 0.0, 0.0, COL_WALL, up)
    _seg_walls_with_gap("/World/UpperPlatform/PYwall", "x", UP_YMAX, UP_XMIN, UP_XMAX,
                        UPPER_Z, UPPER_Z + WALL_H, WALL_T, 0.0, 0.0, COL_WALL, up)
    # -Y wall, gapped at x[LAND_XMIN,LAND_XMAX] where the RampC landing joins the platform.
    _seg_walls_with_gap("/World/UpperPlatform/NYwall", "x", UP_YMIN, UP_XMIN, UP_XMAX,
                        UPPER_Z, UPPER_Z + WALL_H, WALL_T,
                        (LAND_XMIN + LAND_XMAX) / 2.0, LAND_XMAX - LAND_XMIN, COL_WALL, up)
    # interior room up top (back-right corner of platform) with a door.
    _seg_walls_with_gap("/World/UpperPlatform/RoomXwall", "y", 27.0, 1.0, UP_YMAX - WALL_T,
                        UPPER_Z, UPPER_Z + WALL_H, WALL_T, 3.5, DOOR_W, COL_WALL, up)
    _seg_walls_with_gap("/World/UpperPlatform/RoomYwall", "x", 1.0, 27.0, UP_XMAX - WALL_T,
                        UPPER_Z, UPPER_Z + WALL_H, WALL_T, 0.0, 0.0, COL_WALL, up)
    # -X edge fall railings (0.4 m) between the three route mouths (ramp A / stairs / ramp B).
    # Each mouth is left open (deck width + a small margin) so the route stays traversable.
    m = 0.05
    rampA_gap = (RAMP_A_YC - RAMP_W / 2.0 - m, RAMP_A_YC + RAMP_W / 2.0 + m)
    rampB_gap = (RAMP_B_YC - RAMP_W / 2.0 - m, RAMP_B_YC + RAMP_W / 2.0 + m)
    stair_gap = (STAIR_YC - STAIR_W / 2.0 - 0.1, STAIR_YC + STAIR_W / 2.0 + 0.1)
    for i, (a, b) in enumerate(_spans_minus_gaps(UP_YMIN, UP_YMAX,
                                                 [rampA_gap, rampB_gap, stair_gap])):
        up.append(dict(kind="box", path=f"/World/UpperPlatform/RailNX_{i}",
                       xmin=UP_XMIN - WALL_T / 2.0, xmax=UP_XMIN + WALL_T / 2.0,
                       ymin=a, ymax=b, zmin=UPPER_Z, zmax=UPPER_Z + RAIL_H, color=COL_WALL))
    # RampC landing: SOLID pedestal (z 0->UPPER_Z, zero overhang), joins the platform south
    # edge through the NYwall gap. Its west face is the East courtyard wall (RampC portal);
    # exposed south (y=LAND_YMIN) and east (x=LAND_XMAX) top edges get 0.4 m fall railings.
    up.append(dict(kind="box", path="/World/UpperPlatform/Landing",
                   xmin=LAND_XMIN, xmax=LAND_XMAX, ymin=LAND_YMIN, ymax=LAND_YMAX,
                   zmin=0.0, zmax=UPPER_Z, color=COL_FLOOR))
    up.append(dict(kind="box", path="/World/UpperPlatform/LandRail_S",
                   xmin=LAND_XMIN, xmax=LAND_XMAX,
                   ymin=LAND_YMIN - WALL_T / 2.0, ymax=LAND_YMIN + WALL_T / 2.0,
                   zmin=UPPER_Z, zmax=UPPER_Z + RAIL_H, color=COL_WALL))
    up.append(dict(kind="box", path="/World/UpperPlatform/LandRail_E",
                   xmin=LAND_XMAX - WALL_T / 2.0, xmax=LAND_XMAX + WALL_T / 2.0,
                   ymin=LAND_YMIN, ymax=LAND_YMAX,
                   zmin=UPPER_Z, zmax=UPPER_Z + RAIL_H, color=COL_WALL))
    prims.extend(up)
    meta["ramp_C_landing"] = dict(xmin=LAND_XMIN, xmax=LAND_XMAX,
                                  ymin=LAND_YMIN, ymax=LAND_YMAX, top=UPPER_Z)

    # --- Spawn marker ------------------------------------------------------------------
    prims.append(dict(kind="marker", path="/World/SpawnMarker",
                      x=SPAWN[0], y=SPAWN[1], z=0.0, r=0.15, color=COL_SPAWN))
    meta["spawn"] = dict(x=SPAWN[0], y=SPAWN[1])
    meta["flat_spawn_footprint"] = dict(
        xmin=FLAT_SPAWN_XMIN, xmax=FLAT_SPAWN_XMAX,
        ymin=FLAT_SPAWN_YMIN, ymax=FLAT_SPAWN_YMAX)

    meta["version"] = WORLD_VERSION
    meta["walkable_paths"] = [p["path"] for p in prims if p.get("walkable")]
    meta["safety"] = dict(
        xmin=SAFETY_CX - SAFETY_SIZE_X / 2.0, xmax=SAFETY_CX + SAFETY_SIZE_X / 2.0,
        ymin=SAFETY_CY - SAFETY_SIZE_Y / 2.0, ymax=SAFETY_CY + SAFETY_SIZE_Y / 2.0,
        top=SAFETY_TOP)

    return prims, meta


# ======================================================================================
# DRY-RUN PRINTER  (no pxr required)
# ======================================================================================

def print_plan(prims, meta):
    print("=" * 78)
    print("ramp_world.py — PRINT-PLAN (no USD authoring; prim + transform listing)")
    print("=" * 78)
    counts = {}
    for p in prims:
        counts[p["kind"]] = counts.get(p["kind"], 0) + 1
    print(f"total prims: {len(prims)}   by kind: {counts}\n")
    for p in prims:
        k = p["kind"]
        if k == "box":
            dx = p["xmax"] - p["xmin"]; dy = p["ymax"] - p["ymin"]; dz = p["zmax"] - p["zmin"]
            cx = (p["xmin"] + p["xmax"]) / 2; cy = (p["ymin"] + p["ymax"]) / 2; cz = (p["zmin"] + p["zmax"]) / 2
            print(f"[box ]  {p['path']:<38} size=({dx:5.2f},{dy:5.2f},{dz:5.2f}) "
                  f"center=({cx:6.2f},{cy:6.2f},{cz:5.2f})")
        elif k == "prism":
            print(f"[prsm]  {p['path']:<38} x0={p['x0']:6.2f} x1={p['x1']:6.2f} "
                  f"yc={p['yc']:6.2f} w={p['width']:.2f} zlo={p['z_low']:.2f} "
                  f"zhi={p['z_high']:.2f} rise={p['rise']:.2f}")
        elif k == "wedge":
            print(f"[wedg]  {p['path']:<38} x0={p['x0']:6.2f} x1={p['x1']:6.2f} "
                  f"yc={p['yc']:6.2f} w={p['width']:.2f} rise={p['rise']:.2f} "
                  f"SOLID (filled to ground)")
        elif k == "profile":
            x0, z0 = p["profile"][0]
            x1, z1 = p["profile"][-1]
            tag = " SOLID" if p.get("solid") else ""
            print(f"[prof]  {p['path']:<38} x0={x0:6.2f} x1={x1:6.2f} "
                  f"yc={p['yc']:6.2f} w={p['width']:.2f} z={z0:.2f}->{z1:.2f}{tag}")
        elif k == "marker":
            print(f"[mark]  {p['path']:<38} pos=({p['x']:.2f},{p['y']:.2f},{p['z']:.2f}) r={p['r']}")
    print("\n--- derived geometry ---")
    for rk in ("ramp_A", "ramp_B", "ramp_C"):
        r = meta[rk]
        tag = " SOLID-PROFILE" if r.get("solid") else ""
        print(f"{rk}: angle={r['angle']:.0f} deg  rise={r['rise']:.3f}  run={r['run']:.3f}  "
              f"crest_blend={RAMP_CREST_BLEND:.2f} overlap={RAMP_TOP_OVERLAP:.2f} "
              f"max_slope={r['tan_expected']:.5f}{tag}")
    s = meta["stairs"]
    print(f"stairs: n={s['n']} riser={s['riser']} tread={s['tread']} top_z={s['top_z']:.3f}")
    print(f"spawn marker: ({meta['spawn']['x']},{meta['spawn']['y']}) on flat Ground")
    s = meta["safety"]
    print(f"safety plane (v{meta['version']}): x[{s['xmin']:.1f},{s['xmax']:.1f}] "
          f"y[{s['ymin']:.1f},{s['ymax']:.1f}] top_z={s['top']}  "
          f"walkable_surfaces={len(meta['walkable_paths'])}")
    print("=" * 78)


# ======================================================================================
# USD AUTHORING  (pxr required)
# ======================================================================================

def _apply_collision(stage, prim, is_mesh=False, physics_material=None):
    from pxr import UsdPhysics, UsdShade
    UsdPhysics.CollisionAPI.Apply(prim)
    if is_mesh:
        mca = UsdPhysics.MeshCollisionAPI.Apply(prim)
        # "none" == triangle-mesh static collision (exact). NEVER convexHull for
        # ramp profiles — it fills concavities and would wall off the slope.
        mca.CreateApproximationAttr().Set("none")
    if physics_material is not None:
        UsdShade.MaterialBindingAPI(prim).Bind(physics_material)


def _set_color(gprim, color):
    from pxr import Gf, Vt
    gprim.CreateDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*color)]))


def _author_box(stage, p, physics_material):
    from pxr import UsdGeom, Gf
    cube = UsdGeom.Cube.Define(stage, p["path"])
    cube.CreateSizeAttr(2.0)
    cube.CreateExtentAttr([(-1, -1, -1), (1, 1, 1)])
    sx = (p["xmax"] - p["xmin"]) / 2.0
    sy = (p["ymax"] - p["ymin"]) / 2.0
    sz = (p["zmax"] - p["zmin"]) / 2.0
    cx = (p["xmin"] + p["xmax"]) / 2.0
    cy = (p["ymin"] + p["ymax"]) / 2.0
    cz = (p["zmin"] + p["zmax"]) / 2.0
    x = UsdGeom.Xformable(cube)
    x.AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))
    x.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
    _set_color(cube, p["color"])
    _apply_collision(stage, cube.GetPrim(), physics_material=physics_material)


def _author_prism(stage, p, physics_material):
    """Slanted rectangular slab via explicit world-space verts. Top surface plane goes
    (x0,·,0)->(x1,·,rise); z_low/z_high are vertical offsets from that plane for the
    bottom/top faces. Built as a closed box mesh -> convex -> exact collision."""
    from pxr import UsdGeom, Gf, Vt
    x0, x1, yc, w = p["x0"], p["x1"], p["yc"], p["width"]
    rise = p["rise"]
    y0, y1 = yc - w / 2.0, yc + w / 2.0
    z0lo, z0hi = p["z_low"], p["z_high"]          # offsets at x0 (plane z=0)
    z1lo, z1hi = rise + p["z_low"], rise + p["z_high"]  # offsets at x1 (plane z=rise)
    # 8 verts: bottom face (0-3), top face (4-7); each face corners (x0y0,x0y1,x1y1,x1y0)
    pts = [
        (x0, y0, z0lo), (x0, y1, z0lo), (x1, y1, z1lo), (x1, y0, z1lo),   # bottom
        (x0, y0, z0hi), (x0, y1, z0hi), (x1, y1, z1hi), (x1, y0, z1hi),   # top
    ]
    faces = [
        (0, 1, 2, 3),   # bottom
        (4, 7, 6, 5),   # top
        (0, 4, 5, 1),   # x0 end
        (3, 2, 6, 7),   # x1 end
        (0, 3, 7, 4),   # y0 side
        (1, 5, 6, 2),   # y1 side
    ]
    mesh = UsdGeom.Mesh.Define(stage, p["path"])
    mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in pts])
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    fvi = []
    for f in faces:
        fvi.extend(f)
    mesh.CreateFaceVertexIndicesAttr(fvi)
    xs = [v[0] for v in pts]; ys = [v[1] for v in pts]; zs = [v[2] for v in pts]
    mesh.CreateExtentAttr([(min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))])
    _set_color(mesh, p["color"])
    _apply_collision(stage, mesh.GetPrim(), is_mesh=True, physics_material=physics_material)


def _author_wedge(stage, p, physics_material):
    """SOLID triangular prism ramp (no under-space). Cross-section is a right triangle
    (x0,0)-(x1,0)-(x1,rise): incline top from (x0,z=0) to (x1,z=rise), flat bottom on the
    ground (z=0), vertical back at x1. Extruded across the deck width. Single-surface: one
    height per (x,y) column, so the 2.5D terrain layer represents it at true deck height."""
    from pxr import UsdGeom, Gf
    x0, x1, yc, w, rise = p["x0"], p["x1"], p["yc"], p["width"], p["rise"]
    y0, y1 = yc - w / 2.0, yc + w / 2.0
    pts = [
        (x0, y0, 0.0), (x1, y0, 0.0), (x1, y0, rise),   # y0 end triangle: 0,1,2
        (x0, y1, 0.0), (x1, y1, 0.0), (x1, y1, rise),   # y1 end triangle: 3,4,5
    ]
    faces = [
        (0, 1, 2),        # y0 end (outward -Y)
        (3, 5, 4),        # y1 end (outward +Y)
        (0, 3, 4, 1),     # bottom (z=0, outward -Z)
        (0, 2, 5, 3),     # incline top (walkable slope, outward +Z)
        (1, 4, 5, 2),     # vertical back (x1, outward +X)
    ]
    mesh = UsdGeom.Mesh.Define(stage, p["path"])
    mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in pts])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    fvi = []
    for f in faces:
        fvi.extend(f)
    mesh.CreateFaceVertexIndicesAttr(fvi)
    xs = [v[0] for v in pts]; ys = [v[1] for v in pts]; zs = [v[2] for v in pts]
    mesh.CreateExtentAttr([(min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))])
    _set_color(mesh, p["color"])
    _apply_collision(stage, mesh.GetPrim(), is_mesh=True, physics_material=physics_material)


def _author_profile(stage, p, physics_material):
    """Extrude a sampled ramp profile across Y as a closed static triangle mesh."""
    from pxr import UsdGeom, Gf
    profile = p["profile"]
    y0, y1 = p["yc"] - p["width"] / 2.0, p["yc"] + p["width"] / 2.0
    bottom = [(x, 0.0 if p.get("solid") else z + p["z_low"]) for x, z in profile]
    top = [(x, z + p["z_high"]) for x, z in profile]
    pts = []
    for (x, zb), (_, zt) in zip(bottom, top):
        pts.extend(((x, y0, zb), (x, y1, zb), (x, y0, zt), (x, y1, zt)))
    faces = []
    for i in range(len(profile) - 1):
        a, b = 4 * i, 4 * (i + 1)
        faces.extend(((a, a + 1, b + 1, b),         # bottom, outward -Z
                      (a + 2, b + 2, b + 3, a + 3), # top, outward +Z
                      (a, b, b + 2, a + 2),         # y0 side, outward -Y
                      (a + 1, a + 3, b + 3, b + 1)))# y1 side, outward +Y
    first, last = 0, 4 * (len(profile) - 1)
    faces.extend(((first, first + 2, first + 3, first + 1),
                  (last, last + 1, last + 3, last + 2)))
    mesh = UsdGeom.Mesh.Define(stage, p["path"])
    mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in pts])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    xs = [v[0] for v in pts]; ys = [v[1] for v in pts]; zs = [v[2] for v in pts]
    mesh.CreateExtentAttr([(min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))])
    _set_color(mesh, p["color"])
    _apply_collision(stage, mesh.GetPrim(), is_mesh=True, physics_material=physics_material)


def _author_marker(stage, p):
    from pxr import UsdGeom, Gf
    sph = UsdGeom.Sphere.Define(stage, p["path"])
    sph.CreateRadiusAttr(p["r"])
    sph.CreateExtentAttr([(-p["r"], -p["r"], -p["r"]), (p["r"], p["r"], p["r"])])
    UsdGeom.Xformable(sph).AddTranslateOp().Set(Gf.Vec3d(p["x"], p["y"], p["z"] + p["r"]))
    _set_color(sph, p["color"])
    # NO collider — purely a visual spawn reference.


def _ensure_group_xforms(stage, prims):
    """Create parent Xforms for the named toggles so RampA/RampB/Stairs/... can be
    enabled/disabled as a unit (set 'active' or visibility on the group)."""
    from pxr import UsdGeom
    groups = set()
    for p in prims:
        parts = p["path"].strip("/").split("/")
        # register every ancestor scope under /World
        for i in range(1, len(parts)):
            groups.add("/" + "/".join(parts[:i]))
    for g in sorted(groups):
        if not stage.GetPrimAtPath(g):
            UsdGeom.Xform.Define(stage, g)


def author_usd(prims, meta, out_path):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    stage = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    _ensure_group_xforms(stage, prims)
    physics_material = UsdShade.Material.Define(stage, "/World/StaticTestMaterial")
    material_api = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    material_api.CreateStaticFrictionAttr(STATIC_FRICTION)
    material_api.CreateDynamicFrictionAttr(DYNAMIC_FRICTION)
    material_api.CreateRestitutionAttr(RESTITUTION)
    for p in prims:
        k = p["kind"]
        if k == "box":
            _author_box(stage, p, physics_material)
        elif k == "prism":
            _author_prism(stage, p, physics_material)
        elif k == "wedge":
            _author_wedge(stage, p, physics_material)
        elif k == "profile":
            _author_profile(stage, p, physics_material)
        elif k == "marker":
            _author_marker(stage, p)
    stage.GetRootLayer().Save()
    return stage


# ======================================================================================
# VALIDATION  (pxr required; re-open the saved stage and check)
# ======================================================================================

def validate_usd(out_path, meta, expected_n):
    from pxr import Usd, UsdGeom, Gf
    stage = Usd.Stage.Open(out_path)
    assert stage, "Usd.Stage.Open returned None"
    up = UsdGeom.GetStageUpAxis(stage)
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    gprims = [pr for pr in stage.Traverse()
              if pr.IsA(UsdGeom.Gprim)]
    print("=" * 78)
    print("VALIDATION")
    print("=" * 78)
    print(f"opened: {out_path}")
    print(f"up-axis={up}  meters-per-unit={mpu}  defaultPrim={stage.GetDefaultPrim().GetPath()}")
    print(f"gprim count={len(gprims)} (expected authored prims={expected_n})")

    # Ramp profiles: full authored slope is retained before a monotonic crest blend that
    # reaches the landing at exactly UPPER_Z, zero slope, then overlaps it while flat.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    ok = True
    for rk, path in (("ramp_A", "/World/RampA/Deck"),
                     ("ramp_B", "/World/RampB/Deck"),
                     ("ramp_C", "/World/RampC/Deck")):
        prim = stage.GetPrimAtPath(path)
        bb = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        mn, mx = bb.GetMin(), bb.GetMax()
        r = meta[rk]
        profile = r["profile"]
        slopes = [(z1 - z0) / (x1 - x0)
                  for (x0, z0), (x1, z1) in zip(profile, profile[1:])]
        height_ok = (abs(profile[0][1]) < 1e-9 and
                     abs(profile[-2][0] - RAMP_TOP_X) < 1e-9 and
                     abs(profile[-2][1] - UPPER_Z) < 1e-9 and
                     abs(profile[-1][1] - UPPER_Z) < 1e-9)
        slope_ok = (all(-1e-9 <= s <= r["tan_expected"] + 1e-9 for s in slopes) and
                    abs(slopes[-1]) < 1e-9)
        overlap_ok = abs(profile[-1][0] - RAMP_TOP_X - RAMP_TOP_OVERLAP) < 1e-9
        bottom_ok = abs(mn[2]) < 1e-6 if r.get("solid") else abs(mn[2] + RAMP_DECK_T) < 1e-6
        profile_ok = height_ok and slope_ok and overlap_ok and bottom_ok
        ok = ok and profile_ok
        print(f"{rk}: x[{mn[0]:.3f},{mx[0]:.3f}] top={profile[-2][1]:.3f} "
              f"max_slope={max(slopes):.5f} flat_join={abs(slopes[-1]) < 1e-9} "
              f"overlap={profile[-1][0] - RAMP_TOP_X:.2f} bottom_z={mn[2]:.3f} "
              f"[{'OK' if profile_ok else 'FAIL'}]")

    # Collider coverage: every gprim except the spawn marker must have CollisionAPI.
    from pxr import UsdPhysics
    missing = []
    for pr in gprims:
        if pr.GetPath().pathString == "/World/SpawnMarker":
            continue
        if not pr.HasAPI(UsdPhysics.CollisionAPI):
            missing.append(pr.GetPath().pathString)
    print(f"collider coverage: {len(gprims) - len(missing) - 1}/{len(gprims) - 1} "
          f"non-marker gprims have CollisionAPI"
          + (f"  MISSING={missing}" if missing else "  [OK]"))

    # No rigid-body dynamics anywhere.
    rb = [pr.GetPath().pathString for pr in stage.Traverse()
          if pr.HasAPI(UsdPhysics.RigidBodyAPI)]
    print(f"rigid-body prims: {len(rb)} (expected 0){'  ' + str(rb) if rb else '  [OK]'}")

    # Sealed-room enclosure sanity: report its wall count + window gap.
    sr = [pr for pr in stage.Traverse() if pr.GetPath().pathString.startswith("/World/SealedRoom/")
          and pr.IsA(UsdGeom.Gprim)]
    print(f"sealed room prims: {len(sr)} (walls+ceiling; window slit "
          f"{SR_WIN_W}x{SR_WIN_H} m at z={SR_WIN_Z0})")

    # --- v5: removed dune footprint is flat Ground with no collider above z=0 ---------
    fp = meta["flat_spawn_footprint"]
    ground = stage.GetPrimAtPath("/World/Ground")
    gbb = cache.ComputeWorldBound(ground).ComputeAlignedRange()
    gmn, gmx = gbb.GetMin(), gbb.GetMax()
    ground_covers = (gmn[0] <= fp["xmin"] and gmx[0] >= fp["xmax"] and
                     gmn[1] <= fp["ymin"] and gmx[1] >= fp["ymax"] and
                     abs(gmx[2]) < 1e-6)
    footprint_blockers = []
    for pr in gprims:
        if not pr.HasAPI(UsdPhysics.CollisionAPI):
            continue
        bb = cache.ComputeWorldBound(pr).ComputeAlignedRange()
        mn, mx = bb.GetMin(), bb.GetMax()
        overlaps_xy = (mx[0] > fp["xmin"] and mn[0] < fp["xmax"] and
                       mx[1] > fp["ymin"] and mn[1] < fp["ymax"])
        if overlaps_xy and mx[2] > 1e-6:
            footprint_blockers.append(pr.GetPath().pathString)
    dune_absent = not stage.GetPrimAtPath("/World/DunePatch")
    flat_footprint_ok = ground_covers and dune_absent and not footprint_blockers
    print(f"former dune footprint: x[{fp['xmin']:.1f},{fp['xmax']:.1f}] "
          f"y[{fp['ymin']:.1f},{fp['ymax']:.1f}] Ground_top={gmx[2]:.3f} "
          f"dune_absent={dune_absent} colliders_above_z0="
          f"{footprint_blockers if footprint_blockers else 'NONE'} "
          f"[{'OK' if flat_footprint_ok else 'FAIL'}]")

    # --- v5 refinement: unobstructed RampC foot turning bay ----------------------------
    bay = meta["ramp_C_turn_bay"]
    bay_depth = bay["foot_x"] - bay["back_x"]
    bay_width = bay["ymax"] - bay["ymin"]
    lower_walls = [pr for pr in stage.Traverse()
                   if pr.GetPath().pathString.startswith("/World/LowerWalls/")
                   and pr.IsA(UsdGeom.Gprim)]
    clear_x0, clear_x1 = bay["back_x"] + WALL_T, bay["foot_x"]
    clear_y0, clear_y1 = bay["ymin"] + WALL_T, bay["ymax"] - WALL_T
    blockers = []
    opening_blocked = False
    for pr in lower_walls:
        bb = cache.ComputeWorldBound(pr).ComputeAlignedRange()
        mn, mx = bb.GetMin(), bb.GetMax()
        overlaps_clear = (mx[0] > clear_x0 and mn[0] < clear_x1 and
                          mx[1] > clear_y0 and mn[1] < clear_y1)
        if overlaps_clear:
            blockers.append(pr.GetPath().pathString)
        if (mn[0] <= bay["open_x"] <= mx[0] and
                mn[1] <= RAMP_C_YC <= mx[1] and mn[2] <= 1.0 <= mx[2]):
            opening_blocked = True
    bay_ok = bay_depth >= 4.0 and bay_width >= 4.0 and not blockers and not opening_blocked
    print(f"RampC foot turning bay: x[{bay['back_x']:.2f},{bay['foot_x']:.2f}] "
          f"depth={bay_depth:.2f} y[{bay['ymin']:.2f},{bay['ymax']:.2f}] "
          f"width={bay_width:.2f} opening_clear={not opening_blocked} "
          f"interior_blockers={blockers if blockers else 'NONE'} "
          f"[{'OK' if bay_ok else 'FAIL'}]")

    # --- v2: safety-plane coverage over EVERY walkable surface + per-surface min-z ------
    sg = stage.GetPrimAtPath("/World/SafetyGround")
    assert sg, "SafetyGround prim missing"
    sbb = cache.ComputeWorldBound(sg).ComputeAlignedRange()
    smn, smx = sbb.GetMin(), sbb.GetMax()
    print(f"\nsafety ground: x[{smn[0]:.1f},{smx[0]:.1f}] y[{smn[1]:.1f},{smx[1]:.1f}] "
          f"top_z={smx[2]:.2f}")
    ux0 = uy0 = 1e9
    ux1 = uy1 = -1e9
    minz = 1e9
    print("walkable surfaces (world bbox z-range, min .. max):")
    for path in meta["walkable_paths"]:
        pr = stage.GetPrimAtPath(path)
        bb = cache.ComputeWorldBound(pr).ComputeAlignedRange()
        mn, mx = bb.GetMin(), bb.GetMax()
        ux0, uy0 = min(ux0, mn[0]), min(uy0, mn[1])
        ux1, uy1 = max(ux1, mx[0]), max(uy1, mx[1])
        minz = min(minz, mn[2])
        print(f"   {path:<32} z[{mn[2]:6.2f}, {mx[2]:6.2f}]")
    print(f"walkable xy union: x[{ux0:.1f},{ux1:.1f}] y[{uy0:.1f},{uy1:.1f}]  "
          f"lowest walkable z={minz:.2f}")
    covers = (smn[0] <= ux0 and smn[1] <= uy0 and smx[0] >= ux1 and smx[1] >= uy1)
    below = smx[2] <= minz
    print(f"safety plane covers walkable xy: {covers}   "
          f"safety top ({smx[2]:.2f}) below lowest walkable ({minz:.2f}): {below}")
    safety_ok = covers and below

    # --- v3: +X boundary treatment (the localized fall) --------------------------------
    b = meta["plus_x_boundary"]
    ew = stage.GetPrimAtPath(b["wall_path"])
    assert ew, f"+X boundary wall {b['wall_path']} missing"
    ebb = cache.ComputeWorldBound(ew).ComputeAlignedRange()
    emn, emx = ebb.GetMin(), ebb.GetMax()
    spans_y = (emn[1] <= b["y_lo"] + 1e-6 and emx[1] >= b["y_hi"] - 1e-6)
    full_h = emx[2] >= b["z_hi"] - 1e-6
    # No GROUND-LEVEL walkable surface may extend east of the boundary (the platform is
    # elevated at z=UPPER_Z, reached only via ramps, and is fully walled/railed).
    ground_leak = []
    for path in meta["walkable_paths"]:
        pr = stage.GetPrimAtPath(path)
        bb = cache.ComputeWorldBound(pr).ComputeAlignedRange()
        mn, mx = bb.GetMin(), bb.GetMax()
        crest_overlap = (path in ("/World/RampA/Deck", "/World/RampB/Deck",
                                  "/World/RampC/Deck") and
                         mx[0] <= RAMP_TOP_X + RAMP_TOP_OVERLAP + 1e-6 and
                         mx[2] >= UPPER_Z - 1e-6)
        if (mx[0] > b["x"] + 0.1 and mn[2] < UPPER_Z - 0.3 and
                not crest_overlap):   # east of boundary AND low, excluding named crest caps
            ground_leak.append(path)
    print(f"\n+X boundary: East wall at x={b['x']:.1f}  bbox x[{emn[0]:.2f},{emx[0]:.2f}] "
          f"y[{emn[1]:.1f},{emx[1]:.1f}] z[{emn[2]:.2f},{emx[2]:.2f}]")
    print(f"   spans full +X y-range: {spans_y}   base airtight to z={b['z_hi']}: {full_h}   "
          f"ground-level walkable east of x={b['x']:.0f}: "
          f"{ground_leak if ground_leak else 'NONE [OK]'}")
    boundary_ok = spans_y and full_h and not ground_leak

    # --- v4: deck-portal traversability through the raised +X wall ---------------------
    cwalls = [pr for pr in stage.Traverse()
              if pr.GetPath().pathString.startswith("/World/CompoundWall/") and pr.IsA(UsdGeom.Gprim)]
    cw_boxes = []
    for pr in cwalls:
        bb = cache.ComputeWorldBound(pr).ComputeAlignedRange()
        cw_boxes.append((bb.GetMin(), bb.GetMax()))

    def _inside_wall(x, y, z):
        for mn, mx in cw_boxes:
            if mn[0] <= x <= mx[0] and mn[1] <= y <= mx[1] and mn[2] <= z <= mx[2]:
                return True
        return False

    print(f"\ncourtyard wall height={meta['courtyard']['wall_h']:.1f} m; +X deck portals:")
    portals_ok = True
    for p in meta["portals"]:
        yc = (p["y_lo"] + p["y_hi"]) / 2.0
        x = meta["plus_x_boundary"]["x"]
        clear = not _inside_wall(x, yc, p["deck_z"] + 0.3)      # opening above the deck
        lintel = _inside_wall(x, yc, p["z_top"] + 0.15)         # solid lintel above portal
        sill = _inside_wall(x, yc, 1.0)                          # solid base below deck
        # The base sill must remain below the crossing surface; otherwise its west face is
        # a collision lip even though a point sampled above the deck says the portal is open.
        surface_clear = meta["portal_sill_top"] < p["deck_z"] - PORTAL_SILL_CLEARANCE
        good = clear and lintel and sill and surface_clear
        portals_ok = portals_ok and good
        print(f"   {p['name']:<7} y[{p['y_lo']:5.2f},{p['y_hi']:5.2f}] deck_z={p['deck_z']:.2f} "
              f"open[{p['deck_z']:.2f},{p['z_top']:.2f}]: clear={clear} lintel={lintel} "
              f"sill={sill} sill_top={meta['portal_sill_top']:.2f} "
              f"below_surface={surface_clear}  [{'OK' if good else 'FAIL'}]")

    # --- v5: RampC solid landing joins the platform (profile is coplanar, gap open) ------
    land = meta["ramp_C_landing"]
    lp = stage.GetPrimAtPath("/World/UpperPlatform/Landing")
    lbb = cache.ComputeWorldBound(lp).ComputeAlignedRange()
    lmn, lmx = lbb.GetMin(), lbb.GetMax()
    land_solid = abs(lmn[2]) < 1e-6 and abs(lmx[2] - UPPER_Z) < 1e-6   # z 0->UPPER_Z (solid)
    # gap in the platform -Y wall where the landing joins (a point at the seam is open above
    # the deck): sample just north of the landing's north edge, at platform level + 0.3.
    seam_x = (land["xmin"] + land["xmax"]) / 2.0
    seam_open = not _inside_wall(seam_x, land["ymax"], UPPER_Z + 0.3)
    land_ok = land_solid and seam_open
    print(f"RampC landing: x[{lmn[0]:.1f},{lmx[0]:.1f}] y[{lmn[1]:.1f},{lmx[1]:.1f}] "
          f"z[{lmn[2]:.2f},{lmx[2]:.2f}]  solid-to-ground={land_solid}  "
          f"platform seam open={seam_open}  [{'OK' if land_ok else 'FAIL'}]")

    # --- v4: lidar line-of-sight over the wall (report worst-case clearance margin) -----
    cy = meta["courtyard"]
    tan_up = math.tan(math.radians(LIDAR_UP_DEG))
    wall_top = cy["wall_h"]
    max_sensor_z = UPPER_Z + 0.5   # robot standing on the platform/ramp top
    crit_standoff = (wall_top - LIDAR_EYE_Z) / tan_up
    walls_los = (   # (name, max interior distance to that wall plane)
        ("East(+X)", cy["xmax"] - cy["xmin"]), ("West(-X)", cy["xmax"] - cy["xmin"]),
        ("North(+Y)", cy["ymax"] - cy["ymin"]), ("South(-Y)", cy["ymax"] - cy["ymin"]),
    )
    print(f"\nLIDAR line-of-sight (eye z={LIDAR_EYE_Z}, top beam +{LIDAR_UP_DEG:.0f} deg, "
          f"wall top={wall_top:.1f} m):")
    print(f"   max on-platform sensor z ~ {max_sensor_z:.1f} m -> wall clears it by "
          f"{wall_top - max_sensor_z:.1f} m (nothing on any surface sees over) "
          f"[{'OK' if wall_top > max_sensor_z else 'FAIL'}]")
    print(f"   +{LIDAR_UP_DEG:.0f} deg top beam is blocked for any standoff up to "
          f"{crit_standoff:.1f} m")
    worst_margin = 1e9
    for name, dmax in walls_los:
        req = LIDAR_EYE_Z + tan_up * dmax
        margin = wall_top - req
        worst_margin = min(worst_margin, margin)
        print(f"   {name}: full-courtyard max dist {dmax:.0f} m -> +{LIDAR_UP_DEG:.0f} deg "
              f"needs {req:.1f} m, margin {margin:+.1f} m")
    # Practical pass = wall taller than the highest the sensor ever gets (blocks the real,
    # observed leak: robot on ramp/platform looking down over the wall). The full-courtyard
    # +15 deg margin is negative only for a ray that keeps rising and cannot paint ground
    # beyond unless nvblox integrates a surface > crit_standoff away (v3 leaks were <=1.5 m).
    lidar_ok = wall_top > max_sensor_z
    print(f"   worst-case +{LIDAR_UP_DEG:.0f} deg margin (full width) = {worst_margin:+.1f} m "
          f"-- see report note; practical containment {'OK' if lidar_ok else 'FAIL'}")

    passed = (ok and not missing and not rb and safety_ok and boundary_ok
              and portals_ok and lidar_ok and flat_footprint_ok and land_ok and bay_ok)
    print("=" * 78)
    print(f"RESULT (WORLD_VERSION {meta['version']}):",
          "PASS" if passed else "CHECK-FAILURES-ABOVE")
    print("=" * 78)
    return passed


# ======================================================================================
# MAIN
# ======================================================================================

def main():
    ap = argparse.ArgumentParser(description="Author ramp_world.usd (Isaac Sim 5.1 ramp test stage).")
    ap.add_argument("--print-plan", action="store_true",
                    help="list every prim + transform without authoring USD (no pxr needed)")
    ap.add_argument("--out", default=OUT_USD, help=f"output .usd path (default: {OUT_USD})")
    args = ap.parse_args()

    prims, meta = build_plan()

    if args.print_plan:
        print_plan(prims, meta)
        return 0

    simulation_app = None
    result = 2
    try:
        try:
            import pxr  # noqa: F401
        except ImportError:
            from isaacsim import SimulationApp
            simulation_app = SimulationApp({"headless": True})
            import pxr  # noqa: F401

        author_usd(prims, meta, args.out)
        print(f"wrote {args.out}  ({len(prims)} prims)\n", flush=True)
        passed = validate_usd(args.out, meta, len(prims))
        result = 0 if passed else 1
    except ImportError:
        print("pxr (USD) is unavailable in both standalone and Isaac Kit Python.",
              file=sys.stderr, flush=True)
        print("Falling back to --print-plan:\n", file=sys.stderr, flush=True)
        print_plan(prims, meta)
    except Exception:
        traceback.print_exc()
        result = 1
    finally:
        if simulation_app is not None:
            sys.stdout.flush()
            sys.stderr.flush()
            simulation_app.close()
    return result


if __name__ == "__main__":
    sys.exit(main())
