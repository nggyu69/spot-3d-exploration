#!/usr/bin/env python3
# dune_world.py — author dune_world.usd, a smooth wavy-dune locomotion test stage for
# judging a new Spot walking policy by GUI teleop (terrain_locomotion_2026-07-24).
#
# WORLD_VERSION 1 (2026-07-24): flat 24x24 m apron + an irregular field of smooth dune
# mounds covering roughly half of it, with flat corridors between patches so the driver
# can cross flat -> dune -> flat repeatedly.
#
# WHY ONE MESH: the terrain top is a SINGLE continuous triangle mesh sampled from an
# analytic height field, not a set of patch props dropped onto a floor. Consequences:
#   * C0/C1 by construction — dune vertices ARE flat-ground vertices, so a dune edge
#     cannot form a lip, a step, or a z-fighting overlap with the ground.
#   * Every dune is a raised-cosine bump with COMPACT support: w(r)=0.5*(1+cos(pi*r))
#     for r=dist/R in [0,1]. w(1)=0 AND dw/dr(1)=0, so each mound feathers to exactly
#     zero height and zero slope at its own border. That is the "smooth blend to flat"
#     requirement, satisfied analytically rather than tuned.
#   * Overlapping mounds are combined with a SOFT MAX (p-norm, SOFT_MAX_P), not a sum.
#     Summing stacked the gradients of neighbouring mounds, which drove the field to
#     22 deg and forced a 0.69x global amplitude rescale that flattened every crest to
#     0.21 m. Under a p-norm the merged crest stays at the taller mound's height and the
#     blend slope stays bounded by roughly the steepest single mound, so the field keeps
#     full 0.1-0.35 m relief AND merges into dune ridges instead of conical piles.
#   * Max local slope is measured off the authored triangles and, if it exceeds
#     TARGET_SLOPE_DEG, every amplitude is rescaled and the field rebuilt (heights are
#     linear in amplitude, so this converges in 1-2 passes).
#
# CONVENTIONS (match Isaac Sim 5.1 / spot_lidar_ros2.py / ramp_world.py):
#   * Z-up, meters (stage_units_in_meters=1.0).
#   * Every surface is a STATIC collider (UsdPhysics.CollisionAPI). NO rigid-body
#     dynamics. The terrain mesh uses MeshCollisionAPI approximation="none" (exact
#     triangle mesh) — NEVER convexHull, which would dome over the whole dune field.
#   * A "SpawnMarker" prim marks the flat spawn disc; spot_lidar_ros2.py finds it by
#     name and drops Spot 0.6 m above it. Flat floor top is z=0.
#
# USAGE:
#   Inside the isaac-sim container (authoritative — pxr matches the runtime):
#       ./python.sh /isaac-sim/dune_world.py          # writes dune_world.usd + validates
#   On the host (no pxr needed) — geometry metrics only, for fast iteration:
#       python3 dune_world.py --report
#   Layout summary without touching geometry:
#       python3 dune_world.py --print-plan
#
# Deterministic: SEED fixes the dune layout, so the same inputs give a byte-identical
# prim graph. See dune_world_report.md for verification numbers and launch env.

import argparse
import math
import os
import random
import sys

OUT_USD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dune_world.usd")

# ======================================================================================
# PARAMETERS  (edit here; geometry, validation and the report all read these constants)
# ======================================================================================

WORLD_VERSION = 1

SEED         = 20260724   # fixes cluster/dune placement; change for a new dune layout

EXTENT_HALF  = 13.0    # terrain slab half-size (26 x 26 m of authored surface)
USABLE_HALF  = 12.0    # advertised usable region (24 x 24 m)
DUNE_LIMIT   = 11.0    # no dune support crosses this -> >=1 m flat ring inside usable
GRID_N       = 220     # cells per axis; cell = 2*EXTENT_HALF/GRID_N = 0.118 m. Finer than
                       # needed for collision, but the seam step at a dune border falls
                       # with cell^2 and the render reads smoother at a grazing angle.
SLAB_T       = 0.20    # terrain slab thickness (m); bottom face at z=-SLAB_T

# Dune field shape limits.
DUNE_H_MIN   = 0.12    # design amplitude range (m). Spec asks for 0.10-0.35 crests;
DUNE_H_MAX   = 0.36    # the slope guard may scale these down slightly.
MAX_SLOPE_DEG    = 18.0   # hard ceiling from the spec (policy trains to ~23 deg)
TARGET_SLOPE_DEG = 16.0   # rebuild target, leaves margin under the ceiling
SLOPE_PASSES     = 6      # max amplitude-rescale iterations

# A bump of amplitude A and short semi-axis R has max slope A*pi/(2R). Inverting at
# TARGET_SLOPE_DEG gives the minimum R for a given A; AXIS_MIN floors it so the small
# mounds still have a >=1.5 m footprint instead of becoming pimples.
AXIS_MIN     = 0.85   # short semi-axis floor (m) -> 1.7 m minimum footprint
AXIS_MAX     = 2.00   # short semi-axis ceiling (m) -> 4.0 m footprint
ANISO_MAX    = 1.35   # long/short axis ratio; elongates mounds into dune ridges
SOFT_MAX_P   = 4.0    # p-norm exponent for merging overlapping mounds (see header)

# Patch (cluster) layout: dunes live inside cluster discs, so every cluster border is
# flat ground and the gaps between clusters are walkable flat corridors.
#
# LAYOUT: dune massifs everywhere, with flat CORRIDOR LANES carved through them. This is
# the inverse of the obvious approach and the third layout tried; the first two are worth
# recording because the failure was geometric, not a tuning miss:
#   1. Rejection-sampling (center, radius) patch discs on flat ground -> 10% dune coverage;
#      dart throwing packs discs at only ~60-70% of hex density.
#   2. Same, with radii assigned by round-robin growth -> 25%. Still short, and the reason
#      is a hard bound: ringing every patch of radius r with a corridor of width w caps
#      patch coverage at 0.9069*(r/(r+w/2))^2, and boundary + spawn keep-out losses take
#      another third of that. "Roughly half the area" is unreachable that way.
# Carving lanes instead inverts which side pays for the corridors: the flat ground is a
# few explicit lanes (cheap, and they double as driving routes out of the spawn plaza)
# while the dune field is everything else. Mounds are dart-thrown over the whole arena and
# rejected if their support would touch a lane or the spawn disc, so lane edges stay
# perfectly flat and every crossing is a clean flat -> dune -> flat transition.
LANE_W           = 2.4    # flat corridor width (m); Spot is ~0.5 m wide
N_RADIAL_LANES   = 3      # lanes through the spawn plaza, at jittered headings
N_CROSS_LANES    = 2      # extra lanes offset from the origin, for more crossings
DART_ATTEMPTS    = 24000  # per size pass; saturates the mound packing
DUNE_OVERLAP_MIN = 0.35   # min center separation as a fraction of (reach_i+reach_j): <1
                          # lets neighbours merge into wavy ridges, not isolated domes
# Mounds are placed largest-first in descending amplitude bands so the big dunes claim
# space and the small ones nestle into the gaps between them.
SIZE_BANDS       = ((0.27, 0.36), (0.20, 0.27), (0.14, 0.20), (0.10, 0.14))

# Spawn: flat disc at the world origin. Default spot_lidar_ros2.py spawn (0,0,0.8) and
# the SpawnMarker path both land here, so the world works with no env override.
SPAWN            = (0.0, 0.0)
SPAWN_FLAT_R     = 3.0    # flat radius (m); spec floor is 2.5
SPAWN_CLEAR      = 1.5    # extra flat corridor between the spawn disc and any cluster

# Boundary curb — a low wall on the flat rim so a teleop driver cannot walk off the
# slab into the void. Own Xform group (/World/Boundary) so it can be toggled off.
CURB_H       = 0.40
CURB_T       = 0.20
CURB_AT      = 12.6      # curb centerline (m from origin), outside USABLE_HALF

STATIC_FRICTION  = 1.0
DYNAMIC_FRICTION = 1.0
RESTITUTION      = 0.0

# Colors. The terrain carries a per-vertex displayColor ramp: gray floor -> sand, which
# makes patch borders legible in the GUI while the GEOMETRY blend stays smooth. Full
# sand is reached by COLOR_FULL_Z, so even a 5 cm rise reads as dune.
COL_FLOOR     = (0.42, 0.44, 0.47)   # cool gray flat apron
COL_SAND_LOW  = (0.76, 0.66, 0.45)   # dune skirt
COL_SAND_HIGH = (0.92, 0.84, 0.64)   # sunlit crest
COLOR_FULL_Z  = 0.05
COL_CURB      = (0.35, 0.35, 0.38)
COL_SPAWN     = (0.20, 0.85, 0.30)
COL_SLAB_SIDE = (0.30, 0.30, 0.33)


# ======================================================================================
# HEIGHT FIELD
# ======================================================================================

class Dune(object):
    """One raised-cosine mound. a = long semi-axis, b = short semi-axis (slope-limiting),
    yaw = long-axis heading. Support is the ellipse (u/a)^2+(v/b)^2 <= 1."""

    __slots__ = ("cx", "cy", "amp", "a", "b", "yaw", "cluster")

    def __init__(self, cx, cy, amp, a, b, yaw, cluster):
        self.cx, self.cy, self.amp = cx, cy, amp
        self.a, self.b, self.yaw = a, b, yaw
        self.cluster = cluster

    @property
    def reach(self):
        return max(self.a, self.b)

    @property
    def design_slope_deg(self):
        return math.degrees(math.atan(self.amp * math.pi / (2.0 * self.b)))


def _axis_for(amp):
    """Shortest semi-axis that keeps a lone bump of this amplitude at/below target."""
    need = amp * math.pi / (2.0 * math.tan(math.radians(TARGET_SLOPE_DEG)))
    return max(AXIS_MIN, min(AXIS_MAX, need))


def plan_lanes(rng):
    """Flat corridor lanes as segments: N_RADIAL_LANES through the spawn plaza at jittered
    headings, plus N_CROSS_LANES offset from it. Returns (x0,y0,x1,y1) in world meters."""
    lanes = []
    reach = 2.0 * EXTENT_HALF
    for i in range(N_RADIAL_LANES):
        th = math.pi * i / N_RADIAL_LANES + rng.uniform(-0.22, 0.22)
        c, s = math.cos(th), math.sin(th)
        lanes.append((SPAWN[0] - reach * c, SPAWN[1] - reach * s,
                      SPAWN[0] + reach * c, SPAWN[1] + reach * s))
    for i in range(N_CROSS_LANES):
        th = rng.uniform(0.0, math.pi)
        c, s = math.cos(th), math.sin(th)
        off = rng.choice((-1.0, 1.0)) * rng.uniform(5.0, 8.5)
        px, py = -s * off, c * off       # offset perpendicular to the heading
        lanes.append((px - reach * c, py - reach * s, px + reach * c, py + reach * s))
    return lanes


def _dist_to_lane(x, y, lane):
    x0, y0, x1, y1 = lane
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 <= 0.0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / L2))
    return math.hypot(x - (x0 + t * dx), y - (y0 + t * dy))


def plan_dunes():
    """Dart-throw mounds over the whole arena, largest first, rejecting any mound whose
    support would touch a corridor lane or the spawn disc. Deterministic under SEED."""
    rng = random.Random(SEED)
    lanes = plan_lanes(rng)
    sx, sy = SPAWN
    half_lane = LANE_W / 2.0
    dunes = []
    for band, (lo, hi) in enumerate(SIZE_BANDS):
        for _ in range(DART_ATTEMPTS):
            amp = rng.uniform(lo, hi)
            b = _axis_for(amp)
            a = b * rng.uniform(1.0, ANISO_MAX)
            yaw = rng.uniform(0.0, math.pi)
            reach = max(a, b)
            lim = DUNE_LIMIT - reach
            if lim <= 0.0:
                continue
            cx, cy = rng.uniform(-lim, lim), rng.uniform(-lim, lim)
            # support must clear the spawn disc and every lane, so those stay dead flat
            if math.hypot(cx - sx, cy - sy) < SPAWN_FLAT_R + reach:
                continue
            if any(_dist_to_lane(cx, cy, ln) < half_lane + reach for ln in lanes):
                continue
            if any(math.hypot(cx - d.cx, cy - d.cy) < DUNE_OVERLAP_MIN * (reach + d.reach)
                   for d in dunes):
                continue
            dunes.append(Dune(cx, cy, amp, a, b, yaw, band))
    return lanes, dunes


def sample_field(dunes, n=GRID_N, half=EXTENT_HALF):
    """Accumulate the soft-max height field + its analytic gradient on an (n+1)^2 grid.

    Mounds combine as z = (sum w_i^p)^(1/p). Both that sum and the gradient numerator
    N = sum w_i^(p-1) * grad(w_i) are plain sums, so one windowed pass per dune suffices:
    afterwards z = S^(1/p) and grad(z) = N * z^(1-p). Each dune only touches the grid
    window under its own support, so this stays cheap in pure Python."""
    cell = 2.0 * half / n
    m = n + 1
    p = SOFT_MAX_P
    z = [0.0] * (m * m)
    gx = [0.0] * (m * m)
    gy = [0.0] * (m * m)
    for d in dunes:
        cs, sn = math.cos(d.yaw), math.sin(d.yaw)
        reach = d.reach
        i0 = max(0, int(math.floor((d.cx - reach + half) / cell)))
        i1 = min(n, int(math.ceil((d.cx + reach + half) / cell)))
        j0 = max(0, int(math.floor((d.cy - reach + half) / cell)))
        j1 = min(n, int(math.ceil((d.cy + reach + half) / cell)))
        aa, bb = d.a * d.a, d.b * d.b
        for i in range(i0, i1 + 1):
            x = -half + i * cell
            dx = x - d.cx
            base = i * m
            for j in range(j0, j1 + 1):
                y = -half + j * cell
                dy = y - d.cy
                u = dx * cs + dy * sn
                v = -dx * sn + dy * cs
                r2 = u * u / aa + v * v / bb
                if r2 >= 1.0:
                    continue
                r = math.sqrt(r2)
                k = base + j
                w = d.amp * 0.5 * (1.0 + math.cos(math.pi * r))
                if w <= 0.0:
                    continue
                z[k] += w ** p
                if r > 1e-9:
                    wp = w ** (p - 1.0)
                    dwdr = -0.5 * math.pi * math.sin(math.pi * r) * d.amp
                    du = dwdr * u / (aa * r)
                    dv = dwdr * v / (bb * r)
                    gx[k] += wp * (du * cs - dv * sn)
                    gy[k] += wp * (du * sn + dv * cs)
    for k in range(m * m):
        if z[k] <= 0.0:
            continue
        h = z[k] ** (1.0 / p)
        z[k] = h
        f = h ** (1.0 - p)
        gx[k] *= f
        gy[k] *= f
    return z, gx, gy, cell, m


def field_at(dunes, x, y):
    """Analytic soft-max height at one point (for corridor-width probing)."""
    s = 0.0
    for d in dunes:
        dx, dy = x - d.cx, y - d.cy
        cs, sn = math.cos(d.yaw), math.sin(d.yaw)
        u = dx * cs + dy * sn
        v = -dx * sn + dy * cs
        r2 = u * u / (d.a * d.a) + v * v / (d.b * d.b)
        if r2 < 1.0:
            w = d.amp * 0.5 * (1.0 + math.cos(math.pi * math.sqrt(r2)))
            if w > 0.0:
                s += w ** SOFT_MAX_P
    return 0.0 if s <= 0.0 else s ** (1.0 / SOFT_MAX_P)


def build_terrain(verbose=False):
    """Sample the field, then rescale amplitudes until the measured triangle slope sits
    at/below TARGET_SLOPE_DEG. Returns (lanes, dunes, grid, scale, passes)."""
    lanes, dunes = plan_dunes()
    scale = 1.0
    for p in range(SLOPE_PASSES):
        z, gx, gy, cell, m = sample_field(dunes)
        tri_max = _max_tri_slope_deg(z, cell, m)
        if verbose:
            print("  pass %d: scale=%.4f  max triangle slope=%.2f deg" % (p, scale, tri_max))
        if tri_max <= TARGET_SLOPE_DEG or tri_max <= 1e-6:
            break
        f = math.tan(math.radians(TARGET_SLOPE_DEG)) / math.tan(math.radians(tri_max))
        f *= 0.995
        scale *= f
        for d in dunes:
            d.amp *= f
    return lanes, dunes, (z, gx, gy, cell, m), scale, p


def _max_tri_slope_deg(z, cell, m):
    """Max slope over the same triangles the collider will use (alternating diagonals)."""
    worst = 0.0
    inv = 1.0 / cell
    for i in range(m - 1):
        b0, b1 = i * m, (i + 1) * m
        for j in range(m - 1):
            z00, z10 = z[b0 + j], z[b1 + j]
            z01, z11 = z[b0 + j + 1], z[b1 + j + 1]
            if z00 == 0.0 and z10 == 0.0 and z01 == 0.0 and z11 == 0.0:
                continue
            if (i + j) % 2 == 0:
                tris = (((z10 - z00), (z01 - z00)), ((z11 - z01), (z11 - z10)))
            else:
                tris = (((z11 - z01), (z01 - z00)), ((z10 - z00), (z11 - z10)))
            for dzx, dzy in tris:
                g = math.hypot(dzx * inv, dzy * inv)
                if g > worst:
                    worst = g
    return math.degrees(math.atan(worst))


# ======================================================================================
# PLAN  (prim list; identical structure to ramp_world.py so the authoring loop matches)
# ======================================================================================

def build_plan(verbose=False):
    lanes, dunes, grid, scale, passes = build_terrain(verbose=verbose)
    z, gx, gy, cell, m = grid
    prims = [{"kind": "heightfield", "path": "/World/Terrain/DuneField",
              "z": z, "gx": gx, "gy": gy, "cell": cell, "m": m, "half": EXTENT_HALF,
              "slab_t": SLAB_T}]
    # boundary curb (4 walls on the flat rim)
    for name, xmin, xmax, ymin, ymax in (
            ("South", -CURB_AT - CURB_T, CURB_AT + CURB_T, -CURB_AT - CURB_T, -CURB_AT),
            ("North", -CURB_AT - CURB_T, CURB_AT + CURB_T, CURB_AT, CURB_AT + CURB_T),
            ("West", -CURB_AT - CURB_T, -CURB_AT, -CURB_AT, CURB_AT),
            ("East", CURB_AT, CURB_AT + CURB_T, -CURB_AT, CURB_AT)):
        prims.append({"kind": "box", "path": "/World/Boundary/Curb" + name,
                      "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
                      "zmin": 0.0, "zmax": CURB_H, "color": COL_CURB})
    prims.append({"kind": "marker", "path": "/World/SpawnMarker",
                  "x": SPAWN[0], "y": SPAWN[1], "z": 0.0, "r": 0.15, "color": COL_SPAWN})
    prims.append({"kind": "sun", "path": "/World/Lights/Sun"})
    meta = {"lanes": lanes, "dunes": dunes, "grid": grid,
            "amp_scale": scale, "slope_passes": passes}
    return prims, meta


def print_plan(prims, meta):
    dunes, lanes = meta["dunes"], meta["lanes"]
    z, gx, gy, cell, m = meta["grid"]
    print("=" * 78)
    print("dune_world PLAN (WORLD_VERSION %d, SEED %d)" % (WORLD_VERSION, SEED))
    print("=" * 78)
    print("slab           : %.1f x %.1f m, thickness %.2f m, grid %dx%d cells @ %.4f m"
          % (2 * EXTENT_HALF, 2 * EXTENT_HALF, SLAB_T, GRID_N, GRID_N, cell))
    print("usable         : %.1f x %.1f m; dune support confined to |x|,|y| <= %.1f m"
          % (2 * USABLE_HALF, 2 * USABLE_HALF, DUNE_LIMIT))
    print("amplitude scale: %.4f applied after %d slope pass(es)"
          % (meta["amp_scale"], meta["slope_passes"]))
    print("spawn          : (%.1f, %.1f) flat disc r=%.1f m (SpawnMarker prim)"
          % (SPAWN[0], SPAWN[1], SPAWN_FLAT_R))
    print("corridors      : %d flat lanes, %.1f m wide" % (len(lanes), LANE_W))
    for i, (x0, y0, x1, y1) in enumerate(lanes):
        print("  lane %d: heading %5.1f deg, passes (%6.2f,%6.2f)"
              % (i, math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0,
                 (x0 + x1) / 2.0, (y0 + y1) / 2.0))
    print("dunes          : %d  (size bands: %s)"
          % (len(dunes), ", ".join("%d@%.2f-%.2f" %
                                   (sum(1 for d in dunes if d.cluster == b), lo, hi)
                                   for b, (lo, hi) in enumerate(SIZE_BANDS))))
    for d in dunes:
        print("  (%6.2f,%6.2f) h=%.3f m  axes %.2f/%.2f m  footprint %.2f-%.2f m  "
              "yaw=%5.1f deg  lone-slope=%.1f deg"
              % (d.cx, d.cy, d.amp, d.a, d.b, 2 * d.b, 2 * d.a,
                 math.degrees(d.yaw), d.design_slope_deg))
    print("prims          : %d" % len(prims))
    for p in prims:
        print("  %-28s %s" % (p["kind"], p["path"]))


# ======================================================================================
# GEOMETRY REPORT  (pure python; the same math validate_usd() re-runs on the saved stage)
# ======================================================================================

def geometry_report(meta):
    z, gx, gy, cell, m = meta["grid"]
    dunes = meta["dunes"]
    half = EXTENT_HALF
    print("=" * 78)
    print("GEOMETRY REPORT")
    print("=" * 78)

    tri_max = _max_tri_slope_deg(z, cell, m)
    ana = max(math.hypot(gx[k], gy[k]) for k in range(len(z)))
    print("max local slope (authored triangles) : %.2f deg   [ceiling %.1f]"
          % (tri_max, MAX_SLOPE_DEG))
    print("max local slope (analytic field)     : %.2f deg"
          % math.degrees(math.atan(ana)))
    over = 0
    inv = 1.0 / cell
    for i in range(m - 1):
        for j in range(m - 1):
            g = math.hypot((z[(i + 1) * m + j] - z[i * m + j]) * inv,
                           (z[i * m + j + 1] - z[i * m + j]) * inv)
            if math.degrees(math.atan(g)) > MAX_SLOPE_DEG:
                over += 1
    print("cells over ceiling                   : %d / %d" % (over, (m - 1) ** 2))

    # Seam: the mesh is vertex-shared, so a dune edge cannot be a discontinuity. What CAN
    # be felt is the height of the first non-zero vertex reached when stepping off flat
    # ground; that is the effective step at a dune<->flat boundary.
    step = 0.0
    edge_slope = 0.0
    nb = 0
    for i in range(m):
        for j in range(m):
            k = i * m + j
            if z[k] <= 0.0:
                continue
            flat_adj = False
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < m and 0 <= jj < m and z[ii * m + jj] <= 0.0:
                    flat_adj = True
                    break
            if flat_adj:
                nb += 1
                if z[k] > step:
                    step = z[k]
                s = math.degrees(math.atan(math.hypot(gx[k], gy[k])))
                if s > edge_slope:
                    edge_slope = s
    print("dune<->flat boundary vertices        : %d" % nb)
    print("max seam step at a boundary          : %.4f m  [limit 0.0100]" % step)
    print("max slope at a boundary vertex       : %.2f deg" % edge_slope)
    print("topological seam (shared vertices)   : 0.0000 m by construction")

    heights = [v for v in z if v > 1e-9]
    usable = 0
    usable_dune = 0
    for i in range(m):
        x = -half + i * cell
        if abs(x) > USABLE_HALF:
            continue
        for j in range(m):
            if abs(-half + j * cell) > USABLE_HALF:
                continue
            usable += 1
            if z[i * m + j] > 1e-9:
                usable_dune += 1
    print("dune support (z>0) coverage          : %.1f %% of the %.0f x %.0f usable area"
          % (100.0 * usable_dune / usable, 2 * USABLE_HALF, 2 * USABLE_HALF))
    relief = sum(1 for i in range(m) for j in range(m)
                 if z[i * m + j] > 0.03
                 and abs(-half + i * cell) <= USABLE_HALF
                 and abs(-half + j * cell) <= USABLE_HALF)
    print("  of which above 3 cm of relief      : %.1f %% of usable"
          % (100.0 * relief / usable))
    if heights:
        print("dune height range                    : %.3f - %.3f m" % (min(heights), max(heights)))
        bins = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
        print("dune height histogram (vertices with z>0):")
        for lo, hi in zip(bins[:-1], bins[1:]):
            c = sum(1 for v in heights if lo <= v < hi)
            print("   %.2f - %.2f m : %6d  %s" % (lo, hi, c, "#" * int(60.0 * c / len(heights))))
    peaks = []
    for d in dunes:
        i = int(round((d.cx + half) / cell))
        j = int(round((d.cy + half) / cell))
        peaks.append(z[i * m + j])
    print("per-dune crest heights               : %.3f - %.3f m (n=%d)"
          % (min(peaks), max(peaks), len(peaks)))

    sx, sy = SPAWN
    worst_z = 0.0
    worst_s = 0.0
    for i in range(m):
        x = -half + i * cell
        if abs(x - sx) > SPAWN_FLAT_R:
            continue
        for j in range(m):
            y = -half + j * cell
            if math.hypot(x - sx, y - sy) > SPAWN_FLAT_R:
                continue
            k = i * m + j
            worst_z = max(worst_z, abs(z[k]))
            worst_s = max(worst_s, math.degrees(math.atan(math.hypot(gx[k], gy[k]))))
    print("spawn disc r=%.1f m: max |z|=%.5f m  max slope=%.3f deg"
          % (SPAWN_FLAT_R, worst_z, worst_s))

    # Corridor widths are MEASURED off the field, not asserted from the layout: walk
    # perpendicular from each lane centerline until the height leaves zero.
    lane_min = []
    for lane in meta["lanes"]:
        x0, y0, x1, y1 = lane
        L = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        px, py = -uy, ux
        widest_z = 0.0
        narrowest = 1e9
        t = 0.0
        while t <= L:
            cx, cy = x0 + ux * t, y0 + uy * t
            t += 0.25
            if abs(cx) > USABLE_HALF or abs(cy) > USABLE_HALF:
                continue
            widest_z = max(widest_z, field_at(dunes, cx, cy))
            span = 0.0
            for sgn in (1.0, -1.0):
                d = 0.0
                while d < 6.0:
                    d += 0.05
                    if field_at(dunes, cx + px * sgn * d, cy + py * sgn * d) > 1e-9:
                        break
                span += d
            narrowest = min(narrowest, span)
        lane_min.append((narrowest, widest_z))
    for i, (w, zc) in enumerate(lane_min):
        print("lane %d flat width (measured)         : %.2f m  (max |z| on centerline %.5f m)"
              % (i, w, zc))
    lanes_ok = all(w >= LANE_W - 0.05 and zc < 1e-9 for w, zc in lane_min)

    ok = (tri_max <= MAX_SLOPE_DEG and step < 0.01 and worst_z < 1e-6
          and max(peaks) <= 0.36 and min(peaks) >= 0.09 and lanes_ok)
    print("VERDICT: %s" % ("PASS" if ok else "FAIL"))
    return ok


# ======================================================================================
# USD AUTHORING  (pxr required)
# ======================================================================================

def _apply_collision(stage, prim, is_mesh=False, physics_material=None, look=None):
    from pxr import UsdPhysics, UsdShade
    UsdPhysics.CollisionAPI.Apply(prim)
    if is_mesh:
        mca = UsdPhysics.MeshCollisionAPI.Apply(prim)
        # "none" == exact triangle-mesh static collision. NEVER convexHull here: it
        # would hull over the entire dune field and bury every corridor.
        mca.CreateApproximationAttr().Set("none")
    api = UsdShade.MaterialBindingAPI(prim)
    if physics_material is not None:
        # Bind the physics material for the "physics" purpose ONLY. Binding it
        # allPurpose (as ramp_world.py does) also makes it the RENDER material, and
        # because it carries no surface output the renderer falls back to a shiny
        # default: the first screenshots had the spawn sphere mirrored in the floor.
        # "physics" is UsdPhysics' purpose token; UsdShade.Tokens has no member for it.
        api.Bind(physics_material, UsdShade.Tokens.fallbackStrength, "physics")
    if look is not None:
        api.Bind(look, UsdShade.Tokens.fallbackStrength, UsdShade.Tokens.allPurpose)


def _define_look(stage):
    """Matte surface whose diffuse color is READ FROM the displayColor primvar, so the
    per-vertex gray->sand ramp survives having a real material bound. Without this the
    terrain renders as polished plastic and washes out at grazing angles."""
    from pxr import UsdShade, Sdf, Gf
    mat = UsdShade.Material.Define(stage, "/World/Looks/TerrainLook")
    reader = UsdShade.Shader.Define(stage, "/World/Looks/TerrainLook/ColorReader")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*COL_SAND_LOW))
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    surf = UsdShade.Shader.Define(stage, "/World/Looks/TerrainLook/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.92)
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    surf.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.2)
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.ConnectableAPI(), "result")
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def _set_color(gprim, color):
    from pxr import Gf, Vt
    gprim.CreateDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*color)]))


def _author_box(stage, p, physics_material, look=None):
    from pxr import UsdGeom, Gf
    cube = UsdGeom.Cube.Define(stage, p["path"])
    cube.CreateSizeAttr(2.0)
    cube.CreateExtentAttr([(-1, -1, -1), (1, 1, 1)])
    x = UsdGeom.Xformable(cube)
    x.AddTranslateOp().Set(Gf.Vec3d((p["xmin"] + p["xmax"]) / 2.0,
                                    (p["ymin"] + p["ymax"]) / 2.0,
                                    (p["zmin"] + p["zmax"]) / 2.0))
    x.AddScaleOp().Set(Gf.Vec3f((p["xmax"] - p["xmin"]) / 2.0,
                                (p["ymax"] - p["ymin"]) / 2.0,
                                (p["zmax"] - p["zmin"]) / 2.0))
    _set_color(cube, p["color"])
    _apply_collision(stage, cube.GetPrim(), physics_material=physics_material, look=look)


def _author_marker(stage, p, look=None):
    from pxr import UsdGeom, Gf
    sph = UsdGeom.Sphere.Define(stage, p["path"])
    sph.CreateRadiusAttr(p["r"])
    sph.CreateExtentAttr([(-p["r"], -p["r"], -p["r"]), (p["r"], p["r"], p["r"])])
    UsdGeom.Xformable(sph).AddTranslateOp().Set(Gf.Vec3d(p["x"], p["y"], p["z"] + p["r"]))
    _set_color(sph, p["color"])
    if look is not None:
        from pxr import UsdShade
        UsdShade.MaterialBindingAPI(sph.GetPrim()).Bind(look)
    # NO collider — purely a visual spawn reference (spot_lidar_ros2 reads its xform).


def _author_sun(stage, p):
    from pxr import UsdLux, UsdGeom, Gf
    light = UsdLux.DistantLight.Define(stage, p["path"])
    # 350, not 1400: spot_lidar_ros2.py adds its own DomeLight at intensity 1000 in GUI
    # mode, and sun 1400 on top of that blew the whole terrain out to white.
    light.CreateIntensityAttr(350.0)
    light.CreateAngleAttr(1.0)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.88))
    # ~28 deg elevation from the SW: grazing light is what makes 0.1-0.3 m mounds read
    # as 3D relief instead of flat colour patches.
    x = UsdGeom.Xformable(light)
    x.AddRotateXYZOp().Set(Gf.Vec3f(-62.0, 0.0, -128.0))


def _vertex_color(zv):
    t = min(1.0, max(0.0, zv / COLOR_FULL_Z))
    t = t * t * (3.0 - 2.0 * t)                     # smoothstep: crisp but not aliased
    lo = [COL_FLOOR[i] + (COL_SAND_LOW[i] - COL_FLOOR[i]) * t for i in range(3)]
    zmax = 0.30
    s = min(1.0, max(0.0, zv / zmax))
    s = s * s * (3.0 - 2.0 * s)
    return tuple(lo[i] + (COL_SAND_HIGH[i] - lo[i]) * s for i in range(3))


def _author_heightfield(stage, p, physics_material, look=None):
    """Closed terrain slab: sampled top surface (alternating diagonals) + 4 side quads +
    bottom quad, in ONE mesh. Smooth analytic normals are authored faceVarying so the
    render looks like dunes while collision stays exactly the authored triangles."""
    from pxr import UsdGeom, Gf, Vt
    z, gx, gy = p["z"], p["gx"], p["gy"]
    cell, m, half, t = p["cell"], p["m"], p["half"], p["slab_t"]

    pts = []
    for i in range(m):
        x = -half + i * cell
        for j in range(m):
            pts.append(Gf.Vec3f(x, -half + j * cell, z[i * m + j]))
    base = len(pts)
    for cx, cy in ((-half, -half), (half, -half), (half, half), (-half, half)):
        pts.append(Gf.Vec3f(cx, cy, -t))

    def vnorm(k):
        n = Gf.Vec3f(-gx[k], -gy[k], 1.0)
        return n.GetNormalized()

    counts, idx, normals = [], [], []
    for i in range(m - 1):
        b0, b1 = i * m, (i + 1) * m
        for j in range(m - 1):
            v00, v10 = b0 + j, b1 + j
            v01, v11 = b0 + j + 1, b1 + j + 1
            tris = (((v00, v10, v11), (v00, v11, v01)) if (i + j) % 2 == 0
                    else ((v00, v10, v01), (v10, v11, v01)))
            for tri in tris:
                counts.append(3)
                idx.extend(tri)
                normals.extend(vnorm(v) for v in tri)

    corners = [0, (m - 1) * m, (m - 1) * m + (m - 1), (m - 1)]   # SW, SE, NE, NW (top)
    sides = ((corners[0], corners[1], base + 1, base + 0, (0.0, -1.0, 0.0)),
             (corners[1], corners[2], base + 2, base + 1, (1.0, 0.0, 0.0)),
             (corners[2], corners[3], base + 3, base + 2, (0.0, 1.0, 0.0)),
             (corners[3], corners[0], base + 0, base + 3, (-1.0, 0.0, 0.0)))
    for a, b, c, d, n in sides:
        counts.append(4)
        idx.extend((a, b, c, d))
        normals.extend([Gf.Vec3f(*n)] * 4)
    counts.append(4)
    idx.extend((base + 0, base + 3, base + 2, base + 1))
    normals.extend([Gf.Vec3f(0.0, 0.0, -1.0)] * 4)

    mesh = UsdGeom.Mesh.Define(stage, p["path"])
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
    # polygonal, NOT subdivided: the render surface must equal the collision surface.
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr(Vt.Vec3fArray(normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateExtentAttr([(-half, -half, -t), (half, half, max(z))])
    cols = Vt.Vec3fArray([Gf.Vec3f(*_vertex_color(v)) for v in z]
                         + [Gf.Vec3f(*COL_SLAB_SIDE)] * 4)
    pv = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
    pv.Set(cols)
    _apply_collision(stage, mesh.GetPrim(), is_mesh=True,
                     physics_material=physics_material, look=look)
    return len(pts), len(counts)


def _ensure_group_xforms(stage, prims):
    from pxr import UsdGeom
    groups = set()
    for p in prims:
        parts = p["path"].strip("/").split("/")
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
    physics_material = UsdShade.Material.Define(stage, "/World/DuneTerrainMaterial")
    api = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    api.CreateStaticFrictionAttr(STATIC_FRICTION)
    api.CreateDynamicFrictionAttr(DYNAMIC_FRICTION)
    api.CreateRestitutionAttr(RESTITUTION)
    look = _define_look(stage)
    for p in prims:
        k = p["kind"]
        if k == "heightfield":
            npts, nfaces = _author_heightfield(stage, p, physics_material, look)
            meta["mesh_points"], meta["mesh_faces"] = npts, nfaces
        elif k == "box":
            _author_box(stage, p, physics_material, look)
        elif k == "marker":
            _author_marker(stage, p, look)
        elif k == "sun":
            _author_sun(stage, p)
    stage.SetMetadata("comment",
                      "dune_world v%d seed=%d — smooth dune locomotion test stage"
                      % (WORLD_VERSION, SEED))
    stage.GetRootLayer().Save()
    return stage


# ======================================================================================
# VALIDATION  (pxr required; reopen the saved stage and measure the REAL triangles)
# ======================================================================================

def validate_usd(out_path, meta):
    from pxr import Usd, UsdGeom, Gf
    stage = Usd.Stage.Open(out_path)
    assert stage, "Usd.Stage.Open returned None"
    print("=" * 78)
    print("USD VALIDATION")
    print("=" * 78)
    print("opened: %s (%.2f MB)" % (out_path, os.path.getsize(out_path) / 1e6))
    print("up-axis=%s  meters-per-unit=%s  defaultPrim=%s"
          % (UsdGeom.GetStageUpAxis(stage), UsdGeom.GetStageMetersPerUnit(stage),
             stage.GetDefaultPrim().GetPath()))

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    rng = cache.ComputeWorldBound(stage.GetPrimAtPath("/World")).ComputeAlignedRange()
    print("world bbox: min=%s max=%s" % (rng.GetMin(), rng.GetMax()))

    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Terrain/DuneField"))
    assert mesh, "terrain mesh missing"
    prim = mesh.GetPrim()
    from pxr import UsdPhysics
    assert prim.HasAPI(UsdPhysics.CollisionAPI), "terrain has no CollisionAPI"
    approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
    print("terrain collision approximation: %s (must be 'none')" % approx)
    assert approx == "none", "collision approximation is not exact triangle mesh"
    assert mesh.GetSubdivisionSchemeAttr().Get() == "none", "mesh would be subdivided"

    pts = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    fvi = mesh.GetFaceVertexIndicesAttr().Get()
    print("mesh: %d points, %d faces, %d face-verts" % (len(pts), len(counts), len(fvi)))

    # Slope + seam measured on the stage's own triangles, independent of the planner.
    worst = 0.0
    off = 0
    tri_over = 0
    for c in counts:
        if c == 3:
            a, b, d = pts[fvi[off]], pts[fvi[off + 1]], pts[fvi[off + 2]]
            n = Gf.Cross(b - a, d - a)
            ln = n.GetLength()
            if ln > 1e-12:
                cz = abs(n[2]) / ln
                s = math.degrees(math.acos(max(-1.0, min(1.0, cz))))
                if s > worst:
                    worst = s
                if s > MAX_SLOPE_DEG:
                    tri_over += 1
        off += c
    print("max triangle slope from stage : %.2f deg  (over ceiling: %d tris)"
          % (worst, tri_over))
    assert worst <= MAX_SLOPE_DEG, "slope ceiling violated in the saved stage"

    zs = [p[2] for p in pts if p[2] > 1e-9]
    print("stage dune height range       : %.3f - %.3f m" % (min(zs), max(zs)))
    sx, sy = SPAWN
    spawn_worst = max((abs(p[2]) for p in pts
                       if math.hypot(p[0] - sx, p[1] - sy) <= SPAWN_FLAT_R), default=0.0)
    print("stage spawn-disc max |z|      : %.5f m" % spawn_worst)
    assert spawn_worst < 1e-5, "spawn disc is not flat in the saved stage"

    marker = stage.GetPrimAtPath("/World/SpawnMarker")
    assert marker, "SpawnMarker prim missing (spot_lidar_ros2.py needs it)"
    t = UsdGeom.Xformable(marker).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()).ExtractTranslation()
    print("SpawnMarker at %s -> Spot spawns at z=%.2f" % (t, t[2] + 0.6))
    print("VERDICT: PASS")
    return True


def _ensure_pxr():
    """Make the bundled USD python bindings importable under ./python.sh.

    Isaac's kit python does NOT have pxr on sys.path until Kit loads the omni.usd.libs
    extension, and booting Kit just to author a USD would pull in the renderer. The
    extension ships a complete pxr package, so point PYTHONPATH at it and its .so
    directory at LD_LIBRARY_PATH, then re-exec: the dynamic loader reads LD_LIBRARY_PATH
    at process start, so setting it in-process would be too late for the pxr .so files."""
    try:
        import pxr  # noqa: F401
        return True
    except ImportError:
        pass
    import glob
    if os.environ.get("DUNE_WORLD_PXR_BOOTSTRAP") == "1":
        return False
    cands = sorted(glob.glob("/isaac-sim/extscache/omni.usd.libs-*/pxr"))
    if not cands:
        return False
    ext = os.path.dirname(cands[-1])
    env = dict(os.environ)
    env["DUNE_WORLD_PXR_BOOTSTRAP"] = "1"
    env["PYTHONPATH"] = ext + os.pathsep + env.get("PYTHONPATH", "")
    env["LD_LIBRARY_PATH"] = (os.path.join(ext, "bin") + os.pathsep
                              + env.get("LD_LIBRARY_PATH", ""))
    print("[dune_world] re-exec with pxr from %s" % ext, flush=True)
    os.execve(sys.executable, [sys.executable] + sys.argv, env)


def main():
    ap = argparse.ArgumentParser(description="author dune_world.usd")
    ap.add_argument("--print-plan", action="store_true", help="list layout, author nothing")
    ap.add_argument("--report", action="store_true", help="geometry metrics, no pxr needed")
    ap.add_argument("--out", default=OUT_USD)
    args = ap.parse_args()

    # Resolve pxr BEFORE building geometry: _ensure_pxr may re-exec the interpreter.
    has_pxr = True if (args.print_plan or args.report) else _ensure_pxr()

    prims, meta = build_plan(verbose=True)
    if args.print_plan:
        print_plan(prims, meta)
        return 0
    if args.report:
        print_plan(prims, meta)
        return 0 if geometry_report(meta) else 1

    print_plan(prims, meta)
    ok = geometry_report(meta)
    if not has_pxr:
        print("\npxr unavailable — run inside the isaac-sim container:"
              "\n    ./python.sh /isaac-sim/dune_world.py", file=sys.stderr)
        return 2
    author_usd(prims, meta, args.out)
    print("wrote %s (%d mesh points, %d faces)"
          % (args.out, meta["mesh_points"], meta["mesh_faces"]))
    return 0 if (validate_usd(args.out, meta) and ok) else 1


if __name__ == "__main__":
    sys.exit(main())
