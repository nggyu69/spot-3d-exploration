#!/usr/bin/env python3
# dune_world_small.py — author dune_world_small.usd, a COMPACT walled dune arena for
# 3D-exploration episodes that finish in ~10-15 sim-minutes instead of ~60.
#
# WORLD_VERSION 1 (2026-08-17). Derived from dune_world.py (24x24 m, central spawn plaza,
# radial lanes, dozens of mounds). Everything structural is inherited unchanged:
#   * analytic height field, raised-cosine COMPACT-SUPPORT mounds w(r)=0.5*(1+cos(pi*r)),
#   * SOFT-MAX p-norm merge (never a sum — summing stacks gradients and forces a global
#     amplitude rescale that flattens every crest),
#   * ONE continuous triangle mesh for the whole terrain top (C0/C1 by construction: a
#     dune vertex IS a flat-ground vertex, so no lip, no step, no z-fighting),
#   * slope-guard rebuild loop measured off the AUTHORED triangles,
#   * deterministic SEED,
#   * exact-triangle-mesh STATIC colliders (approximation="none"), no rigid bodies,
#   * "SpawnMarker" prim that spot_lidar_ros2.py finds by name and drops Spot 0.6 m above,
#   * flat floor top at z=0, Z-up, metres.
#
# WHAT CHANGED vs dune_world.py, and why:
#   1. ARENA 24x24 m -> 14x10 m usable (576 m^2 -> 140 m^2, 4.1x smaller). A 60-sim-min
#      episode was needed to surface explorer problems; at 4x less area the same coverage
#      lands at roughly 10-15 sim-min (~30-40 min wall at the 0.36x sim rate).
#   2. LAYOUT is no longer "central spawn plaza + radial lanes through an all-over dune
#      field". It is a FLAT RECTANGULAR PAD on the west side (spawn lives there) and ONE
#      CONTIGUOUS DUNE FIELD occupying the rest of the arena beside it. The lane system is
#      DELETED outright, not reduced: with a 14 m span, a 1.2 m flat perimeter ring plus a
#      4 m pad already give every flat route a planner needs, and carved lanes would eat
#      most of the remaining dune area.
#   3. DUNES 5-8 instead of dozens (this build: 7). Same size/character (0.10-0.36 m,
#      elongated into ridges), and the placement rule now CHAINS every mound to an already
#      placed one (centre distance <= CHAIN_MAX*(b_i+b_j), i.e. guaranteed support overlap
#      in the worst direction) so the field is a single connected massif rather than
#      scattered domes. Verified by flood fill in the report, not asserted.
#   4. WALLS ON ALL FOUR SIDES instead of a boundary curb ring at one radius. Same
#      construction (0.40 m high, 0.20 m thick static boxes; 0.40 m is measured-proven to
#      register 100% OCCUPIED in /map and to be seen by the depth cameras — do not lower
#      it). N/S walls run the full outer width and E/W fill between them, so the corners
#      are covered twice over and the perimeter has zero gaps (checked analytically).
#   5. GRID is RECTANGULAR (mx x my) rather than square, and the cell is 0.10 m rather
#      than 0.118 m. The slab hugs the walls (only 0.20 m of terrain beyond the outer wall
#      face) ON PURPOSE: a wide apron behind a 0.40 m wall would be visible to the depth
#      cameras over the top of it and would seed frontiers in territory the robot can
#      never reach.
#
# GROUND TRUTH EXPORT: writes dune_small_ztrue.npy (float32, shape (mx,my), z[i,j] with
# x = -EXTENT_HALF_X + i*cell, y = -EXTENT_HALF_Y + j*cell) — same index convention as
# dune_ztrue.npy, which crest_probe.py reads. crest_probe.py hardcodes a SQUARE grid
# (HALF = 13.0, cell = 2*HALF/(shape[0]-1)); this world is rectangular, so the extents are
# published in the sidecar dune_small_ztrue.json and crest_probe.py needs its HALF/cell
# derivation swapped for the sidecar values before it can score this world.
#
# USAGE:
#   Inside the isaac-sim container (authoritative — pxr matches the runtime):
#       ./python.sh /isaac-sim/dune_world_small.py     # writes .usd + .npy + .json, validates
#   On the host (no pxr needed) — geometry metrics only, for fast iteration:
#       python3 dune_world_small.py --report
#   Layout summary without touching geometry:
#       python3 dune_world_small.py --print-plan
#
# Deterministic: SEED fixes the dune layout, so the same inputs give a byte-identical prim
# graph. See dune_world_small_report.md for verification numbers and launch env.

import argparse
import json
import math
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT_USD = os.path.join(_HERE, "dune_world_small.usd")
OUT_NPY = os.path.join(_HERE, "dune_small_ztrue.npy")
OUT_JSON = os.path.join(_HERE, "dune_small_ztrue.json")

# ======================================================================================
# PARAMETERS  (edit here; geometry, validation and the report all read these constants)
# ======================================================================================

WORLD_VERSION = 1

SEED = 20260863          # fixes dune placement; change for a new dune layout.
                         # Chosen by scanning 20260800-20260899 on dune-field SPREAD:
                         # this seed centres the massif at (0.83, 0.03) with a 7.4 x 7.5 m
                         # support span and the largest total mound area (52.7 m^2 of
                         # ellipse) of the batch. The date-only seed 20260817 built a
                         # south-biased field (centroid y=-0.84, y-span 6.3) that left the
                         # whole northern strip featureless.

# --- arena ---------------------------------------------------------------------------
# Usable arena is the rectangle inside the wall inner faces: 14 x 10 m.
USABLE_HALF_X = 7.0
USABLE_HALF_Y = 5.0
# Terrain slab extends just past the wall OUTER face so the walls stand on terrain, and no
# further (see note 5 in the header).
SLAB_MARGIN = 0.20                                  # slab beyond the outer wall face
WALL_H = 0.40            # measured-proven: 100% OCCUPIED in /map, visible to depth cams
WALL_T = 0.20
EXTENT_HALF_X = USABLE_HALF_X + WALL_T + SLAB_MARGIN   # 7.40
EXTENT_HALF_Y = USABLE_HALF_Y + WALL_T + SLAB_MARGIN   # 5.40
CELL = 0.10              # grid pitch (m); both extents are exact multiples of it
SLAB_T = 0.20            # terrain slab thickness (m); bottom face at z=-SLAB_T

# --- flat pad ------------------------------------------------------------------------
# Flat rectangular pad on the WEST side, full arena height. Spawn sits on it.
PAD_X_MAX = -3.0         # pad spans x in [-USABLE_HALF_X, PAD_X_MAX], all y
SPAWN = (-5.0, 0.0)      # centred in the pad
SPAWN_FLAT_R = 3.0       # flat radius (m) around spawn; spec floor is 2.5
WALL_MARGIN = 0.90       # flat ring between the dune field and the wall inner faces

# --- dune field ----------------------------------------------------------------------
DUNE_H_MIN = 0.10        # design amplitude range (m); the slope guard may scale down
DUNE_H_MAX = 0.36
MAX_SLOPE_DEG = 18.0     # hard ceiling (policy limit; walkability cap is 20 deg)
TARGET_SLOPE_DEG = 16.0  # rebuild target, leaves margin under the ceiling
SLOPE_PASSES = 6         # max amplitude-rescale iterations

# A bump of amplitude A and short semi-axis R has max slope A*pi/(2R). Inverting at
# TARGET_SLOPE_DEG gives the minimum R for a given A; AXIS_MIN floors it so small mounds
# keep a >=1.7 m footprint instead of becoming pimples.
AXIS_MIN = 0.85          # short semi-axis floor (m)
AXIS_MAX = 2.00          # short semi-axis ceiling (m); 0.36 m at 16 deg needs 1.97
ANISO_MAX = 1.45         # long/short axis ratio; elongates mounds into dune ridges
A_LONG_MAX = 2.60        # hard cap on the LONG semi-axis. Without it a 0.36 m ridge can
                         # reach 3.2 m and no longer fits the placement region.
SOFT_MAX_P = 4.0         # p-norm exponent for merging overlapping mounds

# Amplitude bands, largest first, with an explicit TARGET COUNT each (dune_world.py
# saturated the arena instead; here the count is the spec). >=2 crests at/above 0.20 m are
# mandatory so the crest-band mapping question stays exercised.
BAND_SPEC = (
    (0.28, 0.36, 2),     # tall crests
    (0.20, 0.27, 2),     # mid crests (also >= 0.20)
    (0.14, 0.19, 2),
    (0.10, 0.13, 1),
)
N_DUNES = sum(b[2] for b in BAND_SPEC)   # 7
CREST_MIN_H = 0.20       # "crest" threshold for the >=2 requirement
CREST_MIN_N = 2

DART_ATTEMPTS = 40000    # per mound; the placement region is small and heavily constrained
DUNE_SEP_MIN = 0.35      # min centre separation as a fraction of (reach_i+reach_j)
CHAIN_MAX = 0.90         # max centre separation to an ALREADY PLACED mound, as a fraction
                         # of (b_i+b_j). b is the SHORT semi-axis, i.e. the smallest radius
                         # the support has in any direction, so <1.0 here guarantees the
                         # two supports actually intersect -> one connected dune field.

# --- physics -------------------------------------------------------------------------
STATIC_FRICTION = 1.0
DYNAMIC_FRICTION = 1.0
RESTITUTION = 0.0

# --- colours -------------------------------------------------------------------------
# The terrain carries a per-vertex displayColor ramp gray floor -> sand, so relief is
# legible in the GUI while the GEOMETRY blend stays smooth.
COL_FLOOR = (0.42, 0.44, 0.47)     # cool gray flat apron / pad
COL_SAND_LOW = (0.76, 0.66, 0.45)  # dune skirt
COL_SAND_HIGH = (0.92, 0.84, 0.64)  # sunlit crest
COLOR_FULL_Z = 0.05
COL_WALL = (0.20, 0.22, 0.28)      # dark slate — deliberately distinct from COL_FLOOR
COL_SPAWN = (0.20, 0.85, 0.30)
COL_SLAB_SIDE = (0.30, 0.30, 0.33)


def grid_dims():
    """(nx, ny, mx, my, cell) — cells per axis and vertices per axis."""
    nx = int(round(2.0 * EXTENT_HALF_X / CELL))
    ny = int(round(2.0 * EXTENT_HALF_Y / CELL))
    assert abs(nx * CELL - 2.0 * EXTENT_HALF_X) < 1e-9, "x extent is not a multiple of CELL"
    assert abs(ny * CELL - 2.0 * EXTENT_HALF_Y) < 1e-9, "y extent is not a multiple of CELL"
    return nx, ny, nx + 1, ny + 1, CELL


# ======================================================================================
# HEIGHT FIELD
# ======================================================================================

class Dune(object):
    """One raised-cosine mound. a = long semi-axis, b = short semi-axis (slope-limiting),
    yaw = long-axis heading. Support is the ellipse (u/a)^2+(v/b)^2 <= 1."""

    __slots__ = ("cx", "cy", "amp", "a", "b", "yaw", "band")

    def __init__(self, cx, cy, amp, a, b, yaw, band):
        self.cx, self.cy, self.amp = cx, cy, amp
        self.a, self.b, self.yaw = a, b, yaw
        self.band = band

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


def plan_dunes():
    """Dart-throw N_DUNES mounds into the region east of the flat pad, largest first.

    Rejections, in order of cost: outside the placement box; support crosses into the flat
    pad; support enters the spawn keep-out disc; support crosses the flat wall ring;
    centre too close to a placed mound; NOT chained to any placed mound. The chain rule is
    what makes this ONE dune field instead of scattered domes. Deterministic under SEED."""
    rng = random.Random(SEED)
    sx, sy = SPAWN
    x_lo_support = PAD_X_MAX                       # dune support may start at the pad edge
    x_hi_support = USABLE_HALF_X - WALL_MARGIN
    y_hi_support = USABLE_HALF_Y - WALL_MARGIN
    dunes = []
    for band, (lo, hi, want) in enumerate(BAND_SPEC):
        placed = 0
        for _ in range(DART_ATTEMPTS):
            if placed >= want:
                break
            amp = rng.uniform(lo, hi)
            b = _axis_for(amp)
            a = min(b * rng.uniform(1.0, ANISO_MAX), A_LONG_MAX)
            yaw = rng.uniform(0.0, math.pi)
            reach = max(a, b)
            xlo, xhi = x_lo_support + reach, x_hi_support - reach
            yhi = y_hi_support - reach
            if xhi <= xlo or yhi <= 0.0:
                continue
            cx = rng.uniform(xlo, xhi)
            cy = rng.uniform(-yhi, yhi)
            # support must clear the spawn disc so the cold-start pad stays dead flat
            if math.hypot(cx - sx, cy - sy) < SPAWN_FLAT_R + reach:
                continue
            if any(math.hypot(cx - d.cx, cy - d.cy) < DUNE_SEP_MIN * (reach + d.reach)
                   for d in dunes):
                continue
            if dunes and not any(math.hypot(cx - d.cx, cy - d.cy) <= CHAIN_MAX * (b + d.b)
                                 for d in dunes):
                continue
            dunes.append(Dune(cx, cy, amp, a, b, yaw, band))
            placed += 1
        if placed < want:
            raise RuntimeError(
                "band %d (%.2f-%.2f m) placed %d/%d mounds in %d attempts — loosen "
                "WALL_MARGIN / SPAWN_FLAT_R / CHAIN_MAX or change SEED"
                % (band, lo, hi, placed, want, DART_ATTEMPTS))
    return dunes


def sample_field(dunes):
    """Accumulate the soft-max height field + its analytic gradient on an (mx,my) grid.

    Mounds combine as z = (sum w_i^p)^(1/p). Both that sum and the gradient numerator
    N = sum w_i^(p-1)*grad(w_i) are plain sums, so one windowed pass per dune suffices:
    afterwards z = S^(1/p) and grad(z) = N*z^(1-p). Each dune only touches the grid window
    under its own support, so this stays cheap in pure Python.

    Flat index k = i*my + j, with x = -EXTENT_HALF_X + i*cell, y = -EXTENT_HALF_Y + j*cell.
    """
    nx, ny, mx, my, cell = grid_dims()
    hx, hy = EXTENT_HALF_X, EXTENT_HALF_Y
    p = SOFT_MAX_P
    n = mx * my
    z = [0.0] * n
    gx = [0.0] * n
    gy = [0.0] * n
    for d in dunes:
        cs, sn = math.cos(d.yaw), math.sin(d.yaw)
        reach = d.reach
        i0 = max(0, int(math.floor((d.cx - reach + hx) / cell)))
        i1 = min(nx, int(math.ceil((d.cx + reach + hx) / cell)))
        j0 = max(0, int(math.floor((d.cy - reach + hy) / cell)))
        j1 = min(ny, int(math.ceil((d.cy + reach + hy) / cell)))
        aa, bb = d.a * d.a, d.b * d.b
        for i in range(i0, i1 + 1):
            x = -hx + i * cell
            dx = x - d.cx
            base = i * my
            for j in range(j0, j1 + 1):
                y = -hy + j * cell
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
    for k in range(n):
        if z[k] <= 0.0:
            continue
        h = z[k] ** (1.0 / p)
        z[k] = h
        f = h ** (1.0 - p)
        gx[k] *= f
        gy[k] *= f
    return z, gx, gy, cell, mx, my


def field_at(dunes, x, y):
    """Analytic soft-max height at one point (for flat-region probing)."""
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


def _max_tri_slope_deg(z, cell, mx, my):
    """Max slope over the same triangles the collider will use (alternating diagonals)."""
    worst = 0.0
    inv = 1.0 / cell
    for i in range(mx - 1):
        b0, b1 = i * my, (i + 1) * my
        for j in range(my - 1):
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


def build_terrain(verbose=False):
    """Sample the field, then rescale amplitudes until the measured triangle slope sits
    at/below TARGET_SLOPE_DEG. Returns (dunes, grid, scale, passes)."""
    dunes = plan_dunes()
    scale = 1.0
    p = 0
    for p in range(SLOPE_PASSES):
        z, gx, gy, cell, mx, my = sample_field(dunes)
        tri_max = _max_tri_slope_deg(z, cell, mx, my)
        if verbose:
            print("  pass %d: scale=%.4f  max triangle slope=%.2f deg" % (p, scale, tri_max))
        if tri_max <= TARGET_SLOPE_DEG or tri_max <= 1e-6:
            break
        f = math.tan(math.radians(TARGET_SLOPE_DEG)) / math.tan(math.radians(tri_max))
        f *= 0.995
        scale *= f
        for d in dunes:
            d.amp *= f
    return dunes, (z, gx, gy, cell, mx, my), scale, p


# ======================================================================================
# WALLS
# ======================================================================================

def wall_boxes():
    """The four boundary walls, as (name, xmin, xmax, ymin, ymax).

    Inner faces sit exactly on the usable rectangle. South/North run the FULL outer width
    and West/East fill between them, so both corner cells are covered and the perimeter
    ring has zero gaps (proved by sampling in the report, not assumed)."""
    xo = USABLE_HALF_X + WALL_T
    yo = USABLE_HALF_Y + WALL_T
    return (
        ("South", -xo, xo, -yo, -USABLE_HALF_Y),
        ("North", -xo, xo, USABLE_HALF_Y, yo),
        ("West", -xo, -USABLE_HALF_X, -USABLE_HALF_Y, USABLE_HALF_Y),
        ("East", USABLE_HALF_X, xo, -USABLE_HALF_Y, USABLE_HALF_Y),
    )


def wall_gap_check(step=0.02):
    """Sample the whole perimeter band (between the inner and outer rectangles) and count
    points not covered by any wall box. Returns (samples, uncovered)."""
    boxes = wall_boxes()
    xo = USABLE_HALF_X + WALL_T
    yo = USABLE_HALF_Y + WALL_T
    n = 0
    bad = 0
    x = -xo + step / 2.0
    while x < xo:
        y = -yo + step / 2.0
        while y < yo:
            inside_usable = abs(x) < USABLE_HALF_X and abs(y) < USABLE_HALF_Y
            if not inside_usable:
                n += 1
                if not any(x0 <= x <= x1 and y0 <= y <= y1
                           for _, x0, x1, y0, y1 in boxes):
                    bad += 1
            y += step
        x += step
    return n, bad


# ======================================================================================
# PLAN  (prim list; identical structure to dune_world.py so the authoring loop matches)
# ======================================================================================

def build_plan(verbose=False):
    dunes, grid, scale, passes = build_terrain(verbose=verbose)
    z, gx, gy, cell, mx, my = grid
    prims = [{"kind": "heightfield", "path": "/World/Terrain/DuneField",
              "z": z, "gx": gx, "gy": gy, "cell": cell, "mx": mx, "my": my,
              "half_x": EXTENT_HALF_X, "half_y": EXTENT_HALF_Y, "slab_t": SLAB_T}]
    for name, xmin, xmax, ymin, ymax in wall_boxes():
        prims.append({"kind": "box", "path": "/World/Boundary/Wall" + name,
                      "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
                      "zmin": 0.0, "zmax": WALL_H, "color": COL_WALL})
    prims.append({"kind": "marker", "path": "/World/SpawnMarker",
                  "x": SPAWN[0], "y": SPAWN[1], "z": 0.0, "r": 0.15, "color": COL_SPAWN})
    prims.append({"kind": "sun", "path": "/World/Lights/Sun"})
    meta = {"dunes": dunes, "grid": grid, "amp_scale": scale, "slope_passes": passes}
    return prims, meta


def print_plan(prims, meta):
    dunes = meta["dunes"]
    z, gx, gy, cell, mx, my = meta["grid"]
    print("=" * 78)
    print("dune_world_small PLAN (WORLD_VERSION %d, SEED %d)" % (WORLD_VERSION, SEED))
    print("=" * 78)
    print("slab           : %.1f x %.1f m, thickness %.2f m, grid %dx%d cells @ %.4f m"
          % (2 * EXTENT_HALF_X, 2 * EXTENT_HALF_Y, SLAB_T, mx - 1, my - 1, cell))
    print("usable arena   : %.1f x %.1f m (inside the wall inner faces) = %.0f m^2"
          % (2 * USABLE_HALF_X, 2 * USABLE_HALF_Y,
             4 * USABLE_HALF_X * USABLE_HALF_Y))
    print("flat pad       : x [%.1f, %.1f] x y [%.1f, %.1f] = %.1f x %.1f m"
          % (-USABLE_HALF_X, PAD_X_MAX, -USABLE_HALF_Y, USABLE_HALF_Y,
             PAD_X_MAX + USABLE_HALF_X, 2 * USABLE_HALF_Y))
    print("spawn          : (%.1f, %.1f) flat disc r=%.1f m (SpawnMarker prim)"
          % (SPAWN[0], SPAWN[1], SPAWN_FLAT_R))
    print("dune field     : support confined to x <= %.1f m, |y| <= %.1f m (%.1f m flat "
          "ring at the walls); lanes: NONE (deleted, see header note 2)"
          % (USABLE_HALF_X - WALL_MARGIN, USABLE_HALF_Y - WALL_MARGIN, WALL_MARGIN))
    print("walls          : 4 sides, h=%.2f m, t=%.2f m, inner faces at x=+-%.1f y=+-%.1f"
          % (WALL_H, WALL_T, USABLE_HALF_X, USABLE_HALF_Y))
    print("amplitude scale: %.4f applied after %d slope pass(es)"
          % (meta["amp_scale"], meta["slope_passes"]))
    print("dunes          : %d  (bands: %s)"
          % (len(dunes), ", ".join("%d@%.2f-%.2f" % (w, lo, hi)
                                   for lo, hi, w in BAND_SPEC)))
    for d in dunes:
        print("  (%6.2f,%6.2f) h=%.3f m  axes %.2f/%.2f m  footprint %.2f x %.2f m  "
              "yaw=%5.1f deg  lone-slope=%.1f deg"
              % (d.cx, d.cy, d.amp, d.a, d.b, 2 * d.a, 2 * d.b,
                 math.degrees(d.yaw), d.design_slope_deg))
    print("prims          : %d" % len(prims))
    for p in prims:
        print("  %-28s %s" % (p["kind"], p["path"]))


# ======================================================================================
# GEOMETRY REPORT  (pure python; the same math validate_usd() re-runs on the saved stage)
# ======================================================================================

def _components(z, mx, my, thr=1e-9):
    """Number of 4-connected components of {z > thr}, and the largest one's cell count."""
    seen = bytearray(mx * my)
    comps = []
    for start in range(mx * my):
        if seen[start] or z[start] <= thr:
            continue
        stack = [start]
        seen[start] = 1
        size = 0
        while stack:
            k = stack.pop()
            size += 1
            i, j = divmod(k, my)
            for ii, jj in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= ii < mx and 0 <= jj < my:
                    kk = ii * my + jj
                    if not seen[kk] and z[kk] > thr:
                        seen[kk] = 1
                        stack.append(kk)
        comps.append(size)
    comps.sort(reverse=True)
    return len(comps), (comps[0] if comps else 0), comps


def geometry_report(meta):
    z, gx, gy, cell, mx, my = meta["grid"]
    dunes = meta["dunes"]
    hx, hy = EXTENT_HALF_X, EXTENT_HALF_Y
    checks = []

    print("=" * 78)
    print("GEOMETRY REPORT")
    print("=" * 78)

    # --- slope -------------------------------------------------------------------
    tri_max = _max_tri_slope_deg(z, cell, mx, my)
    ana = max(math.hypot(gx[k], gy[k]) for k in range(len(z)))
    print("max local slope (authored triangles) : %.2f deg   [ceiling %.1f, target %.1f]"
          % (tri_max, MAX_SLOPE_DEG, TARGET_SLOPE_DEG))
    print("max local slope (analytic field)     : %.2f deg"
          % math.degrees(math.atan(ana)))
    over = 0
    inv = 1.0 / cell
    for i in range(mx - 1):
        for j in range(my - 1):
            g = math.hypot((z[(i + 1) * my + j] - z[i * my + j]) * inv,
                           (z[i * my + j + 1] - z[i * my + j]) * inv)
            if math.degrees(math.atan(g)) > MAX_SLOPE_DEG:
                over += 1
    print("cells over ceiling                   : %d / %d" % (over, (mx - 1) * (my - 1)))
    checks.append(("max triangle slope <= %.1f deg" % MAX_SLOPE_DEG,
                   tri_max <= MAX_SLOPE_DEG))

    # --- seam --------------------------------------------------------------------
    # The mesh is vertex-shared, so a dune edge cannot be a discontinuity. What CAN be
    # felt is the height of the first non-zero vertex reached when stepping off flat
    # ground; that is the effective step at a dune<->flat boundary.
    step = 0.0
    edge_slope = 0.0
    nb = 0
    for i in range(mx):
        for j in range(my):
            k = i * my + j
            if z[k] <= 0.0:
                continue
            flat_adj = False
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < mx and 0 <= jj < my and z[ii * my + jj] <= 0.0:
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
    checks.append(("seam step < 0.01 m", step < 0.01))

    # --- dune field --------------------------------------------------------------
    usable = 0
    usable_dune = 0
    relief = 0
    for i in range(mx):
        x = -hx + i * cell
        if abs(x) > USABLE_HALF_X:
            continue
        for j in range(my):
            if abs(-hy + j * cell) > USABLE_HALF_Y:
                continue
            usable += 1
            v = z[i * my + j]
            if v > 1e-9:
                usable_dune += 1
            if v > 0.03:
                relief += 1
    print("dune support (z>0) coverage          : %.1f %% of the %.0f x %.0f m usable area"
          % (100.0 * usable_dune / usable, 2 * USABLE_HALF_X, 2 * USABLE_HALF_Y))
    print("  of which above 3 cm of relief      : %.1f %% of usable"
          % (100.0 * relief / usable))

    ncomp, biggest, comps = _components(z, mx, my)
    print("dune field connectivity              : %d 4-connected component(s), "
          "sizes %s" % (ncomp, comps[:6]))
    checks.append(("dune field is ONE contiguous massif", ncomp == 1))

    heights = [v for v in z if v > 1e-9]
    if heights:
        print("dune height range (vertices)         : %.3f - %.3f m"
              % (min(heights), max(heights)))
        bins = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
        print("dune height histogram (vertices with z>0):")
        for lo, hi in zip(bins[:-1], bins[1:]):
            c = sum(1 for v in heights if lo <= v < hi)
            print("   %.2f - %.2f m : %6d  %s"
                  % (lo, hi, c, "#" * int(60.0 * c / len(heights))))
    peaks = []
    for d in dunes:
        i = int(round((d.cx + hx) / cell))
        j = int(round((d.cy + hy) / cell))
        peaks.append(z[i * my + j])
    peaks.sort(reverse=True)
    ncrest = sum(1 for v in peaks if v >= CREST_MIN_H)
    print("per-dune crest heights (m)           : %s"
          % ", ".join("%.3f" % v for v in peaks))
    print("crests >= %.2f m                      : %d  [need >= %d]"
          % (CREST_MIN_H, ncrest, CREST_MIN_N))
    checks.append(("dune count in 5-8", 5 <= len(dunes) <= 8))
    checks.append(("crests >= %.2f m: %d >= %d" % (CREST_MIN_H, ncrest, CREST_MIN_N),
                   ncrest >= CREST_MIN_N))
    checks.append(("all crests <= %.2f m" % DUNE_H_MAX, max(peaks) <= DUNE_H_MAX + 1e-9))
    checks.append(("all crests >= %.2f m" % (DUNE_H_MIN - 0.01),
                   min(peaks) >= DUNE_H_MIN - 0.01))

    # --- flat pad ----------------------------------------------------------------
    pad_w = PAD_X_MAX + USABLE_HALF_X
    pad_h = 2.0 * USABLE_HALF_Y
    pad_worst = 0.0
    for i in range(mx):
        x = -hx + i * cell
        if not (-USABLE_HALF_X <= x <= PAD_X_MAX):
            continue
        for j in range(my):
            y = -hy + j * cell
            if abs(y) > USABLE_HALF_Y:
                continue
            pad_worst = max(pad_worst, abs(z[i * my + j]))
    print("flat pad %.1f x %.1f m (x<=%.1f)      : max |z| = %.6f m"
          % (pad_w, pad_h, PAD_X_MAX, pad_worst))
    checks.append(("flat pad is dead flat", pad_worst < 1e-9))

    # --- spawn -------------------------------------------------------------------
    sx, sy = SPAWN
    worst_z = 0.0
    worst_s = 0.0
    for i in range(mx):
        x = -hx + i * cell
        if abs(x - sx) > SPAWN_FLAT_R:
            continue
        for j in range(my):
            y = -hy + j * cell
            if math.hypot(x - sx, y - sy) > SPAWN_FLAT_R:
                continue
            k = i * my + j
            worst_z = max(worst_z, abs(z[k]))
            worst_s = max(worst_s, math.degrees(math.atan(math.hypot(gx[k], gy[k]))))
    print("spawn disc r=%.1f m at (%.1f,%.1f)    : max |z|=%.6f m  max slope=%.3f deg"
          % (SPAWN_FLAT_R, sx, sy, worst_z, worst_s))
    # nearest dune support to the spawn point, measured off the field
    near = 1e9
    for th_i in range(720):
        th = math.pi * th_i / 360.0
        d = 0.0
        while d < 12.0:
            d += 0.02
            if field_at(dunes, sx + math.cos(th) * d, sy + math.sin(th) * d) > 1e-9:
                near = min(near, d)
                break
    print("spawn -> nearest dune support        : %.2f m  [>= %.1f required]"
          % (near, SPAWN_FLAT_R))
    print("spawn -> walls  W %.2f  E %.2f  S %.2f  N %.2f m"
          % (sx + USABLE_HALF_X, USABLE_HALF_X - sx,
             sy + USABLE_HALF_Y, USABLE_HALF_Y - sy))
    checks.append(("spawn disc flat", worst_z < 1e-9 and worst_s < 1e-6))
    checks.append(("spawn clearance >= %.1f m" % SPAWN_FLAT_R, near >= SPAWN_FLAT_R - 1e-6))

    # --- walls -------------------------------------------------------------------
    nsamp, bad = wall_gap_check()
    print("wall perimeter coverage              : %d/%d sample points covered, "
          "%d gap point(s)" % (nsamp - bad, nsamp, bad))
    for name, x0, x1, y0, y1 in wall_boxes():
        print("  Wall%-6s x [%7.2f,%7.2f]  y [%7.2f,%7.2f]  h %.2f"
              % (name, x0, x1, y0, y1, WALL_H))
    checks.append(("wall perimeter has ZERO gaps", bad == 0))
    checks.append(("wall height == 0.40 m", abs(WALL_H - 0.40) < 1e-9))

    # --- rim flatness (the side quads assume a flat rim) --------------------------
    rim = 0.0
    for i in range(mx):
        rim = max(rim, abs(z[i * my]), abs(z[i * my + my - 1]))
    for j in range(my):
        rim = max(rim, abs(z[j]), abs(z[(mx - 1) * my + j]))
    print("slab rim max |z| (side quads planar) : %.6f m" % rim)
    checks.append(("slab rim is flat", rim < 1e-9))

    print("-" * 78)
    ok = True
    for label, good in checks:
        print("  [%s] %s" % ("PASS" if good else "FAIL", label))
        ok = ok and good
    print("VERDICT: %s" % ("PASS" if ok else "FAIL"))
    return ok


# ======================================================================================
# GROUND-TRUTH EXPORT
# ======================================================================================

def export_ztrue(meta, npy_path=OUT_NPY, json_path=OUT_JSON):
    """Write the authored height field as float32 (mx,my) .npy + an extent sidecar.

    Index convention matches dune_ztrue.npy: z[i,j], x = -half_x + i*cell,
    y = -half_y + j*cell. The grid is RECTANGULAR here, so the extents cannot be inferred
    from the shape the way crest_probe.py does for the 24x24 world — read the sidecar."""
    import numpy as np
    z, gx, gy, cell, mx, my = meta["grid"]
    arr = np.asarray(z, dtype=np.float32).reshape(mx, my)
    np.save(npy_path, arr)
    side = {
        "world": "dune_world_small",
        "world_version": WORLD_VERSION,
        "seed": SEED,
        "shape": [mx, my],
        "cell": cell,
        "half_x": EXTENT_HALF_X,
        "half_y": EXTENT_HALF_Y,
        "origin_xy": [-EXTENT_HALF_X, -EXTENT_HALF_Y],
        "index_convention": "z[i,j]; x = origin_x + i*cell, y = origin_y + j*cell",
        "usable_half_x": USABLE_HALF_X,
        "usable_half_y": USABLE_HALF_Y,
        "pad": {"x_min": -USABLE_HALF_X, "x_max": PAD_X_MAX,
                "y_min": -USABLE_HALF_Y, "y_max": USABLE_HALF_Y},
        "spawn": [SPAWN[0], SPAWN[1]],
        "spawn_flat_r": SPAWN_FLAT_R,
        "wall": {"h": WALL_H, "t": WALL_T,
                 "inner_x": USABLE_HALF_X, "inner_y": USABLE_HALF_Y},
        "slab_t": SLAB_T,
        "amp_scale": meta["amp_scale"],
        "max_slope_deg": _max_tri_slope_deg(z, cell, mx, my),
        "z_max": float(arr.max()),
        "dunes": [{"cx": d.cx, "cy": d.cy, "amp": d.amp, "a": d.a, "b": d.b,
                   "yaw": d.yaw, "band": d.band} for d in meta["dunes"]],
        "note": ("crest_probe.py derives cell = 2*HALF/(shape[0]-1) from a single square "
                 "HALF; for this world use half_x/half_y/cell from this sidecar instead."),
    }
    with open(json_path, "w") as fh:
        json.dump(side, fh, indent=2, sort_keys=True)
    print("wrote %s  shape=%s dtype=%s  (+ sidecar %s)"
          % (npy_path, tuple(arr.shape), arr.dtype, os.path.basename(json_path)))
    return arr.shape


# ======================================================================================
# USD AUTHORING  (pxr required)
# ======================================================================================

def _apply_collision(stage, prim, is_mesh=False, physics_material=None, look=None):
    from pxr import UsdPhysics, UsdShade
    UsdPhysics.CollisionAPI.Apply(prim)
    if is_mesh:
        mca = UsdPhysics.MeshCollisionAPI.Apply(prim)
        # "none" == exact triangle-mesh static collision. NEVER convexHull here: it would
        # hull over the entire dune field and bury the flat ring.
        mca.CreateApproximationAttr().Set("none")
    api = UsdShade.MaterialBindingAPI(prim)
    if physics_material is not None:
        # Bind the physics material for the "physics" purpose ONLY. Binding it allPurpose
        # also makes it the RENDER material, and because it carries no surface output the
        # renderer falls back to a shiny default (mirrored spawn sphere in the floor).
        api.Bind(physics_material, UsdShade.Tokens.fallbackStrength, "physics")
    if look is not None:
        api.Bind(look, UsdShade.Tokens.fallbackStrength, UsdShade.Tokens.allPurpose)


def _define_look(stage):
    """Matte surface whose diffuse color is READ FROM the displayColor primvar, so the
    per-vertex gray->sand ramp survives having a real material bound."""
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
    # mode, and sun 1400 on top of that blows the terrain out to white.
    light.CreateIntensityAttr(350.0)
    light.CreateAngleAttr(1.0)
    light.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.88))
    # ~28 deg elevation from the SW: grazing light is what makes 0.1-0.3 m mounds read as
    # 3D relief instead of flat colour patches.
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
    cell, mx, my = p["cell"], p["mx"], p["my"]
    hx, hy, t = p["half_x"], p["half_y"], p["slab_t"]

    pts = []
    for i in range(mx):
        x = -hx + i * cell
        for j in range(my):
            pts.append(Gf.Vec3f(x, -hy + j * cell, z[i * my + j]))
    base = len(pts)
    for cx, cy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
        pts.append(Gf.Vec3f(cx, cy, -t))

    def vnorm(k):
        n = Gf.Vec3f(-gx[k], -gy[k], 1.0)
        return n.GetNormalized()

    counts, idx, normals = [], [], []
    for i in range(mx - 1):
        b0, b1 = i * my, (i + 1) * my
        for j in range(my - 1):
            v00, v10 = b0 + j, b1 + j
            v01, v11 = b0 + j + 1, b1 + j + 1
            tris = (((v00, v10, v11), (v00, v11, v01)) if (i + j) % 2 == 0
                    else ((v00, v10, v01), (v10, v11, v01)))
            for tri in tris:
                counts.append(3)
                idx.extend(tri)
                normals.extend(vnorm(v) for v in tri)

    corners = [0, (mx - 1) * my, (mx - 1) * my + (my - 1), (my - 1)]  # SW, SE, NE, NW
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
    mesh.CreateExtentAttr([(-hx, -hy, -t), (hx, hy, max(z))])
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
                      "dune_world_small v%d seed=%d — compact walled dune arena "
                      "(%.0fx%.0f m usable, flat pad + one contiguous dune field)"
                      % (WORLD_VERSION, SEED, 2 * USABLE_HALF_X, 2 * USABLE_HALF_Y))
    stage.GetRootLayer().Save()
    return stage


# ======================================================================================
# VALIDATION  (pxr required; reopen the saved stage and measure the REAL triangles)
# ======================================================================================

def validate_usd(out_path, meta):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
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

    # --- prim inventory ----------------------------------------------------------
    gprims, no_collider, rigid = [], [], []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Gprim):
            gprims.append(prim.GetPath().pathString)
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                no_collider.append(prim.GetPath().pathString)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid.append(prim.GetPath().pathString)
    print("gprims (%d): %s" % (len(gprims), ", ".join(gprims)))
    print("gprims WITHOUT a collider: %s" % (no_collider or "none"))
    print("prims with RigidBodyAPI  : %s" % (rigid or "none (static world, as required)"))
    assert no_collider == ["/World/SpawnMarker"], \
        "expected exactly the SpawnMarker to be collider-free, got %s" % no_collider
    assert not rigid, "world must contain NO rigid bodies"
    # 1 terrain mesh + 4 walls + 1 marker = 6 gprims
    assert len(gprims) == 6, "expected 6 gprims (terrain + 4 walls + marker)"

    # --- terrain mesh ------------------------------------------------------------
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Terrain/DuneField"))
    assert mesh, "terrain mesh missing"
    prim = mesh.GetPrim()
    assert prim.HasAPI(UsdPhysics.CollisionAPI), "terrain has no CollisionAPI"
    approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
    print("terrain collision approximation: %s (must be 'none')" % approx)
    assert approx == "none", "collision approximation is not exact triangle mesh"
    assert mesh.GetSubdivisionSchemeAttr().Get() == "none", "mesh would be subdivided"
    print("collision surface == visual surface: YES "
          "(approximation 'none' + subdivisionScheme 'none' on the ONE authored mesh)")

    pts = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    fvi = mesh.GetFaceVertexIndicesAttr().Get()
    print("mesh: %d points, %d faces, %d face-verts" % (len(pts), len(counts), len(fvi)))
    assert len(pts) == meta["mesh_points"] and len(counts) == meta["mesh_faces"]

    # Slope measured on the stage's own triangles, independent of the planner.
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
    ncrest_pts = sum(1 for v in zs if v >= CREST_MIN_H)
    print("stage vertices at/above %.2f m: %d" % (CREST_MIN_H, ncrest_pts))
    assert ncrest_pts > 0, "no crest band in the saved stage"

    sx, sy = SPAWN
    spawn_worst = max((abs(p[2]) for p in pts
                       if math.hypot(p[0] - sx, p[1] - sy) <= SPAWN_FLAT_R), default=0.0)
    print("stage spawn-disc max |z|      : %.6f m" % spawn_worst)
    assert spawn_worst < 1e-5, "spawn disc is not flat in the saved stage"

    pad_worst = max((abs(p[2]) for p in pts
                     if -USABLE_HALF_X <= p[0] <= PAD_X_MAX
                     and abs(p[1]) <= USABLE_HALF_Y), default=0.0)
    print("stage flat-pad max |z|        : %.6f m" % pad_worst)
    assert pad_worst < 1e-5, "flat pad is not flat in the saved stage"

    # --- walls -------------------------------------------------------------------
    for name, _, _, _, _ in wall_boxes():
        wp = stage.GetPrimAtPath("/World/Boundary/Wall" + name)
        assert wp, "wall %s missing" % name
        wr = cache.ComputeWorldBound(wp).ComputeAlignedRange()
        print("Wall%-6s bbox min=%s max=%s" % (name, wr.GetMin(), wr.GetMax()))
        assert abs(wr.GetMax()[2] - WALL_H) < 1e-4, "wall %s is not %.2f m tall" % (name, WALL_H)
        assert wp.HasAPI(UsdPhysics.CollisionAPI), "wall %s has no collider" % name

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
    extension ships a complete pxr package, so point PYTHONPATH at it and its .so directory
    at LD_LIBRARY_PATH, then re-exec: the dynamic loader reads LD_LIBRARY_PATH at process
    start, so setting it in-process would be too late for the pxr .so files."""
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
    print("[dune_world_small] re-exec with pxr from %s" % ext, flush=True)
    os.execve(sys.executable, [sys.executable] + sys.argv, env)


def main():
    ap = argparse.ArgumentParser(description="author dune_world_small.usd")
    ap.add_argument("--print-plan", action="store_true", help="list layout, author nothing")
    ap.add_argument("--report", action="store_true", help="geometry metrics, no pxr needed")
    ap.add_argument("--npy", action="store_true",
                    help="with --report: also write the ground-truth .npy + sidecar")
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
        ok = geometry_report(meta)
        if args.npy:
            export_ztrue(meta)
        return 0 if ok else 1

    print_plan(prims, meta)
    ok = geometry_report(meta)
    if not has_pxr:
        print("\npxr unavailable — run inside the isaac-sim container:"
              "\n    ./python.sh /isaac-sim/dune_world_small.py", file=sys.stderr)
        return 2
    author_usd(prims, meta, args.out)
    print("wrote %s (%d mesh points, %d faces)"
          % (args.out, meta["mesh_points"], meta["mesh_faces"]))
    export_ztrue(meta)
    return 0 if (validate_usd(args.out, meta) and ok) else 1


if __name__ == "__main__":
    sys.exit(main())
