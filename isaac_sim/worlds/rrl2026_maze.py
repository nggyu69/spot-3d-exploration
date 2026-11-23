#!/usr/bin/env python3
# rrl2026_maze.py — author seeded RoboCup Rescue Robot League 2026 "Search & Map" maze stages.
#
# SOURCES (rrl.robocup.org, RoboCup Rescue 2026, Incheon):
#   * Rules 2026D p.2 + p.20-25: the maze ("Dwelling Search") is 44 x 16 ft, covered by a
#     blackout tarp, reconfigured between trials (entrances, layout, fiducials); no pre-mapping.
#   * Arena Fabrication Guide 2026C-Korea p.63-67: 25 tall "L" walls (10 mm OSB, legs
#     122 cm wide x 220 cm tall), hallway diagonals (2x 5x10x120 cm boards on edge, corner to
#     corner, overlapping in the middle), 2 room terrains (a "+" of 5x10x130 cm boards with an
#     omni task in the centre), 10 split-cylinder fiducials (30 cm diam x 60 cm, on BOTH sides
#     of a wall, centred 1 m and 2 m above the floor).
#   * SketchUp "RoboCup2026v5" (STL export -> 1 cm height map): the maze floor is 11 x 4
#     tiles of 1.2192 m (4 ft), 2.5 cm thick, in the hall's NE corner. The model has NO maze
#     walls, and the guide's wall diagram is the 2025 10 x 5 layout (does not fit 11 x 4).
#
# So the wall layout is generated, seeded, with the real construction rules:
#   * walls sit on the 1.2192 m grid lines, one OSB panel per grid edge, 2.20 m tall;
#     25 L walls = 50 panels is the league's stock -> PANEL_BUDGET.
#   * the outline is an irregular polyomino inside the 11 x 4 footprint (N_CUT boundary cells
#     removed, like the published 2025 layout), walled except for N_ENTRANCES openings.
#     Entrance 0 is always on the west side so the robot spawns facing +x (yaw 0).
#   * a spanning tree over the cells (N_ROOMS 2x2 rooms pre-merged) guarantees every cell is
#     reachable; interior walls are then removed (>= MIN_LOOPS) until the budget holds.
#
# FRAME: x east along the 11 cells, y north along the 4 cells, origin = maze SW grid corner,
# z = 0 hall floor top, meters, Z-up. HALL_ORIGIN places it in the measured 2026 hall frame
# (hall SW floor corner). The mapping rules put the scored map origin at the robot start
# (front centre, +Y forward): the JSON sidecar records the spawn pose for that transform.
#
# CONVENTIONS (match ramp_world.py / spot_lidar_ros2_v6.py): every surface is a STATIC
# collider, no rigid bodies, explicit physics material, /World/SpawnMarker (no collider) sets
# the launcher spawn. A 2.6 m courtyard wall + floor slab enclose maze and apron so lidar
# never sees a void (the ramp_world v3 fall).
#
# USAGE:
#   python3 rrl2026_maze.py                     # seed 1 -> ../assets/rrl2026_maze_s1.{usd,json}
#   python3 rrl2026_maze.py --seeds 1 2 3 --preview /tmp/maze_previews
#   python3 rrl2026_maze.py --seeds 1 --tarp    # + blackout tarp roof -> rrl2026_maze_s1_tarp.usd
#   python3 rrl2026_maze.py --print-plan        # no pxr needed: layout + prim listing
#   inside the Isaac container:  ./python.sh /isaac-sim/rrl2026_maze.py --out-dir /tmp
# Run in sim:  SPOT_ENV_USD=/isaac-sim/rrl2026_maze_s1.usd isaac_sim/run_isaac_stack_v6.sh
#
# Deterministic: same seed + parameters -> same layout and prim graph.

import argparse
import json
import math
import os
import random
import sys
import traceback
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rrl_common import (author_usd, basic_checks, box, cyl, import_pxr_or_kit,  # noqa: E402
                        marker, obox, print_plan, world_bboxes)

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.normpath(os.path.join(HERE, "..", "assets"))

# ======================================================================================
# PARAMETERS
# ======================================================================================

WORLD_VERSION = 1

CELL = 1.2192           # 4 ft grid (tile size and L-wall leg width)
NX, NY = 11, 4          # 44 x 16 ft footprint
WALL_H = 2.20           # OSB panel height
WALL_T = 0.012          # 7/16 in OSB
TILE_T = 0.025          # floor tile thickness (measured in the SketchUp model)

N_CUT = 8               # footprint cells left outside the outline (2026 model: 34-36 tiled)
N_ROOMS = 2             # open 2x2 rooms, each gets the "+" room terrain
N_ENTRANCES = 2
PANEL_BUDGET = 50       # 25 L walls x 2 panels
MIN_LOOPS = 2           # interior walls removed beyond the spanning tree (>= 2 loops)
N_DIAG_CELLS = 10       # 20 hallway diagonal boards = 10 cells
N_FID_PER_LEVEL = 5     # fiducial ids 1..5 at each level
FID_LEVELS = (("low", 1.0), ("high", 2.0))
FID_R = 0.15
FID_LEN = 0.60

BOARD_W, BOARD_H = 0.05, 0.10   # 2x4 lumber standing on edge (10 cm step-over)
DIAG_BOARD_L = 1.20
ROOM_BOARD_L = 1.30
BOARD_CLEAR = 0.03              # gap between board corners and the wall faces

APRON = 2.5             # flat floor between the footprint and the courtyard wall
COURT_H = 2.6           # courtyard wall height (> WALL_H)
COURT_T = 0.15
SLAB_T = 0.20
TARP_T = 0.01
SPAWN_STANDOFF = 1.5    # spawn this far west of the west entrance, facing +x
SPAWN_MARKER_R = 0.10   # launcher spawn z = marker centre + 0.6 = 0.7 m

HALL_ORIGIN = (24.68, 30.17)    # maze SW grid corner in the 2026 hall frame [m]
MAX_ATTEMPTS = 2000

COL_FLOOR = (0.55, 0.55, 0.58)
COL_COURT = (0.40, 0.40, 0.43)
COL_TILE = (0.85, 0.80, 0.25)
COL_WALL = (0.80, 0.68, 0.45)   # OSB
COL_BOARD = (0.60, 0.42, 0.22)
COL_FID = (0.95, 0.45, 0.10)
COL_TARP = (0.08, 0.08, 0.08)
COL_SPAWN = (0.20, 0.85, 0.30)

SIDES = (("E", (1, 0)), ("N", (0, 1)), ("W", (-1, 0)), ("S", (0, -1)))

# ======================================================================================
# LAYOUT  (pure python; a grid edge is ("v", i, j): x = i*CELL, y in [j, j+1]*CELL, or
#          ("h", i, j): y = j*CELL, x in [i, i+1]*CELL)
# ======================================================================================


def _neighbors(c):
    for _, (di, dj) in SIDES:
        yield (c[0] + di, c[1] + dj)


def _in_grid(c):
    return 0 <= c[0] < NX and 0 <= c[1] < NY


def _edge(a, b):
    """Grid edge shared by 4-adjacent cells a and b (either may lie outside the grid)."""
    (i0, j0), (i1, j1) = sorted((a, b))
    return ("v", i1, j0) if j0 == j1 else ("h", i0, j1)


def _edge_cells(e):
    k, i, j = e
    return ((i - 1, j), (i, j)) if k == "v" else ((i, j - 1), (i, j))


def _edge_seg(e):
    k, i, j = e
    if k == "v":
        return (i * CELL, j * CELL), (i * CELL, (j + 1) * CELL)
    return (i * CELL, j * CELL), ((i + 1) * CELL, j * CELL)


def _edge_mid(e):
    (x0, y0), (x1, y1) = _edge_seg(e)
    return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)


def _connected(cells):
    cells = set(cells)
    start = min(cells)
    seen, q = {start}, deque([start])
    while q:
        for n in _neighbors(q.popleft()):
            if n in cells and n not in seen:
                seen.add(n)
                q.append(n)
    return len(seen) == len(cells)


def _outline(rng):
    """Remove N_CUT cells, each touching the grid boundary or an earlier cut (so the cut
    region never forms a hole). Cuts are weighted by how many non-inside neighbours they
    have, so they grow from corners into compact notches; a cut that leaves a one-cell
    peninsula (inside cell with >= 3 non-inside neighbours) is rejected. Compact notches
    keep the outline short, which leaves panel budget for interior walls. The outline
    stays connected, spans every row and column, and keeps both west-entrance cells."""
    inside = {(i, j) for i in range(NX) for j in range(NY)}
    cut = set()

    def exposure(c, cells):
        return sum(1 for n in _neighbors(c) if n not in cells)

    for _ in range(500):
        if len(cut) == N_CUT:
            return inside
        exposed = sorted(c for c in inside if exposure(c, inside) > 0
                         and not (c[0] == 0 and c[1] in (1, 2)))
        c = rng.choices(exposed, weights=[exposure(c, inside) ** 3 for c in exposed])[0]
        rest = inside - {c}
        if (len({i for i, _ in rest}) < NX or len({j for _, j in rest}) < NY
                or any(exposure(n, rest) >= 3 for n in _neighbors(c) if n in rest)
                or not _connected(rest)):
            continue
        inside = rest
        cut.add(c)
    return None


def _rooms(rng, inside):
    blocks = [(i, j) for i in range(NX - 1) for j in range(NY - 1)
              if all((i + a, j + b) in inside for a in (0, 1) for b in (0, 1))]
    rng.shuffle(blocks)
    rooms, used = [], set()
    for i, j in blocks:
        cells = {(i + a, j + b) for a in (0, 1) for b in (0, 1)}
        ring = {n for c in cells for n in _neighbors(c)}
        if cells & used or ring & used:      # keep rooms distinct (not one big hall)
            continue
        rooms.append(sorted(cells))
        used |= cells
        if len(rooms) == N_ROOMS:
            return rooms
    return None


def _open_sides(c, walls, inside):
    """Sides of an inside cell a robot can leave through (no wall on that edge)."""
    return [s for s, (di, dj) in SIDES if _edge(c, (c[0] + di, c[1] + dj)) not in walls]


def _diag_choice(rng, sides):
    """Pick the cell diagonal that the path through the cell must cross. Diagonal "a"
    (SW->NE) separates {S,E} from {N,W}; diagonal "b" (NW->SE) separates {N,E} from {S,W}."""
    ok = [d for d, grp in (("a", {"S", "E"}), ("b", {"N", "E"}))
          if (set(sides) & grp) and (set(sides) - grp)]
    return rng.choice(ok) if ok else rng.choice(("a", "b"))


def build_layout(seed):
    rng = random.Random(seed)
    for attempt in range(MAX_ATTEMPTS):
        inside = _outline(rng)
        if inside is None:
            continue
        rooms = _rooms(rng, inside)
        if rooms is None:
            continue
        room_of = {c: k for k, r in enumerate(rooms) for c in r}
        interior = sorted({_edge(c, n) for c in inside for n in _neighbors(c) if n in inside})
        boundary = sorted({_edge(c, n) for c in inside for n in _neighbors(c)
                           if n not in inside})

        parent = {c: c for c in inside}

        def find(c):
            while parent[c] != c:
                parent[c] = parent[parent[c]]
                c = parent[c]
            return c

        open_edges = set()
        for e in interior:
            a, b = _edge_cells(e)
            if a in room_of and room_of.get(a) == room_of.get(b):
                open_edges.add(e)
                parent[find(a)] = find(b)
        order = interior[:]
        rng.shuffle(order)
        for e in order:
            a, b = _edge_cells(e)
            if e not in open_edges and find(a) != find(b):
                parent[find(a)] = find(b)
                open_edges.add(e)

        ent0 = rng.choice([("v", 0, 1), ("v", 0, 2)])
        far = [e for e in boundary if _edge_mid(e)[0] > 0.6 * NX * CELL]
        entrances = [ent0] + rng.sample(far, N_ENTRANCES - 1)
        walls_bnd = [e for e in boundary if e not in entrances]
        walls_int = [e for e in interior if e not in open_edges]
        rng.shuffle(walls_int)
        loops = 0
        while walls_int and (len(walls_int) + len(walls_bnd) > PANEL_BUDGET or loops < MIN_LOOPS):
            walls_int.pop()
            loops += 1
        if len(walls_int) < 2 * N_FID_PER_LEVEL:
            continue
        walls_int.sort()
        walls = set(walls_int) | set(walls_bnd)

        entrance_cells = {next(c for c in _edge_cells(e) if c in inside) for e in entrances}
        corridor = [c for c in sorted(inside) if c not in room_of and c not in entrance_cells]
        two_way = [c for c in corridor if len(_open_sides(c, walls, inside)) == 2]
        pool = two_way if len(two_way) >= N_DIAG_CELLS else [
            c for c in corridor if len(_open_sides(c, walls, inside)) >= 2]
        diag_cells = sorted(rng.sample(pool, min(N_DIAG_CELLS, len(pool))))
        diagonals = [{"cell": list(c), "diag": _diag_choice(rng, _open_sides(c, walls, inside))}
                     for c in diag_cells]

        fid_walls = rng.sample(walls_int, 2 * N_FID_PER_LEVEL)
        fiducials = []
        for lvl, (name, z) in enumerate(FID_LEVELS):
            for n in range(N_FID_PER_LEVEL):
                e = fid_walls[lvl * N_FID_PER_LEVEL + n]
                x, y = _edge_mid(e)
                fiducials.append({"id": n + 1, "level": name, "edge": list(e),
                                  "xyz": [round(x, 4), round(y, 4), z]})

        dead_ends = sorted(c for c in inside if c not in room_of
                           and len(_open_sides(c, walls, inside)) == 1)
        j0 = ent0[2]
        spawn = {"xyz": [-SPAWN_STANDOFF, round((j0 + 0.5) * CELL, 4), 0.0], "yaw": 0.0}
        return {
            "seed": seed, "attempt": attempt, "inside": sorted(inside),
            "rooms": rooms, "walls_boundary": walls_bnd, "walls_interior": walls_int,
            "entrances": entrances, "loops_added": loops, "diagonals": diagonals,
            "fiducials": fiducials, "dead_ends": dead_ends, "spawn": spawn,
        }
    raise RuntimeError(f"seed {seed}: no valid layout in {MAX_ATTEMPTS} attempts")


def reachable_cells(layout):
    """BFS from the west-entrance cell through every non-wall interior edge."""
    inside = {tuple(c) for c in layout["inside"]}
    walls = {tuple(e) for e in layout["walls_boundary"] + layout["walls_interior"]}
    start = _edge_cells(tuple(layout["entrances"][0]))[1]
    seen, q = {start}, deque([start])
    while q:
        c = q.popleft()
        for n in _neighbors(c):
            if n in inside and n not in seen and _edge(c, n) not in walls:
                seen.add(n)
                q.append(n)
    return seen


def ascii_map(layout):
    inside = {tuple(c) for c in layout["inside"]}
    walls = {tuple(e) for e in layout["walls_boundary"] + layout["walls_interior"]}
    ents = {tuple(e) for e in layout["entrances"]}
    rooms = {tuple(c) for r in layout["rooms"] for c in r}
    diag = {tuple(d["cell"]): ("/" if d["diag"] == "a" else "\\") for d in layout["diagonals"]}
    lines = []
    for j in range(NY, -1, -1):
        row = ""
        for i in range(NX):
            e = ("h", i, j)
            row += "+" + ("---" if e in walls else " E " if e in ents else "   ")
        lines.append(row + "+")
        if j == 0:
            break
        row = ""
        for i in range(NX + 1):
            e = ("v", i, j - 1)
            row += "|" if e in walls else "E" if e in ents else " "
            if i < NX:
                c = (i, j - 1)
                row += ("###" if c not in inside else " R " if c in rooms
                        else f" {diag[c]} " if c in diag else "   ")
        lines.append(row)
    return "\n".join(lines)


# ======================================================================================
# PLAN  (prim dicts; no pxr)
# ======================================================================================

def build_plan(layout, tarp=False, standalone=True):
    """Maze prims in the maze frame. standalone=True adds the floor slab, apron courtyard
    and SpawnMarker (the rrl2026_maze_s<seed>.usd worlds); standalone=False returns only
    /World/Maze/* for composition into the full course (caller offsets it)."""
    W, H = NX * CELL, NY * CELL
    cx0, cx1, cy0, cy1 = -APRON, W + APRON, -APRON, H + APRON
    t, half = WALL_T, WALL_T / 2.0
    prims = []
    if standalone:
        prims.append(box("/World/Floor", cx0 - COURT_T, cx1 + COURT_T, cy0 - COURT_T, cy1 + COURT_T,
                         -SLAB_T, 0.0, COL_FLOOR))
        prims += [
            box("/World/Courtyard/South", cx0 - COURT_T, cx1 + COURT_T, cy0 - COURT_T, cy0, 0.0, COURT_H, COL_COURT),
            box("/World/Courtyard/North", cx0 - COURT_T, cx1 + COURT_T, cy1, cy1 + COURT_T, 0.0, COURT_H, COL_COURT),
            box("/World/Courtyard/West", cx0 - COURT_T, cx0, cy0, cy1, 0.0, COURT_H, COL_COURT),
            box("/World/Courtyard/East", cx1, cx1 + COURT_T, cy0, cy1, 0.0, COURT_H, COL_COURT),
        ]
    for i, j in layout["inside"]:
        prims.append(box(f"/World/Maze/Tiles/Tile_{i}_{j}", i * CELL, (i + 1) * CELL,
                         j * CELL, (j + 1) * CELL, 0.0, TILE_T, COL_TILE))
    for k, i, j in sorted(layout["walls_boundary"] + layout["walls_interior"]):
        (x0, y0), (x1, y1) = _edge_seg((k, i, j))
        prims.append(box(f"/World/Maze/Walls/{k.upper()}_{i}_{j}", x0 - half, x1 + half,
                         y0 - half, y1 + half, 0.0, WALL_H, COL_WALL))
    # (tiles and walls above)

    # Hallway diagonals: board corners stay BOARD_CLEAR inside the wall faces.
    s = math.sqrt(2.0) * (CELL / 2.0 - half - BOARD_CLEAR)
    d = s - DIAG_BOARD_L / 2.0 - BOARD_W
    for dg in layout["diagonals"]:
        i, j = dg["cell"]
        ccx, ccy = (i + 0.5) * CELL, (j + 0.5) * CELL
        yaw = 45.0 if dg["diag"] == "a" else -45.0
        ux, uy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        for tag, sgn in (("a", 1.0), ("b", -1.0)):
            bx = ccx + sgn * (d * ux - (BOARD_W / 2.0) * uy)
            by = ccy + sgn * (d * uy + (BOARD_W / 2.0) * ux)
            prims.append(obox(f"/World/Maze/Terrain/Diag_{i}_{j}_{tag}", (bx, by, TILE_T + BOARD_H / 2.0),
                              (DIAG_BOARD_L, BOARD_W, BOARD_H), (0.0, 0.0, yaw), COL_BOARD))

    # Room terrain: "+" of overlapping 1.30 m boards through the room centre vertex.
    rd = CELL - half - BOARD_CLEAR - ROOM_BOARD_L / 2.0
    for k, room in enumerate(layout["rooms"]):
        i0, j0 = min(room)
        rcx, rcy = (i0 + 1) * CELL, (j0 + 1) * CELL
        for tag, sgn in (("a", 1.0), ("b", -1.0)):
            prims.append(obox(f"/World/Maze/Terrain/Room{k}_X{tag}",
                              (rcx + sgn * rd, rcy + sgn * BOARD_W / 2.0, TILE_T + BOARD_H / 2.0),
                              (ROOM_BOARD_L, BOARD_W, BOARD_H), (0.0, 0.0, 0.0), COL_BOARD))
            prims.append(obox(f"/World/Maze/Terrain/Room{k}_Y{tag}",
                              (rcx + sgn * BOARD_W / 2.0, rcy + sgn * rd, TILE_T + BOARD_H / 2.0),
                              (ROOM_BOARD_L, BOARD_W, BOARD_H), (0.0, 0.0, 90.0), COL_BOARD))

    for f in layout["fiducials"]:
        x, y, z = f["xyz"]
        prims.append(cyl(f"/World/Maze/Fiducials/{f['level'].title()}_{f['id']}",
                         (x, y, z), FID_R, FID_LEN, COL_FID))
    if tarp:
        prims.append(box("/World/Maze/Tarp", -t, W + t, -t, H + t, WALL_H, WALL_H + TARP_T, COL_TARP))
    if standalone:
        sx, sy, sz = layout["spawn"]["xyz"]
        prims.append(marker("/World/SpawnMarker", sx, sy, sz, SPAWN_MARKER_R, COL_SPAWN))
    meta = {"version": WORLD_VERSION, "court": (cx0, cx1, cy0, cy1), "tarp": tarp}
    return prims, meta


def summary(layout):
    n_panels = len(layout["walls_boundary"]) + len(layout["walls_interior"])
    sx, sy, _ = layout["spawn"]["xyz"]
    return (f"seed {layout['seed']}: {len(layout['inside'])} cells, {n_panels} panels "
            f"({len(layout['walls_boundary'])} outline + {len(layout['walls_interior'])} interior, "
            f"budget {PANEL_BUDGET}), {layout['loops_added']} loop walls removed, "
            f"{len(layout['rooms'])} rooms, {len(layout['diagonals'])} diagonal cells, "
            f"{len(layout['dead_ends'])} dead ends, spawn ({sx:.2f},{sy:.2f}) yaw 0")


# ======================================================================================
# VALIDATION  (pxr required)
# ======================================================================================

def validate_usd(out_path, layout, prims, meta):
    boxes = world_bboxes(out_path)
    checks = []

    def check(name, ok, detail=""):
        checks.append(ok)
        print(f"  {'OK  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")

    print(f"VALIDATION {out_path}")
    basic_checks(out_path, prims, check)

    wall_boxes = [b for p, b in boxes.items() if p.startswith("/World/Maze/Walls/")]
    n_walls = len(layout["walls_boundary"]) + len(layout["walls_interior"])
    W, H = NX * CELL, NY * CELL
    tol = WALL_T / 2 + 1e-6
    in_fp = all(mn[0] >= -tol and mx[0] <= W + tol and mn[1] >= -tol and mx[1] <= H + tol
                and abs(mn[2]) < 1e-6 and abs(mx[2] - WALL_H) < 1e-6 for mn, mx in wall_boxes)
    check("maze walls", len(wall_boxes) == n_walls and in_fp and n_walls <= PANEL_BUDGET,
          f"{len(wall_boxes)} panels, z[0,{WALL_H}], inside footprint, budget {PANEL_BUDGET}")

    reach = reachable_cells(layout)
    inside = {tuple(c) for c in layout["inside"]}
    ent_cells = {next(c for c in _edge_cells(tuple(e)) if c in inside) for e in layout["entrances"]}
    check("connectivity", reach == inside and ent_cells <= reach,
          f"{len(reach)}/{len(inside)} cells reachable from entrance 0")

    colliders = {p: b for p, b in boxes.items() if p not in ("/World/SpawnMarker", "/World/Floor")}

    def blocked(x, y, z):
        return [p for p, (mn, mx) in colliders.items()
                if mn[0] <= x <= mx[0] and mn[1] <= y <= mx[1] and mn[2] <= z <= mx[2]]

    ent_block = {str(e): blocked(*_edge_mid(tuple(e)), 1.0) for e in layout["entrances"]}
    check("entrances open", not any(ent_block.values()),
          ", ".join(f"{e}->{b or 'clear'}" for e, b in ent_block.items()))

    sx, sy, _ = layout["spawn"]["xyz"]
    fp = (sx - 0.7, sx + 0.7, sy - 0.45, sy + 0.45, 0.05, 1.0)
    spawn_hits = [p for p, (mn, mx) in colliders.items()
                  if mx[0] > fp[0] and mn[0] < fp[1] and mx[1] > fp[2] and mn[1] < fp[3]
                  and mx[2] > fp[4] and mn[2] < fp[5]]
    check("spawn clearance", not spawn_hits, f"1.4x0.9 m footprint at ({sx:.2f},{sy:.2f}) "
          + (f"hits {spawn_hits}" if spawn_hits else "clear"))

    lim = CELL / 2 - WALL_T / 2
    bad = []
    for dg in layout["diagonals"]:
        i, j = dg["cell"]
        for tag in "ab":
            mn, mx = boxes[f"/World/Maze/Terrain/Diag_{i}_{j}_{tag}"]
            ccx, ccy = (i + 0.5) * CELL, (j + 0.5) * CELL
            if max(abs(mn[0] - ccx), abs(mx[0] - ccx), abs(mn[1] - ccy), abs(mx[1] - ccy)) > lim:
                bad.append((i, j, tag))
    check("diagonal boards inside cells", not bad, str(bad) if bad else f"{2 * len(layout['diagonals'])} boards")
    fid_ok = all(tuple(f["edge"]) in set(map(tuple, layout["walls_interior"])) for f in layout["fiducials"])
    check("fiducials on interior walls", fid_ok and len(layout["fiducials"]) == 2 * N_FID_PER_LEVEL,
          f"{len(layout['fiducials'])} cylinders (low z=1.0, high z=2.0)")
    cx0, cx1, cy0, cy1 = meta["court"]
    court_top = min(boxes[f"/World/Courtyard/{s}"][1][2] for s in ("North", "South", "East", "West"))
    fmn, fmx = boxes["/World/Floor"]
    check("containment", court_top > WALL_H and fmn[0] <= cx0 and fmx[0] >= cx1
          and fmn[1] <= cy0 and fmx[1] >= cy1 and abs(fmx[2]) < 1e-6,
          f"courtyard {court_top:.1f} m tall, floor slab covers x[{cx0:.1f},{cx1:.1f}] y[{cy0:.1f},{cy1:.1f}]")
    passed = all(checks)
    print(f"  RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


# ======================================================================================
# OUTPUTS
# ======================================================================================

def write_json(path, layout, meta):
    sx, sy, sz = layout["spawn"]["xyz"]
    doc = {
        "world": "rrl2026_maze", "version": WORLD_VERSION, "seed": layout["seed"],
        "frame": "x east (11 cells), y north (4 cells), origin maze SW grid corner, z=0 floor top",
        "hall_origin_xy": HALL_ORIGIN, "cell": CELL, "grid": [NX, NY], "wall_h": WALL_H,
        "wall_t": WALL_T, "tile_t": TILE_T, "tarp": meta["tarp"],
        "courtyard": dict(zip(("xmin", "xmax", "ymin", "ymax"), meta["court"])),
        "inside_cells": layout["inside"], "rooms": layout["rooms"],
        "entrances": [{"edge": list(e), "segment": _edge_seg(tuple(e))} for e in layout["entrances"]],
        "walls": [{"edge": list(e), "segment": _edge_seg(tuple(e)), "outline": e in layout["walls_boundary"]}
                  for e in sorted(layout["walls_boundary"] + layout["walls_interior"])],
        "diagonals": layout["diagonals"], "fiducials": layout["fiducials"],
        "dead_end_cells": layout["dead_ends"],
        "spawn": {"xyz": [sx, sy, sz], "yaw": layout["spawn"]["yaw"],
                  "launcher_spawn_z": SPAWN_MARKER_R + 0.6},
        "ascii": ascii_map(layout).split("\n"),
    }
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)


def write_preview(path, layout):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    W, H = NX * CELL, NY * CELL
    inside = {tuple(c) for c in layout["inside"]}
    fig, ax = plt.subplots(figsize=(14, 6.6), dpi=100)
    ax.add_patch(Rectangle((-APRON, -APRON), W + 2 * APRON, H + 2 * APRON, fc="0.85", ec="0.3", lw=3))
    for i in range(NX):
        for j in range(NY):
            fc = "#e8d44d" if (i, j) in inside else "0.75"
            ax.add_patch(Rectangle((i * CELL, j * CELL), CELL, CELL, fc=fc, ec="0.6", lw=0.4))
    for room in layout["rooms"]:
        i0, j0 = min(room)
        ax.add_patch(Rectangle((i0 * CELL, j0 * CELL), 2 * CELL, 2 * CELL, fc="#f5b041", ec="none", alpha=0.5))
        c = ((i0 + 1) * CELL, (j0 + 1) * CELL)
        r = CELL - 0.1
        ax.plot([c[0] - r, c[0] + r], [c[1], c[1]], color="#7b4a1f", lw=3)
        ax.plot([c[0], c[0]], [c[1] - r, c[1] + r], color="#7b4a1f", lw=3)
    for dg in layout["diagonals"]:
        i, j = dg["cell"]
        x0, y0 = i * CELL + 0.08, j * CELL + 0.08
        x1, y1 = (i + 1) * CELL - 0.08, (j + 1) * CELL - 0.08
        ax.plot([x0, x1], [y0, y1] if dg["diag"] == "a" else [y1, y0], color="#7b4a1f", lw=3)
    for e in layout["walls_boundary"] + layout["walls_interior"]:
        (x0, y0), (x1, y1) = _edge_seg(tuple(e))
        ax.plot([x0, x1], [y0, y1], color="k", lw=4, solid_capstyle="projecting")
    for n, e in enumerate(layout["entrances"]):
        x, y = _edge_mid(tuple(e))
        ax.text(x, y, f"E{n}", color="white", ha="center", va="center", fontsize=9, weight="bold",
                bbox=dict(boxstyle="round", fc="green", lw=0))
    for f in layout["fiducials"]:
        x, y, _ = f["xyz"]
        col = "tab:blue" if f["level"] == "high" else "tab:green"
        ax.add_patch(Circle((x, y), FID_R, fc=col, ec="k", zorder=5))
        ax.text(x, y, str(f["id"]), color="white", ha="center", va="center", fontsize=7, zorder=6)
    sx, sy, _ = layout["spawn"]["xyz"]
    ax.annotate("", xy=(sx + 0.6, sy), xytext=(sx - 0.3, sy),
                arrowprops=dict(arrowstyle="-|>", color="red", lw=3))
    ax.text(sx, sy - 0.35, "spawn", color="red", ha="center", fontsize=8)
    ax.set_xlim(-APRON - 0.3, W + APRON + 0.3)
    ax.set_ylim(-APRON - 0.3, H + APRON + 0.3)
    ax.set_aspect("equal")
    ax.set_title(f"rrl2026_maze seed {layout['seed']}: walls (black, 2.2 m), fiducials "
                 f"(blue high 2 m / green low 1 m), diagonals + room crosses (brown, 10 cm)", fontsize=9)
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


# ======================================================================================
# MAIN
# ======================================================================================

def main():
    ap = argparse.ArgumentParser(description="Author seeded RoboCup Rescue 2026 maze stages.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1], help="layout seeds (default: 1)")
    ap.add_argument("--out-dir", default=ASSETS_DIR, help=f"output directory (default: {ASSETS_DIR})")
    ap.add_argument("--tarp", action="store_true", help="add the blackout tarp roof at z=2.2 m")
    ap.add_argument("--preview", metavar="DIR", help="also write a top-down PNG per seed into DIR")
    ap.add_argument("--print-plan", action="store_true", help="layout + prim listing only (no pxr)")
    args = ap.parse_args()

    jobs = []
    for seed in args.seeds:
        layout = build_layout(seed)
        prims, meta = build_plan(layout, tarp=args.tarp)
        print(summary(layout))
        print(ascii_map(layout))
        jobs.append((layout, prims, meta))
        if args.print_plan:
            print_plan(prims, title=f"seed {layout['seed']}: ")
    if args.print_plan:
        return 0

    simulation_app = None
    result = 0
    try:
        simulation_app = import_pxr_or_kit()
        os.makedirs(args.out_dir, exist_ok=True)
        for layout, prims, meta in jobs:
            stem = f"rrl2026_maze_s{layout['seed']}" + ("_tarp" if args.tarp else "")
            usd = os.path.join(args.out_dir, stem + ".usd")
            author_usd(prims, usd)
            write_json(os.path.join(args.out_dir, stem + ".json"), layout, meta)
            if args.preview:
                os.makedirs(args.preview, exist_ok=True)
                write_preview(os.path.join(args.preview, stem + ".png"), layout)
            if not validate_usd(usd, layout, prims, meta):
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
