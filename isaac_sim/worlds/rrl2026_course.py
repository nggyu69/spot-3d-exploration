#!/usr/bin/env python3
# rrl2026_course.py — author the full RoboCup Rescue Robot League 2026 arena (Incheon) stage.
#
# COMPOSITION (all in the HALL FRAME: x east, y north, z up, meters; origin = hall SW floor
# corner, z = 0 hall floor top; derived from the league's SketchUp model "RoboCup2026v5"):
#   * rrl2026_lanes.py   six terrain lanes: shifty gravel, diagonal K-rails, half-cubic
#                         stepfields (south row), pitch/roll ramps, center in alleys,
#                         pallets & pipes (east column)                  -> /World/Lanes/*
#   * rrl2026_access.py  push/pull door, stairs + pallet climb, avoid path -> /World/Access/*
#   * rrl2026_maze.py    seeded maze (official 2026 wall layout unpublished), placed at its
#                         measured hall position HALL_ORIGIN                -> /World/Maze/*
#   * here: hall floor slab, hall perimeter wall (containment: lidar never sees a void),
#     SpawnMarker on open hall floor facing the lanes (launcher yaw 0 = +x).
# Team tables, chairs, people and the RMRC area of the SketchUp hall are deliberately omitted.
#
# USAGE:
#   python3 rrl2026_course.py                  # maze seed 1 -> ../assets/rrl2026_course_m1.{usd,json}
#   python3 rrl2026_course.py --maze-seed 2 --tarp
#   python3 rrl2026_course.py --print-plan
# Run in sim:  SPOT_ENV_USD=/isaac-sim/rrl2026_course_m1.usd isaac_sim/run_isaac_stack_v6.sh
# Every lane end zone is listed in the JSON sidecar ("spawn_points") for SPOT_SPAWN_XYZ /
# SPOT_SPAWN_YAW (launcher spawn z = surface z + ~0.6).
#
# Deterministic: same maze seed + module constants -> same prim graph.

import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rrl2026_access as access  # noqa: E402
import rrl2026_lanes as lanes  # noqa: E402
import rrl2026_maze as maze  # noqa: E402
from rrl_common import (author_usd, basic_checks, box, import_pxr_or_kit, marker,  # noqa: E402
                        offset_prims, print_plan, world_bboxes)

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.normpath(os.path.join(HERE, "..", "assets"))

# ======================================================================================
# PARAMETERS
# ======================================================================================

WORLD_VERSION = 1
HALL_X, HALL_Y = 38.08, 35.05   # SketchUp hall floor extent (maze is flush with its NE corner)
NE_MARGIN = 1.0         # extra floor north/east of the maze so its outline entrances open onto floor
HALL_WALL_H = 3.2       # > belay arches (3.06 m) and > any on-course sensor height (~2 m)
HALL_WALL_T = 0.20
SLAB_T = 0.20
SPAWN = (29.0, 12.0)    # open hall floor, 4.5 m west of the east lane column, facing +x
SPAWN_MARKER_R = 0.10   # launcher spawn z = 0.7 m
COL_FLOOR = (0.55, 0.55, 0.58)
COL_HALL = (0.40, 0.40, 0.43)
COL_SPAWN = (0.20, 0.85, 0.30)

X1, Y1 = HALL_X + NE_MARGIN, HALL_Y + NE_MARGIN


# ======================================================================================
# PLAN
# ======================================================================================

def build_plan(maze_seed, tarp=False):
    t = HALL_WALL_T
    prims = [box("/World/Floor", -t, X1 + t, -t, Y1 + t, -SLAB_T, 0.0, COL_FLOOR),
             box("/World/Hall/South", -t, X1 + t, -t, 0.0, 0.0, HALL_WALL_H, COL_HALL),
             box("/World/Hall/North", -t, X1 + t, Y1, Y1 + t, 0.0, HALL_WALL_H, COL_HALL),
             box("/World/Hall/West", -t, 0.0, 0.0, Y1, 0.0, HALL_WALL_H, COL_HALL),
             box("/World/Hall/East", X1, X1 + t, 0.0, Y1, 0.0, HALL_WALL_H, COL_HALL)]
    lane_prims, lane_info = lanes.build()
    access_prims, access_info = access.build()
    layout = maze.build_layout(maze_seed)
    maze_prims, maze_meta = maze.build_plan(layout, tarp=tarp, standalone=False)
    offset_prims(maze_prims, *maze.HALL_ORIGIN)
    prims += lane_prims + access_prims + maze_prims
    prims.append(marker("/World/SpawnMarker", SPAWN[0], SPAWN[1], 0.0, SPAWN_MARKER_R, COL_SPAWN))
    elements = {**lane_info["elements"], **access_info["elements"]}
    ox, oy = maze.HALL_ORIGIN
    elements["Maze"] = {
        "bbox": [ox, ox + maze.NX * maze.CELL, oy, oy + maze.NY * maze.CELL],
        "top_z": maze.WALL_H,
        "end_zones": [[ox + layout["spawn"]["xyz"][0], oy + layout["spawn"]["xyz"][1], 0.0, 0.0]],
        "notes": f"seed {maze_seed}; entrance 0 on the west side; layout in rrl2026_maze_s{maze_seed}.json",
    }
    modules = {"lanes": lane_prims, "access": access_prims, "maze": maze_prims}
    return prims, {"layout": layout, "elements": elements, "modules": modules, "tarp": tarp}


# ======================================================================================
# VALIDATION
# ======================================================================================

def _overlap(a, b, eps=1e-3):
    (amn, amx), (bmn, bmx) = a, b
    return all(amx[i] - bmn[i] > eps and bmx[i] - amn[i] > eps for i in range(3))


def validate(out_path, prims, meta):
    boxes = world_bboxes(out_path)
    checks = []

    def check(name, ok, detail=""):
        checks.append(ok)
        print(f"  {'OK  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")

    print(f"VALIDATION {out_path}")
    basic_checks(out_path, prims, check)

    course = {p: b for p, b in boxes.items()
              if p.startswith(("/World/Lanes/", "/World/Access/", "/World/Maze/"))}
    xs0 = min(b[0][0] for b in course.values()); xs1 = max(b[1][0] for b in course.values())
    ys0 = min(b[0][1] for b in course.values()); ys1 = max(b[1][1] for b in course.values())
    zmax = max(b[1][2] for b in course.values())
    fmn, fmx = boxes["/World/Floor"]
    wall_top = min(boxes[f"/World/Hall/{s}"][1][2] for s in ("North", "South", "East", "West"))
    check("containment", fmn[0] <= xs0 and fmx[0] >= xs1 and fmn[1] <= ys0 and fmx[1] >= ys1
          and 0.0 <= xs0 and xs1 <= X1 and 0.0 <= ys0 and ys1 <= Y1 and wall_top > zmax,
          f"course x[{xs0:.2f},{xs1:.2f}] y[{ys0:.2f},{ys1:.2f}] top {zmax:.2f} m inside hall "
          f"x[0,{X1:.2f}] y[0,{Y1:.2f}], wall {wall_top:.1f} m")

    # No module may intrude into another (maze vs lanes vs access): pairwise AABB overlap.
    groups = {m: [boxes[p["path"]] for p in ps] for m, ps in meta["modules"].items()}
    names = {m: [p["path"] for p in ps] for m, ps in meta["modules"].items()}
    clashes = []
    keys = sorted(groups)
    for ia, a in enumerate(keys):
        for b in keys[ia + 1:]:
            for pa, ba in zip(names[a], groups[a]):
                for pb, bb in zip(names[b], groups[b]):
                    if _overlap(ba, bb):
                        clashes.append((pa, pb))
    check("no inter-module intrusion", not clashes,
          f"{len(clashes)} clashes, e.g. {clashes[:3]}" if clashes else "lanes / access / maze disjoint")

    layout = meta["layout"]
    inside = {tuple(c) for c in layout["inside"]}
    reach = maze.reachable_cells(layout)
    check("maze connectivity", reach == inside, f"{len(reach)}/{len(inside)} cells from entrance 0")

    colliders = {p: b for p, b in boxes.items() if p not in ("/World/Floor", "/World/SpawnMarker")}

    def clear_box(x0, x1, y0, y1, z0, z1):
        return [p for p, (mn, mx) in colliders.items()
                if mx[0] > x0 and mn[0] < x1 and mx[1] > y0 and mn[1] < y1 and mx[2] > z0 and mn[2] < z1]

    ox, oy = maze.HALL_ORIGIN
    blocked = {}
    for e in layout["entrances"]:
        e = tuple(e)
        mx_, my_ = maze._edge_mid(e)
        cell = next(c for c in maze._edge_cells(e) if c in inside)
        cx, cy = (cell[0] + 0.5) * maze.CELL, (cell[1] + 0.5) * maze.CELL
        nx, ny = mx_ - cx, my_ - cy                       # outward normal * CELL/2
        n = (nx ** 2 + ny ** 2) ** 0.5
        px, py = ox + mx_ + 0.6 * nx / n, oy + my_ + 0.6 * ny / n   # 0.6 m outside the opening
        hits = clear_box(px - 0.3, px + 0.3, py - 0.3, py + 0.3, 0.3, 1.0)
        blocked[str(e)] = hits if (0.3 <= px <= X1 - 0.3 and 0.3 <= py <= Y1 - 0.3) else ["outside hall"]
    check("maze entrances reachable from hall floor", not any(blocked.values()),
          ", ".join(f"{e}->{h[:2] or 'clear'}" for e, h in blocked.items()))

    sx, sy = SPAWN
    hits = clear_box(sx - 0.7, sx + 0.7, sy - 0.45, sy + 0.45, 0.05, 1.0)
    check("spawn clearance", not hits, f"1.4x0.9 m at ({sx},{sy}) " + (f"hits {hits[:3]}" if hits else "clear"))
    passed = all(checks)
    print(f"  RESULT: {'PASS' if passed else 'FAIL'}")
    return passed


def write_json(path, maze_seed, meta):
    spawn_points = {name: el["end_zones"] for name, el in meta["elements"].items()}
    doc = {
        "world": "rrl2026_course", "version": WORLD_VERSION, "maze_seed": maze_seed,
        "frame": "hall: x east, y north, origin hall SW floor corner, z=0 floor top",
        "hall": {"xmin": 0.0, "xmax": X1, "ymin": 0.0, "ymax": Y1, "wall_h": HALL_WALL_H},
        "spawn": {"xyz": [SPAWN[0], SPAWN[1], 0.0], "yaw": 0.0, "launcher_spawn_z": SPAWN_MARKER_R + 0.6},
        "elements": meta["elements"],
        "spawn_points": spawn_points,
        "maze_origin_xy": list(maze.HALL_ORIGIN),
        "maze_layout_json": f"rrl2026_maze_s{maze_seed}.json",
        "door_open": access.DOOR_OPEN, "tarp": meta["tarp"],
    }
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description="Author the full RoboCup Rescue 2026 arena stage.")
    ap.add_argument("--maze-seed", type=int, default=1)
    ap.add_argument("--tarp", action="store_true", help="add the maze blackout tarp roof")
    ap.add_argument("--out-dir", default=ASSETS_DIR)
    ap.add_argument("--print-plan", action="store_true")
    args = ap.parse_args()

    prims, meta = build_plan(args.maze_seed, tarp=args.tarp)
    counts = {m: len(ps) for m, ps in meta["modules"].items()}
    print(f"course (maze seed {args.maze_seed}): {len(prims)} prims, by module {counts}")
    if args.print_plan:
        print_plan(prims)
        return 0
    app = None
    try:
        app = import_pxr_or_kit()
        stem = f"rrl2026_course_m{args.maze_seed}" + ("_tarp" if args.tarp else "")
        usd = os.path.join(args.out_dir, stem + ".usd")
        author_usd(prims, usd)
        write_json(os.path.join(args.out_dir, stem + ".json"), args.maze_seed, meta)
        return 0 if validate(usd, prims, meta) else 1
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        if app is not None:
            sys.stdout.flush()
            app.close()


if __name__ == "__main__":
    sys.exit(main())
