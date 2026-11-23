#!/usr/bin/env python3
"""rrl_ground_truth.py -- ground-truth maps for the RoboCup Rescue 2026 sim worlds.

Reads an authored world USD (rrl2026_course_m<seed>.usd, rrl2026_maze_s<seed>.usd, or any
static-collider stage) and samples every collider surface exactly as Isaac simulates it.
Writes, into --out-dir, with prefix <stem>_gt:
  .ply         3D reference cloud, ASCII PLY (x y z red green blue), the format the 2026 rules
               score team maps against (coverage + mean cloud-to-cloud error). Visible surfaces
               only (downward-facing faces and the floor slab's sides/bottom are dropped),
               voxel-downsampled to --voxel. Colours = the prims' display colours.
  _height.npy  top-down height map (float32, row 0 = max y): highest surface point per cell at
               or below --z-cap (overhead belay beams etc. excluded); NaN = no geometry.
  _occ.pgm/.yaml  2D occupancy for ROS map_server: occupied where the height range inside a
               3x3 cell window exceeds --step (walls, railings, posts, steps taller than a
               legged robot steps), free elsewhere, unknown where there is no geometry.
               15-deg slopes (1.3 cm per 5 cm cell) and 10-15 cm step-overs stay free at the
               default 0.20 m step.
  _meta.json   grid origin/resolution, crop, frame, parameters, counts.
  .png         height map + occupancy preview.

Frames: world (hall) frame by default. --start-frame applies the rules' map frame to the PLY:
origin at the centre of the robot's FRONT at floor height, +Y = robot heading, Z up.
"spawn" reads the spawn pose from the world's JSON sidecar (<stem>.json next to the USD);
or pass "x,y,yaw_rad". --front-offset is the distance from the spawn point to the robot front.

Usage:
  python3 tools/rrl_ground_truth.py isaac_sim/assets/rrl2026_course_m1.usd
  python3 tools/rrl_ground_truth.py isaac_sim/assets/rrl2026_maze_s1.usd --start-frame spawn
  # maze-only reference inside the full course (maze rectangle from the course JSON):
  python3 tools/rrl_ground_truth.py isaac_sim/assets/rrl2026_course_m1.usd \
      --crop 24.68 38.09 30.17 35.05 --tag maze --start-frame 23.18,33.218,0
Needs pxr (usd-core), numpy, scipy; matplotlib for the preview.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from scipy import ndimage

CUBE_FACES = ((0, 4, 6, 2), (1, 3, 7, 5), (0, 1, 5, 4), (2, 6, 7, 3), (0, 2, 3, 1), (4, 5, 7, 6))
CYL_SEGMENTS = 32
CHUNK = 2_000_000          # samples per processing chunk


def _world_matrix(prim):
    from pxr import Usd, UsdGeom
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))


def _to_world(pts, m):
    return np.c_[pts, np.ones(len(pts))] @ m[:, :3]


def _quads_to_tris(faces):
    tris = []
    for f in faces:
        tris += [(f[0], f[i], f[i + 1]) for i in range(1, len(f) - 1)]
    return np.array(tris, dtype=np.int64)


def _orient_out(v, tris, centre):
    """Flip triangles of a convex solid whose normal points toward its centre."""
    a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    n = np.cross(b - a, c - a)
    inward = np.einsum("ij,ij->i", n, (a + b + c) / 3.0 - centre) < 0
    tris[inward] = tris[inward][:, [0, 2, 1]]
    return tris


def triangles(stage_path):
    """Yield (path, world triangles (n,3,3), rgb) for every collider gprim."""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(stage_path)
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        m = _world_matrix(prim)
        col = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
        rgb = tuple(int(round(255 * c)) for c in col[0]) if col else (180, 180, 180)
        if prim.IsA(UsdGeom.Cube):
            h = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2.0
            local = np.array([[(-h, h)[i & 1], (-h, h)[(i >> 1) & 1], (-h, h)[(i >> 2) & 1]] for i in range(8)])
            v = _to_world(local, m)
            tris = _orient_out(v, _quads_to_tris(CUBE_FACES), v.mean(0))
        elif prim.IsA(UsdGeom.Cylinder):
            g = UsdGeom.Cylinder(prim)
            r, hh, axis = g.GetRadiusAttr().Get(), g.GetHeightAttr().Get() / 2.0, g.GetAxisAttr().Get()
            ang = np.linspace(0, 2 * math.pi, CYL_SEGMENTS, endpoint=False)
            ring = np.c_[r * np.cos(ang), r * np.sin(ang)]
            local = np.r_[np.c_[ring, -hh * np.ones(CYL_SEGMENTS)], np.c_[ring, hh * np.ones(CYL_SEGMENTS)],
                          [[0, 0, -hh], [0, 0, hh]]]
            perm = {"X": [2, 0, 1], "Y": [1, 2, 0], "Z": [0, 1, 2]}[axis]
            local = local[:, perm]
            n = CYL_SEGMENTS
            faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
            faces += [(2 * n, (i + 1) % n, i) for i in range(n)] + [(2 * n + 1, n + i, n + (i + 1) % n) for i in range(n)]
            v = _to_world(local, m)
            tris = _orient_out(v, _quads_to_tris(faces), v.mean(0))
        elif prim.IsA(UsdGeom.Mesh):
            g = UsdGeom.Mesh(prim)
            v = _to_world(np.array(g.GetPointsAttr().Get(), dtype=np.float64), m)
            counts, idx = g.GetFaceVertexCountsAttr().Get(), list(g.GetFaceVertexIndicesAttr().Get())
            faces, k = [], 0
            for c in counts:
                faces.append(idx[k:k + c])
                k += c
            tris = _quads_to_tris(faces)
        else:
            continue
        yield prim.GetPath().pathString, v[tris], rgb


def _lattice(n):
    """Barycentric weights of a triangular lattice with n intervals per edge."""
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = (i + j) <= n
    i, j = i[keep], j[keep]
    return np.c_[n - i - j, i, j].astype(np.float64) / n


def sample(tri, spacing):
    """Deterministic lattice samples: every triangle edge is divided into intervals no longer
    than `spacing`, so every grid cell of size >= 2*spacing that a triangle covers gets a point
    (random sampling leaves some cells empty). Yields (points, triangle index) batches."""
    edges = np.stack([np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
                      np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
                      np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)], 1).max(1)
    nsub = np.maximum(1, np.ceil(edges / spacing)).astype(np.int64)
    for n in np.unique(nsub):
        sel = np.nonzero(nsub == n)[0]
        w = _lattice(int(n))
        step = max(1, CHUNK // len(w))
        for s in range(0, len(sel), step):
            idx = sel[s:s + step]
            p = np.einsum("kv,tvd->tkd", w, tri[idx]).reshape(-1, 3)
            yield p, np.repeat(idx, len(w))


def start_transform(spec, usd_path, front_offset):
    """Rules map frame: origin at the robot front centre on the floor, +Y = heading, Z up."""
    if spec == "spawn":
        doc = json.load(open(os.path.splitext(usd_path)[0] + ".json"))
        (x, y, _), yaw = doc["spawn"]["xyz"], doc["spawn"]["yaw"]
    else:
        x, y, yaw = (float(v) for v in spec.split(","))
    fx, fy = math.cos(yaw), math.sin(yaw)
    origin = (x + front_offset * fx, y + front_offset * fy)
    return {"origin_xy": origin, "yaw": yaw, "forward": (fx, fy), "right": (fy, -fx)}


def apply_start(pts, tf):
    d = pts[:, :2] - np.array(tf["origin_xy"])
    return np.c_[d @ np.array(tf["right"]), d @ np.array(tf["forward"]), pts[:, 2]]


def main():
    ap = argparse.ArgumentParser(description="Ground-truth PLY / height map / occupancy from a world USD.")
    ap.add_argument("usd")
    ap.add_argument("--out-dir", default=None, help="default: <usd dir>/ground_truth")
    ap.add_argument("--tag", default="", help="suffix for output names (e.g. 'maze' with --crop)")
    ap.add_argument("--res", type=float, default=0.05, help="height/occupancy cell size [m]")
    ap.add_argument("--voxel", type=float, default=0.05, help="PLY voxel size [m]")
    ap.add_argument("--z-cap", type=float, default=1.5, help="height map ignores geometry above [m]")
    ap.add_argument("--step", type=float, default=0.20, help="occupied if 3x3 height range exceeds [m]")
    ap.add_argument("--crop", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"))
    ap.add_argument("--start-frame", default=None, help="'spawn' or 'x,y,yaw_rad' (PLY only)")
    ap.add_argument("--front-offset", type=float, default=0.55, help="spawn point -> robot front [m] (Spot ~0.55)")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.usd))[0] + (f"_{args.tag}" if args.tag else "") + "_gt"
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.usd)), "ground_truth")
    os.makedirs(out_dir, exist_ok=True)

    prims = list(triangles(args.usd))
    allv = np.concatenate([t.reshape(-1, 3) for _, t, _ in prims])
    if args.crop:
        x0, x1, y0, y1 = args.crop
    else:
        x0, y0 = allv[:, :2].min(0)
        x1, y1 = allv[:, :2].max(0)
    W, H = int(math.ceil((x1 - x0) / args.res)), int(math.ceil((y1 - y0) / args.res))
    hm = np.full(H * W, -np.inf, dtype=np.float64)
    spacing = min(args.res, args.voxel) / 2.0
    vox_keys, vox_pts, vox_rgb = [], [], []
    n_samples = 0
    for path, tri, rgb in prims:
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        nz = np.cross(b - a, c - a)
        nz = nz[:, 2] / np.maximum(np.linalg.norm(nz, axis=1), 1e-12)
        floor = path == "/World/Floor"
        for p, ti in sample(tri, spacing):
            n_samples += len(p)
            inb = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)
            up = nz[ti] > -0.5                     # downward faces never define the top surface
            # height map: every non-downward surface point at or below the cap
            hsel = inb & up & (p[:, 2] <= args.z_cap)
            ix = ((p[hsel, 0] - x0) / args.res).astype(np.int64)
            iy = ((y1 - p[hsel, 1]) / args.res).astype(np.int64)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            np.maximum.at(hm, iy[ok] * W + ix[ok], p[hsel][ok, 2])
            # cloud: visible surfaces only
            vis = inb & up & (p[:, 2] > -0.01) & ~(floor & (p[:, 2] < -1e-6))
            q = p[vis]
            if len(q):
                k = np.floor(q / args.voxel).astype(np.int64)
                key = (k[:, 0] + (1 << 20)) * (1 << 42) + (k[:, 1] + (1 << 20)) * (1 << 21) + (k[:, 2] + (1 << 20))
                key, first = np.unique(key, return_index=True)
                vox_keys.append(key)
                vox_pts.append(q[first])
                vox_rgb.append(np.tile(np.array(rgb, dtype=np.uint8), (len(first), 1)))
    keys = np.concatenate(vox_keys)
    keys, first = np.unique(keys, return_index=True)
    cloud = np.concatenate(vox_pts)[first]
    colors = np.concatenate(vox_rgb)[first]

    hm = hm.reshape(H, W)
    known = np.isfinite(hm)
    hfill = np.where(known, hm, np.nan)
    hmax = ndimage.maximum_filter(np.where(known, hm, -1e9), size=3)
    hmin = ndimage.minimum_filter(np.where(known, hm, 1e9), size=3)
    occ = known & ((hmax - hmin) > args.step)
    pgm = np.full((H, W), 205, dtype=np.uint8)
    pgm[known] = 254
    pgm[occ] = 0

    tf = None
    if args.start_frame:
        tf = start_transform(args.start_frame, args.usd, args.front_offset)
        cloud = apply_start(cloud, tf)

    ply = os.path.join(out_dir, stem + ".ply")
    with open(ply, "w") as f:
        f.write("ply\nformat ascii 1.0\ncomment rrl_ground_truth.py reference cloud\n"
                f"comment source {os.path.basename(args.usd)} frame {'start' if tf else 'world'}\n"
                f"element vertex {len(cloud)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(f, np.c_[cloud, colors], fmt="%.4f %.4f %.4f %d %d %d")
    np.save(os.path.join(out_dir, stem + "_height.npy"), hfill.astype(np.float32))
    pgm_path = os.path.join(out_dir, stem + "_occ.pgm")
    with open(pgm_path, "wb") as f:
        f.write(f"P5\n{W} {H}\n255\n".encode())
        f.write(pgm.tobytes())
    with open(os.path.join(out_dir, stem + "_occ.yaml"), "w") as f:
        f.write(f"image: {os.path.basename(pgm_path)}\nmode: trinary\nresolution: {args.res}\n"
                f"origin: [{x0:.4f}, {y0:.4f}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    meta = {
        "source_usd": os.path.basename(args.usd), "frame_height_occ": "world (hall/maze stage frame)",
        "grid": {"x0": x0, "y0": y0, "x1": x0 + W * args.res, "y1": y0 + H * args.res,
                 "res": args.res, "shape_hw": [H, W], "row0": "max y"},
        "z_cap": args.z_cap, "step": args.step, "voxel": args.voxel, "crop": args.crop,
        "ply_frame": ({"type": "start", **tf} if tf else {"type": "world"}),
        "counts": {"prims": len(prims), "samples": n_samples, "ply_points": int(len(cloud)),
                   "cells_known": int(known.sum()), "cells_occupied": int(occ.sum())},
    }
    with open(os.path.join(out_dir, stem + "_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    if not args.no_preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ext = [x0, x0 + W * args.res, y0, y0 + H * args.res]
        aspect = (ext[3] - ext[2]) / (ext[1] - ext[0])
        fig, axs = plt.subplots(1, 2, figsize=(18, 9 * aspect + 1.5), dpi=100)
        im = axs[0].imshow(np.ma.masked_invalid(hfill), extent=ext, cmap="turbo", vmin=0, vmax=min(args.z_cap, 1.2),
                           interpolation="nearest")
        plt.colorbar(im, ax=axs[0], fraction=0.03, label="height [m]")
        axs[1].imshow(pgm, extent=ext, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axs[0].set_title(f"{stem}: height (<= {args.z_cap} m)")
        axs[1].set_title(f"occupancy (step > {args.step} m): black occupied, grey unknown")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, stem + ".png"))
    print(f"{stem}: {len(prims)} prims, {n_samples:,} samples -> {len(cloud):,} PLY points "
          f"({'start' if tf else 'world'} frame), grid {W}x{H} @ {args.res} m, "
          f"{int(occ.sum()):,} occupied / {int(known.sum()):,} known cells -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
