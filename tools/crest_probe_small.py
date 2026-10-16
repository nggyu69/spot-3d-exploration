#!/usr/bin/env python3
"""crest_probe.py -- the acceptance instrument for the dune-crest mapper fixes
(isaac_stack_integration_plan.md section 13).

Takes ONE latched /map and ONE latched /nvblox_live/support_surface, and scores them against
the AUTHORED dune_world height field (ground truth, exported from dune_world.build_terrain()
as a 221x221 float32 .npy over +-13 m) plus the trajectory the robot actually walked.

Reported:
  1. TERRAIN-BAND TABLE -- FREE / OCCUPIED / UNKNOWN % of /map cells, bucketed by the GROUND
     TRUTH terrain height of the cell. The dune-crest band is the acceptance number: cells
     over real crests must classify FREE, not UNKNOWN, or A* detours around walkable dunes.
  2. FLOOR INTEGRITY -- occupied cells (and small 8-connected speckle clusters) on ground that
     is genuinely FLAT. Any rise here is a mapper artifact, not terrain.
  3. WALKED CELLS -- cells the robot's own footprint passed over. A cell you stood on cannot
     be an obstacle; occupied there is a false positive, by construction.
  4. SUPPORT SURFACE -- signed height error vs ground truth + coverage, i.e. whether adding a
     sensor degraded the 3D reconstruction the costmap band anchors to.

The evaluation region is every cell within --eval-r of the PLANNED waypoint polyline (NOT the
flown trajectory), so it is identical for every config being compared.

Usage:
  python3 crest_probe_small.py --truth /root/dune_small_ztrue.npy \
      --sidecar /root/dune_small_ztrue.json --traj /root/nav2x_logs/x.traj.csv \
      --wp "-5,0; -2,1; ..." --label expsmall0 --json /root/nav2x_logs/x.probe.json

DERIVED FROM crest_probe.py -- that file is UNMODIFIED and remains the instrument for the
24x24 m dune_world. The only difference here is that the ground-truth grid geometry is read
from the dune_small_ztrue.json sidecar instead of assuming a square HALF=13.0 grid.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

# ---------------------------------------------------------------------------------
# GEOMETRY: read from the dune_world_small sidecar, NOT hardcoded.
#
# crest_probe.py (the original, unmodified, still the instrument for the 24x24 world)
# assumes a SQUARE ground-truth grid: HALF = 13.0 and cell = 2*HALF/(shape[0]-1).
# dune_world_small is RECTANGULAR (14 x 10 m usable, 149 x 109 grid at a 0.10 m pitch),
# so both of those assumptions are wrong here. dune_world_small.py publishes the real
# extents in dune_small_ztrue.json; everything below is read from it.
# ---------------------------------------------------------------------------------
SIDECAR_PATH = os.environ.get('DUNE_SMALL_SIDECAR', '/root/dune_small_ztrue.json')

HALF_X = HALF_Y = CELL = USABLE_X = USABLE_Y = None   # set by load_sidecar()


def load_sidecar(path=None):
    """Bind the grid geometry globals from the sidecar written by dune_world_small.py."""
    global SIDECAR_PATH, HALF_X, HALF_Y, CELL, USABLE_X, USABLE_Y
    if path:
        SIDECAR_PATH = path
    with open(SIDECAR_PATH) as fh:
        s = json.load(fh)
    HALF_X = float(s['half_x'])
    HALF_Y = float(s['half_y'])
    CELL = float(s['cell'])
    USABLE_X = float(s['usable_half_x'])
    USABLE_Y = float(s['usable_half_y'])
    return s


def check_truth_shape(z):
    """The .npy and the sidecar must describe the same grid, or every index is silently
    off. Cheap assertion, catches a stale pairing immediately."""
    ei = int(round(2.0 * HALF_X / CELL)) + 1
    ej = int(round(2.0 * HALF_Y / CELL)) + 1
    if z.shape != (ei, ej):
        raise SystemExit("truth grid %s does not match sidecar %s (expected (%d, %d)) -- "
                         "stale .npy/.json pairing?" % (z.shape, SIDECAR_PATH, ei, ej))
BANDS = [(0.00, 0.05), (0.05, 0.10), (0.10, 0.15),
         (0.15, 0.20), (0.20, 0.25), (0.25, 0.40)]
FOOT_R = 0.30          # robot footprint radius for the walked-cell test (m)


class Grab(Node):
    def __init__(self):
        super().__init__('crest_probe')
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.map = None
        self.sf = None
        self.create_subscription(OccupancyGrid, '/map', self._m, latched)
        self.create_subscription(PointCloud2, '/nvblox_live/support_surface', self._s, latched)
        self.fr = None
        self.create_subscription(PointCloud2, '/nvblox_live/frontier_voxels', self._f, latched)

    def _m(self, m):
        self.map = m

    def _s(self, m):
        self.sf = m

    def _f(self, m):
        self.fr = m


def truth_at(z, xs, ys):
    """Bilinear sample of the authored height field at map-cell centres (xs, ys 1-D axes)."""
    ni = z.shape[0] - 1
    nj = z.shape[1] - 1
    fi = np.clip((xs + HALF_X) / CELL, 0, ni - 1e-6)
    fj = np.clip((ys + HALF_Y) / CELL, 0, nj - 1e-6)
    i0 = fi.astype(np.int32)
    j0 = fj.astype(np.int32)
    ti = (fi - i0)[:, None]
    tj = (fj - j0)[None, :]
    a = z[np.ix_(i0, j0)]
    b = z[np.ix_(i0 + 1, j0)]
    c = z[np.ix_(i0, j0 + 1)]
    d = z[np.ix_(i0 + 1, j0 + 1)]
    return a * (1 - ti) * (1 - tj) + b * ti * (1 - tj) + c * (1 - ti) * tj + d * ti * tj


def dist_to_polyline(xs, ys, pts):
    """Min distance from every (x,y) cell centre to a polyline, as an (nx,ny) array."""
    X = xs[:, None]
    Y = ys[None, :]
    best = np.full((xs.size, ys.size), 1e9, np.float32)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        if L2 <= 1e-9:
            d = np.hypot(X - x0, Y - y0)
        else:
            t = np.clip(((X - x0) * dx + (Y - y0) * dy) / L2, 0.0, 1.0)
            d = np.hypot(X - (x0 + t * dx), Y - (y0 + t * dy))
        best = np.minimum(best, d.astype(np.float32))
    return best


def label8(mask):
    """8-connected component sizes of a boolean 2-D mask -> (labels, sizes[1:])."""
    try:
        from scipy import ndimage
        lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
        return lab, np.bincount(lab.ravel())[1:] if n else np.zeros(0, int)
    except Exception:
        pass
    lab = np.zeros(mask.shape, np.int32)
    sizes = []
    cur = 0
    nx, ny = mask.shape
    for i in range(nx):
        for j in range(ny):
            if not mask[i, j] or lab[i, j]:
                continue
            cur += 1
            stack = [(i, j)]
            lab[i, j] = cur
            n = 0
            while stack:
                a, b = stack.pop()
                n += 1
                for da in (-1, 0, 1):
                    for db in (-1, 0, 1):
                        p, q = a + da, b + db
                        if 0 <= p < nx and 0 <= q < ny and mask[p, q] and not lab[p, q]:
                            lab[p, q] = cur
                            stack.append((p, q))
            sizes.append(n)
    return lab, np.array(sizes, int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--truth', default='/root/dune_small_ztrue.npy')
    ap.add_argument('--sidecar', default=SIDECAR_PATH,
                    help='dune_small_ztrue.json -- supplies half_x/half_y/cell/origin, '
                         'which this rectangular world cannot infer from the .npy shape')
    ap.add_argument('--traj', default='')
    ap.add_argument('--wp', required=True)
    ap.add_argument('--label', default='run')
    ap.add_argument('--json', default='')
    ap.add_argument('--npz', default='')
    ap.add_argument('--eval-r', type=float, default=3.0)
    ap.add_argument('--interior-r', type=float, default=1.0,
                    help='a frontier is INTERIOR if its /map cell is FREE and this far '
                         'from the nearest UNKNOWN cell (m)')
    ap.add_argument('--wait', type=float, default=30.0)
    a = ap.parse_args()

    load_sidecar(a.sidecar)
    ztrue = np.load(a.truth)
    check_truth_shape(ztrue)
    print(f"geometry from {SIDECAR_PATH}: grid {ztrue.shape} cell {CELL} m, "
          f"half ({HALF_X}, {HALF_Y}) m, usable +-({USABLE_X}, {USABLE_Y}) m")
    plan = []
    for seg in a.wp.split(';'):
        seg = seg.strip()
        if seg:
            x, y = seg.split(',')
            plan.append((float(x), float(y)))

    rclpy.init()
    node = Grab()
    import time
    t0 = time.monotonic()
    while rclpy.ok() and time.monotonic() - t0 < a.wait and (node.map is None or node.sf is None or node.fr is None):
        rclpy.spin_once(node, timeout_sec=0.2)
    if node.map is None:
        print("crest_probe: NO /map received", flush=True)
        sys.exit(2)
    g = node.map
    nx, ny = g.info.width, g.info.height
    res = g.info.resolution
    ox, oy = g.info.origin.position.x, g.info.origin.position.y
    grid = np.asarray(g.data, np.int8).reshape(ny, nx).T          # (nx,ny), data[y*nx+x]
    xs = ox + (np.arange(nx) + 0.5) * res
    ys = oy + (np.arange(ny) + 0.5) * res

    H = truth_at(ztrue, xs, ys)
    dplan = dist_to_polyline(xs, ys, plan)
    inarena = (np.abs(xs)[:, None] <= USABLE_X) & (np.abs(ys)[None, :] <= USABLE_Y)
    evalm = (dplan <= a.eval_r) & inarena

    out = {'label': a.label, 'map': {'nx': int(nx), 'ny': int(ny), 'res': float(res),
                                     'occ': int((grid == 100).sum()),
                                     'free': int((grid == 0).sum()),
                                     'unknown': int((grid == -1).sum())},
           'eval_cells': int(evalm.sum()), 'eval_r': a.eval_r, 'bands': []}

    print(f"\n=== crest_probe [{a.label}] ===")
    print(f"/map {nx}x{ny}@{res} origin=({ox:.2f},{oy:.2f})  "
          f"occ={out['map']['occ']} free={out['map']['free']} unk={out['map']['unknown']}")
    print(f"eval region: within {a.eval_r} m of the planned polyline -> {int(evalm.sum())} cells\n")
    print("1. TERRAIN-BAND TABLE (ground-truth terrain height of the cell)")
    print(f"   {'band (m)':>12} {'cells':>7} {'FREE%':>7} {'OCC%':>7} {'UNK%':>7}")
    for lo, hi in BANDS:
        m = evalm & (H >= lo) & (H < hi)
        n = int(m.sum())
        if n == 0:
            print(f"   {f'{lo:.2f}-{hi:.2f}':>12} {0:>7}       -       -       -")
            out['bands'].append({'lo': lo, 'hi': hi, 'n': 0})
            continue
        fr = float((grid[m] == 0).mean() * 100)
        oc = float((grid[m] == 100).mean() * 100)
        un = float((grid[m] == -1).mean() * 100)
        print(f"   {f'{lo:.2f}-{hi:.2f}':>12} {n:>7} {fr:>7.1f} {oc:>7.1f} {un:>7.1f}")
        out['bands'].append({'lo': lo, 'hi': hi, 'n': n, 'free_pct': fr,
                            'occ_pct': oc, 'unk_pct': un})
    crest = evalm & (H >= 0.20)
    if crest.any():
        out['crest_free_pct'] = float((grid[crest] == 0).mean() * 100)
        out['crest_occ_pct'] = float((grid[crest] == 100).mean() * 100)
        out['crest_unk_pct'] = float((grid[crest] == -1).mean() * 100)
        out['crest_n'] = int(crest.sum())
        print(f"   CREST (>=0.20 m): n={out['crest_n']} FREE {out['crest_free_pct']:.1f}%  "
              f"OCC {out['crest_occ_pct']:.1f}%  UNK {out['crest_unk_pct']:.1f}%")

    print("\n2. FLOOR INTEGRITY (genuinely flat ground, truth < 0.05 m)")
    flat = evalm & (H < 0.05)
    focc = flat & (grid == 100)
    lab, sizes = label8(focc)
    small = int((sizes <= 6).sum()) if sizes.size else 0
    out['floor'] = {'flat_cells': int(flat.sum()), 'occ_cells': int(focc.sum()),
                    'clusters': int(sizes.size), 'small_clusters': small,
                    'occ_pct': float((grid[flat] == 100).mean() * 100) if flat.any() else 0.0,
                    'free_pct': float((grid[flat] == 0).mean() * 100) if flat.any() else 0.0}
    print(f"   flat cells {out['floor']['flat_cells']}, occupied {out['floor']['occ_cells']} "
          f"({out['floor']['occ_pct']:.2f}%), free {out['floor']['free_pct']:.1f}%")
    print(f"   occupied clusters {out['floor']['clusters']} "
          f"(speckle, <=6 cells: {small})")

    traj = []
    if a.traj:
        import csv as _csv
        with open(a.traj) as fh:
            for row in _csv.DictReader(fh):
                traj.append((float(row['x']), float(row['y'])))
    print("\n3. WALKED CELLS (footprint of the actual trajectory; occupied here = false positive)")
    if traj:
        dtraj = dist_to_polyline(xs, ys, traj)
        walked = (dtraj <= FOOT_R) & inarena
        wocc = int((grid[walked] == 100).sum())
        out['walked'] = {'cells': int(walked.sum()), 'occ': wocc,
                         'unknown': int((grid[walked] == -1).sum()),
                         'free': int((grid[walked] == 0).sum()),
                         'path_len_m': float(sum(math.dist(traj[i], traj[i + 1])
                                                 for i in range(len(traj) - 1)))}
        print(f"   walked cells {out['walked']['cells']}: FREE {out['walked']['free']} "
              f"OCC {wocc} UNKNOWN {out['walked']['unknown']}  "
              f"(path {out['walked']['path_len_m']:.2f} m)")
    else:
        print("   (no trajectory csv given)")

    print("\n4. SUPPORT SURFACE vs ground truth")
    if node.sf is None:
        print("   NO /nvblox_live/support_surface received")
        out['support'] = None
    else:
        pts = pc2.read_points(node.sf, field_names=('x', 'y', 'z'), skip_nans=True)
        P = np.stack([pts['x'], pts['y'], pts['z']], axis=-1).astype(np.float64)
        keep = (np.abs(P[:, 0]) <= USABLE_X) & (np.abs(P[:, 1]) <= USABLE_Y)
        P = P[keep]
        # ground truth at each support point (bilinear on the authored field)
        ni = ztrue.shape[0] - 1
        nj = ztrue.shape[1] - 1
        fi = np.clip((P[:, 0] + HALF_X) / CELL, 0, ni - 1e-6)
        fj = np.clip((P[:, 1] + HALF_Y) / CELL, 0, nj - 1e-6)
        i0, j0 = fi.astype(int), fj.astype(int)
        ti, tj = fi - i0, fj - j0
        gt = (ztrue[i0, j0] * (1 - ti) * (1 - tj) + ztrue[i0 + 1, j0] * ti * (1 - tj)
              + ztrue[i0, j0 + 1] * (1 - ti) * tj + ztrue[i0 + 1, j0 + 1] * ti * tj)
        err = P[:, 2] - gt
        # restrict to the same evaluation corridor
        dsel = np.full(len(P), 1e9)
        for (x0, y0), (x1, y1) in zip(plan[:-1], plan[1:]):
            dx, dy = x1 - x0, y1 - y0
            L2 = dx * dx + dy * dy
            t = np.clip(((P[:, 0] - x0) * dx + (P[:, 1] - y0) * dy) / max(L2, 1e-9), 0, 1)
            dsel = np.minimum(dsel, np.hypot(P[:, 0] - (x0 + t * dx), P[:, 1] - (y0 + t * dy)))
        sel = dsel <= a.eval_r
        e = err[sel]
        out['support'] = {
            'points_total': int(len(P)), 'points_eval': int(sel.sum()),
            'mean_err': float(e.mean()) if e.size else None,
            'rms_err': float(np.sqrt((e ** 2).mean())) if e.size else None,
            'p95_abs_err': float(np.percentile(np.abs(e), 95)) if e.size else None,
            'frac_within_5cm': float((np.abs(e) <= 0.05).mean()) if e.size else None,
            'frac_below_10cm': float((e < -0.10).mean()) if e.size else None,
        }
        print(f"   points {len(P)} total, {int(sel.sum())} in the eval corridor")
        if e.size:
            print(f"   height error vs truth: mean {e.mean():+.3f} m  RMS {np.sqrt((e**2).mean()):.3f} m"
                  f"  p95|e| {np.percentile(np.abs(e), 95):.3f} m")
            print(f"   within 5 cm: {100 * (np.abs(e) <= 0.05).mean():.1f}%   "
                  f"sunk >10 cm below truth: {100 * (e < -0.10).mean():.2f}%")

    # 5. LAYER CONSISTENCY -- interior frontiers. A frontier voxel is INTERIOR when its (x,y)
    # falls on a /map cell the mapper itself calls FREE and that sits more than --interior-r
    # from the nearest UNKNOWN /map cell: i.e. a magenta ring drawn in the MIDDLE of the free
    # blob rather than on its border. Over a dune crest those frontiers are unclearable by the
    # body cameras at any pose (the air above the crest is never swept), so an explorer is
    # permanently attracted to goals it can never retire. /map, the support surface and the
    # frontier set must tell the same story; this counts where they do not.
    print("\n5. LAYER CONSISTENCY (interior frontier voxels)")
    if node.fr is None:
        print("   NO /nvblox_live/frontier_voxels received")
        out['frontiers'] = None
    else:
        fp = pc2.read_points(node.fr, field_names=('x', 'y', 'z'), skip_nans=True)
        F = np.stack([fp['x'], fp['y'], fp['z']], axis=-1).astype(np.float64) if len(fp) else np.zeros((0, 3))
        # distance from every map cell to the nearest UNKNOWN cell (map's own border)
        unk = (grid == -1)
        if unk.any():
            try:
                from scipy import ndimage
                dunk = ndimage.distance_transform_edt(~unk) * res
            except Exception:
                dunk = np.full(grid.shape, 1e9, np.float32)
                iu, ju = np.nonzero(unk)
                for i in range(grid.shape[0]):
                    dunk[i] = np.sqrt(((i - iu) ** 2)[:, None] + (np.arange(grid.shape[1])[None, :] - ju[:, None]) ** 2).min(axis=0) * res
        else:
            dunk = np.full(grid.shape, 1e9, np.float32)
        fi = np.clip(((F[:, 0] - ox) / res).astype(int), 0, grid.shape[0] - 1)
        fj = np.clip(((F[:, 1] - oy) / res).astype(int), 0, grid.shape[1] - 1)
        inmap = (F[:, 0] >= ox) & (F[:, 0] < ox + grid.shape[0] * res) & \
                (F[:, 1] >= oy) & (F[:, 1] < oy + grid.shape[1] * res)
        cellv = grid[fi, fj]
        dv = dunk[fi, fj]
        interior = inmap & (cellv == 0) & (dv > a.interior_r)
        # dune-field subset: frontiers standing over genuinely raised ground
        Hf = np.zeros(len(F))
        if len(F):
            nTi = ztrue.shape[0] - 1
            nTj = ztrue.shape[1] - 1
            gi = np.clip(((F[:, 0] + HALF_X) / CELL).astype(int), 0, nTi)
            gj = np.clip(((F[:, 1] + HALF_Y) / CELL).astype(int), 0, nTj)
            Hf = ztrue[gi, gj]
        interior_dune = interior & (Hf >= 0.15)
        # only frontiers in the evaluation corridor, so configs are comparable
        dpl = np.full(len(F), 1e9)
        for (x0, y0), (x1, y1) in zip(plan[:-1], plan[1:]):
            dx, dy = x1 - x0, y1 - y0
            L2 = max(dx * dx + dy * dy, 1e-9)
            t = np.clip(((F[:, 0] - x0) * dx + (F[:, 1] - y0) * dy) / L2, 0, 1)
            dpl = np.minimum(dpl, np.hypot(F[:, 0] - (x0 + t * dx), F[:, 1] - (y0 + t * dy)))
        inev = dpl <= a.eval_r
        out['frontiers'] = {
            'total': int(len(F)), 'in_eval': int(inev.sum()),
            'interior': int((interior & inev).sum()),
            'interior_pct': float(100.0 * (interior & inev).sum() / max(int(inev.sum()), 1)),
            'interior_over_dunes': int((interior_dune & inev).sum()),
            'interior_r': a.interior_r,
        }
        print(f"   frontier voxels: {len(F)} total, {int(inev.sum())} in the eval corridor")
        print(f"   INTERIOR (on a FREE /map cell >{a.interior_r} m from any UNKNOWN cell): "
              f"{int((interior & inev).sum())}  ({out['frontiers']['interior_pct']:.1f}% of corridor frontiers)")
        print(f"   of those, standing over raised ground (truth >= 0.15 m): "
              f"{int((interior_dune & inev).sum())}")

    if a.npz:
        sfp = np.zeros((0, 3), np.float32)
        if node.sf is not None:
            _p = pc2.read_points(node.sf, field_names=('x', 'y', 'z'), skip_nans=True)
            sfp = np.stack([_p['x'], _p['y'], _p['z']], axis=-1).astype(np.float32)
        frp = np.zeros((0, 3), np.float32)
        if node.fr is not None:
            _f = pc2.read_points(node.fr, field_names=('x', 'y', 'z'), skip_nans=True)
            frp = np.stack([_f['x'], _f['y'], _f['z']], axis=-1).astype(np.float32)
        np.savez_compressed(a.npz, grid=grid, xs=xs.astype(np.float32),
                            ys=ys.astype(np.float32), support=sfp, frontiers=frp)
        print(f"[wrote {a.npz}]")
    if a.json:
        with open(a.json, 'w') as fh:
            json.dump(out, fh, indent=1)
        print(f"\n[wrote {a.json}]")
    rclpy.shutdown()


if __name__ == '__main__':
    main()
