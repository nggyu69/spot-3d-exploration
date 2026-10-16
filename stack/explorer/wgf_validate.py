#!/usr/bin/env python3
"""wgf_validate.py -- offline acceptance instrument for the Walkable Goal Filter (WGF).

Runs alongside nvblox_live.py + nvblox_explorer.py during a bag replay and independently
re-checks EVERY /way_point against nvblox_explorer.py's own gates (surface-exists, z-match,
walkable-footprint, headroom, geodesic-reachable) using a SEPARATE implementation -- this
file must not import nvblox_explorer.py, so a bug shared by both would still slip through,
but a bug in either alone is caught. See PLAN_custom_explorer_walkable_goals.md sec 6.

Subscribes: /way_point (PointStamped, the goal to verify), /nvblox_live/support_surface
(PointCloud2, TRANSIENT_LOCAL, float32 x/y/z/walk/head), /nvblox_live/frontier_voxels and
<goal_candidates_topic> (MarkerArray) for informational cadence/cross-check bookkeeping only.

Per /way_point, re-verifies against the LATEST support_surface grid: surface_exists (cell
present), z_match (|goal_z-cell_z| <= --z_tol), walkable (every existing cell within
--footprint_r has walk==1 and >= --footprint_min_valid of the disk exists), headroom (cell
head >= --head_clearance), reachable (connected to the robot's TF cell via this node's OWN
8-connected Dijkstra flood over walk==1, binary-closed by --bridge_gap_cells to bridge small
sensor holes, per-step |dz| <= --step_max; g = accumulated 2D path length).

On SIGINT or --duration timeout, writes a JSON report to --out (default
~/handoff/spot/nvblox_live/wgf_reports/<timestamp>.json): goals_total, per-check
pass/fail/n-a counts, per-goal records, cadence stats, and (with --baseline) a comparison
of unique-goal count + cadence to flag goal-production collapse from over-filtering.

    python3 wgf_validate.py --base_frame spot/body --duration 300
"""
import argparse
import heapq
import json
import math
import os
import sys
from collections import deque
from datetime import datetime

import numpy as np
from scipy import ndimage

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
    from rclpy.executors import ExternalShutdownException
    from geometry_msgs.msg import PointStamped
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2 as pc2
    from visualization_msgs.msg import MarkerArray
    import tf2_ros
    _HAVE_ROS = True
except ImportError:
    # Allows the pure grid/flood/report functions below to be unit-tested on a workstation
    # that doesn't have the ROS stack installed. main()/WGFValidate still require rclpy.
    _HAVE_ROS = False

# ============================================================================ pure helpers
# Everything below (down to "ROS node") is plain numpy/scipy/stdlib -- no ROS types -- so it
# can be imported and unit-tested standalone. This IS the independent re-implementation of
# the WGF gates; it must not import nvblox_explorer.py.

DEFAULT_PARAMS = dict(z_tol=0.10, footprint_r=0.35, footprint_min_valid=0.8,
                      footprint_min_walk=0.9,
                      step_max=0.15, head_clearance=0.75, bridge_gap_cells=2,
                      robot_snap_max=0.5)

def cell_of(x, y, res, x0=0.0, y0=0.0):
    """Snap a map-frame (x, y) to its grid cell index. ANCHOR-RELATIVE binning: the
    support_surface points are cell CENTERS at aabb0+(i+0.5)*res with voxel-aligned
    aabb0, so absolute x/res sits on exact integers OR half-integers depending on AABB
    alignment -- both round() and floor() alias under float jitter for one of the two.
    Binning relative to the point-set anchor (x0,y0 = min point = center of cell (0,0))
    keeps values near integers and gives query points nearest-center assignment."""
    return int(round((x - x0) / res)), int(round((y - y0) / res))

def build_grid(xs, ys, zs, walks, heads, res):
    """Build the (ix, iy) -> {z, walk, head} dict from a support_surface point cloud.
    Returns (grid, x0, y0); pass the anchors to every subsequent cell_of/lookup."""
    x0 = float(min(xs))
    y0 = float(min(ys))
    grid = {}
    for x, y, z, w, h in zip(xs, ys, zs, walks, heads):
        grid[cell_of(x, y, res, x0, y0)] = {'z': float(z), 'walk': float(w), 'head': float(h)}
    return grid, x0, y0

def nearest_existing_cell(grid, x, y, res, max_dist, x0=0.0, y0=0.0):
    """Nearest existing cell to world (x, y) within max_dist meters, or None. Used to snap
    the robot's TF pose onto the support-surface grid before flooding."""
    if not grid:
        return None
    cx, cy = cell_of(x, y, res, x0, y0)
    r = int(math.ceil(max_dist / res)) + 1
    best, bestd = None, None
    for dix in range(-r, r + 1):
        for diy in range(-r, r + 1):
            cell = (cx + dix, cy + diy)
            if cell not in grid:
                continue
            d = math.hypot(x0 + cell[0] * res - x, y0 + cell[1] * res - y)
            if d <= max_dist and (best is None or d < bestd):
                best, bestd = cell, d
    return best

def nearest_walkable_cell(grid, closed_mask, x, y, res, max_dist, x0=0.0, y0=0.0):
    """Nearest existing cell within max_dist that is walkable in the closed mask.
    Returns the (ix, iy) cell key, or None. The index-radius and tie ordering match
    the explorer's wgf_nearest_walkable_cell helper."""
    if not grid:
        return None
    ixs = [cell[0] for cell in grid]
    iys = [cell[1] for cell in grid]
    ix_min, iy_min = min(ixs), min(iys)
    h, w = closed_mask.shape
    cx, cy = cell_of(x, y, res, x0, y0)
    r_cells = max(1, int(round(max_dist / res)))
    best, best_d2 = None, None
    for diy in range(-r_cells, r_cells + 1):
        for dix in range(-r_cells, r_cells + 1):
            d2 = dix * dix + diy * diy
            if d2 > r_cells * r_cells:
                continue
            cell = (cx + dix, cy + diy)
            if cell not in grid:
                continue
            row, col = cell[1] - iy_min, cell[0] - ix_min
            if 0 <= row < h and 0 <= col < w and closed_mask[row, col]:
                if best_d2 is None or d2 < best_d2:
                    best_d2, best = d2, cell
    return best

def check_walkable_footprint(grid, ix, iy, res, footprint_r, footprint_min_valid,
                             footprint_min_walk):
    """GATE 1: at least footprint_min_walk of EXISTING cells within footprint_r of (ix, iy)
    must have walk==1, and >= footprint_min_valid of the disk's cells must exist. Returns
    (ok, coverage_fraction)."""
    r_cells = int(math.ceil(footprint_r / res))
    total = exist = n_walk = 0
    for dix in range(-r_cells, r_cells + 1):
        for diy in range(-r_cells, r_cells + 1):
            if math.hypot(dix * res, diy * res) > footprint_r + 1e-9:
                continue
            total += 1
            c = grid.get((ix + dix, iy + diy))
            if c is not None:
                exist += 1
                if c['walk'] >= 0.5:
                    n_walk += 1
    coverage = (exist / total) if total else 0.0
    walk_fraction = (n_walk / exist) if exist else 0.0
    return (walk_fraction >= footprint_min_walk and coverage >= footprint_min_valid), coverage

def build_dense_arrays(grid):
    """Rasterize the sparse grid dict to dense arrays for the flood. Returns
    (ix_min, iy_min, exist, walk_mask, z) -- row = iy - iy_min, col = ix - ix_min."""
    ixs = [c[0] for c in grid]
    iys = [c[1] for c in grid]
    ix_min, ix_max = min(ixs), max(ixs)
    iy_min, iy_max = min(iys), max(iys)
    h, w = iy_max - iy_min + 1, ix_max - ix_min + 1
    exist = np.zeros((h, w), dtype=bool)
    walk_mask = np.zeros((h, w), dtype=bool)
    z = np.full((h, w), np.nan, dtype=np.float64)
    for (ix, iy), c in grid.items():
        r, col = iy - iy_min, ix - ix_min
        exist[r, col] = True
        walk_mask[r, col] = c['walk'] >= 0.5
        z[r, col] = c['z']
    return ix_min, iy_min, exist, walk_mask, z

def closed_walkable_mask(walk_mask, bridge_gap_cells):
    """Binary-close the walkable mask so small sensor holes don't sever the floor for the
    FLOOD. Cells that become True only via closing are traversable for the flood but are
    never valid goal cells -- gate 1 checks the raw walk field, not this closed mask."""
    if bridge_gap_cells <= 0:
        return walk_mask.copy()
    struct = np.ones((3, 3), dtype=bool)
    return ndimage.binary_closing(walk_mask, structure=struct, iterations=int(bridge_gap_cells))

_NEIGHBORS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

def flood_geodesic(closed_mask, z, src_rc, res, step_max):
    """GATE 2 (reachable): 8-connected Dijkstra over closed_mask from src_rc (array coords).
    Per-step |dz| <= step_max is enforced only when both endpoints have real surface data --
    a bridged hole has no z and must not sever the floor. Returns {(r, c): geodesic_m}."""
    h, w = closed_mask.shape
    dist = {}
    if not (0 <= src_rc[0] < h and 0 <= src_rc[1] < w) or not closed_mask[src_rc]:
        return dist
    dist[src_rc] = 0.0
    pq = [(0.0, src_rc)]
    diag = res * math.sqrt(2.0)
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if d > dist.get((r, c), math.inf):
            continue
        zc = z[r, c]
        for dr, dc in _NEIGHBORS8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or not closed_mask[nr, nc]:
                continue
            zn = z[nr, nc]
            if not (math.isnan(zc) or math.isnan(zn)) and abs(zn - zc) > step_max:
                continue
            step = diag if (dr != 0 and dc != 0) else res
            nd = d + step
            if nd < dist.get((nr, nc), math.inf):
                dist[(nr, nc)] = nd
                heapq.heappush(pq, (nd, (nr, nc)))
    return dist

def validate_goal(grid, robot_xy, goal_xyz, res, params=None, x0=0.0, y0=0.0):
    """Independently re-check ONE /way_point goal against the current support_surface grid.
    Every check is computed (not short-circuited on the first failure) so per-check
    pass/fail counts stay meaningful across many goals. Returns a dict:
      cell, surface_exists, z_match, walkable, coverage, headroom, reachable, g, reason
    reason is the first FAILING check in spec order, or 'ok' if all pass."""
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    gx, gy, gz = goal_xyz
    ix, iy = cell_of(gx, gy, res, x0, y0)
    cell = grid.get((ix, iy))
    out = {'cell': (ix, iy), 'surface_exists': cell is not None,
          'z_match': False, 'walkable': False, 'coverage': None,
          'headroom': False, 'reachable': False, 'g': None, 'reason': None}

    if cell is None:
        out['reason'] = 'surface_exists'
        return out

    out['z_match'] = abs(gz - cell['z']) <= p['z_tol']
    out['walkable'], out['coverage'] = check_walkable_footprint(
        grid, ix, iy, res, p['footprint_r'], p['footprint_min_valid'], p['footprint_min_walk'])
    out['headroom'] = cell['head'] >= p['head_clearance']

    ix_min, iy_min, _exist, walk_mask, z = build_dense_arrays(grid)
    closed = closed_walkable_mask(walk_mask, p['bridge_gap_cells'])
    robot_cell = nearest_walkable_cell(grid, closed, robot_xy[0], robot_xy[1], res,
                                       p['robot_snap_max'], x0, y0)
    if robot_cell is None:
        out['reason'] = 'reachable'
        return _finalize_reason(out)

    src_rc = (robot_cell[1] - iy_min, robot_cell[0] - ix_min)
    goal_rc = (iy - iy_min, ix - ix_min)
    dist = flood_geodesic(closed, z, src_rc, res, p['step_max'])
    if goal_rc in dist:
        out['reachable'] = True
        out['g'] = dist[goal_rc]
    return _finalize_reason(out)

def _finalize_reason(out):
    if out['reason'] is None:
        for name in ('surface_exists', 'z_match', 'walkable', 'headroom', 'reachable'):
            if not out[name]:
                out['reason'] = name
                break
        else:
            out['reason'] = 'ok'
    return out

def unique_goal_count(xy_list, tol=0.30):
    """Dedupe goal positions onto a tol-meter grid (matches the explorer's cluster_tol
    default) to count distinct goals rather than raw /way_point message count."""
    return len({(round(x / tol), round(y / tol)) for x, y in xy_list})

def cadence_stats(timestamps):
    ts = sorted(timestamps)
    if len(ts) < 2:
        return {'n': len(ts), 'mean_interval_s': None, 'min_interval_s': None,
                'max_interval_s': None, 'std_interval_s': None}
    ivals = np.diff(np.asarray(ts, dtype=np.float64))
    return {'n': len(ts), 'mean_interval_s': float(np.mean(ivals)),
            'min_interval_s': float(np.min(ivals)), 'max_interval_s': float(np.max(ivals)),
            'std_interval_s': float(np.std(ivals))}

def compare_baseline(records, cadence, baseline_path, tol=0.30, drop_warn_frac=0.30):
    """Compare unique-goal count + cadence against a prior (e.g. pre-WGF) report JSON to
    catch over-filtering: WGF gates rejecting so much that goal production collapses."""
    with open(baseline_path) as f:
        base = json.load(f)
    base_xy = [(r['xyz'][0], r['xyz'][1]) for r in base.get('goals', [])]
    cur_xy = [(r['xyz'][0], r['xyz'][1]) for r in records]
    base_u, cur_u = unique_goal_count(base_xy, tol), unique_goal_count(cur_xy, tol)
    drop = 0.0 if base_u == 0 else (base_u - cur_u) / base_u
    return {
        'baseline_unique_goals': base_u,
        'current_unique_goals': cur_u,
        'unique_goal_drop_frac': drop,
        'over_filtering_warning': drop > drop_warn_frac,
        'baseline_cadence_mean_s': base.get('cadence', {}).get('mean_interval_s'),
        'current_cadence_mean_s': cadence.get('mean_interval_s'),
    }

# goal_candidates MarkerArray colors, per the WGF spec (Work package B debug topic):
# green=accepted, red=gate0(air/no-surface), orange=gate1(non-walkable),
# purple=gate2(unreachable), gray=gate3(headroom). Informational cross-check only.
MARKER_COLORS = {
    'accepted': (0.0, 1.0, 0.0), 'gate0_air': (1.0, 0.0, 0.0),
    'gate1_walk': (1.0, 0.5, 0.0), 'gate2_reach': (0.5, 0.0, 0.5),
    'gate3_head': (0.5, 0.5, 0.5),
}

def classify_marker_color(r, g, b):
    best, bestd = 'unknown', 0.35
    for name, (cr, cg, cb) in MARKER_COLORS.items():
        d = math.sqrt((r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2)
        if d < bestd:
            best, bestd = name, d
    return best

def build_report(records, params, res, baseline_path=None):
    """Assemble the JSON-serializable report dict from accumulated per-goal records."""
    checks = ('surface_exists', 'z_match', 'walkable', 'headroom', 'reachable')
    per_check = {c: {'pass': 0, 'fail': 0, 'na': 0} for c in checks}
    for r in records:
        v = r.get('verdicts')
        for c in checks:
            val = None if r.get('reason') in ('no_tf', 'no_surface_data') or v is None else v.get(c)
            if val is None:
                per_check[c]['na'] += 1
            elif val:
                per_check[c]['pass'] += 1
            else:
                per_check[c]['fail'] += 1
    verifiable = [r for r in records if r.get('reason') not in ('no_tf', 'no_surface_data')]
    n_ok = sum(1 for r in verifiable if r.get('reason') == 'ok')
    cadence = cadence_stats([r['t'] for r in records])
    report = {
        'generated_at': datetime.now().isoformat(),
        'params': params,
        'surface_res': res,
        'goals_total': len(verifiable),
        'goals_pass': n_ok,
        'goals_fail': len(verifiable) - n_ok,
        'goals_unverifiable': len(records) - len(verifiable),
        'per_check': per_check,
        'cadence': cadence,
        'unique_goals': unique_goal_count([(r['xyz'][0], r['xyz'][1]) for r in records]),
        'goals': records,
    }
    if baseline_path:
        try:
            report['baseline_comparison'] = compare_baseline(records, cadence, baseline_path)
        except Exception as e:
            report['baseline_comparison'] = {'error': str(e)}
    return report

def print_summary(report, out_path=None):
    print("=" * 60)
    print("WGF validate report")
    print("=" * 60)
    print(f"goals_total = {report['goals_total']}  pass = {report['goals_pass']}  "
         f"fail = {report['goals_fail']}  unverifiable = {report['goals_unverifiable']}")
    print(f"unique_goals (tol 0.3m) = {report['unique_goals']}")
    print("-" * 60)
    print(f"{'check':<16}{'pass':>8}{'fail':>8}{'n/a':>8}")
    for c, d in report['per_check'].items():
        print(f"{c:<16}{d['pass']:>8}{d['fail']:>8}{d['na']:>8}")
    print("-" * 60)
    cad = report['cadence']
    if cad['mean_interval_s'] is not None:
        print(f"cadence: mean={cad['mean_interval_s']:.2f}s min={cad['min_interval_s']:.2f}s "
             f"max={cad['max_interval_s']:.2f}s std={cad['std_interval_s']:.2f}s (n={cad['n']})")
    else:
        print(f"cadence: n={cad['n']} (not enough goals for an interval)")
    if 'baseline_comparison' in report:
        bc = report['baseline_comparison']
        if 'error' in bc:
            print(f"baseline comparison FAILED to load: {bc['error']}")
        else:
            flag = '*** OVER-FILTERING WARNING ***' if bc['over_filtering_warning'] else 'ok'
            print(f"baseline: unique goals {bc['baseline_unique_goals']} -> "
                 f"{bc['current_unique_goals']} (drop {bc['unique_goal_drop_frac'] * 100:.1f}%) {flag}")
    if out_path:
        print(f"report written -> {out_path}")
    print("=" * 60)

def default_out_path():
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f"~/handoff/spot/nvblox_live/wgf_reports/{ts}.json"

# ============================================================================ ROS node
if _HAVE_ROS:

    class WGFValidate(Node):
        def __init__(self, args):
            super().__init__('wgf_validate')
            self.args = args
            self.res = args.surface_res
            self.params = dict(z_tol=args.z_tol, footprint_r=args.footprint_r,
                               footprint_min_valid=args.footprint_min_valid,
                               footprint_min_walk=args.footprint_min_walk,
                               step_max=args.step_max, head_clearance=args.head_clearance,
                               bridge_gap_cells=args.bridge_gap_cells,
                               robot_snap_max=args.robot_snap_max)

            self.grid = {}
            self.gx0 = self.gy0 = 0.0   # anchors from build_grid (see cell_of)
            self._grid_history = deque(maxlen=3)  # [(grid, x0, y0), ...] newest last
            self.frontier_count = None
            self.candidate_counts = {}
            self.records = []

            self.tf_buf = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)

            latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 history=HistoryPolicy.KEEP_LAST, depth=1)
            self.create_subscription(PointCloud2, args.surface_topic, self._on_surface, latched)
            self.create_subscription(PointCloud2, args.frontier_topic, self._on_frontiers, latched)
            self.create_subscription(PointStamped, args.waypoint_topic, self._on_waypoint, 10)
            self.create_subscription(MarkerArray, args.goal_candidates_topic,
                                     self._on_candidates, 10)

            self.create_timer(15.0, self._log_stats)
            self.get_logger().info(
                f"wgf_validate up: surface={args.surface_topic} waypoint={args.waypoint_topic} "
                f"base_frame={args.base_frame} -> out={args.out}")

        def _on_surface(self, msg):
            try:
                a = pc2.read_points(msg, field_names=('x', 'y', 'z', 'walk', 'head'),
                                    skip_nans=True)
            except Exception as e:
                self.get_logger().warn(f"support_surface parse failed: {e}")
                return
            if len(a['x']) == 0:
                self.grid = {}   # mapper publishes an empty cloud when no surface
                return
            self.grid, self.gx0, self.gy0 = build_grid(
                a['x'], a['y'], a['z'], a['walk'], a['head'], self.res)
            self._grid_history.append((self.grid, self.gx0, self.gy0))

        def _on_frontiers(self, msg):
            self.frontier_count = msg.width * msg.height

        def _on_candidates(self, msg):
            counts = {}
            for m in msg.markers:
                c = m.color
                name = classify_marker_color(c.r, c.g, c.b)
                counts[name] = counts.get(name, 0) + 1
            self.candidate_counts = counts

        def _robot_xy(self):
            try:
                tf = self.tf_buf.lookup_transform(self.args.world_frame, self.args.base_frame,
                                                  rclpy.time.Time())
            except Exception:
                return None
            return (float(tf.transform.translation.x), float(tf.transform.translation.y))

        def _on_waypoint(self, msg):
            t = self.get_clock().now().nanoseconds * 1e-9
            gx, gy, gz = msg.point.x, msg.point.y, msg.point.z
            if not self._grid_history:
                self.records.append({'t': t, 'xyz': [gx, gy, gz], 'verdicts': None,
                                     'reason': 'no_surface_data', 'g': None,
                                     'snapshot_age': None})
                self.get_logger().warn(
                    "way_point received before any support_surface -- can't verify yet",
                    throttle_duration_sec=5.0)
                return
            robot_xy = self._robot_xy()
            if robot_xy is None:
                v = {'cell': None, 'surface_exists': None, 'z_match': None, 'walkable': None,
                    'coverage': None, 'headroom': None, 'reachable': False, 'g': None,
                    'reason': 'no_tf'}
                snapshot_age = None
                self.get_logger().warn(
                    f"no TF {self.args.world_frame}<-{self.args.base_frame}; can't check "
                    f"reachability for this goal", throttle_duration_sec=5.0)
            else:
                verdicts = []
                for age, (grid, x0, y0) in enumerate(reversed(self._grid_history)):
                    verdict = validate_goal(grid, robot_xy, (gx, gy, gz), self.res, self.params,
                                            x0, y0)
                    verdicts.append((age, verdict))
                snapshot_age, v = next(((age, verdict) for age, verdict in verdicts
                                        if verdict['reason'] == 'ok'), verdicts[0])
            self.records.append({'t': t, 'xyz': [gx, gy, gz], 'verdicts': v,
                                 'reason': v['reason'], 'g': v['g'],
                                 'snapshot_age': snapshot_age})
            ok = v['reason'] == 'ok'
            self.get_logger().info(
                f"way_point #{len(self.records)}: ({gx:.2f},{gy:.2f},{gz:.2f}) "
                f"{'PASS' if ok else 'FAIL:' + str(v['reason'])} g={v['g']}")

        def _log_stats(self):
            n = len(self.records)
            npass = sum(1 for r in self.records if r['reason'] == 'ok')
            self.get_logger().info(
                f"wgf_validate: goals={n} pass={npass} grid_cells={len(self.grid)} "
                f"frontiers={self.frontier_count} candidates={self.candidate_counts}")

        def write_report(self):
            report = build_report(self.records, self.params, self.res, self.args.baseline)
            out_path = os.path.expanduser(self.args.out)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, 'w') as f:
                json.dump(report, f, indent=2)
            print_summary(report, out_path)
            return report

# (name, type, default) -- kept as a table so adding a tunable is a one-line change.
_ARG_SPECS = [
    ('--out', str, None), ('--duration', float, 0.0), ('--baseline', str, None),
    ('--base_frame', str, 'spot/body'), ('--world_frame', str, 'map'),
    ('--surface_res', float, 0.10), ('--footprint_r', float, 0.35),
    ('--footprint_min_valid', float, 0.8), ('--footprint_min_walk', float, 0.9),
    ('--step_max', float, 0.15),
    ('--head_clearance', float, 0.75), ('--bridge_gap_cells', int, 2),
    ('--z_tol', float, 0.10), ('--robot_snap_max', float, 0.5),
    ('--surface_topic', str, '/nvblox_live/support_surface'),
    ('--frontier_topic', str, '/nvblox_live/frontier_voxels'),
    ('--waypoint_topic', str, '/way_point'),
    ('--goal_candidates_topic', str, '/nvblox_explorer/goal_candidates'),
]

def _build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, typ, default in _ARG_SPECS:
        ap.add_argument(name, type=typ, default=default)
    return ap

def main():
    if not _HAVE_ROS:
        print("wgf_validate.py: rclpy is not available in this environment.", file=sys.stderr)
        sys.exit(1)
    ap = _build_arg_parser()
    args = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    if args.out is None:
        args.out = default_out_path()

    rclpy.init()
    node = WGFValidate(args)
    try:
        if args.duration and args.duration > 0:
            end = node.get_clock().now().nanoseconds + int(args.duration * 1e9)
            while rclpy.ok() and node.get_clock().now().nanoseconds < end:
                rclpy.spin_once(node, timeout_sec=0.2)
        else:
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.write_report()
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass

if __name__ == '__main__':
    main()
