#!/usr/bin/env python3
"""nvblox_explorer.py -- true-3D frontier / next-best-view explorer for Spot.

The swappable "brain" of the custom exploration stack. It replaces CMU TARE: instead
of TARE picking frontiers, this node consumes the 3D frontier voxels published by
nvblox_live.py (~/frontier_voxels, XYZ + per-voxel unknown-neighbour gain), clusters
them, scores the clusters, and publishes the best one as /way_point. From there the
EXISTING plumbing is reused unchanged:

    nvblox_live.py  --(/nvblox_live/frontier_voxels)-->  nvblox_explorer.py
        --(/way_point  PointStamped, frame 'map')-->  waypoint_to_nav2.py
        --(/navigate_to_pose)-->  Nav2 (MPPI on nvblox /map costmap)  -->  /spot/cmd_vel

So this node owns ONLY the "where to explore next" decision. waypoint_to_nav2.py still
does goal clamping (cap distance, keep inside costmap), heading, throttle/hold and the
NavigateToPose action -- i.e. all the parts that made the hybrid robust.

Why a separate node (not baked into the GPU mapper): the mapper must run in nvblox_venv
and owns the CUDA map; keeping selection here (plain ROS python) means the exploration
STRATEGY is hot-swappable and tunable without touching the mapper. Pick the method with
  -p strategy:=nearest|count_gain|info_gain

  nearest     classic greedy closest-frontier (Yamauchi). Simplest, most predictable.
  count_gain  max unknown-volume reward with exp distance decay (DEFAULT). gain*exp(-d/D).
  info_gain   per-voxel range-decayed gain sum -- a cheap mutual-information proxy that
              prefers clusters whose unknown voxels are nearby/cheap to reveal.

Robustness (the cure for "finicky"): hysteresis (don't abandon a good target for a
marginally better one -> no goal thrash), a stuck-detector that BLACKLISTS a target the
robot can't make progress toward (frontier-at-wall recovery), and a completion latch.

Frames/topics are params; defaults are the REAL-ROBOT values (map / spot/body, wall clock).
"""
import heapq
import math
from collections import deque

import numpy as np
from scipy import ndimage
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from geometry_msgs.msg import PointStamped
from visualization_msgs.msg import Marker, MarkerArray

from rclpy.executors import ExternalShutdownException
import tf2_ros


METHOD_B_GOAL_RADIUS = 0.35
# Slightly ABOVE Method B's radius, but reached only after a dwell LONGER than B's 2 s:
# B always completes first (no early-abandon churn), and the explorer confirms ~0.5 s
# later instead of stalling in the old 0.30-0.35 dead zone behind B's 15 s idle escape.
EXPLORER_REACHED_DIST = 0.36
EXPLORER_REACHED_DWELL = 2.5


# ---------------------------------------------------------------------- WGF
# Walkable Goal Filter: grid-cell math, support-surface gating and geodesic
# flood, kept as free functions (numpy + scipy.ndimage + heapq only) so they
# can be unit-tested against synthetic grids without a live ROS node.

def wgf_cell_of(x, y, res, x0, y0, h, w):
    """World (x,y) -> (row, col) grid index, or None if outside the grid bounds.
    ANCHOR-RELATIVE binning: support_surface points are cell CENTERS at
    aabb0+(i+0.5)*res where aabb0 is voxel-aligned, so absolute x/res sits on exact
    integers OR half-integers depending on AABB alignment -- both round() and floor()
    alias under float jitter for one of the two. Binning relative to the point-set
    anchor (x0,y0 = min point = center of cell 0) keeps values near integers, and
    gives arbitrary query points nearest-center assignment."""
    ix = int(round((x - x0) / res))
    iy = int(round((y - y0) / res))
    if 0 <= iy < h and 0 <= ix < w:
        return iy, ix
    return None


def wgf_build_grid(xs, ys, zs, walk, head, res):
    """Build dense (row,col)-indexed arrays from a sparse support-surface point set.
    Returns dict: res, x0, y0 (world anchor = center of cell (0,0); see wgf_cell_of),
    h, w, z, walk, valid, head."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    x0 = float(xs.min())
    y0 = float(ys.min())
    col = np.round((xs - x0) / res).astype(np.int64)   # anchor-relative: see wgf_cell_of
    row = np.round((ys - y0) / res).astype(np.int64)
    w = int(col.max()) + 1
    h = int(row.max()) + 1
    z_grid = np.full((h, w), np.nan, dtype=np.float32)
    walk_grid = np.zeros((h, w), dtype=bool)
    head_grid = np.zeros((h, w), dtype=np.float32)
    z_grid[row, col] = np.asarray(zs, dtype=np.float32)
    walk_grid[row, col] = np.asarray(walk, dtype=np.float32) > 0.5
    head_grid[row, col] = np.asarray(head, dtype=np.float32)
    valid_grid = ~np.isnan(z_grid)
    return {'res': res, 'x0': x0, 'y0': y0, 'h': h, 'w': w,
            'z': z_grid, 'walk': walk_grid, 'valid': valid_grid, 'head': head_grid}


def air_weighted_frontier_gain(pts, gain, sf, air_gain_weight):
    """Downweight unknown volume above a locally observed support surface.

    Columns use the WGF's anchor-relative lookup. A missing/invalid column keeps
    full gain, which preserves unexplored terrain continuing beyond a ramp edge.
    """
    weighted = np.asarray(gain).copy()
    air_mask = np.zeros(len(weighted), dtype=bool)
    if sf is None:
        return weighted, air_mask
    res, x0, y0, h, w = sf['res'], sf['x0'], sf['y0'], sf['h'], sf['w']
    for i, pt in enumerate(np.asarray(pts)):
        cell = wgf_cell_of(float(pt[0]), float(pt[1]), res, x0, y0, h, w)
        if (cell is not None and sf['valid'][cell] and
                float(sf['z'][cell]) < float(pt[2])):
            weighted[i] *= float(air_gain_weight)
            air_mask[i] = True
    return weighted, air_mask


def count_gain_score(gain, distance, gain_decay=12.0):
    """Count-gain utility with configurable exponential distance decay."""
    return float(gain) * math.exp(-float(distance) / float(gain_decay))


def wgf_bridge(walk_grid, bridge_gap_cells):
    """Binary-closing bridge for FLOOD TRAVERSAL only: fills small gaps in the
    walkable mask so sensor holes don't sever the floor. Bridged-in cells are
    traversable but callers must still gate goal validity on the original
    (unbridged) walk_grid."""
    if bridge_gap_cells <= 0:
        return walk_grid.copy()
    return ndimage.binary_closing(walk_grid, structure=np.ones((3, 3), dtype=bool),
                                  iterations=bridge_gap_cells)


def wgf_footprint_ok(walk_grid, valid_grid, row, col, res, footprint_r, footprint_min_valid,
                     footprint_min_walk):
    """GATE 1: at least footprint_min_walk of EXISTING cells within footprint_r of
    (row,col) must be walkable, and at least footprint_min_valid of the metric disk's
    cells must exist."""
    h, w = walk_grid.shape
    r_cells = int(math.ceil(footprint_r / res))
    total = 0
    n_valid = 0
    n_walk = 0
    for dr in range(-r_cells, r_cells + 1):
        for dc in range(-r_cells, r_cells + 1):
            if math.hypot(dr * res, dc * res) > footprint_r + 1e-9:
                continue
            total += 1
            nr, nc = row + dr, col + dc
            if 0 <= nr < h and 0 <= nc < w and valid_grid[nr, nc]:
                n_valid += 1
                if walk_grid[nr, nc]:
                    n_walk += 1
    if total == 0 or n_valid == 0:
        return False
    return (n_walk / n_valid) >= footprint_min_walk and (n_valid / total) >= footprint_min_valid


def wgf_flood(mask, z, valid, start_rc, step_max, res):
    """GATE 2: Dijkstra geodesic flood from start_rc over `mask` (8-connected).
    A step is rejected if |dz| > step_max; the dz check is skipped (step allowed)
    when either endpoint has no z sample -- e.g. a bridged gap, where we can't
    judge slope but still want small holes to not sever the floor. Returns a
    (h,w) float64 distance array, np.inf where unreached."""
    h, w = mask.shape
    dist = np.full((h, w), np.inf, dtype=np.float64)
    sr, sc = start_rc
    if not (0 <= sr < h and 0 <= sc < w) or not mask[sr, sc]:
        return dist
    diag = res * math.sqrt(2.0)
    steps = ((-1, -1, diag), (-1, 0, res), (-1, 1, diag),
             (0, -1, res), (0, 1, res),
             (1, -1, diag), (1, 0, res), (1, 1, diag))
    dist[sr, sc] = 0.0
    pq = [(0.0, sr, sc)]
    while pq:
        d, r, c = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        for dr, dc, cost in steps:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or not mask[nr, nc]:
                continue
            if valid[nr, nc] and valid[r, c] and abs(float(z[nr, nc]) - float(z[r, c])) > step_max:
                continue
            nd = d + cost
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                heapq.heappush(pq, (nd, nr, nc))
    return dist


def wgf_nearest_walkable_cell(x, y, res, x0, y0, mask, valid_grid, radius_m):
    """Snap (x,y) to the nearest cell (within radius_m) that is walkable in `mask`
    (the bridged mask, since this feeds the flood start) and has a valid surface
    sample. Returns (row,col) or None."""
    h, w = mask.shape
    brow = int(round((y - y0) / res))   # anchor-relative: see wgf_cell_of
    bcol = int(round((x - x0) / res))
    r_cells = max(1, int(round(radius_m / res)))
    best, best_d2 = None, None
    for dr in range(-r_cells, r_cells + 1):
        for dc in range(-r_cells, r_cells + 1):
            d2 = dr * dr + dc * dc
            if d2 > r_cells * r_cells:
                continue
            nr, nc = brow + dr, bcol + dc
            if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and valid_grid[nr, nc]:
                if best_d2 is None or d2 < best_d2:
                    best_d2, best = d2, (nr, nc)
    return best


def done_retry_decision(empty_ticks, complete_ticks, has_target, blacklist_nonempty, now,
                        clear_times, max_clears=2, window_sec=600.0):
    """Return wait/clear/done and the bounded blacklist-clear history."""
    recent = deque((t for t in clear_times if now - t < window_sec), maxlen=max_clears)
    if empty_ticks < complete_ticks or has_target:
        return 'wait', recent
    if blacklist_nonempty and len(recent) < max_clears:
        recent.append(now)
        return 'clear', recent
    return 'done', recent


def cluster_target(cl, robot, reached_dist, strategy='count_gain', gain_decay=12.0):
    """Choose the best sufficiently distant member of a frontier cluster."""
    candidates = cluster_target_candidates(cl, robot, reached_dist, strategy, gain_decay)
    return candidates[0] if candidates else None


def cluster_target_candidates(cl, robot, reached_dist, strategy='count_gain', gain_decay=12.0):
    """Return sufficiently distant cluster members in strategy preference order.

    Centroids are deliberately excluded: a centroid may lie on an interior column
    even when the information-bearing frontier members are all on the observation
    boundary. Callers gate members in this order and project inward from the centroid
    only when no member passes every WGF gate.
    """
    min_distance = float(reached_dist) + 0.2
    pts = cl['pts']
    qualifying = []
    for i, pt in enumerate(pts):
        distance = math.hypot(float(pt[0]) - float(robot[0]),
                              float(pt[1]) - float(robot[1]))
        if distance >= min_distance:
            qualifying.append((i, distance))
    if strategy == 'info_gain':
        gains = cl['perpt_gain']
        qualifying.sort(
            key=lambda item: float(gains[item[0]]) * math.exp(-item[1] / float(gain_decay)),
            reverse=True)
    else:
        # nearest and count_gain both prefer the cheapest qualifying member;
        # count_gain's cluster reward is constant while its distance decay varies.
        qualifying.sort(key=lambda item: item[1])

    perpt_z = cl.get('perpt_z')
    candidates = []
    seen = set()
    for index, _ in qualifying:
        pt = pts[index]
        key = (round(float(pt[0]), 6), round(float(pt[1]), 6))
        if key in seen:
            continue
        seen.add(key)
        target_z = cl.get('z')
        if perpt_z is not None:
            target_z = float(perpt_z[index])
        candidates.append((pt, target_z))
    return candidates


def tile_cluster_indices(xy, indices, tile_extent=1.5):
    """Split an oversized connected component into spatial tile members.

    Components within the extent remain one cluster.  Larger components are
    partitioned in world-aligned tiles so each tile retains its own members and
    gain sum while target derivation remains unchanged.
    """
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return []
    points = np.asarray(xy, dtype=np.float64)[indices]
    if float(np.ptp(points, axis=0).max()) <= float(tile_extent):
        return [indices]
    keys = np.floor(points / float(tile_extent)).astype(np.int64)
    groups = {}
    for local, key in enumerate(map(tuple, keys)):
        groups.setdefault(key, []).append(int(indices[local]))
    return [np.asarray(groups[key], dtype=np.int64) for key in sorted(groups)]


def wgf_geo_dist_at(x, y, history):
    """Geodesic distance from the newest flood in ``history`` reaching (x,y)."""
    for dist, meta in reversed(history):
        res, x0, y0, h, w = meta
        cell = wgf_cell_of(x, y, res, x0, y0, h, w)
        if cell is None:
            continue
        value = dist[cell]
        if math.isfinite(value):
            return float(value)
    return None


def wgf_gate_target(target, target_z, sf, history, footprint_r, footprint_min_valid,
                    footprint_min_walk, head_clearance):
    """Apply the unchanged WGF gates 0-3 and re-snap a goal to surface z."""
    res, x0, y0, h, w = sf['res'], sf['x0'], sf['y0'], sf['h'], sf['w']
    x, y = float(target[0]), float(target[1])
    cell = wgf_cell_of(x, y, res, x0, y0, h, w)
    if cell is None or not sf['valid'][cell]:
        return None
    row, col = cell
    surface_z = float(sf['z'][row, col])
    if target_z is not None and not (-0.2 <= float(target_z) - surface_z <= 1.5):
        return None
    if not wgf_footprint_ok(
            sf['walk'], sf['valid'], row, col, res,
            footprint_r, footprint_min_valid, footprint_min_walk):
        return None
    if wgf_geo_dist_at(x, y, history) is None:
        return None
    if sf['head'][row, col] < head_clearance:
        return None
    return target, surface_z


def project_boundary_goal(cluster_xy, robot, min_distance, radius_m, score, sf, history,
                          footprint_r, footprint_min_valid, footprint_min_walk,
                          head_clearance, blacklist=(), blacklist_radius=0.0):
    """Project a frontier cluster to its nearest all-gates-valid surface column.

    The returned record carries ``score`` unchanged so the boundary cluster competes
    using its original information gain rather than the projected column's local gain.
    """
    res, x0, y0, h, w = sf['res'], sf['x0'], sf['y0'], sf['h'], sf['w']
    cx, cy = float(cluster_xy[0]), float(cluster_xy[1])
    rr = int(math.ceil(radius_m / res))
    center = wgf_cell_of(cx, cy, res, x0, y0, h, w)
    if center is None:
        center_row = int(round((cy - y0) / res))
        center_col = int(round((cx - x0) / res))
    else:
        center_row, center_col = center

    best = None
    for row in range(max(0, center_row - rr), min(h, center_row + rr + 1)):
        for col in range(max(0, center_col - rr), min(w, center_col + rr + 1)):
            x = x0 + col * res
            y = y0 + row * res
            cluster_d = math.hypot(x - cx, y - cy)
            if cluster_d > radius_m + 1e-9:
                continue
            if math.hypot(x - float(robot[0]), y - float(robot[1])) < min_distance:
                continue
            if any(math.hypot(x - bx, y - by) < blacklist_radius for bx, by in blacklist):
                continue
            gated = wgf_gate_target(
                (x, y), float(sf['z'][row, col]) if sf['valid'][row, col] else None,
                sf, history, footprint_r, footprint_min_valid,
                footprint_min_walk, head_clearance)
            if gated is None:
                continue
            geo = wgf_geo_dist_at(x, y, history)
            rank = (cluster_d, float(geo), row, col)
            if best is None or rank < best[0]:
                best = (rank, gated)
    if best is None:
        return None
    return {'target': best[1][0], 'z': best[1][1], 'score': score,
            'projected': True, 'distance_to_cluster': best[0][0]}


def match_cluster(target, clusters, match_radius):
    """Match a held point to a centroid or member of a live cluster."""
    best = None
    best_distance = float(match_radius)
    tx, ty = float(target[0]), float(target[1])
    for cluster in clusters:
        centroid = cluster['centroid']
        distance = math.hypot(float(centroid[0]) - tx, float(centroid[1]) - ty)
        pts = np.asarray(cluster.get('pts', ()))
        if pts.size:
            distance = min(distance, float(np.min(np.hypot(pts[:, 0] - tx, pts[:, 1] - ty))))
        if distance < best_distance:
            best_distance, best = distance, cluster
    return best


def held_target_choice(held_target, held_z, held_projected, held_gate, current_utility,
                       best_candidate, hysteresis):
    """Keep a valid held point unless the matched cluster loses hysteresis."""
    if (held_target is not None and held_gate is not None and current_utility is not None and
            best_candidate['utility'][0] <= current_utility * (1.0 + hysteresis)):
        return {'target': held_target, 'z': held_z, 'projected': held_projected,
                'utility': (current_utility, None), 'held': True}
    out = dict(best_candidate)
    out['held'] = False
    return out


class NvbloxExplorer(Node):
    def __init__(self):
        super().__init__('nvblox_explorer')
        gp = self.declare_parameter

        # --- I/O ---
        self.frontier_topic = gp('frontier_topic', '/nvblox_live/frontier_voxels').value
        self.waypoint_topic = gp('waypoint_topic', '/way_point').value
        self.world_frame = gp('world_frame', 'map').value
        self.base_frame = gp('base_frame', 'spot/body').value
        # NB: use_sim_time is auto-declared by rclpy; set it via --ros-args -p use_sim_time:=...
        # (the run script passes false on the real robot). Do NOT re-declare it here.

        # --- strategy ---
        self.strategy = gp('strategy', 'count_gain').value     # nearest|count_gain|info_gain
        self.gain_decay = float(gp('gain_decay', 12.0).value)  # m, exp distance decay for gain
        self.air_gain_weight = float(gp('air_gain_weight', 0.15).value)

        # --- clustering (dependency-free coarse-grid connected components) ---
        self.cluster_tol = float(gp('cluster_tol', 0.30).value)   # m, cell size for grouping
        self.cluster_tile_extent = float(gp('cluster_tile_extent', 1.5).value)
        self.min_cluster_gain = float(gp('min_cluster_gain', 4.0).value)  # drop tiny clusters

        # --- robustness ---
        self.replan_period = float(gp('replan_period', 1.0).value)
        self.hysteresis = float(gp('hysteresis', 0.35).value)      # keep target unless alt > cur*(1+h)
        self.match_radius = float(gp('match_radius', 0.6).value)   # current target <-> cluster match
        # Method B owns completion at 0.35 m plus a 2 s dwell.  The explorer's reached
        # latch is time-ordered instead of radius-ordered: slightly larger radius with a
        # LONGER dwell, so B still reports first but the explorer follows promptly.
        self.reached_dist = float(gp('reached_dist', EXPLORER_REACHED_DIST).value)
        self.reached_dwell = float(gp('reached_dwell', EXPLORER_REACHED_DWELL).value)
        self._reach_since = None
        self.blacklist_radius = float(gp('blacklist_radius', 1.0).value)
        self.stuck_timeout = float(gp('stuck_timeout', 25.0).value)
        self.stuck_progress = float(gp('stuck_progress', 0.5).value)  # m of progress needed in window
        self.complete_ticks = int(gp('complete_ticks', 8).value)   # empty replans -> "complete"

        # --- navigable-height gate (kill "waypoint under the floor") ---
        # A goal must be physically standable. The robot is ALWAYS on a real floor, so accept
        # only frontier voxels within a band relative to the robot's own z. This removes the
        # under-floor / holey-floor frontiers (the unobserved volume under the floor borders
        # thin "free" shells with maximum unknown-neighbour gain, so count_gain keeps picking
        # them). Anchoring to robot_z is robust to the map-z origin and to an unobserved floor
        # (robot_z is always known -- unlike the observed floor, cf. the basement blind zone),
        # and it rides UP with the robot on stairs. Set nav_z_below huge (1e9) to disable.
        self.nav_z_below = float(gp('nav_z_below', 0.4).value)   # max m a goal may be BELOW the body
        self.nav_z_above = float(gp('nav_z_above', 1.2).value)   # max m a goal may be ABOVE the body

        # --- WGF (Walkable Goal Filter): support-surface gates 0-3 ahead of clustering ---
        self.wgf_enable = bool(gp('wgf_enable', True).value)   # false -> exact old behavior
        self.surface_topic = gp('surface_topic', '/nvblox_live/support_surface').value
        self.surface_res = float(gp('surface_res', 0.10).value)  # grid resolution (matches fr_res)
        self.footprint_r = float(gp('footprint_r', 0.35).value)
        self.footprint_min_valid = float(gp('footprint_min_valid', 0.8).value)
        self.footprint_min_walk = float(gp('footprint_min_walk', 0.9).value)
        self.step_max = float(gp('step_max', 0.15).value)
        self.head_clearance = float(gp('head_clearance', 0.75).value)
        self.bridge_gap_cells = int(gp('bridge_gap_cells', 2).value)
        self.robot_snap_max = float(gp('robot_snap_max', 0.5).value)
        self.projection_radius = float(gp('projection_radius', 1.5).value)

        # --- state ---
        self.fr_pts = None          # (M,3) float32, latest frontier voxels (world frame)
        self.fr_gain = None         # (M,) float32
        self.fr_stamp = None
        self.cur_target = None      # (x,y) currently pursued
        self.cur_target_set_t = None
        self.cur_best_dist = None   # closest the robot has gotten to cur_target
        self.cur_best_dist_t = None
        self._robot_z = None        # latest robot z in world frame (for the nav-height gate)
        self.blacklist = deque(maxlen=200)   # [(x,y), ...]
        self._done_clear_times = deque(maxlen=2)
        self._empty = 0
        self._done = False
        self._n_sent = 0

        # --- WGF state ---
        self.sf = None              # dict from wgf_build_grid()+'closed_walk', or None
        self.sf_stamp = None
        self.cur_target_z = None    # surface z of cur_target (None -> _send falls back to robot z)
        self.cur_target_projected = False
        self._wgf_dist = None       # (h,w) geodesic distance grid from the last replan's flood
        self._wgf_grid_meta = None  # (res, x0, y0, h, w) matching _wgf_dist
        self._wgf_history = deque(maxlen=3)  # [(dist_grid, grid_meta), ...] newest last
        self._wgf_rejects = []      # [(x,y,z,gate_reason), ...] from the last replan
        self._air_stats = (0, 0, 0.0, 0.0)  # total, air, raw gain, weighted gain

        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)

        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.sub = self.create_subscription(PointCloud2, self.frontier_topic,
                                            self._on_frontiers, latched)
        self.sub_surface = self.create_subscription(PointCloud2, self.surface_topic,
                                                     self._on_surface, latched)
        self.pub_wp = self.create_publisher(PointStamped, self.waypoint_topic, 5)
        self.pub_viz = self.create_publisher(Marker, '~/target_marker', 1)
        self.pub_candidates = self.create_publisher(MarkerArray, '~/goal_candidates', 1)

        self.create_timer(self.replan_period, self._replan)
        self.create_timer(15.0, self._stats)
        self.get_logger().info(
            f"nvblox_explorer up: strategy={self.strategy}, frontiers={self.frontier_topic} "
            f"-> {self.waypoint_topic} (world {self.world_frame}, base {self.base_frame})")

    # ------------------------------------------------------------------ I/O
    def _on_frontiers(self, msg):
        try:
            a = pc2.read_points(msg, field_names=('x', 'y', 'z', 'intensity'), skip_nans=True)
        except Exception as e:
            self.get_logger().warn(f"frontier parse failed: {e}")
            return
        n = len(a['x'])
        if n == 0:
            self.fr_pts = np.zeros((0, 3), dtype=np.float32)
            self.fr_gain = np.zeros((0,), dtype=np.float32)
        else:
            self.fr_pts = np.stack([a['x'], a['y'], a['z']], axis=-1).astype(np.float32)
            self.fr_gain = np.asarray(a['intensity'], dtype=np.float32)
        self.fr_stamp = msg.header.stamp

    def _on_surface(self, msg):
        """Ingest /nvblox_live/support_surface (latched) and build the WGF cell grid."""
        try:
            a = pc2.read_points(msg, field_names=('x', 'y', 'z', 'walk', 'head'), skip_nans=True)
        except Exception as e:
            self.get_logger().warn(f"support_surface parse failed: {e}")
            return
        if len(a['x']) == 0:
            self.sf = None
            self.sf_stamp = msg.header.stamp
            return
        grid = wgf_build_grid(a['x'], a['y'], a['z'], a['walk'], a['head'], self.surface_res)
        grid['closed_walk'] = wgf_bridge(grid['walk'], self.bridge_gap_cells)
        self.sf = grid
        self.sf_stamp = msg.header.stamp

    def _robot_xy(self):
        try:
            tf = self.tf_buf.lookup_transform(self.world_frame, self.base_frame,
                                              rclpy.time.Time())
        except Exception:
            return None
        self._robot_z = float(tf.transform.translation.z)
        return np.array([tf.transform.translation.x, tf.transform.translation.y],
                        dtype=np.float64)

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ----------------------------------------------------------- clustering
    def _cluster(self, pts, gain, z=None, raw_gain=None):
        """Group frontier voxels into clusters via connected coarse cells (26-neighbour).
        Returns list of dicts: {centroid(x,y), gain(sum), size, pts(Kx2), perpt_gain(K), z}.
        `z`, if given (WGF path: per-point snapped surface z), sets cluster['z'] to the
        mean surface z of its members; else cluster['z'] is None (old behavior)."""
        if len(pts) == 0:
            return []
        if raw_gain is None:
            raw_gain = gain
        xy = pts[:, :2]
        keys = np.floor(xy / self.cluster_tol).astype(np.int64)   # (M,2) cell coords
        # map cell -> list of point indices
        cell_pts = {}
        for i, (cx, cy) in enumerate(map(tuple, keys)):
            cell_pts.setdefault((cx, cy), []).append(i)
        cells = list(cell_pts.keys())
        cellset = set(cells)
        seen = set()
        clusters = []
        for start in cells:
            if start in seen:
                continue
            # BFS over occupied neighbour cells
            stack = [start]
            seen.add(start)
            members = []
            while stack:
                c = stack.pop()
                members.extend(cell_pts[c])
                cx, cy = c
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nb = (cx + dx, cy + dy)
                        if nb in cellset and nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
            idx = np.asarray(members, dtype=np.int64)
            for tile_idx in tile_cluster_indices(xy, idx, self.cluster_tile_extent):
                g = gain[tile_idx]
                raw_g = raw_gain[tile_idx]
                cxy = xy[tile_idx]
                clusters.append({
                    'centroid': cxy.mean(axis=0),
                    'gain': float(g.sum()),
                    'raw_gain': float(raw_g.sum()),
                    'size': int(len(tile_idx)),
                    'pts': cxy,
                    'perpt_gain': g,
                    'perpt_z': z[tile_idx] if z is not None else None,
                    'z': float(z[tile_idx].mean()) if z is not None else None,
                })
        return clusters

    def _blacklisted(self, c):
        for bx, by in self.blacklist:
            if math.hypot(c[0] - bx, c[1] - by) < self.blacklist_radius:
                return True
        return False

    def _utility(self, cl, robot, distance_override=None):
        c = cl['centroid']
        if distance_override is not None:
            d = float(distance_override)
        elif self.wgf_enable:
            g = self._geo_dist_at(c[0], c[1])
            if g is None:
                d = float(math.hypot(c[0] - robot[0], c[1] - robot[1]))
                self.get_logger().warn(
                    f"WGF: cluster centroid ({c[0]:.2f},{c[1]:.2f}) cell unreached by the "
                    "flood; falling back to Euclidean distance for scoring",
                    throttle_duration_sec=5.0)
            else:
                d = g
        else:
            d = float(math.hypot(c[0] - robot[0], c[1] - robot[1]))
        if self.strategy == 'nearest':
            return -d, d
        if self.strategy == 'info_gain':
            di = np.hypot(cl['pts'][:, 0] - robot[0], cl['pts'][:, 1] - robot[1])
            return float(np.sum(cl['perpt_gain'] * np.exp(-di / self.gain_decay))), d
        # count_gain (default): total unknown reward, exp-decayed by centroid distance
        return count_gain_score(cl['gain'], d, self.gain_decay), d

    # -------------------------------------------------------------- replan
    def _replan(self):
        if self.fr_pts is None:
            return
        robot = self._robot_xy()
        if robot is None:
            self.get_logger().warn("no robot TF yet (%s <- %s)" %
                                   (self.world_frame, self.base_frame),
                                   throttle_duration_sec=5.0)
            return

        # navigable-height gate: drop frontier voxels the robot cannot stand at (under-floor /
        # ceiling). Anchored to robot_z so it is origin-agnostic and follows the robot up stairs.
        pts, gain = self.fr_pts, self.fr_gain
        if self._robot_z is not None and len(pts):
            zlo, zhi = self._robot_z - self.nav_z_below, self._robot_z + self.nav_z_above
            zmask = (pts[:, 2] >= zlo) & (pts[:, 2] <= zhi)
            n_cut = int((~zmask).sum())
            pts, gain = pts[zmask], gain[zmask]
            if n_cut:
                self.get_logger().info(
                    f"nav-z gate: kept {len(pts)}/{len(self.fr_pts)} voxels "
                    f"(cut {n_cut} outside z[{zlo:.2f},{zhi:.2f}], robot_z={self._robot_z:.2f})",
                    throttle_duration_sec=5.0)

        # Weight only: a locally observed support surface below a frontier identifies
        # unknown air. Missing surface columns retain full gain, including terrain that
        # continues beyond an observed ramp. The raw gain still owns min_cluster_gain so
        # this preference cannot remove a candidate that existed before air weighting.
        raw_gain = gain
        gain, air_mask = air_weighted_frontier_gain(
            pts, raw_gain, self.sf, self.air_gain_weight)
        n_air = int(air_mask.sum())
        self._air_stats = (len(pts), n_air, float(raw_gain.sum()), float(gain.sum()))
        self.get_logger().info(
            f"air-weight: total={len(pts)} air={n_air} full={len(pts) - n_air} "
            f"raw_gain={raw_gain.sum():.1f} weighted_gain={gain.sum():.1f} "
            f"weight={self.air_gain_weight:g}")

        # CLUSTER FIRST: WGF failures at a thin observation edge must remain members of
        # their source cluster so that the whole cluster can be projected inward.
        clusters = [cl for cl in self._cluster(
                        pts, gain, z=(pts[:, 2] if self.wgf_enable else None),
                        raw_gain=raw_gain)
                    if cl['raw_gain'] >= self.min_cluster_gain and
                    not self._blacklisted(cl['centroid'])]

        # WGF funnel stays per-voxel for diagnostics and prepares the geodesic flood,
        # but its output never feeds clustering or target derivation.
        held_geo_dist = None
        if self.wgf_enable:
            if self._wgf_filter(pts, raw_gain, robot) is None:
                return

            # A held target must pass the current surface gates before hysteresis can
            # re-publish it. The held XY is intentionally not re-derived from members;
            # only its z is re-snapped to the newest surface sample.
            if self.cur_target is not None:
                tx, ty = float(self.cur_target[0]), float(self.cur_target[1])
                held_gate = self._gate_target(self.cur_target, self.cur_target_z)
                if held_gate is None:
                    self.get_logger().info(
                        f"WGF: dropped stale target at ({tx:.2f},{ty:.2f})",
                        throttle_duration_sec=5.0)
                    self.cur_target = None
                    self.cur_target_z = None
                    self.cur_target_projected = False
                    self.cur_target_set_t = None
                    self.cur_best_dist = None
                    self.cur_best_dist_t = None
                    held_geo_dist = None
                else:
                    self.cur_target_z = held_gate[1]
                    held_geo_dist = self._geo_dist_at(tx, ty)

        # Clear a reached held target before candidate selection so it cannot keep
        # the done retry waiting.  Do not exclude a whole cluster by its centroid:
        # a cold-start frontier ring can legitimately surround the robot.
        if self.cur_target is not None:
            dcur = math.hypot(self.cur_target[0] - robot[0], self.cur_target[1] - robot[1])
            if dcur < self.reached_dist:
                if self._reach_since is None:
                    self._reach_since = self._now()
                elif self._now() - self._reach_since >= self.reached_dwell:
                    self.get_logger().info("target reached; reselecting.")
                    self.cur_target = None
                    self.cur_target_projected = False
                    self._reach_since = None
            else:
                self._reach_since = None

        scored = sorted(((self._utility(cl, robot), cl) for cl in clusters),
                        key=lambda t: t[0][0], reverse=True)
        selectable = []
        projections = []
        accepted_markers = []
        member_direct = projected_count = skipped_count = 0
        for utility, cluster in scored:
            gated = None
            for target, target_z in cluster_target_candidates(
                    cluster, robot, self.reached_dist, self.strategy, self.gain_decay):
                gated = self._gate_target(target, target_z)
                if gated is not None and not self._blacklisted(gated[0]):
                    break
            projected = False
            if gated is None and self.wgf_enable:
                projected_candidate = project_boundary_goal(
                    cluster['centroid'], robot, self.reached_dist + 0.2,
                    self.projection_radius, utility, self.sf, self._wgf_history,
                    self.footprint_r, self.footprint_min_valid, self.footprint_min_walk,
                    self.head_clearance, self.blacklist, self.blacklist_radius)
                if projected_candidate is not None:
                    gated = (projected_candidate['target'], projected_candidate['z'])
                    projected = True
                    projections.append((float(gated[0][0]), float(gated[0][1]),
                                        float(gated[1]), 'proj'))
                    self.get_logger().info(
                        f"proj: cluster ({cluster['centroid'][0]:.2f},{cluster['centroid'][1]:.2f}) "
                        f"-> ({gated[0][0]:.2f},{gated[0][1]:.2f}) score={utility[0]:.3f}",
                        throttle_duration_sec=5.0)
            if gated is not None:
                if not projected:
                    accepted_markers.append(cluster)
                    member_direct += 1
                else:
                    projected_count += 1
                selectable.append({'utility': utility, 'cluster': cluster,
                                   'target': gated[0], 'z': gated[1],
                                   'projected': projected})
            else:
                skipped_count += 1

        self.get_logger().info(
            f"cluster-derive: total={len(clusters)} member-direct={member_direct} "
            f"projected={projected_count} skipped={skipped_count}")

        if self.wgf_enable:
            self._publish_candidates(accepted_markers, self._wgf_rejects, projections)

        if not selectable:
            self._empty += 1
            action, recent = done_retry_decision(
                self._empty, self.complete_ticks, self.cur_target is not None,
                bool(self.blacklist), self._now(), self._done_clear_times)
            self._done_clear_times = recent
            if action == 'clear':
                self.blacklist.clear()
                self.get_logger().info("done-check: clearing blacklist for final retry")
                return
            if action == 'done' and not self._done:
                self._done = True
                self.get_logger().info("EXPLORATION COMPLETE: no reachable frontier clusters.")
            return
        self._empty = 0
        self._done = False

        best_candidate = selectable[0]
        best_u, best_d = best_candidate['utility']

        # --- stuck detection on the CURRENT target -> blacklist + drop ---
        if self.cur_target is not None:
            dcur = math.hypot(self.cur_target[0] - robot[0], self.cur_target[1] - robot[1])
            now = self._now()
            if self.cur_best_dist is None or dcur < self.cur_best_dist - self.stuck_progress:
                self.cur_best_dist = dcur
                self.cur_best_dist_t = now
            if dcur < self.reached_dist:
                self.get_logger().info("target reached; reselecting.")
                self.cur_target = None
                self.cur_target_projected = False
            elif now - (self.cur_best_dist_t or now) > self.stuck_timeout:
                self.get_logger().warn(
                    f"stuck at target ({self.cur_target[0]:.1f},{self.cur_target[1]:.1f}); blacklisting.")
                self.blacklist.append((float(self.cur_target[0]), float(self.cur_target[1])))
                self.cur_target = None

        # --- hysteresis: keep current target unless a clearly better one appears ---
        target = best_candidate['target']
        target_z = best_candidate['z']
        target_projected = best_candidate['projected']
        if self.cur_target is not None:
            cur_cl = self._match(self.cur_target, clusters)
            if cur_cl is not None:
                if self.wgf_enable:
                    cur_u, _ = self._utility(cur_cl, robot, held_geo_dist)
                else:
                    cur_u, _ = self._utility(cur_cl, robot)
                held_choice = held_target_choice(
                    self.cur_target, self.cur_target_z, self.cur_target_projected,
                    self._gate_target(self.cur_target, self.cur_target_z), cur_u,
                    best_candidate, self.hysteresis)
                target = held_choice['target']
                target_z = held_choice['z']
                target_projected = held_choice['projected']
            # if current target's cluster vanished (fully explored), fall through to best

        if self.cur_target is None or not np.allclose(target, self.cur_target, atol=1e-3):
            self.cur_target = np.asarray(target, dtype=np.float64)
            self.cur_target_z = target_z
            self.cur_target_projected = target_projected
            self.cur_target_set_t = self._now()
            self.cur_best_dist = None
            self.cur_best_dist_t = self._now()
        elif not self.wgf_enable:
            self.cur_target_z = target_z
            self.cur_target_projected = target_projected

        # Guard rail: no path, including held-target hysteresis, may publish a point
        # that does not pass the current WGF gates. Re-snap z from the same validation.
        publish_gate = self._gate_target(self.cur_target, self.cur_target_z)
        assert publish_gate is not None, "refusing to publish a WGF-invalid exploration goal"
        self.cur_target_z = publish_gate[1]
        self._send(self.cur_target, self.cur_target_z)
        self._viz(self.cur_target, self.cur_target_projected)

    def _match(self, target, clusters):
        return match_cluster(target, clusters, self.match_radius)

    def _gate_target(self, target, target_z):
        """Run the existing WGF target gates; return surface-snapped z or None."""
        if not self.wgf_enable:
            return target, target_z
        return wgf_gate_target(
            target, target_z, self.sf, self._wgf_history,
            self.footprint_r, self.footprint_min_valid,
            self.footprint_min_walk, self.head_clearance)

    # ------------------------------------------------------------------ WGF
    def _wgf_filter(self, pts, gain, robot):
        """Compute the diagnostic voxel funnel and refresh the geodesic flood.

        The accepted arrays are retained only as diagnostic output. They must never
        feed clustering; ``None`` alone means the replan lacks usable surface state.
        """
        sf = self.sf
        if sf is None:
            self.get_logger().warn("WGF: no support_surface data yet; skipping replan",
                                   throttle_duration_sec=5.0)
            return None
        res, x0, y0, h, w = sf['res'], sf['x0'], sf['y0'], sf['h'], sf['w']
        z_grid, walk_grid, valid_grid, head_grid = sf['z'], sf['walk'], sf['valid'], sf['head']
        closed = sf['closed_walk']

        robot_cell = wgf_nearest_walkable_cell(robot[0], robot[1], res, x0, y0,
                                               closed, valid_grid, self.robot_snap_max)
        if robot_cell is None:
            self.get_logger().warn(
                f"WGF: robot cell not found on support surface within {self.robot_snap_max:g} m of "
                f"({robot[0]:.2f},{robot[1]:.2f}); skipping replan", throttle_duration_sec=5.0)
            return None

        dist = wgf_flood(closed, z_grid, valid_grid, robot_cell, self.step_max, res)
        self._wgf_dist = dist
        self._wgf_grid_meta = (res, x0, y0, h, w)
        self._wgf_history.append((dist, self._wgf_grid_meta))

        n_in = len(pts)
        n_g0 = n_g1 = n_g2 = n_g3 = 0
        acc_pts, acc_gain = [], []
        rejects = []
        footprint_cache = {}

        for i in range(n_in):
            x, y, vz = float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])
            cell = wgf_cell_of(x, y, res, x0, y0, h, w)
            if cell is None or not valid_grid[cell]:
                n_g0 += 1
                rejects.append((x, y, vz, 'gate0'))
                continue
            row, col = cell
            cz = float(z_grid[row, col])
            if not (-0.2 <= (vz - cz) <= 1.5):
                n_g0 += 1
                rejects.append((x, y, vz, 'gate0'))
                continue
            cx = x0 + col * res    # cell CENTER (anchor = center of cell 0)
            cy = y0 + row * res

            key = (row, col)
            if key not in footprint_cache:
                footprint_cache[key] = wgf_footprint_ok(
                    walk_grid, valid_grid, row, col, res,
                    self.footprint_r, self.footprint_min_valid, self.footprint_min_walk)
            if not footprint_cache[key]:
                n_g1 += 1
                rejects.append((cx, cy, cz, 'gate1'))
                continue

            g = self._geo_dist_at(cx, cy)
            if g is None:
                n_g2 += 1
                rejects.append((cx, cy, cz, 'gate2'))
                continue

            if head_grid[row, col] < self.head_clearance:
                n_g3 += 1
                rejects.append((cx, cy, cz, 'gate3'))
                continue

            acc_pts.append((cx, cy, cz))
            acc_gain.append(gain[i])

        n_out = len(acc_pts)
        self.get_logger().info(
            f"WGF: in={n_in} snap-={n_g0} walk-={n_g1} reach-={n_g2} head-={n_g3} out={n_out}",
            throttle_duration_sec=5.0)
        self._wgf_rejects = rejects

        if n_out == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        return np.asarray(acc_pts, dtype=np.float32), np.asarray(acc_gain, dtype=np.float32)

    def _geo_dist_at(self, x, y):
        """Geodesic distance from the most recent flood that reaches (x,y)."""
        return wgf_geo_dist_at(x, y, self._wgf_history)

    def _publish_candidates(self, clusters, rejects, projections=()):
        """~/goal_candidates: green=accepted candidate clusters, red/orange/purple/gray
        = gate0(air)/gate1(non-walkable)/gate2(unreachable)/gate3(headroom) rejects.
        Caps at 500 markers total (rejects uniformly subsampled)."""
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        wipe = Marker()
        wipe.header.frame_id = self.world_frame
        wipe.header.stamp = stamp
        wipe.ns = 'goal_candidates'
        wipe.action = Marker.DELETEALL
        arr.markers.append(wipe)

        colors = {
            'accepted': (0.1, 0.9, 0.1, 0.9),
            'proj': (0.0, 0.85, 1.0, 0.95),
            'gate0': (0.9, 0.1, 0.1, 0.6),
            'gate1': (0.95, 0.55, 0.1, 0.6),
            'gate2': (0.55, 0.1, 0.85, 0.6),
            'gate3': (0.5, 0.5, 0.5, 0.6),
        }
        cap = 500
        entries = [(float(cl['centroid'][0]), float(cl['centroid'][1]),
                    float(cl['z']) if cl.get('z') is not None else 0.0, 'accepted')
                   for cl in clusters]
        entries.extend(projections)
        budget = max(0, cap - len(entries))
        if len(rejects) > budget:
            idx = np.linspace(0, len(rejects) - 1, budget).astype(int) if budget > 0 else []
            rejects = [rejects[i] for i in idx]
        entries.extend(rejects)

        for i, (x, y, z, reason) in enumerate(entries[:cap]):
            m = Marker()
            m.header.frame_id = self.world_frame
            m.header.stamp = stamp
            m.ns = 'goal_candidates'
            m.id = i + 1
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = x
            m.pose.position.y = y
            m.pose.position.z = z
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.15
            r, g, b, a = colors.get(reason, (1.0, 1.0, 1.0, 0.4))
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, a
            arr.markers.append(m)
        self.pub_candidates.publish(arr)

    def _send(self, xy, z=None):
        """z: surface z of the cluster (WGF path). None -> old behavior (robot z / 0.0)."""
        m = PointStamped()
        m.header.stamp = self.fr_stamp if self.fr_stamp is not None else self.get_clock().now().to_msg()
        m.header.frame_id = self.world_frame
        m.point.x = float(xy[0])
        m.point.y = float(xy[1])
        if z is not None:
            m.point.z = float(z)
        else:
            m.point.z = float(self._robot_z) if self._robot_z is not None else 0.0
        self.pub_wp.publish(m)
        self._n_sent += 1

    def _viz(self, xy, projected=False):
        m = Marker()
        m.header.frame_id = self.world_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'explorer_target'
        m.id = 0
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = float(xy[0])
        m.pose.position.y = float(xy[1])
        m.pose.position.z = float(self._robot_z) if self._robot_z is not None else 0.3
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.5
        if projected:
            m.color.r, m.color.g, m.color.b, m.color.a = 0.0, 0.85, 1.0, 0.95
        else:
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.2, 0.8, 0.9
        self.pub_viz.publish(m)

    def _stats(self):
        nfr = 0 if self.fr_pts is None else len(self.fr_pts)
        tgt = "none" if self.cur_target is None else (
            f"proj({self.cur_target[0]:.1f},{self.cur_target[1]:.1f})"
            if self.cur_target_projected else
            f"({self.cur_target[0]:.1f},{self.cur_target[1]:.1f})")
        air_total, air_count, raw_gain, weighted_gain = self._air_stats
        self.get_logger().info(
            f"[{self.strategy}] frontiers={nfr} target={tgt} sent={self._n_sent} "
            f"blacklist={len(self.blacklist)} done={self._done} "
            f"air={air_count}/{air_total} gain={weighted_gain:.1f}/{raw_gain:.1f}")


def main():
    rclpy.init()
    node = NvbloxExplorer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
