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


def air_cull_mask(pts, sf, air_cull_z_rel, mode='column', floor_ref=None):
    """Air-classified voxels whose height above ground exceeds air_cull_z_rel --
    the ones a ground robot can never close.

    Both modes require a column to HAVE an observed support surface below the voxel
    (the air_weighted_frontier_gain classifier: `sf['z'][cell] < pt.z`), so unobserved
    terrain beyond a ramp edge is never culled and the returned mask is a strict subset
    of that function's air_mask. Callers REMOVE these voxels (crop-boundary wall tops).

    mode == 'column' (default, v1 behavior): height is measured against the voxel's OWN
    column ground -- `pt.z - sf['z'][cell] > air_cull_z_rel`.
    mode == 'floor': height is measured against an ABSOLUTE floor reference (a robust low
    quantile of the observed-ground z) -- the voxel is air (`sf['z'][cell] < pt.z`) AND
    `pt.z > floor_ref + air_cull_z_rel`. This catches crop junk that floats above furniture
    whose tops register as that column's ground (so column-relative height stays small).
    If floor_ref is None (no ground observed yet) nothing is culled.
    """
    cull = np.zeros(len(pts), dtype=bool)
    if sf is None:
        return cull
    res, x0, y0, h, w = sf['res'], sf['x0'], sf['y0'], sf['h'], sf['w']
    thr = float(air_cull_z_rel)
    floor_mode = (mode == 'floor')
    if floor_mode:
        if floor_ref is None:
            return cull
        abs_thr = float(floor_ref) + thr
    for i, pt in enumerate(np.asarray(pts)):
        cell = wgf_cell_of(float(pt[0]), float(pt[1]), res, x0, y0, h, w)
        if cell is None or not sf['valid'][cell]:
            continue
        gz = float(sf['z'][cell])
        pz = float(pt[2])
        if floor_mode:
            # air (surface below the voxel) AND absolutely high above the floor
            if gz < pz and pz > abs_thr:
                cull[i] = True
        elif pz - gz > thr:
            cull[i] = True
    return cull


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


def tile_grid_key(xy, tile_extent):
    """Return the world-aligned tile index used for visit accounting."""
    extent = float(tile_extent)
    return (int(math.floor(float(xy[0]) / extent)),
            int(math.floor(float(xy[1]) / extent)))


def traversal_tile_update(visits, robot_xy, now, tile_extent=1.5,
                          dwell_seconds=1.0, path_length=0.3):
    """Accumulate physical traversal and permanently mark a tile after both guards.

    The reserved ``__traversal__`` record tracks one contiguous tile segment. Re-entry
    starts a fresh segment, so a corner clip cannot accumulate distance from a prior pass.
    """
    xy = (float(robot_xy[0]), float(robot_xy[1]))
    key = tile_grid_key(xy, tile_extent)
    state = visits.setdefault('__traversal__', {})
    if state.get('key') != key:
        state.update(key=key, entered_at=float(now), last_xy=xy, path=0.0)
    else:
        last = state.get('last_xy', xy)
        state['path'] = float(state.get('path', 0.0)) + math.hypot(xy[0] - last[0], xy[1] - last[1])
        state['last_xy'] = xy
    elapsed = float(now) - float(state.get('entered_at', now))
    record = visits.setdefault(key, {'visited': False, 'frontier_count': None,
                                     'marked_at': None, 'final_visits': 0,
                                     'final_no_growth': False})
    marked = False
    if (not record.get('visited') and elapsed >= float(dwell_seconds)
            and float(state.get('path', 0.0)) >= float(path_length)):
        record['visited'] = True
        record['marked_at'] = float(now)
        marked = True
    return key, marked, elapsed, float(state.get('path', 0.0))


def refresh_tile_visits(visits, frontier_counts, growth_ratio=0.40, growth_min=20):
    """Lift permanent marks only after material live frontier growth."""
    reset = set()
    for key, record in list(visits.items()):
        if not isinstance(key, tuple) or not record.get('visited'):
            continue
        baseline = record.get('frontier_count')
        current = frontier_counts.get(key)
        if (baseline is not None and current is not None
                and float(current) >= float(baseline) * (1.0 + float(growth_ratio))
                and float(current) >= float(baseline) + float(growth_min)):
            record['visited'] = False
            record['frontier_count'] = int(current)
            record['final_no_growth'] = False
            reset.add(key)
    return reset


def mark_tile_frontier_counts(visits, frontier_counts, marked_keys=()):
    """Capture the live frontier baseline for tiles newly marked by traversal."""
    for key in marked_keys:
        if key in visits and visits[key].get('frontier_count') is None:
            visits[key]['frontier_count'] = int(frontier_counts.get(key, 0))


def visited_tile_keys(visits):
    return {key for key, record in visits.items()
            if isinstance(key, tuple) and record.get('visited')}


def apply_visit_penalty(score, tile_key, visited_keys, penalty=0.03,
                        strategy='count_gain', lifted_keys=()):
    """Apply a multiplicative visited penalty while preserving score ordering."""
    if tile_key not in visited_keys or tile_key in set(lifted_keys):
        return float(score)
    factor = float(penalty)
    if strategy == 'nearest':
        return float(score) / factor if float(score) < 0.0 else float(score) * factor
    return float(score) * factor


def visit_candidate_rank(utility, tile_key, visited_keys, lifted_keys=()):
    """Sort all unvisited candidates ahead of penalized ones without gating either."""
    penalized = tile_key in set(visited_keys) and tile_key not in set(lifted_keys)
    return (0 if penalized else 1, float(utility[0]))


def record_tile_final_visit(visits, key, frontier_count, baseline_count=None,
                            reduction=0.30, growth_ratio=0.40, growth_min=20):
    """Record a final retry and distinguish reduction, growth, and no progress."""
    record = visits.setdefault(key, {'visited': True, 'frontier_count': int(frontier_count),
                                     'marked_at': None, 'final_visits': 0,
                                     'final_no_growth': False})
    baseline = record.get('frontier_count') if baseline_count is None else baseline_count
    grew = (baseline is not None and float(frontier_count) >= float(baseline) * (1.0 + float(growth_ratio))
            and float(frontier_count) >= float(baseline) + float(growth_min))
    reduced = tile_material_change(baseline, frontier_count, reduction)
    record['final_visits'] = int(record.get('final_visits', 0)) + 1
    record['final_no_growth'] = not grew and not reduced
    if grew:
        record['visited'] = False
        record['frontier_count'] = int(frontier_count)
    return {'material_growth': grew, 'material_reduction': reduced,
            'no_progress': not grew and not reduced, 'record': record}


def only_visited_retry_decision(candidate_keys, visited_keys, retry_active,
                                retry_pending, retry_complete=False):
    """Bound the one-final-visit retry when every remaining candidate is visited."""
    candidate_keys = set(candidate_keys)
    visited_keys = set(visited_keys)
    if not candidate_keys or candidate_keys - visited_keys:
        return 'normal'
    if retry_complete:
        return 'done'
    if not retry_active:
        return 'retry'
    if retry_pending:
        return 'wait'
    return 'done'


def visitmark3_endgame_decision(now, support_history, frontier_total, air_total,
                                candidate_keys, visited_keys, blacklisted_keys,
                                unreachable_keys, retry_active, retry_pending,
                                retry_lifted, retry_no_progress, latched=False,
                                support_window=480.0, support_tolerance=0.0075,
                                air_fraction=0.985):
    """Bounded visitmark-v3 endgame state machine.

    ``candidate_keys`` are tiles with a WGF-passing member or a member rejected
    only by the geodesic gate.  A tile is resolved by a physical visit, a
    blacklist entry, or an unreachable geodesic flood cell.  Once a tile is
    lifted for the final retry it is never lifted a second time; a no-progress
    final visit is sufficient to classify it as unobservable and finish the
    latch.
    """
    if latched:
        return {'action': 'done', 'lift_keys': set(), 'pending': set(),
                'unobservable': set(candidate_keys), 'ready': True}
    now = float(now)
    samples = [(float(t), float(c)) for t, c in support_history
               if now - float(t) <= float(support_window)]
    stable = False
    if samples and now - min(t for t, _ in samples) >= float(support_window) * 0.99:
        counts = [c for _, c in samples]
        mean = sum(counts) / len(counts)
        stable = mean > 0.0 and max(abs(c - mean) / mean for c in counts) <= float(support_tolerance)
    total = int(frontier_total)
    air = int(air_total)
    all_air = total == 0 or air / total >= float(air_fraction)
    candidates = set(candidate_keys)
    visited = set(visited_keys)
    blacklisted = set(blacklisted_keys)
    unreachable = set(unreachable_keys)
    lifted = set(retry_lifted)
    pending = set(retry_pending)
    no_progress = set(retry_no_progress)
    resolved = visited | blacklisted | unreachable
    unresolved = candidates - resolved
    ready = stable and all_air
    if not ready:
        return {'action': 'wait', 'lift_keys': set(), 'pending': pending,
                'unobservable': set(), 'ready': False}
    if retry_active and pending:
        return {'action': 'wait', 'lift_keys': set(), 'pending': pending,
                'unobservable': set(), 'ready': True}
    retryable = candidates - blacklisted - unreachable
    fresh = retryable - lifted
    if fresh:
        return {'action': 'retry', 'lift_keys': fresh, 'pending': fresh,
                'unobservable': set(), 'ready': True}
    if not unresolved or unresolved <= no_progress:
        return {'action': 'done', 'lift_keys': set(), 'pending': set(),
                'unobservable': candidates, 'ready': True}
    return {'action': 'wait', 'lift_keys': set(), 'pending': pending,
            'unobservable': set(), 'ready': True}


def aggregate_tile_frontiers(clusters):
    """Aggregate the current frontier voxel count for each tile key."""
    counts = {}
    for cluster in clusters:
        key = cluster.get('tile_key')
        if key is not None:
            counts[key] = counts.get(key, 0) + int(cluster.get('size', 0))
    return counts


def tile_material_change(previous_count, current_count, reduction=0.30):
    """Whether the current tile has lost at least ``reduction`` of its frontier."""
    return (previous_count is not None and previous_count > 0 and
            float(current_count) <= float(previous_count) * (1.0 - float(reduction)))


def refresh_tile_suppression(visits, key, frontier_count, now, reduction=0.30):
    """Expire suppression or reset a tile's visit history after material progress."""
    record = visits.get(key)
    if record is None:
        return False, False
    if tile_material_change(record.get('last_count'), frontier_count, reduction):
        if record.get('visited'):
            record.update(reached=0, reach_counts=[], last_count=int(frontier_count),
                          suppressed_until=0.0)
        else:
            del visits[key]
        return False, True
    until = float(record.get('suppressed_until', 0.0))
    if until and float(now) >= until:
        record['suppressed_until'] = 0.0
        return False, False
    return bool(until and float(now) < until), False


def record_tile_reached(visits, key, frontier_count, now, reduction=0.30,
                         suppress_seconds=300.0, min_reaches=2):
    """Record one reached event and suppress an unresolved tile on its second visit."""
    _, reset = refresh_tile_suppression(visits, key, frontier_count, now, reduction)
    record = visits.setdefault(key, {'visited': False, 'frontier_count': None,
                                     'marked_at': None, 'final_visits': 0,
                                     'final_no_growth': False})
    record.setdefault('reached', 0)
    record.setdefault('reach_counts', [])
    record.setdefault('last_count', None)
    record.setdefault('suppressed_until', 0.0)
    previous = record.get('last_count')
    record['reached'] += 1
    record['reach_counts'].append(int(frontier_count))
    record['last_count'] = int(frontier_count)
    reduction_fraction = (None if previous in (None, 0) else
                          (float(previous) - float(frontier_count)) / float(previous))
    suppressed = (record['reached'] >= int(min_reaches) and
                  reduction_fraction is not None and
                  reduction_fraction < float(reduction))
    if suppressed:
        record['suppressed_until'] = float(now) + float(suppress_seconds)
    return {'suppressed': suppressed, 'reset': reset,
            'reduction': reduction_fraction, 'record': record}


def partition_suppressed_clusters(clusters, visits, now, reduction=0.30):
    """Return active clusters, suppressed clusters, tile counts, and reset keys."""
    counts = aggregate_tile_frontiers(clusters)
    suppressed_keys = set()
    reset_keys = set()
    for key, count in counts.items():
        suppressed, reset = refresh_tile_suppression(visits, key, count, now, reduction)
        if suppressed:
            suppressed_keys.add(key)
        if reset:
            reset_keys.add(key)
    active = [cl for cl in clusters if cl.get('tile_key') not in suppressed_keys]
    suppressed = [cl for cl in clusters if cl.get('tile_key') in suppressed_keys]
    return active, suppressed, counts, reset_keys


def only_suppressed_retry_decision(empty_ticks, complete_ticks, suppressed_keys,
                                   retry_active, retry_pending):
    """Bound the one-more-visit retry for a frontier set made only of suppressed tiles."""
    if empty_ticks < complete_ticks:
        return 'wait'
    if not suppressed_keys:
        return 'normal'
    if not retry_active:
        return 'retry'
    if not retry_pending:
        return 'done'
    return 'wait'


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


def known_support_disk_count(sf, row, col, disk_r):
    """Count KNOWN-SUPPORT (walkable) support-surface cells within ``disk_r`` metres of
    grid cell (row,col), reusing the caller's existing walk grid -- no new map query.
    Backs the area-based landing placement (proj_disk_r/proj_disk_min)."""
    res, h, w = sf['res'], sf['h'], sf['w']
    walk = sf['walk']
    rr = int(math.ceil(disk_r / res))
    count = 0
    for dr in range(-rr, rr + 1):
        for dc in range(-rr, rr + 1):
            if math.hypot(dr * res, dc * res) > disk_r + 1e-9:
                continue
            nr, nc = row + dr, col + dc
            if 0 <= nr < h and 0 <= nc < w and walk[nr, nc]:
                count += 1
    return count


def project_boundary_goal(cluster_xy, robot, min_distance, radius_m, score, sf, history,
                          footprint_r, footprint_min_valid, footprint_min_walk,
                          head_clearance, blacklist=(), blacklist_radius=0.0,
                          max_proj_dist=0.0, disk_r=0.0, disk_min=0):
    """Project a frontier cluster to its nearest all-gates-valid surface column.

    The returned record carries ``score`` unchanged so the boundary cluster competes
    using its original information gain rather than the projected column's local gain.

    ``max_proj_dist`` (>0): reject any landing column farther than this XY distance from
    the cluster centroid, so the projection cannot retreat deep into already-explored
    floor; if nothing gate-valid lands within the cap the cluster is skipped this cycle
    (returns None). ``disk_r``/``disk_min`` (>0): area-based placement -- a candidate
    column qualifies only if at least ``disk_min`` KNOWN-SUPPORT (walkable) cells lie
    within ``disk_r`` of it (known_support_disk_count, reusing the walk grid), replacing
    single-cell placement luck. Among qualifying columns the closest-to-cluster one still
    wins (rank unchanged); the WGF gates below remain the final authority on the column.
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
            if max_proj_dist > 0.0 and cluster_d > max_proj_dist + 1e-9:
                continue
            if math.hypot(x - float(robot[0]), y - float(robot[1])) < min_distance:
                continue
            if any(math.hypot(x - bx, y - by) < blacklist_radius for bx, by in blacklist):
                continue
            if disk_r > 0.0 and known_support_disk_count(sf, row, col, disk_r) < disk_min:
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
        # AIR-CULL (default off = exact old behavior): REMOVE -- not just down-weight --
        # air-classified frontier voxels more than air_cull_z_rel above their column's
        # observed ground. These are height-crop-boundary artifacts (wall tops at the
        # nvblox max_height crop) a ground robot can never close, so they are dropped
        # from the pool before clustering/gain instead of diluting cluster gain.
        self.air_cull = bool(gp('air_cull', False).value)
        self.air_cull_z_rel = float(gp('air_cull_z_rel', 1.2).value)
        # air_cull_mode: 'column' (default, v1) measures height above each voxel's OWN
        # column ground; 'floor' measures against an absolute floor reference (a robust
        # low quantile of the observed ground z) so crop junk floating above furniture --
        # whose tops read as that column's ground, keeping column-relative height small --
        # is still culled. Real-room recommendation: 'floor' with air_cull_z_rel:=0.9.
        self.air_cull_mode = str(gp('air_cull_mode', 'column').value)

        # --- clustering (dependency-free coarse-grid connected components) ---
        self.cluster_tol = float(gp('cluster_tol', 0.30).value)   # m, cell size for grouping
        self.cluster_tile_extent = float(gp('cluster_tile_extent', 1.5).value)
        self.min_cluster_gain = float(gp('min_cluster_gain', 4.0).value)  # drop tiny clusters

        # --- robustness ---
        self.replan_period = float(gp('replan_period', 1.0).value)
        self.hysteresis = float(gp('hysteresis', 0.35).value)      # keep target unless alt > cur*(1+h)
        self.match_radius = float(gp('match_radius', 0.6).value)   # current target <-> cluster match
        # min_hold: time-based target commitment. When > 0, a freshly-set target is KEPT
        # for this many seconds without requiring its cluster to re-match against the
        # (churny, 1 Hz-reshuffled) fresh cluster set, so long as it still passes the WGF
        # gate. 0.0 = off = exact prior behavior. Real-robot recommendation: 8.0 (roughly
        # alignment time at the 0.38 rad/s yaw cap plus a couple seconds of driving). The
        # reached/dwell, stuck-blacklist, and stale-WGF drops all run BEFORE this and still
        # win; it only suppresses re-selection churn inside the hysteresis step.
        self.min_hold_s = float(gp('min_hold_s', 0.0).value)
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

        # --- traversal-based permanent visited-tile marking ---
        self.visit_tile_extent = float(gp('visit_tile_extent', self.cluster_tile_extent).value)
        self.visit_penalty = max(1e-6, min(1.0, float(gp('visit_penalty', 0.03).value)))
        self.visit_traversal_dwell = float(gp('visit_traversal_dwell', 1.0).value)
        self.visit_traversal_path = float(gp('visit_traversal_path', 0.30).value)
        self.visit_growth_ratio = float(gp('visit_growth_ratio', 0.40).value)
        self.visit_growth_min = int(gp('visit_growth_min', 20).value)
        self.endgame_support_window = float(gp('endgame_support_window', 480.0).value)
        self.endgame_support_tolerance = float(gp('endgame_support_tolerance', 0.0075).value)
        self.endgame_air_fraction = float(gp('endgame_air_fraction', 0.985).value)
        # The reach-based suppression remains as a faster inner loop. Its expiry can
        # only reveal the permanent visit penalty; it cannot erase a traversal mark.
        self.visit_reduction = float(gp('visit_reduction', 0.30).value)
        self.visit_suppress_seconds = float(gp('visit_suppress_seconds', 300.0).value)
        self.visit_min_reaches = int(gp('visit_min_reaches', 2).value)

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
        # PROJECTION GUARD (default off = exact old behavior): reject an inward
        # projection whose landing tile is already visitmark-visited OR carries no live
        # frontier voxels (fully-known explored floor), so cluster-inward projection can
        # no longer drop goals back onto covered ground. Guarded clusters are skipped
        # this cycle (their members already failed every WGF gate).
        self.proj_guard = bool(gp('proj_guard', False).value)
        # proj_guard_min_unknown: minimum live frontier-voxel count the landing tile must
        # carry to accept a projection. 0 (default) == v1 "any adjacent unknown" (reject
        # only a fully frontier-free tile). >0 demands real unknown mass, so a projection
        # can no longer land in explored floor riddled with single-cell occlusion pockets.
        # Real-room recommendation: 6.
        self.proj_guard_min_unknown = int(gp('proj_guard_min_unknown', 0).value)
        # PROJECTION DISTANCE CAP + AREA PLACEMENT (all default off = exact old behavior):
        # max_proj_dist (>0) caps how far an inward projection may land from the cluster
        # centroid so goals stay fringe-adjacent instead of retreating into explored floor;
        # a cluster with no gate-valid landing inside the cap is skipped this cycle.
        # proj_disk_r/proj_disk_min (>0) add an area test: a landing column qualifies only
        # with >= proj_disk_min walkable support cells within proj_disk_r (reusing the walk
        # grid) -- replacing single-cell placement luck; WGF gates still validate the chosen
        # column. Real-room rec: max_proj_dist:=2.0 proj_disk_r:=0.35 proj_disk_min:=8.
        self.max_proj_dist = float(gp('max_proj_dist', 0.0).value)
        self.proj_disk_r = float(gp('proj_disk_r', 0.0).value)
        self.proj_disk_min = int(gp('proj_disk_min', 0).value)

        # --- locality gain (unknown-disk) ---
        # gain_disk_r (>0) makes the count_gain utility reward LOCAL unknown mass instead of
        # a cluster's own (distance-cheapened) gain sum: for each candidate cluster we count
        # the live frontier voxels within XY radius gain_disk_r of its centroid and SCALE the
        # cluster gain term (which _utility feeds to count_gain_score) by that count. Frontier
        # voxels are the unknown boundary, so their local density is a cheap honest proxy for
        # local unknown volume -- no new map queries. This lifts a far fringe cluster with a
        # large unexplored region behind it above a nearby low-information sliver (wall-top /
        # occlusion pocket) that the 1/distance term would otherwise float to the top. The
        # air_gain_weight still applies (it stays baked into the scaled gain). 0.0 = off =
        # exact prior behavior. Sim maze AND real room rec: gain_disk_r:=1.2 (locality; the
        # same radius works in both because the point is locality, not scene scale).
        self.gain_disk_r = float(gp('gain_disk_r', 0.0).value)

        # --- state ---
        self.fr_pts = None          # (M,3) float32, latest frontier voxels (world frame)
        self.fr_gain = None         # (M,) float32
        self.fr_stamp = None
        self._diskgain_cycle = 0    # selection-cycle counter for throttled disk-gain logging
        self.cur_target = None      # (x,y) currently pursued
        self.cur_target_set_t = None
        self._min_hold_events = 0   # count of cycles min_hold suppressed a target switch
        self.cur_best_dist = None   # closest the robot has gotten to cur_target
        self.cur_best_dist_t = None
        self._robot_z = None        # latest robot z in world frame (for the nav-height gate)
        self.blacklist = deque(maxlen=200)   # [(x,y), ...]
        self._reject_marker_id = 0   # monotonic id for persistent rejected-target markers
        self._done_clear_times = deque(maxlen=2)
        self._suppression_clear_times = deque(maxlen=1)
        self._empty = 0
        self._done = False
        self._n_sent = 0
        self._tile_visits = {}
        self._suppression_retry_active = False
        self._suppression_retry_pending = set()
        self._suppressed_tiles = set()
        self._visited_tiles = set()
        self._newly_visited = set()
        self._visit_retry_active = False
        self._visit_retry_pending = set()
        self._visit_retry_complete = False
        self._visit_retry_logged = set()
        self._visit_retry_counts = {}
        self._visit_retry_progress = False
        self._support_history = deque()
        self._endgame_retry_active = False
        self._endgame_retry_pending = set()
        self._endgame_retry_lifted = set()
        self._endgame_retry_no_progress = set()
        self._endgame_unreachable = set()
        self.cur_target_tile = None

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
        # Persistent red markers at BLACKLISTED targets (viz only; off the WGF path).
        self.pub_rejected = self.create_publisher(Marker, '~/rejected_marker', 5)

        self.create_timer(self.replan_period, self._replan)
        self.create_timer(15.0, self._stats)
        self.get_logger().info(
            f"nvblox_explorer up: strategy={self.strategy}, frontiers={self.frontier_topic} "
            f"-> {self.waypoint_topic} (world {self.world_frame}, base {self.base_frame})")
        self.get_logger().info(
            "LATCHFIX VARIANT: endgame span guard 0.99 -- visitmark3_endgame_decision accepts "
            f"{0.99 * self.endgame_support_window:.1f}s of the {self.endgame_support_window:.0f}s "
            "support window (the original demands a sample exactly on the boundary, which "
            "discrete jittered sampling can never supply, so `stable` could never become True)")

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
                    'tile_key': tile_grid_key(cxy.mean(axis=0), self.visit_tile_extent),
                    'gain': float(g.sum()),
                    'raw_gain': float(raw_g.sum()),
                    'size': int(len(tile_idx)),
                    'pts': cxy,
                    'perpt_gain': g,
                    'perpt_z': z[tile_idx] if z is not None else None,
                    'z': float(z[tile_idx].mean()) if z is not None else None,
                })
        # Unknown-disk locality gain: scale each cluster's count_gain term by the local
        # density of live frontier voxels (the unknown boundary) around its centroid, so a
        # nearby low-information sliver can no longer outrank a far fringe backed by a large
        # unexplored region. Off by default (gain_disk_r == 0.0 -> exact prior behavior);
        # `xy` here is the full frontier voxel pool already in hand this cycle, so no new
        # map query is made. air_gain_weight stays baked into cl['gain'] and thus survives.
        if self.gain_disk_r > 0.0 and clusters:
            r2 = float(self.gain_disk_r) * float(self.gain_disk_r)
            for cl in clusters:
                cx, cy = float(cl['centroid'][0]), float(cl['centroid'][1])
                d2 = (xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2
                lu = int(np.count_nonzero(d2 <= r2))
                cl['local_unknown'] = lu
                cl['air_gain'] = cl['gain']            # pre-disk (air-weighted) sum, for logs
                cl['gain'] = float(cl['gain']) * float(lu)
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
            score = -d
        elif self.strategy == 'info_gain':
            di = np.hypot(cl['pts'][:, 0] - robot[0], cl['pts'][:, 1] - robot[1])
            score = float(np.sum(cl['perpt_gain'] * np.exp(-di / self.gain_decay)))
        else:
            # count_gain (default): total unknown reward, exp-decayed by centroid distance
            score = count_gain_score(cl['gain'], d, self.gain_decay)
        score = apply_visit_penalty(
            score, cl.get('tile_key'), self._visited_tiles, self.visit_penalty,
            self.strategy, self._visit_retry_pending if self._visit_retry_active else ())
        return score, d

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

        traversal_key, newly_visited, dwell, traversed = traversal_tile_update(
            self._tile_visits, robot, self._now(), self.visit_tile_extent,
            self.visit_traversal_dwell, self.visit_traversal_path)
        if newly_visited:
            self._newly_visited.add(traversal_key)
            self.get_logger().info(
                f"visit-mark: tile={traversal_key} dwell={dwell:.2f}s path={traversed:.2f}m")

        now = self._now()
        if self.sf is not None:
            support_cells = int(np.count_nonzero(self.sf['valid']))
            self._support_history.append((now, support_cells))
            cutoff = now - self.endgame_support_window - max(5.0, 2.0 * self.replan_period)
            while self._support_history and self._support_history[0][0] < cutoff:
                self._support_history.popleft()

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
        # AIR-CULL: drop crop-boundary air voxels far above the local floor from the pool
        # entirely (before clustering/gain) so they cannot dilute cluster gain. Off by
        # default; the culled set is a strict subset of air_mask (see air_cull_mask).
        if self.air_cull and len(pts):
            # 'floor' mode needs an absolute floor reference: the 10th-percentile of the
            # observed-ground z the air classifier already uses (sf['z'] at valid cells).
            # Reusing that data (no new map query) keeps the cull a subset of air_mask.
            floor_ref = None
            if self.air_cull_mode == 'floor' and self.sf is not None:
                valid_z = self.sf['z'][self.sf['valid']]
                if valid_z.size:
                    floor_ref = float(np.quantile(valid_z, 0.10))
            cull = air_cull_mask(pts, self.sf, self.air_cull_z_rel,
                                 mode=self.air_cull_mode, floor_ref=floor_ref)
            ref_desc = (f"floor_ref={floor_ref:.2f}" if floor_ref is not None
                        else "column ground")
            n_cull = int(cull.sum())
            if n_cull:
                keep = ~cull
                pts, gain, raw_gain, air_mask = (
                    pts[keep], gain[keep], raw_gain[keep], air_mask[keep])
                self.get_logger().info(
                    f"air-cull[{self.air_cull_mode}]: removed {n_cull} air voxels > "
                    f"{self.air_cull_z_rel:g} m above {ref_desc}; kept {len(pts)}",
                    throttle_duration_sec=5.0)
        n_air = int(air_mask.sum())
        self._air_stats = (len(pts), n_air, float(raw_gain.sum()), float(gain.sum()))
        self.get_logger().info(
            f"air-weight: total={len(pts)} air={n_air} full={len(pts) - n_air} "
            f"raw_gain={raw_gain.sum():.1f} weighted_gain={gain.sum():.1f} "
            f"weight={self.air_gain_weight:g}")

        # CLUSTER FIRST: WGF failures at a thin observation edge must remain members of
        # their source cluster so that the whole cluster can be projected inward.
        all_clusters = [cl for cl in self._cluster(
                            pts, gain, z=(pts[:, 2] if self.wgf_enable else None),
                            raw_gain=raw_gain)
                        if cl['raw_gain'] >= self.min_cluster_gain]
        tile_counts = aggregate_tile_frontiers(all_clusters)
        mark_tile_frontier_counts(self._tile_visits, tile_counts, self._newly_visited)
        self._newly_visited.clear()
        visit_reset_keys = refresh_tile_visits(
            self._tile_visits, tile_counts, self.visit_growth_ratio, self.visit_growth_min)
        for key in visit_reset_keys:
            self._visit_retry_pending.discard(key)
            self._visit_retry_complete = False
            self.get_logger().info(
                f"visit-mark reset tile={key} frontier={tile_counts[key]} (material growth)")
        self._visited_tiles = visited_tile_keys(self._tile_visits)

        # WGF funnel stays per-voxel for diagnostics and prepares the geodesic flood,
        # but its output never feeds clustering or target derivation.
        held_geo_dist = None
        if self.wgf_enable:
            if self._wgf_filter(pts, raw_gain, robot) is None:
                return
            geodesic_unreachable_keys = {
                tile_grid_key((x, y), self.visit_tile_extent)
                for x, y, _z, reason in self._wgf_rejects if reason == 'gate2'
            }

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
                    self.cur_target_tile = None
                    self.cur_target_z = None
                    self.cur_target_projected = False
                    self.cur_target_set_t = None
                    self.cur_best_dist = None
                    self.cur_best_dist_t = None
                    held_geo_dist = None
                else:
                    self.cur_target_z = held_gate[1]
                    held_geo_dist = self._geo_dist_at(tx, ty)
        else:
            geodesic_unreachable_keys = set()

        # Clear a reached held target before candidate selection so it cannot keep
        # the done retry waiting.  Do not exclude a whole cluster by its centroid:
        # a cold-start frontier ring can legitimately surround the robot.
        if self.cur_target is not None:
            dcur = math.hypot(self.cur_target[0] - robot[0], self.cur_target[1] - robot[1])
            if dcur < self.reached_dist:
                if self._reach_since is None:
                    self._reach_since = self._now()
                elif self._now() - self._reach_since >= self.reached_dwell:
                    tile_key = self.cur_target_tile
                    if tile_key is None:
                        matched = self._match(self.cur_target, all_clusters)
                        tile_key = matched.get('tile_key') if matched is not None else None
                    tile_counts = aggregate_tile_frontiers(all_clusters)
                    if tile_key in tile_counts:
                        if self._visit_retry_active and tile_key in self._visit_retry_pending:
                            final = record_tile_final_visit(
                                self._tile_visits, tile_key, tile_counts[tile_key],
                                self._visit_retry_counts.get(tile_key), self.visit_reduction,
                                self.visit_growth_ratio, self.visit_growth_min)
                            self._visit_retry_pending.discard(tile_key)
                            self._endgame_retry_pending.discard(tile_key)
                            if final['no_progress']:
                                self._visit_retry_logged.add(tile_key)
                                self._endgame_retry_no_progress.add(tile_key)
                            elif final['material_growth']:
                                self._visited_tiles.discard(tile_key)
                                self._visit_retry_complete = False
                                self._visit_retry_progress = True
                                self._endgame_retry_active = False
                                self._endgame_retry_pending.clear()
                            else:
                                self._visit_retry_complete = False
                                self._visit_retry_progress = True
                                self._endgame_retry_no_progress.discard(tile_key)
                            if not self._visit_retry_pending:
                                self._visit_retry_active = False
                                self._visit_retry_complete = not self._visit_retry_progress
                            if not self._endgame_retry_pending:
                                self._endgame_retry_active = False
                        outcome = record_tile_reached(
                            self._tile_visits, tile_key, tile_counts[tile_key], self._now(),
                            self.visit_reduction, self.visit_suppress_seconds,
                            self.visit_min_reaches)
                        if outcome['reset']:
                            self._suppression_retry_pending.discard(tile_key)
                            self.get_logger().info(
                                f"visit-suppression reset tile={tile_key} "
                                f"frontier={tile_counts[tile_key]} (material change)")
                        self.get_logger().info(
                            f"target reached; tile={tile_key} visits="
                            f"{outcome['record']['reached']} frontier={tile_counts[tile_key]} "
                            f"reduction={outcome['reduction'] if outcome['reduction'] is not None else 'n/a'}")
                        if outcome['suppressed']:
                            self._suppression_retry_pending.discard(tile_key)
                            self.get_logger().warn(
                                f"visit-suppression: tile={tile_key} frontier="
                                f"{tile_counts[tile_key]} for {self.visit_suppress_seconds:.0f}s")
                    self.cur_target = None
                    self.cur_target_tile = None
                    self.cur_target_projected = False
                    self._reach_since = None
            else:
                self._reach_since = None

        # Refresh time-limited suppressions and keep their markers in the diagnostic
        # funnel.  Only unsuppressed, non-blacklisted tiles may enter selection.
        unsuppressed_all, suppressed_all, tile_counts, reset_keys = partition_suppressed_clusters(
            all_clusters, self._tile_visits, self._now(), self.visit_reduction)
        for key in reset_keys:
            self._suppression_retry_pending.discard(key)
            self.get_logger().info(
                f"visit-suppression reset tile={key} frontier={tile_counts[key]} (material change)")
        suppressed_keys = {key for key in tile_counts
                           if key in self._tile_visits and
                           float(self._tile_visits[key].get('suppressed_until', 0.0)) > self._now()}
        self._suppressed_tiles = suppressed_keys
        if self._suppression_retry_active:
            self._suppression_retry_pending.intersection_update(tile_counts)
        clusters = [cl for cl in unsuppressed_all if not self._blacklisted(cl['centroid'])]
        suppressed_clusters = [cl for cl in suppressed_all
                               if not self._blacklisted(cl['centroid'])]

        lifted_keys = self._visit_retry_pending if self._visit_retry_active else ()
        scored = sorted(((self._utility(cl, robot), cl) for cl in clusters),
                        key=lambda t: visit_candidate_rank(
                            t[0], t[1]['tile_key'], self._visited_tiles, lifted_keys),
                        reverse=True)
        if self.gain_disk_r > 0.0 and scored:
            self._diskgain_cycle += 1
            if self._diskgain_cycle == 1 or self._diskgain_cycle % 50 == 0:
                top = scored[0][1]
                self.get_logger().info(
                    f"disk-gain[r={self.gain_disk_r:g}]: top cand "
                    f"local_unknown={top.get('local_unknown')} "
                    f"old_gain(air)={top.get('air_gain', top['gain']):.1f} "
                    f"scaled_gain={top['gain']:.1f} util={scored[0][0][0]:.3f}")
        selectable = []
        projections = []
        accepted_markers = []
        visited_markers = []
        suppressed_markers = []
        suppressed_marker_keys = set()
        wgf_candidate_keys = set()
        for cluster in suppressed_clusters:
            if cluster['tile_key'] not in suppressed_marker_keys:
                suppressed_markers.append(cluster)
                suppressed_marker_keys.add(cluster['tile_key'])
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
                    self.head_clearance, self.blacklist, self.blacklist_radius,
                    self.max_proj_dist, self.proj_disk_r, self.proj_disk_min)
                if projected_candidate is not None:
                    cand = projected_candidate['target']
                    proj_tile = tile_grid_key(cand, self.visit_tile_extent)
                    # guard_min == 1 (proj_guard_min_unknown==0) reproduces the v1 test
                    # exactly (< 1 == frontier-free); >1 demands real unknown mass so a
                    # projection cannot land in explored floor full of single-cell pockets.
                    guard_min = max(1, self.proj_guard_min_unknown)
                    if self.proj_guard and (proj_tile in self._visited_tiles
                                            or tile_counts.get(proj_tile, 0) < guard_min):
                        # Landing tile is already covered (visited) or carries too little
                        # unknown mass: projecting here would drop a goal onto explored
                        # floor. Skip the cluster this cycle (gated stays None).
                        self.get_logger().info(
                            f"proj-guard: rejected projection -> ({cand[0]:.2f},{cand[1]:.2f}) "
                            f"tile={proj_tile} unknown={tile_counts.get(proj_tile, 0)} "
                            f"(visited or < {guard_min} unknown)",
                            throttle_duration_sec=5.0)
                    else:
                        gated = (projected_candidate['target'], projected_candidate['z'])
                        projected = True
                        projections.append((float(gated[0][0]), float(gated[0][1]),
                                            float(gated[1]),
                                            'visited' if cluster['tile_key'] in self._visited_tiles
                                            else 'proj'))
                        self.get_logger().info(
                            f"proj: cluster ({cluster['centroid'][0]:.2f},{cluster['centroid'][1]:.2f}) "
                            f"-> ({gated[0][0]:.2f},{gated[0][1]:.2f}) score={utility[0]:.3f}",
                            throttle_duration_sec=5.0)
            if gated is not None:
                wgf_candidate_keys.add(cluster['tile_key'])
                if not projected:
                    if cluster['tile_key'] in self._visited_tiles:
                        visited_markers.append(cluster)
                    else:
                        accepted_markers.append(cluster)
                    member_direct += 1
                else:
                    projected_count += 1
                selectable.append({'utility': utility, 'cluster': cluster,
                                   'target': gated[0], 'z': gated[1],
                                   'projected': projected,
                                   'tile_key': cluster['tile_key']})
            else:
                skipped_count += 1

        self.get_logger().info(
            f"cluster-derive: total={len(all_clusters)} active={len(clusters)} "
            f"suppressed={len(suppressed_keys)} member-direct={member_direct} "
            f"projected={projected_count} skipped={skipped_count}")

        if self.wgf_enable:
            self._publish_candidates(accepted_markers, self._wgf_rejects,
                                     projections, suppressed_markers, visited_markers)

        blacklisted_keys = {
            tile_grid_key(point, self.visit_tile_extent) for point in self.blacklist
        }
        current_tiles = set(tile_counts)
        self._endgame_unreachable = ((geodesic_unreachable_keys & current_tiles) -
                                     wgf_candidate_keys)
        endgame_candidate_keys = (wgf_candidate_keys | suppressed_keys |
                                  (blacklisted_keys & current_tiles) |
                                  self._endgame_unreachable)
        if self._endgame_retry_active:
            self._endgame_retry_pending.intersection_update(endgame_candidate_keys)
            self._endgame_retry_pending.difference_update(
                blacklisted_keys | self._endgame_unreachable)
            self._visit_retry_pending.intersection_update(self._endgame_retry_pending)
            if not self._endgame_retry_pending:
                self._endgame_retry_active = False
        endgame = visitmark3_endgame_decision(
            self._now(), self._support_history, len(pts), n_air,
            endgame_candidate_keys, self._visited_tiles | suppressed_keys,
            blacklisted_keys, self._endgame_unreachable,
            self._endgame_retry_active, self._endgame_retry_pending,
            self._endgame_retry_lifted, self._endgame_retry_no_progress,
            self._done, self.endgame_support_window,
            self.endgame_support_tolerance, self.endgame_air_fraction)
        if endgame['action'] == 'retry':
            lift_keys = set(endgame['lift_keys'])
            self._endgame_retry_active = True
            self._endgame_retry_pending = set(lift_keys)
            self._endgame_retry_lifted.update(lift_keys)
            self._visit_retry_active = True
            self._visit_retry_pending = set(lift_keys)
            self._visit_retry_counts.update(
                {key: int(tile_counts.get(key, 0)) for key in lift_keys})
            self._visit_retry_progress = False
            for key in lift_keys:
                if key in self._tile_visits:
                    self._tile_visits[key]['suppressed_until'] = 0.0
            self._empty = 0
            self.get_logger().info(
                f"endgame-latch-v3: one-time retry-lift tiles={sorted(lift_keys)}")
            return
        if endgame['action'] == 'done':
            if not self._done:
                self._done = True
                logged = sorted(endgame['unobservable'])
                self.get_logger().info(
                    "EXPLORATION COMPLETE: endgame latch v3 "
                    f"unobservable-from-current-sensors: {logged}")
            return

        if not selectable:
            self._empty += 1
            if endgame['ready']:
                return
            only_suppressed = bool(suppressed_keys) and not clusters
            if only_suppressed:
                action = only_suppressed_retry_decision(
                    self._empty, self.complete_ticks, suppressed_keys,
                    self._suppression_retry_active, self._suppression_retry_pending)
                if action == 'retry':
                    retry_action, recent = done_retry_decision(
                        self._empty, self.complete_ticks, self.cur_target is not None,
                        True, self._now(), self._suppression_clear_times, max_clears=1)
                    self._suppression_clear_times = recent
                    if retry_action == 'clear':
                        self.blacklist.clear()
                        self._suppression_retry_active = True
                        self._suppression_retry_pending = set(suppressed_keys)
                        for key in suppressed_keys:
                            if key in self._tile_visits:
                                self._tile_visits[key]['suppressed_until'] = 0.0
                        self._empty = 0
                        self.get_logger().info(
                            f"done-check: clearing blacklist for final suppressed-tile retry "
                            f"tiles={sorted(suppressed_keys)}")
                        return
                return
            action, recent = done_retry_decision(
                self._empty, self.complete_ticks, self.cur_target is not None,
                bool(self.blacklist), self._now(), self._done_clear_times)
            self._done_clear_times = recent
            if action == 'clear':
                self.blacklist.clear()
                self.get_logger().info("done-check: clearing blacklist for final retry")
                return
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
            # The dwell-aware block above exclusively owns reached-target clearing.
            # Applying the old immediate clear here would bypass reached_dwell.
            if (dcur >= self.reached_dist
                    and now - (self.cur_best_dist_t or now) > self.stuck_timeout):
                self.get_logger().warn(
                    f"stuck at target ({self.cur_target[0]:.1f},{self.cur_target[1]:.1f}); blacklisting.")
                self.blacklist.append((float(self.cur_target[0]), float(self.cur_target[1])))
                self._viz_rejected(self.cur_target, self.cur_target_z)
                if self._visit_retry_active and self.cur_target_tile in self._visit_retry_pending:
                    self._visit_retry_pending.discard(self.cur_target_tile)
                    self._visit_retry_logged.add(self.cur_target_tile)
                    self._endgame_retry_pending.discard(self.cur_target_tile)
                    self._endgame_retry_no_progress.add(self.cur_target_tile)
                    if not self._visit_retry_pending:
                        self._visit_retry_active = False
                        self._visit_retry_complete = True
                    if not self._endgame_retry_pending:
                        self._endgame_retry_active = False
                self.cur_target = None
                self.cur_target_tile = None

        # --- min_hold: time-based commitment (suppresses re-selection churn) ---
        # By this point the reached/dwell, stale-WGF, and stuck-blacklist paths above
        # have already nulled cur_target if any of them fired this cycle, so a surviving
        # cur_target is safe to hold. When min_hold_s > 0 and the target is younger than
        # the hold window AND still passes the WGF gate, keep it WITHOUT requiring _match
        # to find its (reshuffled) cluster. A gate failure falls through to normal
        # hysteresis/selection immediately. min_hold_s == 0.0 reproduces prior behavior.
        target = best_candidate['target']
        target_z = best_candidate['z']
        target_projected = best_candidate['projected']
        target_tile = best_candidate['tile_key']
        held_by_min_hold = False
        if (self.min_hold_s > 0.0 and self.cur_target is not None
                and self.cur_target_set_t is not None
                and (self._now() - self.cur_target_set_t) < self.min_hold_s):
            hold_gate = self._gate_target(self.cur_target, self.cur_target_z)
            if hold_gate is not None:
                held_by_min_hold = True
                would_switch = not np.allclose(
                    best_candidate['target'], self.cur_target, atol=1e-3)
                target = self.cur_target
                target_z = hold_gate[1]
                target_projected = self.cur_target_projected
                target_tile = self.cur_target_tile
                if would_switch:
                    self._min_hold_events += 1
                    if self._min_hold_events == 1 or self._min_hold_events % 20 == 0:
                        self.get_logger().info(
                            f"min-hold: kept target "
                            f"({float(self.cur_target[0]):.2f},{float(self.cur_target[1]):.2f}) "
                            f"age={self._now() - self.cur_target_set_t:.1f}s < "
                            f"{self.min_hold_s:.1f}s over best "
                            f"({float(best_candidate['target'][0]):.2f},"
                            f"{float(best_candidate['target'][1]):.2f}) "
                            f"[suppressed switch #{self._min_hold_events}]")

        # --- hysteresis: keep current target unless a clearly better one appears ---
        if not held_by_min_hold and self.cur_target is not None:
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
                if held_choice['held']:
                    target_tile = self.cur_target_tile
            # if current target's cluster vanished (fully explored), fall through to best

        if self.cur_target is None or not np.allclose(target, self.cur_target, atol=1e-3):
            self.cur_target = np.asarray(target, dtype=np.float64)
            self.cur_target_tile = target_tile
            self.cur_target_z = target_z
            self.cur_target_projected = target_projected
            self.cur_target_set_t = self._now()
            self.cur_best_dist = None
            self.cur_best_dist_t = self._now()
        elif not self.wgf_enable:
            self.cur_target_tile = target_tile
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

    def _publish_candidates(self, clusters, rejects, projections=(), suppressed=(), visited=()):
        """~/goal_candidates: green=accepted, blue=projected, yellow=suppressed, grey=visited,
        red/orange/purple/gray = gate0/1/2/3 rejects.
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
            'suppressed': (1.0, 0.85, 0.0, 0.95),
            'visited': (0.55, 0.55, 0.55, 0.95),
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
        entries.extend((float(cl['centroid'][0]), float(cl['centroid'][1]),
                        float(cl['z']) if cl.get('z') is not None else 0.0, 'suppressed')
                       for cl in suppressed)
        entries.extend((float(cl['centroid'][0]), float(cl['centroid'][1]),
                        float(cl['z']) if cl.get('z') is not None else 0.0, 'visited')
                       for cl in visited)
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

    def _viz_rejected(self, xy, z=None):
        """Persistent red cube at a BLACKLISTED target so a rejection is instantly
        visible in RViz; ~60 s lifetime so stale rejections fade. Viz only -- this
        runs after the blacklist decision and never touches the WGF gates/selection."""
        self._reject_marker_id += 1
        m = Marker()
        m.header.frame_id = self.world_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'rejected'
        m.id = self._reject_marker_id
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.pose.position.x = float(xy[0])
        m.pose.position.y = float(xy[1])
        m.pose.position.z = (float(z) if z is not None else
                             (float(self._robot_z) if self._robot_z is not None else 0.3))
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.4
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.0, 0.0, 0.9
        m.lifetime.sec = 60
        self.pub_rejected.publish(m)

    def _stats(self):
        nfr = 0 if self.fr_pts is None else len(self.fr_pts)
        tgt = "none" if self.cur_target is None else (
            f"proj({self.cur_target[0]:.1f},{self.cur_target[1]:.1f})"
            if self.cur_target_projected else
            f"({self.cur_target[0]:.1f},{self.cur_target[1]:.1f})")
        air_total, air_count, raw_gain, weighted_gain = self._air_stats
        self.get_logger().info(
            f"[{self.strategy}] frontiers={nfr} target={tgt} sent={self._n_sent} "
            f"blacklist={len(self.blacklist)} suppressed={len(self._suppressed_tiles)} "
            f"visited={len(self._visited_tiles)} "
            f"done={self._done} "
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
