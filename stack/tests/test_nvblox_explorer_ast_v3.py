#!/usr/bin/env python3
"""Dependency-light AST tests for explorer selection and done-latch helpers."""
import ast
import math
from collections import deque
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name('nvblox_explorer.py.with-visitmark3')
NAMES = {
    'wgf_cell_of', 'wgf_footprint_ok', 'air_weighted_frontier_gain',
    'count_gain_score', 'done_retry_decision',
    'cluster_target', 'cluster_target_candidates', 'tile_cluster_indices', 'wgf_geo_dist_at',
    'wgf_gate_target', 'project_boundary_goal', 'match_cluster',
    'held_target_choice', 'tile_grid_key', 'aggregate_tile_frontiers',
    'tile_material_change', 'refresh_tile_suppression', 'record_tile_reached',
    'partition_suppressed_clusters', 'only_suppressed_retry_decision',
    'traversal_tile_update', 'refresh_tile_visits', 'mark_tile_frontier_counts',
    'visited_tile_keys', 'apply_visit_penalty', 'record_tile_final_visit',
    'visit_candidate_rank', 'only_visited_retry_decision', 'refresh_tile_suppression',
    'visitmark3_endgame_decision',
}
tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
ns = {'math': math, 'deque': deque, 'np': np}
exec(compile(ast.Module(body=defs, type_ignores=[]), str(SOURCE), 'exec'), ns)
cluster_target = ns['cluster_target']
done_retry_decision = ns['done_retry_decision']
wgf_gate_target = ns['wgf_gate_target']
project_boundary_goal = ns['project_boundary_goal']
match_cluster = ns['match_cluster']
held_target_choice = ns['held_target_choice']
tile_cluster_indices = ns['tile_cluster_indices']
air_weighted_frontier_gain = ns['air_weighted_frontier_gain']
count_gain_score = ns['count_gain_score']
tile_grid_key = ns['tile_grid_key']
record_tile_reached = ns['record_tile_reached']
partition_suppressed_clusters = ns['partition_suppressed_clusters']
only_suppressed_retry_decision = ns['only_suppressed_retry_decision']
traversal_tile_update = ns['traversal_tile_update']
refresh_tile_visits = ns['refresh_tile_visits']
mark_tile_frontier_counts = ns['mark_tile_frontier_counts']
visited_tile_keys = ns['visited_tile_keys']
apply_visit_penalty = ns['apply_visit_penalty']
visit_candidate_rank = ns['visit_candidate_rank']
record_tile_final_visit = ns['record_tile_final_visit']
only_visited_retry_decision = ns['only_visited_retry_decision']
refresh_tile_suppression = ns['refresh_tile_suppression']
visitmark3_endgame_decision = ns['visitmark3_endgame_decision']


def surface_grid(size=31, res=0.1, x0=0.0, y0=0.0, z_value=0.0):
    shape = (size, size)
    return {
        'res': res, 'x0': x0, 'y0': y0, 'h': size, 'w': size,
        'z': np.full(shape, z_value, dtype=np.float32),
        'walk': np.ones(shape, dtype=bool),
        'valid': np.ones(shape, dtype=bool),
        'head': np.ones(shape, dtype=np.float32),
    }


def full_history(sf):
    dist = np.ones((sf['h'], sf['w']), dtype=float)
    meta = (sf['res'], sf['x0'], sf['y0'], sf['h'], sf['w'])
    return [(dist, meta)]


def test_ramp_boundary_keeps_full_gain():
    sf = surface_grid(size=31, x0=-1.5, y0=-1.5)
    cols = np.arange(sf['w'], dtype=np.float32)
    sf['z'][:] = 2.0 + cols[np.newaxis, :] * 0.05
    frontier_cell = (15, 24)
    sf['valid'][frontier_cell] = False
    sf['z'][frontier_cell] = np.nan
    ramp_pt = np.array([[0.9, 0.0, 3.25]], dtype=np.float32)
    flat_boundary_pt = np.array([[0.9, 0.0, 0.2]], dtype=np.float32)
    gain = np.array([6.0], dtype=np.float32)
    ramp_gain, ramp_air = air_weighted_frontier_gain(ramp_pt, gain, sf, 0.15)
    flat_gain, flat_air = air_weighted_frontier_gain(flat_boundary_pt, gain, sf, 0.15)
    assert not ramp_air[0] and not flat_air[0]
    assert ramp_gain[0] / flat_gain[0] == 1.0


def test_air_pocket_over_local_surface_is_downweighted():
    sf = surface_grid(size=31, x0=-1.5, y0=-1.5)
    row, col = 15, 18
    sf['z'][row, col] = 4.2
    pt = np.array([[0.3, 0.0, 4.7]], dtype=np.float32)
    weighted, air = air_weighted_frontier_gain(
        pt, np.array([10.0], dtype=np.float32), sf, 0.15)
    assert air[0]
    assert math.isclose(float(weighted[0]), 1.5, rel_tol=1e-6)


def test_far_boundary_beats_near_air_under_defaults():
    sf = surface_grid(size=101, x0=-1.0, y0=-5.0)
    near = np.array([[2.0, 0.0, 1.0]], dtype=np.float32)
    far = np.array([[8.0, 0.0, 1.8]], dtype=np.float32)
    near_gain, near_air = air_weighted_frontier_gain(
        near, np.array([10.0], dtype=np.float32), sf, 0.15)
    sf['valid'][50, 90] = False
    sf['z'][50, 90] = np.nan
    far_gain, far_air = air_weighted_frontier_gain(
        far, np.array([20.0], dtype=np.float32), sf, 0.15)
    assert near_air[0] and not far_air[0]
    assert count_gain_score(far_gain[0], 8.0) > count_gain_score(near_gain[0], 2.0)


def test_ring_cluster_uses_qualifying_member():
    robot = (0.0, 0.0)
    cluster = {
        'centroid': (0.0, 0.0),
        'pts': [(-2.0, 0.0), (1.1, 0.0), (0.0, 2.0), (0.9, 0.0)],
        'perpt_gain': [4.0, 4.0, 4.0, 4.0],
        'perpt_z': [0.0, 0.1, 0.2, 0.3],
        'z': 0.15,
    }
    target, target_z = cluster_target(cluster, robot, 0.8, 'count_gain', 4.0)
    assert tuple(target) == (1.1, 0.0)
    assert math.hypot(target[0] - robot[0], target[1] - robot[1]) >= 1.0
    assert target_z == 0.1
    sf = surface_grid(size=61, x0=-3.0, y0=-3.0)
    gated = wgf_gate_target(target, target_z, sf, full_history(sf), 0.2, 0.8, 0.9, 0.75)
    assert gated is not None
    assert math.hypot(gated[0][0] - robot[0], gated[0][1] - robot[1]) >= 1.0


def test_interior_cluster_uses_best_valid_member():
    centroid = (2.0, 0.5)
    cluster = {
        'centroid': centroid,
        'pts': [(2.2, 0.4), (2.4, 0.6)],
        'perpt_gain': [3.0, 5.0],
        'perpt_z': [0.1, 0.2],
        'z': -0.05,
    }
    target, target_z = cluster_target(cluster, (0.0, 0.0), 0.8)
    assert tuple(target) == (2.2, 0.4)
    assert target is not centroid
    assert target_z == 0.1
    sf = surface_grid(size=61, x0=-3.0, y0=-3.0)
    assert wgf_gate_target(
        target, target_z, sf, full_history(sf), 0.2, 0.8, 0.9, 0.75) is not None


def test_near_cluster_without_qualifying_member_is_skipped():
    cluster = {
        'centroid': (0.1, 0.0),
        'pts': [(0.2, 0.0), (0.8, 0.1), (0.0, -0.9)],
        'perpt_gain': [2.0, 3.0, 4.0],
        'z': 0.0,
    }
    assert cluster_target(cluster, (0.0, 0.0), 0.8) is None


def test_oversized_ring_tiles_keep_all_sides_as_candidates():
    angles = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    pts = np.column_stack((2.0 * np.cos(angles), 2.0 * np.sin(angles)))
    tiles = tile_cluster_indices(pts, np.arange(len(pts)), 1.5)
    assert len(tiles) >= 4
    tile_points = [pts[idx].mean(axis=0) for idx in tiles]
    assert any(x > 0.5 for x, _ in tile_points)
    assert any(x < -0.5 for x, _ in tile_points)
    assert any(y > 0.5 for _, y in tile_points)
    assert any(y < -0.5 for _, y in tile_points)
    for idx in tiles:
        cluster = {
            'pts': pts[idx], 'perpt_gain': np.ones(len(idx)),
            'perpt_z': np.zeros(len(idx)), 'z': 0.0,
        }
        assert cluster_target(cluster, (0.0, 0.0), 0.30) is not None


def test_method_b_completion_precedes_explorer_reach_latch():
    constants = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in {
                    'METHOD_B_GOAL_RADIUS', 'EXPLORER_REACHED_DIST',
                    'EXPLORER_REACHED_DWELL'}:
                constants[target.id] = ast.literal_eval(node.value)
    assert constants['EXPLORER_REACHED_DIST'] > constants['METHOD_B_GOAL_RADIUS']
    assert constants['EXPLORER_REACHED_DWELL'] > 2.0
    inside_since = 1.0
    b_done = inside_since + 2.0
    explorer_done = inside_since + constants['EXPLORER_REACHED_DWELL']
    assert b_done < explorer_done


def test_held_member_target_stable_under_surface_jitter():
    held = (1.2, 1.2)
    held_z = 0.0
    best = {'utility': (10.0, 1.0), 'target': (1.3, 1.1), 'z': 0.0,
            'projected': False}
    for tick in range(10):
        jitter = 0.002 if tick % 2 else -0.002
        sf = surface_grid(x0=jitter, y0=-jitter, z_value=tick * 0.001)
        gated = wgf_gate_target(
            held, held_z, sf, full_history(sf), 0.2, 0.8, 0.9, 0.75)
        assert gated is not None
        held_z = gated[1]
        choice = held_target_choice(
            held, held_z, False, gated, 10.0, best, 0.35)
        assert choice['held']
        assert tuple(choice['target']) == held


def test_held_drop_on_non_walkable_reselects():
    sf = surface_grid()
    held = (1.2, 1.2)
    row = col = 12
    sf['walk'][row - 3:row + 4, col - 3:col + 4] = False
    gated = wgf_gate_target(
        held, 0.0, sf, full_history(sf), 0.2, 0.8, 0.9, 0.75)
    assert gated is None
    best = {'utility': (12.0, 1.5), 'target': (2.0, 1.2), 'z': 0.0,
            'projected': False}
    choice = held_target_choice(held, 0.0, False, gated, 10.0, best, 0.35)
    assert not choice['held']
    assert tuple(choice['target']) == best['target']


def test_member_target_matches_live_cluster_for_hold():
    target = (2.0, 0.0)
    cluster = {
        'centroid': (0.0, 0.0),
        'pts': np.asarray([(1.95, 0.02), (-1.9, 0.0)]),
    }
    assert match_cluster(target, [cluster], 0.6) is cluster


def test_boundary_projection_inherits_cluster_score():
    sf = surface_grid()
    # Straight observation edge: surface samples stop at x=1.7 m while the
    # frontier cluster sits at x=2.0 m, 0.3 m beyond the sampled floor.
    sf['valid'][:, 18:] = False
    sf['walk'][:, 18:] = False
    sf['z'][:, 18:] = np.nan
    history = full_history(sf)
    history[0][0][~sf['valid']] = np.inf
    score = (123.0, 2.0)
    cluster = {
        'centroid': (2.0, 1.5),
        'pts': [(2.0, 1.4), (2.0, 1.5), (2.0, 1.6)],
        'perpt_gain': [4.0, 5.0, 4.0],
        'perpt_z': [0.0, 0.0, 0.0],
        'z': 0.0,
    }
    direct = None
    for target, target_z in ns['cluster_target_candidates'](
            cluster, (0.0, 1.5), 0.8, 'count_gain', 4.0):
        direct = wgf_gate_target(
            target, target_z, sf, history, 0.2, 0.8, 0.9, 0.75)
        if direct is not None:
            break
    assert direct is None

    projected = project_boundary_goal(
        (2.0, 1.5), (0.0, 1.5), 1.0, 1.5, score, sf, history,
        0.2, 0.8, 0.9, 0.75)
    assert projected is not None
    x, y = projected['target']
    assert math.hypot(x - 2.0, y - 1.5) <= 1.5
    assert math.hypot(x, y - 1.5) >= 1.0
    assert sf['valid'][round(y / 0.1), round(x / 0.1)]
    assert projected['score'] == score
    assert projected['projected']


def test_real_replan_clusters_before_diagnostic_funnel():
    """The real node method must not assign funnel output back to frontier voxels."""
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and
                n.name == 'NvbloxExplorer')
    replan = next(n for n in node.body if isinstance(n, ast.FunctionDef) and
                  n.name == '_replan')
    calls = [(n.lineno, n.func.attr) for n in ast.walk(replan)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and
             n.func.attr in {'_cluster', '_wgf_filter'}]
    cluster_line = min(line for line, name in calls if name == '_cluster')
    funnel_line = min(line for line, name in calls if name == '_wgf_filter')
    assert cluster_line < funnel_line
    for assignment in (n for n in ast.walk(replan) if isinstance(n, ast.Assign)):
        if isinstance(assignment.value, ast.Call) and isinstance(assignment.value.func, ast.Attribute):
            assert assignment.value.func.attr != '_wgf_filter'


def test_wgf_contract_ast_is_unchanged_from_live_source():
    baseline_tree = ast.parse(Path(__file__).with_name('nvblox_explorer.py').read_text(encoding='utf-8'))
    names = {'wgf_cell_of', 'wgf_build_grid', 'wgf_bridge', 'wgf_footprint_ok',
             'wgf_flood', 'wgf_nearest_walkable_cell', 'wgf_geo_dist_at',
             'wgf_gate_target'}
    baseline = {node.name: ast.dump(node, include_attributes=False)
                for node in baseline_tree.body
                if isinstance(node, ast.FunctionDef) and node.name in names}
    candidate = {node.name: ast.dump(node, include_attributes=False)
                 for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names}
    assert candidate == baseline
    baseline_node = next(node for node in baseline_tree.body
                         if isinstance(node, ast.ClassDef) and node.name == 'NvbloxExplorer')
    candidate_node = next(node for node in tree.body
                          if isinstance(node, ast.ClassDef) and node.name == 'NvbloxExplorer')
    baseline_filter = next(node for node in baseline_node.body
                           if isinstance(node, ast.FunctionDef) and node.name == '_wgf_filter')
    candidate_filter = next(node for node in candidate_node.body
                            if isinstance(node, ast.FunctionDef) and node.name == '_wgf_filter')
    assert ast.dump(candidate_filter, include_attributes=False) == ast.dump(
        baseline_filter, include_attributes=False)


def test_wgf_and_non_latch_scoring_ast_match_visitmark_v1():
    baseline_tree = ast.parse(
        Path(__file__).with_name('nvblox_explorer.py.with-visitmark').read_text(encoding='utf-8'))
    names = {
        'wgf_cell_of', 'wgf_build_grid', 'wgf_bridge', 'wgf_footprint_ok',
        'wgf_flood', 'wgf_nearest_walkable_cell', 'wgf_geo_dist_at',
        'wgf_gate_target', 'air_weighted_frontier_gain', 'count_gain_score',
        'apply_visit_penalty', 'visit_candidate_rank', 'cluster_target',
        'cluster_target_candidates', 'project_boundary_goal',
    }
    baseline = {node.name: ast.dump(node, include_attributes=False)
                for node in baseline_tree.body
                if isinstance(node, ast.FunctionDef) and node.name in names}
    candidate = {node.name: ast.dump(node, include_attributes=False)
                 for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names}
    assert candidate == baseline
    baseline_node = next(node for node in baseline_tree.body
                         if isinstance(node, ast.ClassDef) and node.name == 'NvbloxExplorer')
    candidate_node = next(node for node in tree.body
                          if isinstance(node, ast.ClassDef) and node.name == 'NvbloxExplorer')
    methods = {'_utility', '_gate_target', '_wgf_filter'}
    baseline_methods = {node.name: ast.dump(node, include_attributes=False)
                        for node in baseline_node.body
                        if isinstance(node, ast.FunctionDef) and node.name in methods}
    candidate_methods = {node.name: ast.dump(node, include_attributes=False)
                         for node in candidate_node.body
                         if isinstance(node, ast.FunctionDef) and node.name in methods}
    assert candidate_methods == baseline_methods


def test_publish_path_has_wgf_assert_guard():
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and
                n.name == 'NvbloxExplorer')
    replan = next(n for n in node.body if isinstance(n, ast.FunctionDef) and
                  n.name == '_replan')
    sends = [n for n in ast.walk(replan) if isinstance(n, ast.Call) and
             isinstance(n.func, ast.Attribute) and n.func.attr == '_send']
    guards = [n for n in ast.walk(replan) if isinstance(n, ast.Assert)]
    assert len(sends) == 1 and guards
    assert min(n.lineno for n in guards) < sends[0].lineno


def test_done_latch_bound():
    hist = deque(maxlen=2)
    action, hist = done_retry_decision(8, 8, False, True, 100.0, hist)
    assert action == 'clear' and len(hist) == 1
    action, hist = done_retry_decision(9, 8, False, False, 100.1, hist)
    assert action == 'done'


def test_second_unresolved_reach_suppresses_and_selects_other_tile():
    visits = {}
    first = tile_grid_key((0.4, 0.4), 1.5)
    other = tile_grid_key((2.0, 0.4), 1.5)
    assert not record_tile_reached(visits, first, 100, 0.0)['suppressed']
    assert record_tile_reached(visits, first, 95, 1.0)['suppressed']
    clusters = [{'tile_key': first, 'size': 95},
                {'tile_key': other, 'size': 10}]
    active, suppressed, _, _ = partition_suppressed_clusters(
        clusters, visits, 1.0)
    assert [cluster['tile_key'] for cluster in active] == [other]
    assert [cluster['tile_key'] for cluster in suppressed] == [first]


def test_resolving_tile_does_not_suppress():
    visits = {}
    key = tile_grid_key((0.4, 0.4), 1.5)
    assert not record_tile_reached(visits, key, 100, 0.0)['suppressed']
    outcome = record_tile_reached(visits, key, 50, 1.0)
    assert not outcome['suppressed'] and outcome['reset']
    assert visits[key]['reached'] == 1
    assert visits[key]['reach_counts'] == [50]


def test_tile_suppression_expires():
    visits = {}
    key = tile_grid_key((0.4, 0.4), 1.5)
    record_tile_reached(visits, key, 100, 0.0)
    record_tile_reached(visits, key, 100, 1.0)
    cluster = {'tile_key': key, 'size': 100}
    active, suppressed, _, _ = partition_suppressed_clusters(
        [cluster], visits, 300.9)
    assert not active and suppressed
    active, suppressed, _, _ = partition_suppressed_clusters(
        [cluster], visits, 301.1)
    assert active and not suppressed


def test_done_latch_after_only_suppressed_retry_retriggers():
    key = (0, 0)
    assert only_suppressed_retry_decision(7, 8, {key}, False, set()) == 'wait'
    assert only_suppressed_retry_decision(8, 8, {key}, False, set()) == 'retry'
    assert only_suppressed_retry_decision(8, 8, {key}, True, {key}) == 'wait'
    assert only_suppressed_retry_decision(8, 8, {key}, True, set()) == 'done'


def test_traversal_mark_requires_dwell_and_path_not_corner_clip():
    visits = {}
    key, marked, _, _ = traversal_tile_update(visits, (0.05, 0.05), 0.0)
    assert key == (0, 0) and not marked
    _, marked, elapsed, path = traversal_tile_update(visits, (0.10, 0.05), 1.2)
    assert elapsed >= 1.0 and path < 0.3 and not marked
    traversal_tile_update(visits, (1.55, 0.05), 2.0)
    traversal_tile_update(visits, (1.75, 0.05), 2.5)
    key, marked, elapsed, path = traversal_tile_update(visits, (1.90, 0.05), 3.1)
    assert key == (1, 0) and marked and elapsed >= 1.0 and path >= 0.3
    assert visits[key]['visited']


def test_visited_mark_is_permanent_without_growth():
    visits = {}
    traversal_tile_update(visits, (0.05, 0.05), 0.0)
    traversal_tile_update(visits, (0.25, 0.05), 0.5)
    key, marked, _, _ = traversal_tile_update(visits, (0.40, 0.05), 1.1)
    assert marked
    mark_tile_frontier_counts(visits, {key: 100}, {key})
    assert not refresh_tile_visits(visits, {key: 100})
    assert not refresh_tile_visits(visits, {key: 100}, growth_ratio=0.40, growth_min=20)
    assert key in visited_tile_keys(visits)


def test_visited_mark_does_not_expire_with_inner_suppression_timer():
    key = (0, 0)
    visits = {key: {'visited': True, 'frontier_count': 100, 'last_count': 100,
                    'suppressed_until': 300.0}}
    suppressed, _ = refresh_tile_suppression(visits, key, 100, 301.0)
    assert not suppressed and key in visited_tile_keys(visits)


def test_material_growth_lifts_permanent_mark():
    visits = {(0, 0): {'visited': True, 'frontier_count': 100}}
    assert not refresh_tile_visits(visits, {(0, 0): 119})
    assert not refresh_tile_visits(visits, {(0, 0): 139})
    assert refresh_tile_visits(visits, {(0, 0): 140}) == {(0, 0)}
    assert (0, 0) not in visited_tile_keys(visits)


def test_visited_penalty_orders_every_unvisited_tile_first():
    visited = {(0, 0)}
    visited_score = apply_visit_penalty(1000.0, (0, 0), visited, 0.03)
    unvisited_score = apply_visit_penalty(1.0, (1, 0), visited, 0.03)
    choices = [((visited_score, 1.0), (0, 0)), ((unvisited_score, 10.0), (1, 0))]
    ranked = sorted(choices,
                    key=lambda item: visit_candidate_rank(item[0], item[1], visited),
                    reverse=True)
    assert ranked[0][1] == (1, 0)
    only_visited = [((visited_score, 1.0), (0, 0))]
    assert max(only_visited,
               key=lambda item: visit_candidate_rank(item[0], item[1], visited))[1] == (0, 0)


def test_visited_endgame_retry_then_done_latch():
    keys = {(0, 0), (1, 0)}
    assert only_visited_retry_decision(keys, keys, False, set()) == 'retry'
    pending = set(keys)
    assert only_visited_retry_decision(keys, keys, True, pending) == 'wait'
    visits = {key: {'visited': True, 'frontier_count': 100} for key in keys}
    for key in keys:
        outcome = record_tile_final_visit(visits, key, 105, 100)
        assert outcome['no_progress']
        pending.discard(key)
    assert only_visited_retry_decision(keys, keys, True, pending) == 'done'
    assert only_visited_retry_decision(keys, keys, False, set(), True) == 'done'
    progress = record_tile_final_visit(visits, (0, 0), 60, 100)
    assert progress['material_reduction'] and not progress['no_progress']


def endgame_decision(history, air, candidates, visited=(), blacklisted=(),
                     unreachable=(), active=False, pending=(), lifted=(), no_progress=()):
    return visitmark3_endgame_decision(
        480.0, history, 1000, air, candidates, visited, blacklisted,
        unreachable, active, pending, lifted, no_progress)


def test_visitmark3_latches_synthetic_flat_all_air_all_visited_endgame():
    keys = {(0, 0), (1, 0)}
    history = [(0.0, 10000), (240.0, 10002), (480.0, 9999)]
    retry = endgame_decision(history, 995, keys, visited=keys)
    assert retry['action'] == 'retry' and retry['lift_keys'] == keys
    done = endgame_decision(
        history, 995, keys, visited=keys, lifted=keys, no_progress=keys)
    assert done['action'] == 'done'
    assert done['unobservable'] == keys
    latched = visitmark3_endgame_decision(
        1.0, [], 1000, 0, keys, set(), set(), set(),
        False, set(), set(), set(), latched=True)
    assert latched['action'] == 'done'


def test_visitmark3_does_not_latch_during_active_exploration():
    keys = {(0, 0), (1, 0)}
    growing = [(0.0, 10000), (240.0, 10100), (480.0, 10200)]
    assert endgame_decision(growing, 1000, keys, visited=keys)['action'] == 'wait'
    stable = [(0.0, 10000), (240.0, 10002), (480.0, 9999)]
    assert endgame_decision(stable, 984, keys, visited=keys)['action'] == 'wait'
    unvisited = endgame_decision(stable, 995, keys, visited={(0, 0)})
    assert unvisited['action'] == 'retry' and unvisited['action'] != 'done'
    waiting = endgame_decision(
        stable, 995, keys, visited={(0, 0)}, active=True,
        pending={(1, 0)}, lifted=keys)
    assert waiting['action'] == 'wait'


def test_visitmark3_accepts_final24_near_miss_gates():
    keys = {(0, 0)}
    history = [(0.0, 9947.43), (240.0, 10000.0), (480.0, 10052.57)]
    decision = endgame_decision(history, 989, keys, visited=keys)
    assert decision['ready'] and decision['action'] == 'retry'


def test_visitmark3_single_retry_bound_is_total_not_per_cycle():
    key = (3, -2)
    keys = {key}
    history = [(0.0, 10000), (480.0, 10000)]
    first = endgame_decision(history, 1000, keys, visited=keys)
    assert first['action'] == 'retry' and first['lift_keys'] == keys
    waiting = endgame_decision(history, 1000, keys, lifted=keys)
    assert waiting['action'] == 'wait' and not waiting['lift_keys']
    done = endgame_decision(history, 1000, keys, lifted=keys, no_progress=keys)
    assert done['action'] == 'done' and not done['lift_keys']
    unreachable = endgame_decision(history, 1000, keys, unreachable=keys)
    assert unreachable['action'] == 'done' and not unreachable['lift_keys']


if __name__ == '__main__':
    test_ramp_boundary_keeps_full_gain()
    test_air_pocket_over_local_surface_is_downweighted()
    test_far_boundary_beats_near_air_under_defaults()
    test_ring_cluster_uses_qualifying_member()
    test_interior_cluster_uses_best_valid_member()
    test_near_cluster_without_qualifying_member_is_skipped()
    test_oversized_ring_tiles_keep_all_sides_as_candidates()
    test_method_b_completion_precedes_explorer_reach_latch()
    test_held_member_target_stable_under_surface_jitter()
    test_held_drop_on_non_walkable_reselects()
    test_member_target_matches_live_cluster_for_hold()
    test_boundary_projection_inherits_cluster_score()
    test_real_replan_clusters_before_diagnostic_funnel()
    test_wgf_contract_ast_is_unchanged_from_live_source()
    test_wgf_and_non_latch_scoring_ast_match_visitmark_v1()
    test_publish_path_has_wgf_assert_guard()
    test_done_latch_bound()
    test_second_unresolved_reach_suppresses_and_selects_other_tile()
    test_resolving_tile_does_not_suppress()
    test_tile_suppression_expires()
    test_done_latch_after_only_suppressed_retry_retriggers()
    test_traversal_mark_requires_dwell_and_path_not_corner_clip()
    test_visited_mark_is_permanent_without_growth()
    test_visited_mark_does_not_expire_with_inner_suppression_timer()
    test_material_growth_lifts_permanent_mark()
    test_visited_penalty_orders_every_unvisited_tile_first()
    test_visited_endgame_retry_then_done_latch()
    test_visitmark3_latches_synthetic_flat_all_air_all_visited_endgame()
    test_visitmark3_does_not_latch_during_active_exploration()
    test_visitmark3_accepts_final24_near_miss_gates()
    test_visitmark3_single_retry_bound_is_total_not_per_cycle()
    print('explorer AST PASS')
