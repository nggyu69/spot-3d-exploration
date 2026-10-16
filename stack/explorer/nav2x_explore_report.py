#!/usr/bin/env python3
"""nav2x_explore_report.py -- turn an S4 episode's metrics.jsonl into the plan's table.

Offline, no ROS.  Reads the JSONL written by nav2x_explore_metrics.py (plus, if present,
its .final sidecar and the wgf_validate JSON report) and prints:
  * a checkpoint table every --every samples (sim time, support/walkable cells, free/occ,
    frontier voxels, unique goals, arrived/failed, escapes, path length)
  * growth deltas vs the first sample and the coverage rate
  * the goal ledger (issued / arrived / failed) and the wgf_validate verdict

Usage: python3 nav2x_explore_report.py <metrics.jsonl> [--wgf <report.json>] [--every 3]
"""
import argparse
import json
import os
import sys


def load(path):
    recs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except ValueError:
                    pass
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('metrics')
    ap.add_argument('--wgf', default=None)
    ap.add_argument('--every', type=int, default=3)
    a = ap.parse_args()

    recs = load(a.metrics)
    if not recs:
        print('no records')
        return 1
    # first sample with real data
    base = next((r for r in recs if r.get('support_cells')), recs[0])
    last = recs[-1]

    print('| t_wall | t_sim | support | walkable | free | occ | unknown | frontier | goals | arr | fail | esc | path m |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for i, r in enumerate(recs):
        if i % a.every and r is not last:
            continue
        m = r.get('map') or {}
        gs = r.get('goal_status') or {}
        print('| %.0f | %.0f | %d | %d | %s | %s | %s | %d | %d | %d | %d | %d | %.1f |' % (
            r['t_wall'], r['t_sim'], r.get('support_cells', 0), r.get('walkable_cells', 0),
            m.get('free', '-'), m.get('occ', '-'), m.get('unknown', '-'),
            r.get('frontier_voxels', 0), r.get('unique_goals', 0),
            gs.get('ARRIVED', 0), gs.get('FAILED', 0),
            (r.get('escape') or {}).get('STARTED', 0), r.get('path_len', 0.0)))

    dt_sim = last['t_sim'] - base['t_sim']
    dt_wall = last['t_wall'] - base['t_wall']
    dsup = last['support_cells'] - base['support_cells']
    dwalk = last['walkable_cells'] - base['walkable_cells']
    mb, ml = base.get('map') or {}, last.get('map') or {}
    print('\nEPISODE (from first data sample to last)')
    print('  sim %.0f s / wall %.0f s  (sim rate %.2fx)' % (dt_sim, dt_wall, dt_sim / max(1e-6, dt_wall)))
    print('  support   %d -> %d   (+%d, %+.1f%%)' % (base['support_cells'], last['support_cells'], dsup,
                                                     100.0 * dsup / max(1, base['support_cells'])))
    print('  walkable  %d -> %d   (+%d, %+.1f%%)' % (base['walkable_cells'], last['walkable_cells'], dwalk,
                                                     100.0 * dwalk / max(1, base['walkable_cells'])))
    if mb and ml:
        print('  /map free %d -> %d  (+%d)   occ %d -> %d   unknown %d -> %d' % (
            mb.get('free', 0), ml.get('free', 0), ml.get('free', 0) - mb.get('free', 0),
            mb.get('occ', 0), ml.get('occ', 0), mb.get('unknown', 0), ml.get('unknown', 0)))
    print('  path walked %.1f m   (%.3f m/s sim)' % (last['path_len'], last['path_len'] / max(1e-6, dt_sim)))
    print('  support cells gained per metre walked: %.1f' % (dsup / max(1e-6, last['path_len'])))
    gs = last.get('goal_status') or {}
    print('  goals unique=%d  ACCEPTED=%d ARRIVED=%d ABORT=%d FAILED=%d' % (
        last.get('unique_goals', 0), gs.get('ACCEPTED', 0), gs.get('ARRIVED', 0),
        gs.get('ABORT', 0), gs.get('FAILED', 0)))
    print('  escapes STARTED=%d ENDED=%d' % ((last.get('escape') or {}).get('STARTED', 0),
                                             (last.get('escape') or {}).get('ENDED', 0)))
    print('  gate: %s' % last.get('gate'))
    print('  waypoints explorer=%d relay=%d' % (last.get('wp_explorer', 0), last.get('wp_relay', 0)))
    cmd = last.get('cmd') or [0, 0]
    print('  /cmd_vel non-zero %d / %d (%.0f%%)' % (cmd[0], cmd[1], 100.0 * cmd[0] / max(1, cmd[1])))

    fin = a.metrics + '.final'
    if os.path.exists(fin):
        d = json.load(open(fin))
        print('\nGOAL LEDGER (unique issued goals, t_sim x y):')
        for g in d.get('explorer_goals', []):
            print('   %8.1f  (%6.2f, %6.2f)' % tuple(g))
        if d.get('failed'):
            print(' FAILED:')
            for f in d['failed']:
                print('   %8.1f  %s' % tuple(f))
        if d.get('arrived'):
            print(' ARRIVED: %d' % len(d['arrived']))

    if a.wgf and os.path.exists(a.wgf):
        w = json.load(open(a.wgf))
        print('\nWGF VALIDATE (%s):' % a.wgf)
        for k in ('goals_total', 'goals_unique', 'all_pass', 'verdict'):
            if k in w:
                print('  %s: %s' % (k, w[k]))
        checks = w.get('checks') or w.get('summary') or {}
        if isinstance(checks, dict):
            for k, v in checks.items():
                print('  %-18s %s' % (k, v))
    return 0


if __name__ == '__main__':
    sys.exit(main())
