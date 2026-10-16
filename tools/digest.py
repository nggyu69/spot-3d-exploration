#!/usr/bin/env python3
"""digest.py -- end-of-episode digest for expsmall0. Pure log analysis, no ROS, no writes
to anything the running stack touches.

Sources
  expsmall0_metrics.jsonl   coverage curve, goal counters, path, escape, map occupancy
  expsmall0.wgfval.log      per-waypoint PASS/FAIL and the waypoint z (goal-z distribution)
  expsmall0*.log            per-layer error scan

MAP-COMPLETION TIME is defined here as the first metrics sample whose whole-map UNKNOWN
count is within --complete-tol of its final value. The metrics `unknown` counts the whole
occupancy grid, which extends past the arena walls, so it never reaches zero even though
the ARENA is 0.000% unknown -- the plateau, not zero, is the completion signal. The
definition is stated so the split below can be argued with.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

WP_RE = re.compile(r'way_point #(\d+): \(([-0-9.]+),([-0-9.]+),([-0-9.]+)\)\s+(PASS|FAIL)')


def load_metrics(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--logdir', default='/root/nav2x_logs')
    ap.add_argument('--prefix', default='expsmall0')
    ap.add_argument('--truth', default='/root/dune_small_ztrue.npy')
    ap.add_argument('--sidecar', default='/root/dune_small_ztrue.json')
    ap.add_argument('--complete-tol', type=float, default=1.02)
    ap.add_argument('--out', default='/root/nav2x_logs/expsmall0_digest.json')
    a = ap.parse_args()

    L = os.path.join(a.logdir, a.prefix)
    side = json.load(open(a.sidecar))
    HX, HY, C = side['half_x'], side['half_y'], side['cell']
    z = np.load(a.truth)
    D = {}

    # ---------------- coverage curve ---------------------------------------------------
    rows = load_metrics(L + '_metrics.jsonl')
    D['samples'] = len(rows)
    t = [r['t_sim'] for r in rows]
    unk = [r['map']['unknown'] for r in rows]
    final_unk = unk[-1]
    comp_i = next((i for i, u in enumerate(unk) if u <= final_unk * a.complete_tol), len(unk) - 1)
    t_complete = t[comp_i]
    D['map_completion'] = {
        'definition': 'first sample whose whole-map UNKNOWN is within %.0f%% of final'
                      % ((a.complete_tol - 1) * 100),
        't_sim': t_complete, 'sample_index': comp_i,
        'unknown_at_completion': unk[comp_i], 'unknown_final': final_unk,
        'note': 'arena-internal unknown is separately measured at 0.000%; the whole-map '
                'count never reaches 0 because the grid extends past the arena walls',
    }
    D['coverage_curve'] = [
        {'t_sim': r['t_sim'], 'support': r['support_cells'], 'walkable': r['walkable_cells'],
         'free': r['map']['free'], 'occ': r['map']['occ'], 'unknown': r['map']['unknown'],
         'frontier': r['frontier_voxels'], 'path_len': r['path_len']}
        for r in rows]
    D['final'] = {
        't_sim': t[-1], 'path_len_m': rows[-1]['path_len'],
        'support_cells': rows[-1]['support_cells'],
        'walkable_cells': rows[-1]['walkable_cells'],
        'support_z': rows[-1]['support_z'],
        'frontier_voxels': rows[-1]['frontier_voxels'],
        'map': rows[-1]['map'],
    }

    # ---------------- goal stats, split at completion -----------------------------------
    def gs(r):
        g = r['goal_status']
        return g.get('ACCEPTED', 0), g.get('ARRIVED', 0), g.get('ABORT', 0), g.get('FAILED', 0)

    a0, r0, b0, f0 = gs(rows[comp_i])
    a1, r1, b1, f1 = gs(rows[-1])
    pre = {'accepted': a0, 'arrived': r0, 'abort': b0, 'failed': f0,
           'arrival_rate': round(r0 / a0, 3) if a0 else None,
           'abort_rate': round(b0 / a0, 3) if a0 else None}
    post = {'accepted': a1 - a0, 'arrived': r1 - r0, 'abort': b1 - b0, 'failed': f1 - f0}
    post['arrival_rate'] = round(post['arrived'] / post['accepted'], 3) if post['accepted'] else None
    post['abort_rate'] = round(post['abort'] / post['accepted'], 3) if post['accepted'] else None
    D['goals'] = {
        'total': {'accepted': a1, 'arrived': r1, 'abort': b1, 'failed': f1,
                  'arrival_rate': round(r1 / a1, 3) if a1 else None},
        'pre_completion': pre, 'post_completion': post,
        'abort_climb_is_post_completion': (b1 - b0) > b0,
    }
    # arrival rate in windows
    win = []
    step = max(1, len(rows) // 12)
    for i in range(0, len(rows) - step, step):
        aa = gs(rows[i + step])[0] - gs(rows[i])[0]
        rr = gs(rows[i + step])[1] - gs(rows[i])[1]
        bb = gs(rows[i + step])[2] - gs(rows[i])[2]
        win.append({'t_sim_from': rows[i]['t_sim'], 't_sim_to': rows[i + step]['t_sim'],
                    'accepted': aa, 'arrived': rr, 'abort': bb,
                    'arrival_rate': round(rr / aa, 3) if aa else None})
    D['arrival_rate_windows'] = win

    # escape / stall
    esc = rows[-1].get('escape', {})
    D['escape'] = {'started': esc.get('STARTED'), 'ended': esc.get('ENDED'),
                   'other': esc.get('other'), 'last': rows[-1].get('escape_last')}
    D['gate_last'] = rows[-1].get('gate')
    D['wp_counters'] = {'explorer': rows[-1].get('wp_explorer'),
                        'relay': rows[-1].get('wp_relay'),
                        'unique_goals': rows[-1].get('unique_goals')}

    # ---------------- validator + goal-z distribution -----------------------------------
    wps = []
    try:
        for line in open(L + '.wgfval.log'):
            m = WP_RE.search(line)
            if m:
                wps.append((int(m.group(1)), float(m.group(2)), float(m.group(3)),
                            float(m.group(4)), m.group(5)))
    except FileNotFoundError:
        pass
    D['validator'] = {'waypoints': len(wps),
                      'PASS': sum(1 for w in wps if w[4] == 'PASS'),
                      'FAIL': sum(1 for w in wps if w[4] == 'FAIL')}
    if wps:
        gz = np.array([w[3] for w in wps])
        gx = np.array([w[1] for w in wps])
        gy = np.array([w[2] for w in wps])
        # authored truth height under each goal -- the honest crest test, independent of
        # whatever z the mapper attached to the waypoint
        ti = np.clip(((gx + HX) / C).round().astype(int), 0, z.shape[0] - 1)
        tj = np.clip(((gy + HY) / C).round().astype(int), 0, z.shape[1] - 1)
        th = z[ti, tj]
        bands = [(0.00, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20),
                 (0.20, 0.25), (0.25, 0.30), (0.30, 0.40)]
        D['goal_z_distribution'] = {
            'reported_waypoint_z': {'min': float(gz.min()), 'med': float(np.median(gz)),
                                    'max': float(gz.max())},
            'authored_truth_h_under_goal': {
                'min': float(th.min()), 'med': float(np.median(th)), 'max': float(th.max())},
            'bands_by_authored_truth': [
                {'band': [lo, hi], 'n': int(((th >= lo) & (th < hi)).sum()),
                 'pct': round(100.0 * ((th >= lo) & (th < hi)).sum() / len(th), 1)}
                for lo, hi in bands],
            'goals_on_crest_band_0p20_0p34': int(((th >= 0.20) & (th <= 0.34)).sum()),
            'goals_on_crest_band_pct': round(
                100.0 * ((th >= 0.20) & (th <= 0.34)).sum() / len(th), 1),
            'goals_on_raised_ground_ge_0p10': int((th >= 0.10).sum()),
            'goals_on_raised_ground_pct': round(100.0 * (th >= 0.10).sum() / len(th), 1),
            'note': 'bands computed from the AUTHORED height field under each goal (x,y), '
                    'not from the z the waypoint carried',
        }

    # ---------------- per-layer error scan ----------------------------------------------
    scan = {}
    for name in sorted(os.listdir(a.logdir)):
        if not name.startswith(a.prefix) or not name.endswith('.log'):
            continue
        p = os.path.join(a.logdir, name)
        try:
            txt = open(p, errors='replace').read()
        except Exception as e:
            scan[name] = {'read_error': str(e)}
            continue
        low = txt.lower()
        hits = {
            'traceback': low.count('traceback'),
            'exception': low.count('exception'),
            'fatal': low.count('fatal'),
            'error': len(re.findall(r'\[error\]|\berror\b', low)),
            'warn': len(re.findall(r'\[warn\]', low)),
            'lines': txt.count('\n'),
        }
        samples = [l.strip()[:200] for l in txt.splitlines()
                   if 'Traceback' in l or '[ERROR]' in l or 'FATAL' in l][:4]
        scan[name] = {'counts': hits, 'samples': samples}
    D['error_scan'] = scan

    with open(a.out, 'w') as fh:
        json.dump(D, fh, indent=2, sort_keys=True)
    print(json.dumps({k: D[k] for k in
                      ['samples', 'map_completion', 'final', 'goals', 'validator',
                       'goal_z_distribution', 'escape', 'wp_counters']
                      if k in D}, indent=2, sort_keys=True))
    print('\n--- error scan ---')
    for k, v in D['error_scan'].items():
        c = v.get('counts', {})
        print('%-42s lines=%-7s traceback=%s exception=%s fatal=%s error=%s'
              % (k, c.get('lines'), c.get('traceback'), c.get('exception'),
                 c.get('fatal'), c.get('error')))
        for s in v.get('samples', []):
            print('      ! ' + s)
    print('\nwrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
