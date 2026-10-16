#!/usr/bin/env python3
"""Three-way A/B analyzer for S4 episodes expdune0 / expdune1 / expdune2.
Reads only archived artifacts on the host. Prints the section-13 numbers."""
import json, os, re, math, statistics as st, subprocess, sys

# REPO COPY: archive root is EPISODE_ARCHIVE (one sub-dir per episode prefix); was the author's host path.
BASE = os.environ.get('EPISODE_ARCHIVE', os.path.join(os.getcwd(), 'episodes'))


def load_jsonl(p):
    if not os.path.exists(p):
        return []
    out = []
    for l in open(p):
        l = l.strip()
        if not l:
            continue
        try:
            out.append(json.loads(l))
        except Exception:
            pass
    return out


def metrics(prefix):
    d = f'{BASE}/{prefix}'
    # NOTE: *_metrics.jsonl.final is pretty-printed JSON, not JSONL -- use the stream file.
    rows = load_jsonl(f'{d}/{prefix}_metrics.jsonl')
    rows = [r for r in rows if isinstance(r, dict) and 't_sim' in r]
    rows.sort(key=lambda r: r['t_sim'])
    # drop leading rows recorded before the mapper's first tick (support_cells==0):
    # expdune0's first sample predates /map and would fake a 0 -> N growth.
    while len(rows) > 1 and rows[0].get('support_cells', 0) == 0:
        rows.pop(0)
    return rows


def at(rows, tsim):
    """last row with t_sim <= tsim"""
    c = [r for r in rows if r['t_sim'] <= tsim]
    return c[-1] if c else None


def _m(r, k):
    """map sub-field, tolerating rows recorded before /map arrived"""
    v = r.get('map')
    return (v or {}).get(k, 0)


def summarise(prefix, rows, row0=None, rowN=None, label=''):
    if not rows:
        return None
    a = row0 or rows[0]
    b = rowN or rows[-1]
    g = b['goal_status']
    sup0, supN = a['support_cells'], b['support_cells']
    path = b['path_len'] - a['path_len']
    eff = (supN - sup0) / path if path > 0.1 else float('nan')
    return dict(
        label=label or prefix,
        t_sim=b['t_sim'] - a['t_sim'], t_wall=b['t_wall'] - a['t_wall'],
        rate=(b['t_sim'] - a['t_sim']) / max(b['t_wall'] - a['t_wall'], 1),
        sup0=sup0, supN=supN, dsup=supN - sup0,
        walk0=a['walkable_cells'], walkN=b['walkable_cells'],
        free0=_m(a, 'free'), freeN=_m(b, 'free'),
        occ0=_m(a, 'occ'), occN=_m(b, 'occ'),
        fr0=a['frontier_voxels'], frN=b['frontier_voxels'],
        goals=b['unique_goals'] - a['unique_goals'],
        arrived=g['ARRIVED'] - a['goal_status']['ARRIVED'],
        failed=g['FAILED'] - a['goal_status']['FAILED'],
        aborts=g['ABORT'] - a['goal_status']['ABORT'],
        escapes=b['escape']['STARTED'] - a['escape']['STARTED'],
        path=path, eff=eff,
        arate=(g['ARRIVED'] - a['goal_status']['ARRIVED']) / max(b['unique_goals'] - a['unique_goals'], 1),
        gate=b.get('gate', ''),
    )


def fp_curb(prefix, curb=11.6, near=0.9):
    """Curb-zone incident count, exactly the 12.7 definition."""
    p = f'{BASE}/{prefix}/{prefix}_footprint.jsonl'
    rows = [r for r in load_jsonl(p) if 'fp_lethal' in r]
    inc = [r for r in rows if r.get('fp_lethal', 0) > 0]
    curbi, inter = [], []
    for r in inc:
        x, y = r['robot'][0], r['robot'][1]
        (curbi if (abs(x) > curb or abs(y) > curb) else inter).append(r)
    f = lambda rs, k: (st.mean([(r.get(k) or 0) for r in rs]) if rs else float('nan'))
    return dict(n=len(rows), incidents=len(inc), curb=len(curbi), interior=len(inter),
                mean_lethal=f(inc, 'fp_lethal'), max_lethal=max([r['fp_lethal'] for r in inc], default=0),
                mean_unknown=f(inc, 'fp_unknown'), max_unknown=max([(r.get('fp_unknown') or 0) for r in inc], default=0),
                curb_mean_lethal=f(curbi, 'fp_lethal'), int_mean_lethal=f(inter, 'fp_lethal'),
                min_scan=min([r['scan_near'] for r in inc if r.get('scan_near') is not None], default=float('nan')),
                # how close did the robot ever get to a curb face
                max_absx=max([abs(r['robot'][0]) for r in rows], default=0),
                max_absy=max([abs(r['robot'][1]) for r in rows], default=0),
                n_rows_in_curbzone=sum(1 for r in rows if abs(r['robot'][0]) > curb or abs(r['robot'][1]) > curb))


def wgf(prefix):
    p = f'{BASE}/{prefix}/{prefix}_wgf_report.json'
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return dict(total=d['goals_total'], pas=d['goals_pass'], fail=d['goals_fail'],
                unver=d['goals_unverifiable'], uniq=d['unique_goals'],
                per_check={k: v for k, v in d['per_check'].items()},
                cadence=d['cadence'])


def goalplace(prefix):
    p = f'{BASE}/{prefix}/{prefix}_goalplace.jsonl'
    rows = [r for r in load_jsonl(p) if 'd_frontier_xy' in r]
    if not rows:
        return None
    uq = [r for r in rows if r.get('unique')]
    def stats(rs, k):
        v = sorted(r[k] for r in rs if k in r)
        if not v:
            return None
        q = lambda p: v[int(p * (len(v) - 1))]
        return dict(n=len(v), mean=st.mean(v), med=q(.5), p10=q(.1), p90=q(.9), mx=max(v))
    out = dict(n_all=len(rows), n_unique=len(uq))
    for k in ('d_frontier_xy', 'd_unknown', 'disc_free', 'disc_unknown'):
        out[k] = stats(rows, k)
        out[k + '_uniq'] = stats(uq, k)
    for thr in (0.5, 1.0, 2.0, 3.0):
        out[f'frac_dfr_gt_{thr}'] = sum(1 for r in rows if r['d_frontier_xy'] > thr) / len(rows)
        out[f'frac_dfr_gt_{thr}_uniq'] = (sum(1 for r in uq if r['d_frontier_xy'] > thr) / len(uq)) if uq else float('nan')
    out['frac_no_frontier_r2'] = sum(1 for r in rows if r.get('n_fr_r2', 0) == 0) / len(rows)
    out['frac_no_frontier_r2_uniq'] = (sum(1 for r in uq if r.get('n_fr_r2', 0) == 0) / len(uq)) if uq else float('nan')
    return out


def candplace(prefix, t_lo=None, t_hi=None):
    """CANDIDATE-CLOUD layer: placement of the markers the user judges in RViz.
    Pools every candidate across all publishes, per colour class.
    green (= 'accepted') is the class the user's observation was about."""
    path = f'{BASE}/{prefix}/{prefix}_candplace.jsonl'
    rows = [r for r in load_jsonl(path) if r.get('n_markers')]
    if t_lo is not None:
        rows = [r for r in rows if r['t'] >= t_lo]
    if t_hi is not None:
        rows = [r for r in rows if r['t'] <= t_hi]
    if not rows:
        return None
    out = dict(publishes=len(rows),
               t0=rows[0]['t'], t1=rows[-1]['t'],
               n_markers_mean=st.mean(r['n_markers'] for r in rows))
    # pooled green per-candidate distances (exact values, not per-publish means)
    green = [d for r in rows for d in r.get('green_d', [])]
    if green:
        v = sorted(green)
        q = lambda f: v[int(f * (len(v) - 1))]
        out['green'] = dict(n=len(v), mean=st.mean(v), med=q(.5), p10=q(.1),
                            p90=q(.9), mx=v[-1],
                            le05=sum(1 for x in v if x <= 0.5) / len(v),
                            le1=sum(1 for x in v if x <= 1.0) / len(v),
                            gt1=sum(1 for x in v if x > 1.0) / len(v),
                            gt2=sum(1 for x in v if x > 2.0) / len(v),
                            gt3=sum(1 for x in v if x > 3.0) / len(v))
        out['green_per_publish_mean'] = st.mean(
            st.mean(r['green_d']) for r in rows if r.get('green_d'))
    # class-level pooling from the per-publish summaries (weighted by count)
    cls = {}
    for r in rows:
        for name, s in (r.get('classes') or {}).items():
            c = cls.setdefault(name, dict(n=0, sum=0.0, le05=0, le1=0, gt2=0))
            n = s.get('n', 0)
            c['n'] += n
            if 'mean' in s:
                c['sum'] += s['mean'] * n
                c['le05'] += s.get('le05', 0)
                c['le1'] += s.get('le1', 0)
                c['gt2'] += s.get('gt2', 0)
    for name, c in cls.items():
        if c['n']:
            c['mean'] = c['sum'] / c['n']
            c['f_le05'] = c['le05'] / c['n']
            c['f_le1'] = c['le1'] / c['n']
            c['f_gt2'] = c['gt2'] / c['n']
    out['classes'] = cls
    for k in ('green_disc_free', 'green_disc_unknown', 'green_disc_occ'):
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = st.mean(v)
    return out


def explorer_log(prefix):
    """mechanism counters from the explorer's own log inside the container"""
    p = f'/root/nav2x_logs/{prefix}.explorer.log'
    try:
        log = subprocess.run(['docker', 'exec', 'spot_container', 'cat', p],
                             capture_output=True, text=True, timeout=120).stdout
    except Exception:
        return None
    if not log:
        return None
    pr = []
    for m in re.finditer(r'proj: cluster \(([-\d.]+),([-\d.]+)\) -> \(([-\d.]+),([-\d.]+)\)', log):
        cx, cy, gx, gy = map(float, m.groups())
        pr.append(math.hypot(cx - gx, cy - gy))
    tl = re.findall(r'\[count_gain\] frontiers=\d+ target=(proj\(|\(|none)', log)
    import collections
    gfsel = re.findall(r'gf-select: edge-segs=(\d+) scored=(\d+) goals=(\d+) map=(\w+) cooldown=(\d+)', log)
    out = dict(lines=len(log.splitlines()),
               proj_events=len(pr),
               proj_mean=(st.mean(pr) if pr else float('nan')),
               proj_med=(sorted(pr)[len(pr) // 2] if pr else float('nan')),
               proj_max=(max(pr) if pr else float('nan')),
               target_types=dict(collections.Counter(tl)),
               proj_guard_rej=len(re.findall(r'proj-guard: rejected projection', log)),
               flood_fallback=len(re.findall(r'unreached by the flood', log)),
               blacklists=len(re.findall(r'stuck at target', log)),
               minhold=len(re.findall(r'min-hold: kept target', log)),
               no_support=len(re.findall(r'no support_surface', log)),
               no_robot_cell=len(re.findall(r'robot cell not found', log)),
               gf_select_lines=len(gfsel))
    if gfsel:
        out['gf_edge_segs_mean'] = st.mean(int(g[0]) for g in gfsel)
        out['gf_goals_mean'] = st.mean(int(g[2]) for g in gfsel)
        out['gf_map_y'] = sum(1 for g in gfsel if g[3] == 'y')
        out['gf_cooldown_nonzero'] = sum(1 for g in gfsel if int(g[4]) > 0)
        out['gf_cooldown_max'] = max(int(g[4]) for g in gfsel)
    return out


def main():
    prefixes = sys.argv[1:] or ['expdune0', 'expdune1', 'expdune2']
    M = {p: metrics(p) for p in prefixes}
    print('=' * 100)
    print('FULL-EPISODE SUMMARY')
    print('=' * 100)
    S = {}
    for p in prefixes:
        S[p] = summarise(p, M[p])
        s = S[p]
        if not s:
            print(f'{p}: NO DATA'); continue
        print(f"\n[{p}] t_sim={s['t_sim']:.0f}s t_wall={s['t_wall']:.0f}s rate={s['rate']:.3f}x")
        print(f"  support {s['sup0']}->{s['supN']} (+{s['dsup']}, +{100*s['dsup']/max(s['sup0'],1):.0f}%)  "
              f"walkable {s['walk0']}->{s['walkN']}")
        print(f"  map free {s['free0']}->{s['freeN']}  occ {s['occ0']}->{s['occN']}  frontier {s['fr0']}->{s['frN']}")
        print(f"  goals={s['goals']} arrived={s['arrived']} ({100*s['arate']:.0f}%) FAILED={s['failed']} "
              f"ABORT={s['aborts']} escapes={s['escapes']}")
        print(f"  path={s['path']:.1f}m  efficiency={s['eff']:.1f} cells/m")
        print(f"  gate: {s['gate']}")

    # duration-matched cuts
    print('\n' + '=' * 100)
    print('DURATION-MATCHED CUTS')
    print('=' * 100)
    for cut in (1160, 1165, 3605):
        print(f'\n--- cut at t_sim = {cut} s ---')
        for p in prefixes:
            if not M[p]:
                continue
            r = at(M[p], cut)
            if not r or r['t_sim'] < cut * 0.9:
                print(f'  {p}: episode shorter than cut (max t_sim={M[p][-1]["t_sim"]:.0f})'); continue
            s = summarise(p, M[p], rowN=r)
            print(f"  {p}: t_sim={r['t_sim']:.0f} sup={s['supN']} (+{s['dsup']}) walk={s['walkN']} "
                  f"free={s['freeN']} fr={s['frN']} goals={s['goals']} arr={s['arrived']} "
                  f"({100*s['arate']:.0f}%) FAIL={s['failed']} esc={s['escapes']} path={s['path']:.1f}m "
                  f"eff={s['eff']:.1f}")

    print('\n' + '=' * 100)
    print('FOOTPRINT / CURB (12.7 definition: incident = fp_lethal>0; curb zone = |x| or |y| > 11.6)')
    print('=' * 100)
    for p in prefixes:
        f = fp_curb(p)
        if not f or f['n'] == 0:
            print(f'  {p}: no footprint data'); continue
        print(f"  {p}: samples={f['n']} incidents={f['incidents']} curb={f['curb']} interior={f['interior']}")
        print(f"      mean lethal={f['mean_lethal']:.2f} max={f['max_lethal']}  "
              f"fp_unknown mean={f['mean_unknown']:.2f} max={f['max_unknown']}  min scan={f['min_scan']}")
        print(f"      curb-zone mean lethal={f['curb_mean_lethal']:.2f} interior mean={f['int_mean_lethal']:.2f}")
        print(f"      robot max|x|={f['max_absx']:.2f} max|y|={f['max_absy']:.2f} "
              f"samples in curb zone={f['n_rows_in_curbzone']}")

    print('\n' + '=' * 100)
    print('WGF VALIDATOR')
    print('=' * 100)
    for p in prefixes:
        w = wgf(p)
        if not w:
            print(f'  {p}: no report'); continue
        print(f"  {p}: total={w['total']} pass={w['pas']} fail={w['fail']} unverifiable={w['unver']} "
              f"unique={w['uniq']}")
        print(f"      per_check={w['per_check']}")
        print(f"      cadence={w['cadence']}")

    print('\n' + '=' * 100)
    print('GOAL PLACEMENT (live probe; this run only)')
    print('=' * 100)
    for p in prefixes:
        gp = goalplace(p)
        if not gp:
            print(f'  {p}: no goal-place probe data'); continue
        print(f"  {p}: records={gp['n_all']} unique={gp['n_unique']}")
        for k in ('d_frontier_xy', 'd_unknown', 'disc_free', 'disc_unknown'):
            s = gp[k]
            if s:
                print(f"      {k:16s} mean={s['mean']:.3f} med={s['med']:.3f} p10={s['p10']:.3f} "
                      f"p90={s['p90']:.3f} max={s['mx']:.3f} (n={s['n']})")
        for thr in (0.5, 1.0, 2.0, 3.0):
            print(f"      frac goals with nearest frontier > {thr} m: {gp[f'frac_dfr_gt_{thr}']:.1%} "
                  f"(unique {gp[f'frac_dfr_gt_{thr}_uniq']:.1%})")
        print(f"      frac goals with ZERO frontier voxels within 2 m: {gp['frac_no_frontier_r2']:.1%} "
              f"(unique {gp['frac_no_frontier_r2_uniq']:.1%})")

    print('\n' + '=' * 100)
    print('CANDIDATE-CLOUD PLACEMENT  (the GREEN markers the user judges in RViz)')
    print('=' * 100)
    for p in prefixes:
        cp = candplace(p)
        if not cp:
            print(f'  {p}: no candidate-place probe data'); continue
        print(f"  {p}: publishes={cp['publishes']} sim_t {cp['t0']:.0f}..{cp['t1']:.0f} "
              f"markers/publish mean={cp['n_markers_mean']:.1f}")
        g = cp.get('green')
        if g:
            print(f"      GREEN (accepted) candidates pooled: n={g['n']}")
            print(f"        dist-to-nearest-frontier  mean={g['mean']:.3f} med={g['med']:.3f} "
                  f"p10={g['p10']:.3f} p90={g['p90']:.3f} max={g['mx']:.3f}")
            print(f"        near-frontier <=0.5m {g['le05']:.1%} | <=1m {g['le1']:.1%} | "
                  f">1m {g['gt1']:.1%} | >2m {g['gt2']:.1%} | >3m {g['gt3']:.1%}")
        for name in sorted(cp['classes']):
            c = cp['classes'][name]
            if 'mean' in c:
                print(f"      {name:10s} n={c['n']:6d} mean_d={c['mean']:.3f} "
                      f"<=0.5m {c['f_le05']:.1%} <=1m {c['f_le1']:.1%} >2m {c['f_gt2']:.1%}")
            else:
                print(f"      {name:10s} n={c['n']:6d} (no frontier cloud at those publishes)")
        if 'green_disc_free' in cp:
            print(f"      /map disc around green candidates: free={cp['green_disc_free']:.1%} "
                  f"unknown={cp['green_disc_unknown']:.1%} occ={cp['green_disc_occ']:.1%}")

    print('\n' + '=' * 100)
    print('EXPLORER MECHANISM (from each run\'s own log)')
    print('=' * 100)
    for p in prefixes:
        e = explorer_log(p)
        if not e:
            print(f'  {p}: no log'); continue
        print(f"  {p}: log_lines={e['lines']} proj_events={e['proj_events']} "
              f"proj_dist mean={e['proj_mean']:.2f} med={e['proj_med']:.2f} max={e['proj_max']:.2f}")
        print(f"      target types={e['target_types']}  proj_guard_rejections={e['proj_guard_rej']}")
        print(f"      flood_fallback={e['flood_fallback']} blacklists={e['blacklists']} "
              f"min_hold={e['minhold']} no_support={e['no_support']} no_robot_cell={e['no_robot_cell']}")
        if e.get('gf_select_lines'):
            print(f"      GF: select_lines={e['gf_select_lines']} edge_segs_mean={e['gf_edge_segs_mean']:.2f} "
                  f"goals_mean={e['gf_goals_mean']:.2f} map=y in {e['gf_map_y']} "
                  f"cooldown_nonzero={e['gf_cooldown_nonzero']} cooldown_max={e['gf_cooldown_max']}")


if __name__ == '__main__':
    main()
