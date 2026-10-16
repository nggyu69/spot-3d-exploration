#!/usr/bin/env python3
"""nav2r_ledger.py -- REAL-Spot port of nav2x_goal_ledger.py ("why this goal?" ledger).

Compiles, live, WHY nvblox_explorer chose each /way_point and WHY goals get
rejected / dropped / blacklisted en route. It is a passive observer: it tails the
explorer's stdout log and (in live mode) subscribes to /way_point + the explorer's
rejection markers. It never publishes commands and never touches the explorer.

REAL DELTAS vs sim: the live node/argparse log-glob default points at the REAL explorer log
location -- run_explorer_real.sh writes /root/wgf_logs/<prefix>_explorer.log (sim wrote
/root/nav2x_logs/*.explorer.log). Ledger is a STAGE-C tool: it needs an explorer log to exist,
so it is only relevant once the explorer joins. Uses wall time (no /clock dependency). Log
grammar and correlation logic are byte-identical to the sim version.

Two modes:
  * replay  -- parse a completed *.explorer.log end-to-end, print the ledger feed
               + a summary table, then exit. No ROS needed.
  * live    -- run as a ROS2 node: tail the newest (or a given) explorer log AND
               subscribe /way_point, streaming one compact line per goal event.
               Ctrl-C prints the summary table and (optionally) writes it to a file.

The event grammar is mined from nvblox_explorer.py's own log lines (read-only):
  [count_gain] frontiers=N target=X sent=N blacklist=N suppressed=N visited=N ...
  disk-gain[r=..]: top cand local_unknown=N .. util=U
  proj: cluster (cx,cy) -> (px,py) score=S
  proj-guard: rejected projection -> (x,y) tile=(i,j) unknown=K (..)
  min-hold: kept target (x,y) age=..s < ..s over best (x,y) [suppressed switch #n]
  stuck at target (x,y); blacklisting.
  WGF: dropped stale target at (x,y)
  visit-mark: tile=(i,j) dwell=..s path=..m
  target reached; tile=(i,j) visits=n frontier=k reduction=r
  EXPLORATION COMPLETE: ..
"""

import argparse
import glob
import math
import os
import re
import sys
import time
from collections import deque

# ---------------------------------------------------------------------------
# Log line grammar
# ---------------------------------------------------------------------------
_PREFIX = re.compile(
    r'^\[(?:INFO|WARN|ERROR|DEBUG)\]\s+\[(\d+\.\d+)\]\s+\[nvblox_explorer\]:\s+(.*)$')

_NUM = r'[-+]?\d+(?:\.\d+)?'
_STATUS = re.compile(
    r'^\[(?P<strat>\w+)\]\s+frontiers=(?P<fr>\d+)\s+target=(?P<tgt>\S+)\s+'
    r'sent=(?P<sent>\d+)\s+blacklist=(?P<bl>\d+)\s+suppressed=(?P<sup>\d+)\s+'
    r'visited=(?P<vis>\d+)\s+done=(?P<done>\w+)\s+'
    r'air=(?P<ac>\d+)/(?P<at>\d+)\s+gain=(?P<gw>' + _NUM + r')/(?P<gr>' + _NUM + r')$')
_TGT = re.compile(r'^(?P<proj>proj)?\((?P<x>' + _NUM + r'),(?P<y>' + _NUM + r')\)$')
_DISKGAIN = re.compile(
    r'^disk-gain\[r=(?P<r>[^\]]+)\]:\s+top cand local_unknown=(?P<lu>\d+)\s+'
    r'old_gain\(air\)=(?P<og>' + _NUM + r')\s+scaled_gain=(?P<sg>' + _NUM +
    r')\s+util=(?P<util>' + _NUM + r')$')
_PROJ = re.compile(
    r'^proj: cluster \((?P<cx>' + _NUM + r'),(?P<cy>' + _NUM + r')\) -> '
    r'\((?P<px>' + _NUM + r'),(?P<py>' + _NUM + r')\) score=(?P<score>' + _NUM + r')$')
_PROJGUARD = re.compile(
    r'^proj-guard: rejected projection -> \((?P<x>' + _NUM + r'),(?P<y>' + _NUM +
    r')\) tile=\((?P<ti>-?\d+), (?P<tj>-?\d+)\) unknown=(?P<unk>\d+) \((?P<why>.*)\)$')
_MINHOLD = re.compile(
    r'^min-hold: kept target \((?P<x>' + _NUM + r'),(?P<y>' + _NUM + r')\) '
    r'age=(?P<age>' + _NUM + r')s < (?P<hold>' + _NUM + r')s over best '
    r'\((?P<bx>' + _NUM + r'),(?P<by>' + _NUM + r')\) \[suppressed switch #(?P<n>\d+)\]$')
_STUCK = re.compile(
    r'^stuck at target \((?P<x>' + _NUM + r'),(?P<y>' + _NUM + r')\); blacklisting\.$')
_STALE = re.compile(
    r'^WGF: dropped stale target at \((?P<x>' + _NUM + r'),(?P<y>' + _NUM + r')\)$')
_VISITMARK = re.compile(
    r'^visit-mark: tile=\((?P<ti>-?\d+), (?P<tj>-?\d+)\) '
    r'dwell=(?P<dwell>' + _NUM + r')s path=(?P<path>' + _NUM + r')m$')
_REACHED = re.compile(
    r'^target reached; tile=(?P<tile>\S+(?:, -?\d+\))?) visits=(?P<v>\d+)\s+'
    r'frontier=(?P<fr>\d+)\s+reduction=(?P<red>\S+)$')
_COMPLETE = re.compile(r'^EXPLORATION COMPLETE:')


def parse_line(raw):
    """Raw explorer log line -> event dict, or None if not a line of interest."""
    m = _PREFIX.match(raw.strip())
    if not m:
        return None
    ts = float(m.group(1))
    msg = m.group(2)

    s = _STATUS.match(msg)
    if s:
        tgt = s.group('tgt')
        pos, proj = None, False
        tm = _TGT.match(tgt)
        if tm:
            pos = (float(tm.group('x')), float(tm.group('y')))
            proj = tm.group('proj') is not None
        return dict(t='status', ts=ts, frontiers=int(s.group('fr')), pos=pos,
                    projected=proj, sent=int(s.group('sent')), blacklist=int(s.group('bl')),
                    suppressed=int(s.group('sup')), visited=int(s.group('vis')),
                    done=(s.group('done') == 'True'), air_c=int(s.group('ac')),
                    air_t=int(s.group('at')), gain_w=float(s.group('gw')),
                    gain_r=float(s.group('gr')))
    d = _DISKGAIN.match(msg)
    if d:
        return dict(t='diskgain', ts=ts, r=d.group('r'), local_unknown=int(d.group('lu')),
                    scaled_gain=float(d.group('sg')), util=float(d.group('util')))
    p = _PROJ.match(msg)
    if p:
        return dict(t='proj', ts=ts, cluster=(float(p.group('cx')), float(p.group('cy'))),
                    pos=(float(p.group('px')), float(p.group('py'))),
                    score=float(p.group('score')))
    pg = _PROJGUARD.match(msg)
    if pg:
        return dict(t='projguard', ts=ts, pos=(float(pg.group('x')), float(pg.group('y'))),
                    tile=(int(pg.group('ti')), int(pg.group('tj'))),
                    unknown=int(pg.group('unk')), why=pg.group('why'))
    mh = _MINHOLD.match(msg)
    if mh:
        return dict(t='minhold', ts=ts, pos=(float(mh.group('x')), float(mh.group('y'))),
                    age=float(mh.group('age')), hold=float(mh.group('hold')),
                    best=(float(mh.group('bx')), float(mh.group('by'))), n=int(mh.group('n')))
    st = _STUCK.match(msg)
    if st:
        return dict(t='stuck', ts=ts, pos=(float(st.group('x')), float(st.group('y'))))
    sl = _STALE.match(msg)
    if sl:
        return dict(t='stale', ts=ts, pos=(float(sl.group('x')), float(sl.group('y'))))
    vm = _VISITMARK.match(msg)
    if vm:
        return dict(t='visitmark', ts=ts, tile=(int(vm.group('ti')), int(vm.group('tj'))),
                    dwell=float(vm.group('dwell')), path=float(vm.group('path')))
    rc = _REACHED.match(msg)
    if rc:
        return dict(t='reached', ts=ts, tile=rc.group('tile'), visits=int(rc.group('v')),
                    frontier=int(rc.group('fr')), reduction=rc.group('red'))
    if _COMPLETE.match(msg):
        return dict(t='complete', ts=ts, msg=msg)
    return None


def _hhmmss(ts):
    return time.strftime('%H:%M:%S', time.localtime(ts))


def _fmt_pos(pos, proj=False):
    tag = 'proj' if proj else ''
    return '%s(%.1f,%.1f)' % (tag, pos[0], pos[1])


# ---------------------------------------------------------------------------
# Ledger engine (pure stdlib, no ROS -- reused by replay and live)
# ---------------------------------------------------------------------------
class GoalRecord:
    __slots__ = ('idx', 'pos', 'projected', 'chosen_ts', 'util', 'local_unknown',
                 'proj_score', 'frontiers', 'sent_at', 'dist', 'fate', 'fate_ts',
                 'fate_reason', 'min_hold', 'last_seen_ts', 'best_progress')

    def __init__(self, idx, pos, projected, ts):
        self.idx = idx
        self.pos = pos
        self.projected = projected
        self.chosen_ts = ts
        self.last_seen_ts = ts
        self.util = None
        self.local_unknown = None
        self.proj_score = None
        self.frontiers = None
        self.sent_at = None
        self.dist = None
        self.fate = None
        self.fate_ts = None
        self.fate_reason = ''
        self.min_hold = 0
        self.best_progress = None


class LedgerEngine:
    """Correlates parsed explorer events into per-goal lifecycle records and
    streams one compact feed line per event through `emit`."""

    def __init__(self, emit, match_radius=0.35, dist_fn=None):
        self.emit = emit
        self.match_radius = float(match_radius)
        self.dist_fn = dist_fn          # optional (x,y)->dist-from-robot (live/TF)
        self.records = []
        self.cur = None                 # current GoalRecord
        self.last_diskgain = None       # most recent (util, local_unknown)
        self.proj_scores = deque(maxlen=64)   # recent (pos, score)
        self.waypoint_authoritative = False
        # running counters
        self.n_projguard = 0
        self.n_stale = 0
        self.n_blacklist = 0
        self.n_reached = 0
        self.n_visitmark = 0
        self.n_minhold_switch = 0
        self.n_superseded = 0
        self.last_sent = 0
        self.last_visited = 0
        self.last_status_blacklist = 0
        self.done = False

    # -- helpers -----------------------------------------------------------
    def _near(self, a, b):
        return a is not None and b is not None and math.hypot(a[0] - b[0], a[1] - b[1]) <= self.match_radius

    def _proj_score_for(self, pos):
        best = None
        for p, sc in reversed(self.proj_scores):
            if self._near(p, pos):
                best = sc
                break
        return best

    def _finalize(self, rec, ts, fate, reason):
        if rec.fate is not None:
            return
        rec.fate = fate
        rec.fate_ts = ts
        rec.fate_reason = reason

    def _open(self, pos, projected, ts, frontiers=None, sent=None):
        # supersede the still-open current goal
        if self.cur is not None and self.cur.fate is None:
            self._finalize(self.cur, ts, 'SUPERSEDED', 'better candidate appeared')
            self.n_superseded += 1
            self._emit_fate(self.cur)
        rec = GoalRecord(len(self.records), pos, projected, ts)
        rec.frontiers = frontiers
        rec.sent_at = sent
        if self.last_diskgain is not None:
            rec.util, rec.local_unknown = self.last_diskgain
        rec.proj_score = self._proj_score_for(pos)
        if self.dist_fn is not None:
            try:
                rec.dist = self.dist_fn(pos)
            except Exception:
                rec.dist = None
        self.records.append(rec)
        self.cur = rec
        self._emit_chosen(rec)
        return rec

    # -- feed lines --------------------------------------------------------
    def _emit_chosen(self, rec):
        bits = ['%s CHOSEN #%d %s' % (_hhmmss(rec.chosen_ts), rec.idx,
                                      _fmt_pos(rec.pos, rec.projected))]
        if rec.util is not None:
            bits.append('util=%.0f' % rec.util)
        if rec.local_unknown is not None:
            bits.append('gain=%dunk' % rec.local_unknown)
        if rec.proj_score is not None:
            bits.append('score=%.0f' % rec.proj_score)
        if rec.dist is not None:
            bits.append('dist=%.1fm' % rec.dist)
        tail = ''
        if rec.frontiers is not None:
            tail = ' | frontiers=%d' % rec.frontiers
        self.emit(' '.join(bits) + tail)

    def _emit_fate(self, rec):
        dt = (rec.fate_ts - rec.chosen_ts) if rec.fate_ts else 0.0
        line = '%s %s %s after %.0fs' % (_hhmmss(rec.fate_ts or rec.chosen_ts),
                                         rec.fate, _fmt_pos(rec.pos, rec.projected), dt)
        if rec.fate_reason:
            line += ' -- %s' % rec.fate_reason
        self.emit(line)

    # -- main dispatch -----------------------------------------------------
    def on_waypoint(self, ts, x, y, z=None):
        """Authoritative CHOSEN trigger from /way_point (live)."""
        self.waypoint_authoritative = True
        pos = (x, y)
        if self.cur is not None and self.cur.fate is None and self._near(self.cur.pos, pos):
            self.cur.last_seen_ts = ts
            return
        self._open(pos, False, ts, frontiers=(self.cur.frontiers if self.cur else None),
                   sent=self.last_sent)

    def on_event(self, ev):
        t = ev['t']
        ts = ev['ts']
        if t == 'diskgain':
            self.last_diskgain = (ev['util'], ev['local_unknown'])
            return
        if t == 'proj':
            self.proj_scores.append((ev['pos'], ev['score']))
            return
        if t == 'status':
            self.last_sent = ev['sent']
            self.last_visited = ev['visited']
            self.last_status_blacklist = ev['blacklist']
            self.done = ev['done']
            pos = ev['pos']
            if pos is None:
                return
            # keep context fresh on the current goal
            if self.cur is not None and self.cur.fate is None and self._near(self.cur.pos, pos):
                self.cur.last_seen_ts = ts
                if self.cur.frontiers is None:
                    self.cur.frontiers = ev['frontiers']
                return
            if self.waypoint_authoritative:
                # /way_point owns CHOSEN; status only refreshes context
                return
            self._open(pos, ev['projected'], ts, frontiers=ev['frontiers'], sent=ev['sent'])
            return
        if t == 'minhold':
            self.n_minhold_switch = max(self.n_minhold_switch, ev['n'])
            rec = self.cur if (self.cur and self._near(self.cur.pos, ev['pos'])) else None
            if rec is not None:
                rec.min_hold = ev['n']
            self.emit('%s HELD %s vs best %s (age %.1fs<%.1fs) [suppressed switch #%d]' % (
                _hhmmss(ts), _fmt_pos(ev['pos']), _fmt_pos(ev['best']),
                ev['age'], ev['hold'], ev['n']))
            return
        if t == 'stuck':
            self.n_blacklist += 1
            rec = self.cur if (self.cur and self._near(self.cur.pos, ev['pos'])) else None
            if rec is None:
                rec = GoalRecord(len(self.records), ev['pos'], False, ts)
                rec.chosen_ts = ts
                self.records.append(rec)
            prog = ''
            if rec.best_progress is not None:
                prog = ', best approach %.1fm' % rec.best_progress
            self._finalize(rec, ts, 'BLACKLIST', 'no progress -- stuck%s' % prog)
            self._emit_fate(rec)
            if rec is self.cur:
                self.cur = None
            return
        if t == 'stale':
            self.n_stale += 1
            rec = self.cur if (self.cur and self._near(self.cur.pos, ev['pos'])) else None
            if rec is None:
                rec = GoalRecord(len(self.records), ev['pos'], False, ts)
                rec.chosen_ts = ts
                self.records.append(rec)
            self._finalize(rec, ts, 'DROPPED', 'stale -- failed WGF surface gate')
            self._emit_fate(rec)
            if rec is self.cur:
                self.cur = None
            return
        if t == 'reached':
            self.n_reached += 1
            if self.cur is not None and self.cur.fate is None:
                self._finalize(self.cur, ts, 'REACHED', 'tile=%s visits=%d frontier=%d' % (
                    ev['tile'], ev['visits'], ev['frontier']))
                self._emit_fate(self.cur)
                self.cur = None
            else:
                self.emit('%s REACHED tile=%s visits=%d frontier=%d' % (
                    _hhmmss(ts), ev['tile'], ev['visits'], ev['frontier']))
            return
        if t == 'visitmark':
            self.n_visitmark += 1
            self.emit('%s VISITED tile=%s dwell=%.1fs path=%.2fm' % (
                _hhmmss(ts), ev['tile'], ev['dwell'], ev['path']))
            return
        if t == 'projguard':
            self.n_projguard += 1
            # candidate-level rejection (never became a goal); log every 25th to
            # avoid flooding, but always count.
            if self.n_projguard <= 3 or self.n_projguard % 25 == 0:
                self.emit('%s REJECT-PROJ %s tile=%s unknown=%d (%s) [#%d]' % (
                    _hhmmss(ts), _fmt_pos(ev['pos']), ev['tile'], ev['unknown'],
                    ev['why'], self.n_projguard))
            return
        if t == 'complete':
            self.done = True
            self.emit('%s COMPLETE -- exploration latched done' % _hhmmss(ts))
            return

    # -- summary -----------------------------------------------------------
    def summary(self):
        lines = []
        lines.append('=' * 100)
        lines.append('GOAL LEDGER SUMMARY  (%d distinct goals)' % len(self.records))
        lines.append('=' * 100)
        hdr = '%-4s %-8s %-16s %-9s %-8s %-9s %-11s %-7s %s' % (
            'idx', 'chosen', 'position', 'util', 'gain', 'frontiers', 'fate', 'ttf(s)', 'reason')
        lines.append(hdr)
        lines.append('-' * 100)
        for r in self.records:
            ttf = ('%.0f' % (r.fate_ts - r.chosen_ts)) if (r.fate_ts and r.fate) else '-'
            reason = r.fate_reason
            if r.min_hold:
                reason = ('[held x%d] ' % r.min_hold) + reason
            lines.append('%-4d %-8s %-16s %-9s %-8s %-9s %-11s %-7s %s' % (
                r.idx, _hhmmss(r.chosen_ts), _fmt_pos(r.pos, r.projected),
                ('%.0f' % r.util) if r.util is not None else '-',
                ('%dunk' % r.local_unknown) if r.local_unknown is not None else '-',
                str(r.frontiers) if r.frontiers is not None else '-',
                r.fate or '(open)', ttf, reason))
        lines.append('-' * 100)
        fates = {}
        for r in self.records:
            fates[r.fate or '(open)'] = fates.get(r.fate or '(open)', 0) + 1
        lines.append('fate tally: ' + ', '.join('%s=%d' % kv for kv in sorted(fates.items())))
        lines.append(
            'counters: sent=%d visited=%d blacklists=%d stale-drops=%d reached=%d '
            'proj-guard-rejects=%d min-hold-suppressions=%d superseded=%d done=%s' % (
                self.last_sent, self.last_visited, self.n_blacklist, self.n_stale,
                self.n_reached, self.n_projguard, self.n_minhold_switch,
                self.n_superseded, self.done))
        lines.append('=' * 100)
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Offline replay
# ---------------------------------------------------------------------------
def replay(path, match_radius=0.35, out_path=None, quiet=False):
    feed = []

    def emit(line):
        feed.append(line)
        if not quiet:
            print(line)

    eng = LedgerEngine(emit, match_radius=match_radius)
    with open(path, 'r', errors='replace') as f:
        for raw in f:
            ev = parse_line(raw)
            if ev is not None:
                eng.on_event(ev)
    # close any still-open goal
    if eng.cur is not None and eng.cur.fate is None:
        eng._finalize(eng.cur, eng.cur.last_seen_ts, 'OPEN-AT-EOF', 'run ended while pursued')
    summary = eng.summary()
    print('\n' + summary)
    if out_path:
        with open(out_path, 'w') as f:
            f.write('nav2x goal ledger -- replay of %s\n\n' % path)
            f.write('\n'.join(feed))
            f.write('\n\n' + summary + '\n')
        print('\n[ledger written to %s]' % out_path)
    return eng


# ---------------------------------------------------------------------------
# Live ROS2 node
# ---------------------------------------------------------------------------
def _newest_log(pattern):
    matches = sorted(glob.glob(pattern), key=os.path.getmtime)
    return matches[-1] if matches else None


def run_live(args):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
    from geometry_msgs.msg import PointStamped
    from visualization_msgs.msg import Marker

    class GoalLedgerNode(Node):
        def __init__(self):
            super().__init__('nav2r_goal_ledger')
            self.declare_parameter('log_path', '')
            self.declare_parameter('log_glob', '/root/wgf_logs/*_explorer.log')
            self.declare_parameter('poll_hz', 5.0)
            self.declare_parameter('match_radius', 0.35)
            self.declare_parameter('use_waypoint', True)
            self.declare_parameter('waypoint_topic', '/way_point')
            self.declare_parameter('summary_out', '/root/nav2x_logs/live_goal_ledger.txt')
            gp = lambda n: self.get_parameter(n).value

            path = gp('log_path') or _newest_log(gp('log_glob'))
            if not path or not os.path.exists(path):
                self.get_logger().error('no explorer log found (log_path/%s)' % gp('log_glob'))
                raise SystemExit(2)
            self._path = path
            self._summary_out = gp('summary_out')
            self._fh = open(path, 'r', errors='replace')
            self._fh.seek(0, os.SEEK_END)   # only new lines from now
            self.eng = LedgerEngine(lambda ln: print(ln, flush=True),
                                    match_radius=float(gp('match_radius')))
            self.get_logger().info('goal ledger tailing %s' % path)

            if gp('use_waypoint'):
                self.create_subscription(PointStamped, gp('waypoint_topic'),
                                         self._on_wp, 10)
            rej_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.VOLATILE,
                                 history=HistoryPolicy.KEEP_LAST, depth=5)
            self.create_subscription(Marker, '/nvblox_explorer/rejected_marker',
                                     self._on_reject, rej_qos)
            self.create_timer(1.0 / max(0.5, float(gp('poll_hz'))), self._poll)

        def _on_wp(self, msg):
            ts = time.time()
            self.eng.on_waypoint(ts, msg.point.x, msg.point.y, msg.point.z)

        def _on_reject(self, msg):
            # red CUBE in ns 'rejected' = a blacklisted target's viz confirmation.
            if msg.ns == 'rejected' and msg.action == Marker.ADD:
                pass  # blacklist is already captured from the log's 'stuck' line

        def _poll(self):
            for raw in self._fh.readlines():
                ev = parse_line(raw)
                if ev is not None:
                    self.eng.on_event(ev)

        def dump_summary(self):
            s = self.eng.summary()
            print('\n' + s, flush=True)
            try:
                with open(self._summary_out, 'w') as f:
                    f.write('nav2x live goal ledger -- source %s\n\n' % self._path + s + '\n')
                print('\n[summary written to %s]' % self._summary_out, flush=True)
            except Exception as e:
                print('[summary write failed: %s]' % e, flush=True)

    rclpy.init()
    node = GoalLedgerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.dump_summary()
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=('live', 'replay'), default='live')
    ap.add_argument('--log', default='', help='explorer log path (replay: required; '
                                              'live: default newest /root/nav2x_logs/*.explorer.log)')
    ap.add_argument('--glob', default='/root/wgf_logs/*_explorer.log')
    ap.add_argument('--match-radius', type=float, default=0.35,
                    help='m; targets within this radius are the same goal (default 0.35)')
    ap.add_argument('--out', default='', help='write the ledger + summary to this file')
    ap.add_argument('--quiet', action='store_true', help='replay: suppress the streaming feed')
    # ROS passes its own args after --ros-args; ignore unknowns so both worlds coexist.
    args, _unknown = ap.parse_known_args()

    if args.mode == 'replay':
        path = args.log or _newest_log(args.glob)
        if not path or not os.path.exists(path):
            print('replay: no log found (pass --log)', file=sys.stderr)
            sys.exit(2)
        replay(path, match_radius=args.match_radius, out_path=(args.out or None),
               quiet=args.quiet)
    else:
        run_live(args)


if __name__ == '__main__':
    main()
