#!/usr/bin/env python3
"""nav2x_explore_metrics.py -- passive episode recorder for an S4 exploration run.

Subscribe-only.  Publishes NOTHING (no /way_point, no /cmd_vel, no /cmu_escape_cmd_vel),
so it cannot perturb the chain or the publisher audit.

Samples every --period wall seconds and appends one JSON line to --out:
  t_wall, t_sim, support cells / walkable cells, /map free / occ / unknown,
  frontier voxel count, robot xyz, cumulative path length, goal-status tallies
  (ACCEPTED / ARRIVED / ABORT / FAILED), escape-status tallies, gate counters,
  explorer-issued vs relay-received waypoint counts, |cmd_vel| activity.

Usage:
  python3 nav2x_explore_metrics.py --ros-args -p use_sim_time:=true -- \
      --out /root/nav2x_logs/expdune1_metrics.jsonl --period 30
"""

import argparse
import json
import math
import signal
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import String
import tf2_ros

LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
PLAIN = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                   history=HistoryPolicy.KEEP_LAST, depth=20)


class Metrics(Node):
    def __init__(self, args):
        super().__init__('nav2x_explore_metrics')
        self.args = args
        self.t0 = time.time()
        self.sim0 = None
        self.surface = None
        self.frontier_n = 0
        self.map = None
        self.status = {'ACCEPTED': 0, 'ARRIVED': 0, 'ABORT': 0, 'FAILED': 0, 'OTHER': 0}
        self.status_last = ''
        self.escape = {'STARTED': 0, 'ENDED': 0, 'other': 0}
        self.escape_last = ''
        self.gate_last = ''
        self.n_explorer_wp = 0
        self.n_relay_wp = 0
        self.explorer_goals = []      # unique-ish issued goals [(t_sim, x, y)]
        self.arrived_goals = []
        self.failed_goals = []
        self.path_len = 0.0
        self.prev_xy = None
        self.cmd_nonzero = 0
        self.cmd_total = 0

        self.create_subscription(PointCloud2, '/nvblox_live/support_surface',
                                 self._on_surface, LATCHED)
        self.create_subscription(PointCloud2, '/nvblox_live/frontier_voxels',
                                 self._on_frontier, LATCHED)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, LATCHED)
        self.create_subscription(String, '/nav2x/goal_status', self._on_status, PLAIN)
        self.create_subscription(String, '/nav2x/escape_status', self._on_escape, PLAIN)
        self.create_subscription(String, '/nav2x/explore_gate_status',
                                 lambda m: setattr(self, 'gate_last', m.data), PLAIN)
        self.create_subscription(PointStamped, '/nav2x/explorer_way_point',
                                 self._on_exp_wp, PLAIN)
        self.create_subscription(PointStamped, '/way_point', self._on_relay_wp, PLAIN)
        self.create_subscription(Twist, '/cmd_vel', self._on_cmd, PLAIN)
        self.buf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.buf, self)
        self.create_timer(1.0, self._tick_pose)
        self.create_timer(float(args.period), self._sample)
        self.get_logger().info('metrics recording -> %s' % args.out)

    # -------------------------------------------------------------- callbacks
    def _on_surface(self, msg):
        try:
            a = pc2.read_points(msg, field_names=('x', 'y', 'z', 'walk'), skip_nans=True)
            w = np.asarray(a['walk'], dtype=np.float32)
            z = np.asarray(a['z'], dtype=np.float32)
            self.surface = (int(len(w)), int((w > 0.5).sum()),
                            float(z.min()) if len(z) else 0.0,
                            float(z.max()) if len(z) else 0.0)
        except Exception:
            pass

    def _on_frontier(self, msg):
        self.frontier_n = int(msg.width * msg.height)

    def _on_map(self, msg):
        arr = np.asarray(msg.data, dtype=np.int16)
        self.map = (int(msg.info.width), int(msg.info.height),
                    int((arr == 0).sum()), int((arr >= 50).sum()), int((arr < 0).sum()))

    def _on_status(self, msg):
        t = msg.data.strip()
        self.status_last = t
        for k in ('ACCEPTED', 'ARRIVED', 'ABORT', 'FAILED'):
            if t.startswith(k):
                self.status[k] += 1
                if k == 'ARRIVED':
                    self.arrived_goals.append([round(self._tsim(), 1), t])
                if k == 'FAILED':
                    self.failed_goals.append([round(self._tsim(), 1), t])
                break
        else:
            self.status['OTHER'] += 1

    def _on_escape(self, msg):
        # nav2x_stall_escape.py emits "ESCAPE_START #n reason=...", "ESCAPE_END #n why=..."
        # and "SUPPRESSED ... reason=..." -- match those exact tokens, not the log-line
        # wording ("ESCAPE #1 STARTED"), which is a different string.
        t = msg.data.strip()
        self.escape_last = t
        if t.startswith('ESCAPE_START'):
            self.escape['STARTED'] += 1
        elif t.startswith('ESCAPE_END'):
            self.escape['ENDED'] += 1
        else:
            self.escape['other'] += 1

    def _on_exp_wp(self, msg):
        self.n_explorer_wp += 1
        xy = (round(msg.point.x, 2), round(msg.point.y, 2))
        if not self.explorer_goals or \
                math.hypot(xy[0] - self.explorer_goals[-1][1],
                           xy[1] - self.explorer_goals[-1][2]) > 0.15:
            self.explorer_goals.append([round(self._tsim(), 1), xy[0], xy[1]])

    def _on_relay_wp(self, msg):
        self.n_relay_wp += 1

    def _on_cmd(self, msg):
        self.cmd_total += 1
        if abs(msg.linear.x) > 1e-4 or abs(msg.angular.z) > 1e-4:
            self.cmd_nonzero += 1

    # ------------------------------------------------------------------ utils
    def _tsim(self):
        s = self.get_clock().now().nanoseconds * 1e-9
        if self.sim0 is None:
            self.sim0 = s
        return s - self.sim0

    def _tick_pose(self):
        try:
            tf = self.buf.lookup_transform('map', 'base_link', rclpy.time.Time())
        except Exception:
            return
        t = tf.transform.translation
        xy = (t.x, t.y)
        if self.prev_xy is not None:
            d = math.hypot(xy[0] - self.prev_xy[0], xy[1] - self.prev_xy[1])
            if d < 1.0:            # reject TF jumps
                self.path_len += d
        self.prev_xy = xy
        self.z = t.z

    def _sample(self):
        rec = {
            't_wall': round(time.time() - self.t0, 1),
            't_sim': round(self._tsim(), 1),
            'support_cells': self.surface[0] if self.surface else 0,
            'walkable_cells': self.surface[1] if self.surface else 0,
            'support_z': [round(self.surface[2], 2), round(self.surface[3], 2)] if self.surface else None,
            'frontier_voxels': self.frontier_n,
            'map': {'w': self.map[0], 'h': self.map[1], 'free': self.map[2],
                    'occ': self.map[3], 'unknown': self.map[4]} if self.map else None,
            'robot': [round(self.prev_xy[0], 2), round(self.prev_xy[1], 2)] if self.prev_xy else None,
            'path_len': round(self.path_len, 2),
            'goal_status': dict(self.status),
            'status_last': self.status_last,
            'escape': dict(self.escape),
            'escape_last': self.escape_last,
            'gate': self.gate_last,
            'wp_explorer': self.n_explorer_wp,
            'wp_relay': self.n_relay_wp,
            'unique_goals': len(self.explorer_goals),
            'cmd': [self.cmd_nonzero, self.cmd_total],
        }
        with open(self.args.out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        self.get_logger().info(
            "t=%.0fs sim=%.0fs support=%d walk=%d free=%d occ=%d fr=%d goals=%d "
            "arr=%d fail=%d esc=%d path=%.1fm"
            % (rec['t_wall'], rec['t_sim'], rec['support_cells'], rec['walkable_cells'],
               rec['map']['free'] if rec['map'] else -1,
               rec['map']['occ'] if rec['map'] else -1,
               rec['frontier_voxels'], rec['unique_goals'],
               self.status['ARRIVED'], self.status['FAILED'],
               self.escape['STARTED'], self.path_len))

    def final(self):
        return {'explorer_goals': self.explorer_goals,
                'arrived': self.arrived_goals, 'failed': self.failed_goals,
                'path_len': round(self.path_len, 2), 'goal_status': dict(self.status),
                'escape': dict(self.escape), 'gate': self.gate_last}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/root/nav2x_logs/explore_metrics.jsonl')
    ap.add_argument('--period', type=float, default=30.0)
    args = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])

    # SIGTERM would otherwise kill the process outright and skip the `finally` that
    # writes the .final summary.  Turn it into the same exception SIGINT raises.
    def _term(_sig, _frm):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, _term)

    rclpy.init()
    n = Metrics(args)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            with open(args.out + '.final', 'w') as f:
                json.dump(n.final(), f, indent=1)
        except Exception:
            pass
        try:
            n.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
