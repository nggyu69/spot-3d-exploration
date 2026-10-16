#!/usr/bin/env python3
"""nav2x_footprint_watch.py -- catch the MPPI "Optimizer fail to compute path" cause live.

Subscribe-only.  Publishes nothing.

Every --period seconds it samples, at the SAME instant:
  * /local_costmap/costmap  -- how many cells of the MPPI footprint rectangle are LETHAL
    (>=253) or inflated (>0).  A footprint already in collision invalidates all 2000
    rollouts and MPPI aborts outright (plan 9.11).
  * /map (nvblox)           -- how many of the same footprint cells are occupied there.
    This separates the two possible marking sources: /map feeds the static_layer,
    /scan feeds the obstacle_layer.  dune_world has no walls, so if lethal cells show up
    in the local costmap while /map is also occupied under the robot, the source is the
    nvblox observation-edge artifact, not p2l self-marking.
  * /scan nearest return, to rule the obstacle layer in or out.

Writes a JSONL line ONLY when footprint_lethal > 0 (plus one heartbeat every
--heartbeat samples), so the file stays small and every line is an incident.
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
from rclpy.qos import (QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy,
                       qos_profile_sensor_data)
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
import tf2_ros

FOOTPRINT = [(0.48, 0.18), (0.48, -0.18), (-0.48, -0.18), (-0.48, 0.18)]
HALF_L, HALF_W = 0.48, 0.18


class Watch(Node):
    def __init__(self, args):
        super().__init__('nav2x_footprint_watch')
        self.args = args
        self.cm = None
        self.mp = None
        self.scan = None
        self.n = 0
        self.n_incident = 0
        q = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=QoSReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/local_costmap/costmap',
                                 lambda m: setattr(self, 'cm', m), q)
        self.create_subscription(OccupancyGrid, '/map', lambda m: setattr(self, 'mp', m), q)
        self.create_subscription(LaserScan, '/scan', lambda m: setattr(self, 'scan', m),
                                 qos_profile_sensor_data)
        self.buf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.buf, self)
        self.create_timer(float(args.period), self._tick)
        self.get_logger().info('footprint watch -> %s' % args.out)

    def _pose(self):
        tf = self.buf.lookup_transform('map', 'base_link', rclpy.time.Time())
        t = tf.transform.translation
        r = tf.transform.rotation
        yaw = math.atan2(2.0 * (r.w * r.z + r.x * r.y),
                         1.0 - 2.0 * (r.y * r.y + r.z * r.z))
        return t.x, t.y, yaw

    @staticmethod
    def _cells(grid, x, y, yaw):
        """Footprint cell values in an OccupancyGrid, robot at (x, y, yaw) in ITS frame."""
        info = grid.info
        g = np.asarray(grid.data, dtype=np.int16).reshape(info.height, info.width)
        res = info.resolution
        ox, oy = info.origin.position.x, info.origin.position.y
        vals = []
        c, s = math.cos(yaw), math.sin(yaw)
        n_l = int(HALF_L / res) + 1
        n_w = int(HALF_W / res) + 1
        for i in range(-n_l, n_l + 1):
            for j in range(-n_w, n_w + 1):
                bx, by = i * res, j * res
                if abs(bx) > HALF_L or abs(by) > HALF_W:
                    continue
                wx = x + c * bx - s * by
                wy = y + s * bx + c * by
                ci = int((wy - oy) / res)
                cj = int((wx - ox) / res)
                if 0 <= ci < g.shape[0] and 0 <= cj < g.shape[1]:
                    vals.append(int(g[ci, cj]))
        return vals

    def _tick(self):
        self.n += 1
        if self.cm is None:
            return
        try:
            x, y, yaw = self._pose()
        except Exception:
            return
        # The published local costmap is an OccupancyGrid produced by the cost translation
        # table: 100 == LETHAL(254), 99 == INSCRIBED(253), -1 == NO_INFORMATION(255),
        # 1..98 == inflated.  These must be counted SEPARATELY: "unknown under the
        # footprint" and "lethal under the footprint" are different diagnoses and only
        # the second is a real obstacle.
        cmv = self._cells(self.cm, x, y, yaw)
        lethal = sum(1 for v in cmv if v == 100)
        inscribed = sum(1 for v in cmv if v == 99)
        unknown = sum(1 for v in cmv if v < 0)
        inflated = sum(1 for v in cmv if 0 < v < 99)
        mpv = self._cells(self.mp, x, y, yaw) if self.mp is not None else []
        mocc = sum(1 for v in mpv if v >= 50)
        munk = sum(1 for v in mpv if v < 0)
        near = None
        if self.scan is not None:
            r = np.asarray(self.scan.ranges, dtype=np.float32)
            r = r[np.isfinite(r)]
            r = r[r > 0.01]
            near = round(float(r.min()), 2) if len(r) else None
        # MPPI's CostCritic invalidates a rollout on LETHAL or INSCRIBED, not on
        # NO_INFORMATION when track_unknown_space is false -- so the incident test is
        # lethal+inscribed.  Unknown is recorded alongside because it is the competing
        # hypothesis and has to be able to be ruled out.
        blocking = lethal + inscribed
        incident = blocking > 0
        if incident:
            self.n_incident += 1
        if incident or (self.n % max(1, self.args.heartbeat) == 0):
            rec = {'t': round(time.time(), 1), 'robot': [round(x, 2), round(y, 2), round(yaw, 2)],
                   'fp_cells': len(cmv), 'fp_lethal': lethal, 'fp_inscribed': inscribed,
                   'fp_unknown': unknown, 'fp_inflated': inflated,
                   'map_fp_cells': len(mpv), 'map_fp_occ': mocc, 'map_fp_unknown': munk,
                   'scan_near': near, 'incident': incident, 'n_incident': self.n_incident}
            with open(self.args.out, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            if incident:
                self.get_logger().warn(
                    'FOOTPRINT BLOCKING %d/%d (lethal %d inscribed %d unknown %d) at '
                    '(%.2f,%.2f)  /map occ %d unk %d  scan_near %s'
                    % (blocking, len(cmv), lethal, inscribed, unknown, x, y, mocc, munk, near))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/root/nav2x_logs/footprint_watch.jsonl')
    ap.add_argument('--period', type=float, default=1.0)
    ap.add_argument('--heartbeat', type=int, default=60)
    args = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    rclpy.init()
    n = Watch(args)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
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
