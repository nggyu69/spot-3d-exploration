#!/usr/bin/env python3
"""nav2x_goal_place_probe.py -- SUBSCRIBE-ONLY forensics for the S4 gf-vs-v1 A/B.

Answers, per issued explorer goal, the question "is this goal AT the frontier or
sitting in already-known-free space?" with numbers:

  d_frontier_xy   distance from the goal to the NEAREST frontier voxel in the most
                  recent /nvblox_live/frontier_voxels cloud (metres, xy).
  n_fr_r1 / r2    frontier voxels within 1.0 m / 2.0 m of the goal.
  d_unknown       distance from the goal to the nearest UNKNOWN (-1) cell of the
                  nvblox /map OccupancyGrid, searched in a +/-6 m window.
                  A goal deep in already-swept free space has a LARGE d_unknown.
  free/unk/occ    composition of the /map disc of radius `disc_r` around the goal.

It PUBLISHES NOTHING (no publisher of any kind is created). It only subscribes to
/nav2x/explorer_way_point, /nvblox_live/frontier_voxels and /map, and appends JSONL.
"""
import argparse, json, math, sys
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import OccupancyGrid
from sensor_msgs_py import point_cloud2 as pc2


class GoalPlaceProbe(Node):
    def __init__(self, out, disc_r, win_m, min_move):
        super().__init__('nav2x_goal_place_probe')
        self.out = open(out, 'a', buffering=1)
        self.disc_r = disc_r
        self.win_m = win_m
        self.min_move = min_move
        self.fr = np.zeros((0, 3), dtype=np.float32)
        self.fr_n = 0
        self.grid = None          # np.int8 2D
        self.res = self.ox = self.oy = None
        self.last_xy = None
        self.n_goals = 0
        self.n_unique = 0

        latched = QoSProfile(depth=1,
                             history=QoSHistoryPolicy.KEEP_LAST,
                             reliability=QoSReliabilityPolicy.RELIABLE,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(PointCloud2, '/nvblox_live/frontier_voxels',
                                 self._on_fr, latched)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(PointStamped, '/nav2x/explorer_way_point',
                                 self._on_goal, 10)
        self.create_timer(60.0, self._hb)
        self.get_logger().info(f"goal-place probe up (subscribe-only) -> {out}")

    # ---------------- inputs ----------------
    def _on_fr(self, msg):
        try:
            a = pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        except Exception as e:
            self.get_logger().warn(f"frontier parse failed: {e}")
            return
        n = len(a['x'])
        self.fr_n = n
        self.fr = (np.stack([a['x'], a['y'], a['z']], axis=-1).astype(np.float32)
                   if n else np.zeros((0, 3), dtype=np.float32))

    def _on_map(self, msg):
        self.res = msg.info.resolution
        self.ox = msg.info.origin.position.x
        self.oy = msg.info.origin.position.y
        self.grid = np.asarray(msg.data, dtype=np.int8).reshape(msg.info.height,
                                                                msg.info.width)

    # ---------------- per-goal work ----------------
    def _map_probe(self, gx, gy):
        """Return (d_unknown, free, unk, occ) for the disc around (gx,gy)."""
        if self.grid is None:
            return None, None, None, None
        h, w = self.grid.shape
        cx = int((gx - self.ox) / self.res)
        cy = int((gy - self.oy) / self.res)
        wc = int(self.win_m / self.res)
        x0, x1 = max(0, cx - wc), min(w, cx + wc + 1)
        y0, y1 = max(0, cy - wc), min(h, cy + wc + 1)
        if x0 >= x1 or y0 >= y1:
            return None, None, None, None
        sub = self.grid[y0:y1, x0:x1]
        ys, xs = np.mgrid[y0:y1, x0:x1]
        wx = self.ox + (xs + 0.5) * self.res
        wy = self.oy + (ys + 0.5) * self.res
        d2 = (wx - gx) ** 2 + (wy - gy) ** 2
        # nearest unknown in window
        um = (sub < 0)
        d_unk = float(math.sqrt(d2[um].min())) if um.any() else float(self.win_m)
        # disc composition
        disc = d2 <= self.disc_r ** 2
        dv = sub[disc]
        tot = int(dv.size) or 1
        return (d_unk,
                round(float((dv == 0).sum()) / tot, 4),
                round(float((dv < 0).sum()) / tot, 4),
                round(float((dv > 0).sum()) / tot, 4))

    def _on_goal(self, msg):
        gx, gy, gz = msg.point.x, msg.point.y, msg.point.z
        self.n_goals += 1
        unique = (self.last_xy is None or
                  math.hypot(gx - self.last_xy[0], gy - self.last_xy[1]) > self.min_move)
        if unique:
            self.n_unique += 1
        self.last_xy = (gx, gy)

        rec = {'t': self.get_clock().now().nanoseconds * 1e-9,
               'xyz': [round(gx, 3), round(gy, 3), round(gz, 3)],
               'unique': bool(unique), 'fr_n': self.fr_n}
        if self.fr.shape[0]:
            dxy = np.hypot(self.fr[:, 0] - gx, self.fr[:, 1] - gy)
            rec['d_frontier_xy'] = round(float(dxy.min()), 3)
            d3 = np.sqrt(dxy ** 2 + (self.fr[:, 2] - gz) ** 2)
            rec['d_frontier_3d'] = round(float(d3.min()), 3)
            rec['n_fr_r1'] = int((dxy <= 1.0).sum())
            rec['n_fr_r2'] = int((dxy <= 2.0).sum())
        d_unk, fr_, un_, oc_ = self._map_probe(gx, gy)
        if d_unk is not None:
            rec['d_unknown'] = round(d_unk, 3)
            rec['disc_free'] = fr_
            rec['disc_unknown'] = un_
            rec['disc_occ'] = oc_
        self.out.write(json.dumps(rec) + '\n')

    def _hb(self):
        self.get_logger().info(
            f"probe: goals={self.n_goals} unique={self.n_unique} frontier_pts={self.fr_n} "
            f"map={'y' if self.grid is not None else 'n'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/root/nav2x_logs/goal_place.jsonl')
    ap.add_argument('--disc_r', type=float, default=1.0)
    ap.add_argument('--win_m', type=float, default=6.0)
    ap.add_argument('--min_move', type=float, default=0.3)
    # strip --ros-args/-p/-- so argparse sees only our own flags
    argv = rclpy.utilities.remove_ros_args(sys.argv)
    argv = [a for a in argv[1:] if a != '--']
    args, _unknown = ap.parse_known_args(argv)
    rclpy.init(args=sys.argv)
    n = GoalPlaceProbe(args.out, args.disc_r, args.win_m, args.min_move)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.out.flush()
        n.out.close()
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
