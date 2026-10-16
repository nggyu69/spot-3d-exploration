#!/usr/bin/env python3
"""nav2x_cand_place_probe.py -- SUBSCRIBE-ONLY forensics for the S4 gf-vs-v1 A/B,
CANDIDATE-CLOUD layer (companion to nav2x_goal_place_probe.py, which covers the
single ISSUED goal).

Answers the question the user actually asked in RViz: "are the GREEN candidate
markers sitting in free space instead of on the frontier?"  Per publish of
/nvblox_explorer/goal_candidates it records, for every marker in the array and
broken out by marker CLASS (colour):

  d_frontier_xy   distance from the candidate to the NEAREST frontier voxel in the
                  most recent /nvblox_live/frontier_voxels cloud (metres, xy).
  le05 / le1 ...  how many candidates are near-frontier (<=0.5 m) vs interior.
  green_d         the full per-candidate distance list for the ACCEPTED (green)
                  class -- the markers the user was looking at.
  green_disc_*    /map composition of a disc around a sample of green candidates,
                  so "in free space" is substantiated on the occupancy grid too.

Colour classes are identical in nvblox_explorer.py (v1) and nvblox_explorer_gf.py,
so the same classifier serves both the episode and the v1 control run.

It PUBLISHES NOTHING (no publisher of any kind is created).
"""
import argparse, json, math, sys
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import MarkerArray
from sensor_msgs_py import point_cloud2 as pc2

# (r,g,b) rounded to 2dp -> class name. Alpha separates 'visited' (0.95) from
# 'gate3' (0.6), which share a grey-ish rgb.
COLOR_CLASS = {
    (0.10, 0.90, 0.10): 'accepted',
    (0.00, 0.85, 1.00): 'proj',
    (1.00, 0.85, 0.00): 'suppressed',
    (0.55, 0.55, 0.55): 'visited',
    (0.90, 0.10, 0.10): 'gate0',
    (0.95, 0.55, 0.10): 'gate1',
    (0.55, 0.10, 0.85): 'gate2',
    (0.50, 0.50, 0.50): 'gate3',
}


def classify(c):
    key = (round(c.r, 2), round(c.g, 2), round(c.b, 2))
    return COLOR_CLASS.get(key, 'other')


def dstats(d):
    """Summary of a distance array."""
    if d.size == 0:
        return None
    return {
        'n': int(d.size),
        'min': round(float(d.min()), 3),
        'mean': round(float(d.mean()), 3),
        'med': round(float(np.median(d)), 3),
        'p90': round(float(np.percentile(d, 90)), 3),
        'max': round(float(d.max()), 3),
        'le025': int((d <= 0.25).sum()),
        'le05': int((d <= 0.5).sum()),
        'le1': int((d <= 1.0).sum()),
        'le2': int((d <= 2.0).sum()),
        'gt2': int((d > 2.0).sum()),
    }


class CandPlaceProbe(Node):
    def __init__(self, out, period, disc_r, green_sample):
        super().__init__('nav2x_cand_place_probe')
        self.out = open(out, 'a', buffering=1)
        self.period = period
        self.disc_r = disc_r
        self.green_sample = green_sample
        self.fr = np.zeros((0, 3), dtype=np.float32)
        self.fr_n = 0
        self.grid = None
        self.res = self.ox = self.oy = None
        self.t_last = -1e9
        self.n_msgs = 0
        self.n_written = 0

        latched = QoSProfile(depth=1,
                             history=QoSHistoryPolicy.KEEP_LAST,
                             reliability=QoSReliabilityPolicy.RELIABLE,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(PointCloud2, '/nvblox_live/frontier_voxels',
                                 self._on_fr, latched)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(MarkerArray, '/nvblox_explorer/goal_candidates',
                                 self._on_cand, 1)
        self.create_timer(60.0, self._hb)
        self.get_logger().info(f"cand-place probe up (subscribe-only) -> {out}")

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

    def _disc(self, gx, gy):
        """(free, unknown, occ) fractions of the /map disc around (gx,gy)."""
        if self.grid is None:
            return None
        h, w = self.grid.shape
        cx = int((gx - self.ox) / self.res)
        cy = int((gy - self.oy) / self.res)
        wc = max(1, int(self.disc_r / self.res))
        x0, x1 = max(0, cx - wc), min(w, cx + wc + 1)
        y0, y1 = max(0, cy - wc), min(h, cy + wc + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        sub = self.grid[y0:y1, x0:x1]
        ys, xs = np.mgrid[y0:y1, x0:x1]
        d2 = ((self.ox + (xs + 0.5) * self.res - gx) ** 2 +
              (self.oy + (ys + 0.5) * self.res - gy) ** 2)
        dv = sub[d2 <= self.disc_r ** 2]
        tot = int(dv.size) or 1
        return (round(float((dv == 0).sum()) / tot, 4),
                round(float((dv < 0).sum()) / tot, 4),
                round(float((dv > 0).sum()) / tot, 4))

    def _on_cand(self, msg):
        self.n_msgs += 1
        t = self.get_clock().now().nanoseconds * 1e-9
        if t - self.t_last < self.period:
            return
        self.t_last = t

        pts, cls = [], []
        for m in msg.markers:
            if m.action != 0:          # skip DELETEALL / DELETE
                continue
            pts.append((m.pose.position.x, m.pose.position.y, m.pose.position.z))
            cls.append(classify(m.color))
        if not pts:
            rec = {'t': round(t, 2), 'n_markers': 0, 'fr_n': self.fr_n, 'classes': {}}
            self.out.write(json.dumps(rec) + '\n')
            self.n_written += 1
            return

        P = np.asarray(pts, dtype=np.float32)
        C = np.asarray(cls)
        rec = {'t': round(t, 2), 'n_markers': int(P.shape[0]), 'fr_n': self.fr_n,
               'classes': {}}

        if self.fr.shape[0]:
            # (n_cand, n_frontier) xy distances -> nearest per candidate
            dxy = np.sqrt((P[:, None, 0] - self.fr[None, :, 0]) ** 2 +
                          (P[:, None, 1] - self.fr[None, :, 1]) ** 2).min(axis=1)
            rec['all'] = dstats(dxy)
            for name in sorted(set(cls)):
                s = dstats(dxy[C == name])
                if s:
                    rec['classes'][name] = s
            g = dxy[C == 'accepted']
            if g.size:
                rec['green_d'] = [round(float(v), 2) for v in g]
        else:
            rec['classes'] = {name: {'n': int((C == name).sum())}
                              for name in sorted(set(cls))}

        # /map composition around a sample of the green candidates
        gi = np.flatnonzero(C == 'accepted')
        if gi.size and self.grid is not None:
            if gi.size > self.green_sample:
                gi = gi[np.linspace(0, gi.size - 1, self.green_sample).astype(int)]
            fr_, un_, oc_ = [], [], []
            for i in gi:
                d = self._disc(float(P[i, 0]), float(P[i, 1]))
                if d:
                    fr_.append(d[0]); un_.append(d[1]); oc_.append(d[2])
            if fr_:
                rec['green_disc_free'] = round(float(np.mean(fr_)), 4)
                rec['green_disc_unknown'] = round(float(np.mean(un_)), 4)
                rec['green_disc_occ'] = round(float(np.mean(oc_)), 4)
                rec['green_disc_n'] = len(fr_)

        self.out.write(json.dumps(rec) + '\n')
        self.n_written += 1

    def _hb(self):
        self.get_logger().info(
            f"cand-probe: msgs={self.n_msgs} written={self.n_written} "
            f"frontier_pts={self.fr_n} map={'y' if self.grid is not None else 'n'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/root/nav2x_logs/cand_place.jsonl')
    ap.add_argument('--period', type=float, default=2.0)
    ap.add_argument('--disc_r', type=float, default=1.0)
    ap.add_argument('--green_sample', type=int, default=60)
    argv = rclpy.utilities.remove_ros_args(sys.argv)
    argv = [a for a in argv[1:] if a != '--']
    args, _unknown = ap.parse_known_args(argv)
    rclpy.init(args=sys.argv)
    n = CandPlaceProbe(args.out, args.period, args.disc_r, args.green_sample)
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
