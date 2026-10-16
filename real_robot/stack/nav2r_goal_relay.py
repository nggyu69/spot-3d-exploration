#!/usr/bin/env python3
"""nav2r_goal_relay.py -- REAL-Spot port of nav2x_goal_relay2.py (A* mini-global goal relay).

Byte-for-byte the same A* logic as nav2x_goal_relay2.py -- take the explorer's (or a click's)
sparse /way_point, plan an A* route on the nvblox /map OccupancyGrid, and hand MPPI ONE FollowPath
goal whose END is the ACTUAL goal, preempting on each new goal, and STOP resending once inside
ARRIVE_RADIUS (settle/stop, no creep). Anti-churn (goal-change / MIN_RESEND_DT + diverge / drift)
is unchanged -- constant preemption made MPPI never commit to a maneuver.

REAL DELTAS (all env defaults; nothing else touched):
  TARGET_FRAME  odom -> spot/odom   (MPPI local_costmap global_frame; MUST equal nav2r_mppi.yaml
                                     local_costmap.global_frame)
  BASE_FRAME    base_link -> spot/body   (real odom child frame)
  USE_SIM_TIME  env, default false   (real robot has no /clock; the sim node hardcoded True)
  MAP_FRAME stays `map` (nvblox target_frame:=map). map->spot/odom comes from rtabmap.

Planner (unchanged): /map is nav_msgs/OccupancyGrid (-1 unknown, 0 free, 100 occupied); occupied
>= OCC_THRESH is blocked and inflated by INFLATE_CELLS; unknown(-1) is TRAVERSABLE for seeding
(exploration goals sit in unknown). 8-connected octile A* from the robot cell to the goal cell,
both snapped to the nearest traversable cell. Straight-line fallback only when: no map yet,
start/goal out of grid, or A* finds no route.

Env (superset of nav2x_goal_relay2.py):
  WAYPOINT_TOPIC (/way_point)  MAP_TOPIC (/map)  MAP_FRAME (map)
  TARGET_FRAME (spot/odom)     BASE_FRAME (spot/body)   USE_SIM_TIME (false)
  SEED_PATH_TOPIC (/nav2x/seed_path)
  ACTION_NAME (/follow_path)  CONTROLLER_ID (FollowPath)  GOAL_CHECKER_ID (general_goal_checker)
  ARRIVE_RADIUS (0.35)  RESEND_DT (0.5)  PLAN_DT (1.0)  SAMPLE_DS (0.15)
  MIN_RESEND_DT (2.0)  DIVERGE_M (0.3)  DRIFT_M (0.3)
  OCC_THRESH (50)  INFLATE_CELLS (2)  SNAP_CELLS (6)  MAX_EXPAND (250000)
  LOG_DIR / PREFIX
"""
import heapq
import math
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.duration import Duration
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Path, OccupancyGrid
from nav2_msgs.action import FollowPath
import tf2_ros
from tf2_geometry_msgs import do_transform_point

WAYPOINT_TOPIC = os.environ.get("WAYPOINT_TOPIC", "/way_point")
MAP_TOPIC = os.environ.get("MAP_TOPIC", "/map")
MAP_FRAME = os.environ.get("MAP_FRAME", "map")
TARGET_FRAME = os.environ.get("TARGET_FRAME", "spot/odom")
BASE_FRAME = os.environ.get("BASE_FRAME", "spot/body")
USE_SIM_TIME = os.environ.get("USE_SIM_TIME", "false").lower() in ("1", "true", "yes")
SEED_PATH_TOPIC = os.environ.get("SEED_PATH_TOPIC", "/nav2x/seed_path")
ACTION_NAME = os.environ.get("ACTION_NAME", "/follow_path")
CONTROLLER_ID = os.environ.get("CONTROLLER_ID", "FollowPath")
GOAL_CHECKER_ID = os.environ.get("GOAL_CHECKER_ID", "general_goal_checker")
ARRIVE_RADIUS = float(os.environ.get("ARRIVE_RADIUS", "0.35"))
RESEND_DT = float(os.environ.get("RESEND_DT", "0.5"))
PLAN_DT = float(os.environ.get("PLAN_DT", "1.0"))
SAMPLE_DS = float(os.environ.get("SAMPLE_DS", "0.15"))
MIN_RESEND_DT = float(os.environ.get("MIN_RESEND_DT", "2.0"))  # floor between FollowPath re-sends
DIVERGE_M = float(os.environ.get("DIVERGE_M", "0.3"))          # replan-vs-sent path gap to re-send
DRIFT_M = float(os.environ.get("DRIFT_M", "0.3"))              # robot drift off the sent path to re-send
OCC_THRESH = int(os.environ.get("OCC_THRESH", "50"))
INFLATE_CELLS = int(os.environ.get("INFLATE_CELLS", "2"))
SNAP_CELLS = int(os.environ.get("SNAP_CELLS", "6"))
MAX_EXPAND = int(os.environ.get("MAX_EXPAND", "250000"))

_SQRT2 = math.sqrt(2.0)
_NEIGH = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
          (-1, -1, _SQRT2), (-1, 1, _SQRT2), (1, -1, _SQRT2), (1, 1, _SQRT2)]


def _inflate(blocked, k):
    """8-connected binary dilation of `blocked` (bool [ny,nx]) by k cells, numpy-only."""
    if k <= 0:
        return blocked
    out = blocked
    for _ in range(k):
        nb = out.copy()
        nb[:-1, :] |= out[1:, :]
        nb[1:, :] |= out[:-1, :]
        nb[:, :-1] |= out[:, 1:]
        nb[:, 1:] |= out[:, :-1]
        nb[:-1, :-1] |= out[1:, 1:]
        nb[1:, 1:] |= out[:-1, :-1]
        nb[:-1, 1:] |= out[1:, :-1]
        nb[1:, :-1] |= out[:-1, 1:]
        out = nb
    return out


class Grid:
    """Immutable view of one OccupancyGrid: blocked mask + world<->cell mapping (map frame)."""

    def __init__(self, msg: OccupancyGrid):
        self.res = msg.info.resolution
        self.nx = msg.info.width
        self.ny = msg.info.height
        self.x0 = msg.info.origin.position.x
        self.y0 = msg.info.origin.position.y
        data = np.asarray(msg.data, dtype=np.int16).reshape(self.ny, self.nx)  # [row(y), col(x)]
        self.blocked = _inflate(data >= OCC_THRESH, INFLATE_CELLS)

    def world_to_cell(self, wx, wy):
        c = int((wx - self.x0) / self.res)
        r = int((wy - self.y0) / self.res)
        return r, c

    def cell_to_world(self, r, c):
        return (self.x0 + (c + 0.5) * self.res, self.y0 + (r + 0.5) * self.res)

    def in_bounds(self, r, c):
        return 0 <= r < self.ny and 0 <= c < self.nx

    def free(self, r, c):
        return self.in_bounds(r, c) and not self.blocked[r, c]

    def snap(self, r, c, max_ring):
        """Nearest traversable cell to (r,c) within max_ring (ring BFS). None if none."""
        if self.free(r, c):
            return r, c
        for rad in range(1, max_ring + 1):
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    if max(abs(dr), abs(dc)) != rad:
                        continue
                    if self.free(r + dr, c + dc):
                        return r + dr, c + dc
        return None

    def astar(self, start, goal):
        """8-connected A* over free cells. Returns list of (r,c) incl. endpoints, or None."""
        if start == goal:
            return [start]
        nx = self.nx
        blocked = self.blocked
        sr, sc = start
        gr, gc = goal

        def h(r, c):
            dr, dc = abs(r - gr), abs(c - gc)
            return (dr + dc) + (_SQRT2 - 2.0) * min(dr, dc)

        openh = [(h(sr, sc), 0.0, sr, sc)]
        gscore = {sr * nx + sc: 0.0}
        came = {}
        expanded = 0
        while openh:
            _, g, r, c = heapq.heappop(openh)
            if (r, c) == goal:
                path = [(r, c)]
                k = r * nx + c
                while k in came:
                    pr, pc = came[k]
                    path.append((pr, pc))
                    k = pr * nx + pc
                path.reverse()
                return path
            key = r * nx + c
            if g > gscore.get(key, float("inf")):
                continue
            expanded += 1
            if expanded > MAX_EXPAND:
                return None
            for dr, dc, step in _NEIGH:
                nr, nc = r + dr, c + dc
                if nr < 0 or nr >= self.ny or nc < 0 or nc >= nx or blocked[nr, nc]:
                    continue
                if dr != 0 and dc != 0:  # no corner-cutting through blocked diagonals
                    if blocked[r, nc] or blocked[nr, c]:
                        continue
                nk = nr * nx + nc
                ng = g + step
                if ng < gscore.get(nk, float("inf")):
                    gscore[nk] = ng
                    came[nk] = (r, c)
                    heapq.heappush(openh, (ng + h(nr, nc), ng, nr, nc))
        return None


class GoalRelay(Node):
    def __init__(self):
        super().__init__("nav2r_goal_relay")
        self.set_parameters(
            [rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, USE_SIM_TIME)])
        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)
        self.ac = ActionClient(self, FollowPath, ACTION_NAME)
        self.create_subscription(PointStamped, WAYPOINT_TOPIC, self.on_wp, 5)
        self.create_subscription(OccupancyGrid, MAP_TOPIC, self.on_map, 1)
        self.seed_pub = self.create_publisher(Path, SEED_PATH_TOPIC, 1)
        self.grid = None            # latest Grid (map frame)
        self.goal = None            # (x, y) in MAP_FRAME
        self.goal_changed = False   # set on a new /way_point -> send immediately
        self.settled = False
        self.map_path = []          # cached plan, list of (x,y) in MAP_FRAME
        self.last_sent_path = None  # the map-frame path last sent as a FollowPath goal
        self.sent_from = None       # robot xy (map) at the last send -> drift check
        self.last_astar_ok = False
        self.last_plan = 0.0
        self.last_send = 0.0
        self.n_sent = 0
        self.n_astar = 0
        self.n_fallback = 0
        self.create_timer(RESEND_DT, self.tick)
        self.create_timer(3.0, lambda: self.get_logger().info(
            "relay: goal=%s settled=%s sent=%d astar=%d fallback=%d map=%s"
            % (self.goal, self.settled, self.n_sent, self.n_astar, self.n_fallback,
               "yes" if self.grid is not None else "no")))
        log_dir = os.environ.get("LOG_DIR", "/root/nav2x_logs")
        prefix = os.environ.get("PREFIX", "nav2r")
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, prefix + "_relay_pids.txt"), "w") as f:
            f.write("nav2r_goal_relay %d\n" % os.getpid())
        self.get_logger().info(
            "nav2r_goal_relay: %s + %s(A*) -> FollowPath(%s) plan=%s drive=%s arrive=%.2f "
            "inflate=%d occ>=%d sim_time=%s" % (WAYPOINT_TOPIC, MAP_TOPIC, ACTION_NAME, MAP_FRAME,
                                                TARGET_FRAME, ARRIVE_RADIUS, INFLATE_CELLS,
                                                OCC_THRESH, USE_SIM_TIME))

    # ---- inputs ----
    def on_map(self, msg: OccupancyGrid):
        try:
            self.grid = Grid(msg)
        except Exception as e:
            self.get_logger().warn("map parse failed: %s" % e, throttle_duration_sec=5.0)

    def _wp_to_map(self, ps: PointStamped):
        src = ps.header.frame_id or MAP_FRAME
        if src == MAP_FRAME:
            return (ps.point.x, ps.point.y)
        try:
            tf = self.tf_buf.lookup_transform(MAP_FRAME, src, rclpy.time.Time(),
                                              timeout=Duration(seconds=0.1))
            p = do_transform_point(ps, tf)
            return (p.point.x, p.point.y)
        except Exception as e:
            self.get_logger().warn("wp TF %s<-%s failed: %s" % (MAP_FRAME, src, e),
                                   throttle_duration_sec=3.0)
            return None

    def on_wp(self, msg: PointStamped):
        g = self._wp_to_map(msg)
        if g is None:
            return
        if self.goal is None or math.hypot(g[0] - self.goal[0], g[1] - self.goal[1]) > 0.15:
            self.goal = g
            self.settled = False        # new goal -> resume driving
            self.goal_changed = True    # -> send a FollowPath immediately (bypass rate limit)
            self.last_plan = 0.0        # force immediate replan

    def _robot_xy(self, frame):
        try:
            tf = self.tf_buf.lookup_transform(frame, BASE_FRAME, rclpy.time.Time(),
                                              timeout=Duration(seconds=0.1))
            return (tf.transform.translation.x, tf.transform.translation.y)
        except Exception:
            return None

    # ---- planning ----
    def _plan_map_path(self, rob, goal):
        """A* on the grid (map frame). Falls back to a straight line. Returns list of (x,y)."""
        grid = self.grid
        if grid is None:
            self.n_fallback += 1
            return self._straight(rob, goal), False
        s = grid.snap(*grid.world_to_cell(*rob), SNAP_CELLS)
        g = grid.snap(*grid.world_to_cell(*goal), SNAP_CELLS)
        if s is None or g is None:
            self.n_fallback += 1
            return self._straight(rob, goal), False
        cells = grid.astar(s, g)
        if not cells:
            self.n_fallback += 1
            return self._straight(rob, goal), False
        pts = [rob] + [grid.cell_to_world(r, c) for (r, c) in cells] + [goal]
        self.n_astar += 1
        return pts, True

    @staticmethod
    def _straight(a, b):
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(1, int(dist / SAMPLE_DS))
        return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]

    def _map_path_to_msg(self, pts, frame, stamp):
        path = Path()
        path.header.frame_id = frame
        path.header.stamp = stamp
        for i, (x, y) in enumerate(pts):
            nx_, ny_ = (pts[min(i + 1, len(pts) - 1)])
            yaw = math.atan2(ny_ - y, nx_ - x) if (nx_, ny_) != (x, y) else 0.0
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = x
            ps.pose.position.y = y
            ps.pose.orientation.z = math.sin(yaw / 2.0)
            ps.pose.orientation.w = math.cos(yaw / 2.0)
            path.poses.append(ps)
        return path

    @staticmethod
    def _hausdorff(a, b):
        """Directed max-of-min distance from path a to path b (map frame), subsampled."""
        if not a or not b:
            return 999.0
        sb = b[:: max(1, len(b) // 30)]
        worst = 0.0
        for i in range(0, len(a), max(1, len(a) // 30)):
            px, py = a[i]
            dmin = min((px - qx) ** 2 + (py - qy) ** 2 for qx, qy in sb)
            if dmin > worst:
                worst = dmin
        return math.sqrt(worst)

    def _map_to_target(self, pts):
        """Rigid-transform a list of (x,y) from MAP_FRAME into TARGET_FRAME using TF."""
        if TARGET_FRAME == MAP_FRAME:
            return pts
        tf = self.tf_buf.lookup_transform(TARGET_FRAME, MAP_FRAME, rclpy.time.Time(),
                                          timeout=Duration(seconds=0.1))
        tx = tf.transform.translation.x
        ty = tf.transform.translation.y
        q = tf.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        c, s = math.cos(yaw), math.sin(yaw)
        return [(tx + c * x - s * y, ty + s * x + c * y) for (x, y) in pts]

    # ---- drive loop ----
    def tick(self):
        if self.goal is None or not self.ac.server_is_ready():
            return
        rob_map = self._robot_xy(MAP_FRAME)
        if rob_map is None:
            return
        d = math.hypot(self.goal[0] - rob_map[0], self.goal[1] - rob_map[1])
        if d <= ARRIVE_RADIUS:
            self.settled = True          # settle/stop: stop resending, MPPI settles
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        # Replan (A*) for viz + divergence check, at PLAN_DT cadence.
        if now - self.last_plan >= PLAN_DT or not self.map_path:
            self.map_path, self.last_astar_ok = self._plan_map_path(rob_map, self.goal)
            self.last_plan = now
            self.seed_pub.publish(
                self._map_path_to_msg(self.map_path, MAP_FRAME, self.get_clock().now().to_msg()))
        # Anti-churn (team-lead fix): re-send a FollowPath ONLY on goal change, or after
        # MIN_RESEND_DT AND the plan meaningfully diverged / the robot drifted off it.
        # Constant preemption made MPPI never commit to a maneuver (368 replans/goal).
        send, reason = False, ""
        if self.goal_changed:
            send, reason = True, "goal-changed"
        elif self.last_sent_path is None:
            send, reason = True, "first"
        elif now - self.last_send >= MIN_RESEND_DT:
            drift = (math.hypot(rob_map[0] - self.sent_from[0], rob_map[1] - self.sent_from[1])
                     if self.sent_from else 999.0)
            div = self._hausdorff(self.map_path, self.last_sent_path)
            if drift > DRIFT_M:
                send, reason = True, "drift=%.2f" % drift
            elif div > DIVERGE_M:
                send, reason = True, "diverge=%.2f" % div
        if not send:
            return
        try:
            odom_pts = self._map_to_target(self.map_path)
        except Exception as e:
            self.get_logger().warn("map->%s TF failed: %s" % (TARGET_FRAME, e),
                                   throttle_duration_sec=3.0)
            return
        goal = FollowPath.Goal()
        goal.path = self._map_path_to_msg(odom_pts, TARGET_FRAME, self.get_clock().now().to_msg())
        goal.controller_id = CONTROLLER_ID
        goal.goal_checker_id = GOAL_CHECKER_ID
        self.ac.send_goal_async(goal)
        self.last_sent_path = list(self.map_path)
        self.sent_from = rob_map
        self.goal_changed = False
        self.last_send = now
        self.n_sent += 1
        self.get_logger().info("sent FollowPath (%s) n=%d" % (reason, self.n_sent),
                               throttle_duration_sec=2.0)


def main():
    rclpy.init()
    n = GoalRelay()
    n.get_logger().info("waiting for FollowPath server %s ..." % ACTION_NAME)
    n.ac.wait_for_server()
    n.get_logger().info("FollowPath server up; relaying A* goals.")
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
