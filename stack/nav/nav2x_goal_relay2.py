#!/usr/bin/env python3
"""nav2x_goal_relay2.py -- A* mini-global goal relay (nav2x2/nav2x3).

Successor to ab_goal_relay.py. Same job -- take the explorer's sparse /way_point and hand
MPPI ONE FollowPath goal whose END is the ACTUAL goal, preempting on each new goal, and STOP
resending once inside ARRIVE_RADIUS (settle/stop, no creep) -- but replaces the straight-line
seed with a grid plan on the nvblox /map OccupancyGrid so the reference routes AROUND walls
instead of punching through them (which caused nav2x1's 11 MPPI aborts).

Planner:
  * Subscribe /map (nav_msgs/OccupancyGrid, frame `map`, published by nvblox every costmap_period s).
    Encoding: -1 unknown, 0 free, 100 occupied.
  * Blocked = cell value >= OCC_THRESH (occupied). Unknown (-1) is TRAVERSABLE for seeding --
    exploration goals sit in unknown space. Occupied is inflated by INFLATE_CELLS so the path
    does not hug walls.
  * A* (8-connected, octile) from the robot cell to the goal cell, both snapped to the nearest
    traversable cell. Path is built in the `map` frame (cell centres), published on /nav2x/seed_path
    for rviz, then transformed map->TARGET_FRAME (odom, MPPI's global frame) and sent as ONE
    FollowPath goal.
  * Straight-line fallback ONLY when: no map yet, start/goal out of grid, or A* finds no route.

Frames: plan on the `map` grid, drive in `odom` (MPPI global_frame). map->odom comes from rtabmap.

Env (superset of ab_goal_relay.py):
  WAYPOINT_TOPIC  (/way_point)   MAP_TOPIC (/map)   MAP_FRAME (map)
  TARGET_FRAME    (odom)         BASE_FRAME (base_link)
  SEED_PATH_TOPIC (/nav2x/seed_path)
  ACTION_NAME (/follow_path)  CONTROLLER_ID (FollowPath)  GOAL_CHECKER_ID (general_goal_checker)
  ARRIVE_RADIUS (0.35)  RESEND_DT (0.5)  PLAN_DT (0.5)  SAMPLE_DS (0.15)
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
from action_msgs.msg import GoalStatus
from std_msgs.msg import String
import tf2_ros
from tf2_geometry_msgs import do_transform_point

WAYPOINT_TOPIC = os.environ.get("WAYPOINT_TOPIC", "/way_point")
MAP_TOPIC = os.environ.get("MAP_TOPIC", "/map")
MAP_FRAME = os.environ.get("MAP_FRAME", "map")
TARGET_FRAME = os.environ.get("TARGET_FRAME", "odom")
BASE_FRAME = os.environ.get("BASE_FRAME", "base_link")
SEED_PATH_TOPIC = os.environ.get("SEED_PATH_TOPIC", "/nav2x/seed_path")
ACTION_NAME = os.environ.get("ACTION_NAME", "/follow_path")
CONTROLLER_ID = os.environ.get("CONTROLLER_ID", "FollowPath")
GOAL_CHECKER_ID = os.environ.get("GOAL_CHECKER_ID", "general_goal_checker")
ARRIVE_RADIUS = float(os.environ.get("ARRIVE_RADIUS", "0.35"))
# ---- resend-on-abort (plan 9.11 ranked fix 2) -------------------------------------------
# MPPI aborts the FollowPath goal on optimizer failure (corner wedge: footprint self-marked
# LETHAL, so all 2000 rollouts invalid) or on progress_checker timeout (dune flank stall).
# The original anti-churn logic only resends on goal-change / divergence / drift -- none of
# which fire when the robot is standing still on an unchanged goal.  So `sent` froze
# (measured: sent=76 on ramp, sent=58 on dune) while A* kept replanning into the void:
# a permanent, SILENT deadlock.  These knobs convert that into a bounded retry loop that
# ends in a loud failure rather than an infinite quiet one.
ABORT_BACKOFF = float(os.environ.get("ABORT_BACKOFF", "1.0"))   # s before re-sending
ABORT_MAX_RETRIES = int(os.environ.get("ABORT_MAX_RETRIES", "5"))
GOAL_STATUS_TOPIC = os.environ.get("GOAL_STATUS_TOPIC", "/nav2x/goal_status")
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
        super().__init__("nav2x_goal_relay2")
        self.set_parameters(
            [rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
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
        # ---- resend-on-abort state ----
        self.abort_resend_at = None  # monotonic-ish sim time at which to retry, or None
        self.abort_retries = 0       # retries used for the CURRENT goal
        self.n_aborts = 0            # total aborts observed (diagnostics)
        self.goal_failed = False     # retry cap hit -> stop driving, stay loud
        # Send sequence. Sending a new FollowPath goal PREEMPTS the one in flight, and the
        # preempted goal's result comes back ABORTED. Those are not failures -- they are the
        # normal consequence of the relay's own anti-churn resends (MEASURED in run
        # `navSTALL2`: 5 such "aborts" in 14 s while the robot was walking at 0.277 m/s,
        # which burned the whole retry budget and declared GOAL FAILED at the very moment
        # the robot arrived). Only the result of the LATEST send may count.
        self.send_seq = 0
        self.status_pub = self.create_publisher(String, GOAL_STATUS_TOPIC, 10)
        self.create_timer(RESEND_DT, self.tick)
        self.create_timer(3.0, lambda: self.get_logger().info(
            "relay2: goal=%s settled=%s sent=%d astar=%d fallback=%d map=%s "
            "aborts=%d retries=%d/%d failed=%s"
            % (self.goal, self.settled, self.n_sent, self.n_astar, self.n_fallback,
               "yes" if self.grid is not None else "no",
               self.n_aborts, self.abort_retries, ABORT_MAX_RETRIES, self.goal_failed)))
        log_dir = os.environ.get("LOG_DIR", "/root/nav2x_logs")
        prefix = os.environ.get("PREFIX", "nav2x")
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, prefix + "_relay_pids.txt"), "w") as f:
            f.write("nav2x_goal_relay2 %d\n" % os.getpid())
        self.get_logger().info(
            "nav2x_goal_relay2: %s + %s(A*) -> FollowPath(%s) plan=%s drive=%s arrive=%.2f "
            "inflate=%d occ>=%d" % (WAYPOINT_TOPIC, MAP_TOPIC, ACTION_NAME, MAP_FRAME,
                                    TARGET_FRAME, ARRIVE_RADIUS, INFLATE_CELLS, OCC_THRESH))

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
        # A re-publish of the SAME goal must also clear a failure latch: after the retry cap
        # is hit, clicking the same point again is an explicit "try that again" and used to
        # be silently ignored by the >0.15 m change test, leaving the relay permanently
        # refusing to drive with no way back except a different goal.
        same_goal_retry = (self.goal is not None and self.goal_failed and
                           math.hypot(g[0] - self.goal[0], g[1] - self.goal[1]) <= 0.15)
        if (self.goal is None or same_goal_retry or
                math.hypot(g[0] - self.goal[0], g[1] - self.goal[1]) > 0.15):
            self.goal = g
            self.settled = False        # new goal -> resume driving
            self.goal_changed = True    # -> send a FollowPath immediately (bypass rate limit)
            self.last_plan = 0.0        # force immediate replan
            # A new goal gets a full, fresh retry budget; a previous goal's failure must
            # never leave the relay permanently refusing to drive.
            self.abort_retries = 0
            self.abort_resend_at = None
            self.goal_failed = False
            self._publish_status("ACCEPTED goal=(%.2f, %.2f)" % (g[0], g[1]))

    # ---- resend-on-abort ----
    def _publish_status(self, text):
        msg = String()
        msg.data = text
        self.status_pub.publish(msg)

    def _on_goal_response(self, future, seq):
        """FollowPath goal accepted/rejected.  Rejection is treated as an abort."""
        try:
            handle = future.result()
        except Exception as exc:
            self.get_logger().warn("FollowPath send failed: %s" % exc)
            self._note_abort("send-failed", seq)
            return
        if not handle.accepted:
            self.get_logger().warn("FollowPath goal REJECTED by controller_server")
            self._note_abort("rejected", seq)
            return
        try:
            handle.get_result_async().add_done_callback(
                lambda f: self._on_result(f, seq))
        except Exception as exc:
            self.get_logger().warn("get_result_async failed: %s" % exc)

    def _on_result(self, future, seq):
        """Terminal state of a FollowPath goal.  ABORTED is the deadlock we must break."""
        try:
            status = future.result().status
        except Exception as exc:
            self.get_logger().warn("FollowPath result failed: %s" % exc)
            return
        if status == GoalStatus.STATUS_ABORTED:
            self._note_abort("aborted", seq)
        elif status == GoalStatus.STATUS_CANCELED:
            # A cancel is somebody else's decision (nav_safety's stuck watchdog cancels
            # goals); do not fight it with an automatic resend.
            self.get_logger().info("FollowPath CANCELED")
        elif status == GoalStatus.STATUS_SUCCEEDED:
            # The controller finished the path; clear the retry budget so a later,
            # unrelated abort on the same goal gets its own full allowance.
            self.abort_retries = 0
            self.abort_resend_at = None

    def _note_abort(self, why, seq):
        """Schedule a bounded retry, or fail the goal loudly once the cap is hit."""
        # Ignore results from superseded sends: the relay preempted them itself, so their
        # ABORTED status says nothing about whether the robot is stuck.
        if seq != self.send_seq:
            self.get_logger().debug(
                "ignoring %s from superseded send %d (current %d)" % (why, seq, self.send_seq))
            return
        self.n_aborts += 1
        if self.goal is None or self.settled or self.goal_failed:
            return
        if self.abort_retries >= ABORT_MAX_RETRIES:
            if not self.goal_failed:
                self.goal_failed = True
                self.abort_resend_at = None
                self.get_logger().error(
                    "GOAL FAILED: %s after %d resend attempts (goal=%s). Not retrying; "
                    "publish a new /way_point to clear."
                    % (why, self.abort_retries, self.goal))
                self._publish_status(
                    "FAILED goal=(%.2f, %.2f) reason=%s retries=%d"
                    % (self.goal[0], self.goal[1], why, self.abort_retries))
            return
        self.abort_retries += 1
        now = self.get_clock().now().nanoseconds * 1e-9
        self.abort_resend_at = now + ABORT_BACKOFF
        self.get_logger().warn(
            "FollowPath %s -> resend %d/%d in %.1fs"
            % (why, self.abort_retries, ABORT_MAX_RETRIES, ABORT_BACKOFF))
        self._publish_status(
            "ABORT retry=%d/%d reason=%s" % (self.abort_retries, ABORT_MAX_RETRIES, why))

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
        # Retry cap exhausted: stay stopped and stay loud.  A new /way_point clears this.
        if self.goal_failed:
            self.get_logger().error(
                "goal FAILED and not retrying; publish a new /way_point",
                throttle_duration_sec=10.0)
            return
        rob_map = self._robot_xy(MAP_FRAME)
        if rob_map is None:
            return
        d = math.hypot(self.goal[0] - rob_map[0], self.goal[1] - rob_map[1])
        if d <= ARRIVE_RADIUS:
            if not self.settled:
                self._publish_status("ARRIVED goal=(%.2f, %.2f) err=%.2f"
                                     % (self.goal[0], self.goal[1], d))
            self.settled = True          # settle/stop: stop resending, MPPI settles
            self.abort_resend_at = None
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
        elif self.abort_resend_at is not None and now >= self.abort_resend_at:
            # Resend-on-abort bypasses MIN_RESEND_DT deliberately: the anti-churn rate limit
            # exists to stop preempting a controller that is actively working, and an
            # aborted controller is by definition not working.
            send, reason = True, "abort-retry %d/%d" % (self.abort_retries, ABORT_MAX_RETRIES)
            self.abort_resend_at = None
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
        # Track the goal's fate.  Previously the future was discarded, so an ABORTED result
        # was invisible and the deadlock was silent -- the whole point of this fix.
        self.send_seq += 1
        _seq = self.send_seq
        self.ac.send_goal_async(goal).add_done_callback(
            lambda f: self._on_goal_response(f, _seq))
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
