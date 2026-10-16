#!/usr/bin/env python3
"""
6DOF RGBD visual odometry for Spot using NVIDIA cuVSLAM (standalone pycuvslam).

SINGLE-camera RGBD odometry on Spot's frontleft body camera + its registered
depth (`frontleft_depth_in_visual_frame`), publishing the 6DOF correction
`map -> spot/odom`. This is the working sibling of `cuvslam_odometry.py`: that
node uses Multicamera/stereo mode and FAILS on Spot's convergent fisheye front
pair (obs1=0 -> 0 landmarks -> identity pose). RGBD mode sidesteps the broken
cross-camera triangulation entirely by getting scale from the depth image, and
was validated live on the robot (40 s walk -> 14.9 m path, 0 lost).

Why bosdyn-fetch instead of ROS image topics:
  The spot_ros2 driver does NOT publish `frontleft_depth_in_visual_frame`, and
  the registered depth must be pixel-aligned to the exact visual frame we feed.
  Fetching BOTH from the BD SDK in one get_image() guarantees registration and
  matches the proven `/root/rgbd_vo_test.py`. The blocking ~2-3 Hz fetch runs in
  a worker thread so the main executor keeps the TF listener fresh.

Depth scale (the load-bearing detail — see the cuVSLAM saga):
  cuVSLAM DIVIDES: metres = pixel_value / depth_scale_factor. Boston Dynamics
  depth is uint16 millimetres, so the scale is ~999 (from the ImageResponse's
  source.depth_scale). Using 1/999 here is THE bug that pinned every pose at
  identity for weeks. depth_scale_factor = the raw scale; depth fed as uint16.

Coordinate conventions: identical to cuvslam_odometry.py. The cuVSLAM rig frame
is the OpenCV-optical twin of spot/body (change-of-basis C). rig_from_camera =
C . T_ros(body<-cam); world_from_rig is re-expressed in ROS as C^-1 . W . C.
All axis math lives in ros_extrinsic_to_cuvslam / cuvslam_pose_to_ros_matrix —
if the map comes out tilted/mirrored, that's the first suspect.
"""

import os
import threading
import time
from typing import Optional

import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
import tf2_ros

import cuvslam as vslam

import bosdyn.client
from bosdyn.client.image import ImageClient, build_image_request
from bosdyn.api import image_pb2


# ── coordinate conventions (verbatim from cuvslam_odometry.py) ────────────
R_ROS_TO_CUVSLAM = np.array([[0.0, -1.0, 0.0],
                             [0.0, 0.0, -1.0],
                             [1.0, 0.0, 0.0]], dtype=np.float64)


def _basis_4x4(R):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    return T


C = _basis_4x4(R_ROS_TO_CUVSLAM)
C_INV = _basis_4x4(R_ROS_TO_CUVSLAM.T)


def transform_to_matrix(t: TransformStamped) -> np.ndarray:
    q = t.transform.rotation
    p = t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def ros_extrinsic_to_cuvslam(M_body_from_cam: np.ndarray) -> "vslam.Pose":
    M = C @ M_body_from_cam
    q = matrix_to_quat(M[:3, :3])
    t = M[:3, 3]
    return vslam.Pose(rotation=[float(q[0]), float(q[1]), float(q[2]), float(q[3])],
                      translation=[float(t[0]), float(t[1]), float(t[2])])


def cuvslam_pose_to_ros_matrix(pose: "vslam.Pose") -> np.ndarray:
    q = np.asarray(pose.rotation, dtype=np.float64)
    t = np.asarray(pose.translation, dtype=np.float64)
    x, y, z, w = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    T_opt = np.eye(4, dtype=np.float64)
    T_opt[:3, :3] = R
    T_opt[:3, 3] = t
    return C_INV @ T_opt @ C


def _find_keys(d, keys, out):
    """Recursively pull scalar values for `keys` out of a nested dict/list."""
    if isinstance(d, dict):
        for k, v in d.items():
            if k in keys and not isinstance(v, (dict, list)):
                out[k] = v
            _find_keys(v, keys, out)
    elif isinstance(d, list):
        for v in d:
            _find_keys(v, keys, out)


class CuvslamRGBDOdometry(Node):
    def __init__(self):
        super().__init__("cuvslam_rgbd_odometry")

        # BD connection: env overrides win, else read the driver config yaml.
        self.declare_parameter("bd_config",
            "/root/spot_ws/src/spot_ros2/spot_driver/config/spot_ros_config.yaml")
        self.declare_parameter("hostname", "")
        self.declare_parameter("username", "")
        self.declare_parameter("password", "")

        self.declare_parameter("visual_source", "frontleft_fisheye_image")
        self.declare_parameter("depth_source", "frontleft_depth_in_visual_frame")
        # 0 => take depth_scale from the ImageResponse (fallback 999 for BD).
        self.declare_parameter("depth_scale_factor", 0.0)
        self.declare_parameter("crop", 0)            # square centre crop (px); 0 = full
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("odom_frame", "spot/odom")
        self.declare_parameter("body_frame", "spot/body")
        self.declare_parameter("camera_frame", "spot/frontleft_fisheye")
        self.declare_parameter("tf_timeout_sec", 0.2)
        self.declare_parameter("init_timeout_sec", 60.0)
        self.declare_parameter("publish_odometry", True)
        self.declare_parameter("odom_out_topic", "/cuvslam/odometry")
        self.declare_parameter("lost_warn_every", 30)
        self.declare_parameter("verbosity", 0)

        gp = self.get_parameter
        self.bd_config = gp("bd_config").value
        self.visual_source = gp("visual_source").value
        self.depth_source = gp("depth_source").value
        self.depth_scale_param = float(gp("depth_scale_factor").value)
        self.crop = int(gp("crop").value)
        self.map_frame = gp("map_frame").value
        self.odom_frame = gp("odom_frame").value
        self.body_frame = gp("body_frame").value
        self.camera_frame = gp("camera_frame").value
        self.tf_timeout = float(gp("tf_timeout_sec").value)
        self.init_timeout = float(gp("init_timeout_sec").value)
        self.publish_odom = bool(gp("publish_odometry").value)
        self.odom_out_topic = gp("odom_out_topic").value
        self.lost_warn_every = int(gp("lost_warn_every").value)
        vslam.set_verbosity(int(gp("verbosity").value))

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        if self.publish_odom:
            self._odom_pub = self.create_publisher(Odometry, self.odom_out_topic, 10)

        self._last_ts_ns = -1
        self._track_count = 0
        self._lost_count = 0
        self._last_map_from_odom: Optional[np.ndarray] = None
        self._last_pose_xyz = None
        self._dbg_raw_t = None
        self._depth_cov = 0.0
        self._stale = 0            # consecutive identical visual frames (BD serving cached)
        self._prev_vis_sum = None

        # All blocking BD I/O + GPU tracking lives in a worker thread so the
        # node's executor keeps spinning the TF listener.
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()
        self.create_timer(3.0, self._log_stats)
        self._stats_last = (None, 0)

    # ── BD connection ────────────────────────────────────────────────────
    def _connect(self):
        creds = {}
        try:
            _find_keys(yaml.safe_load(open(self.bd_config)),
                       {"username", "password", "hostname"}, creds)
        except Exception as e:
            self.get_logger().warn(f"could not read bd_config {self.bd_config}: {e}")
        host = self.get_parameter("hostname").value or os.environ.get("SPOT_IP") or creds.get("hostname")
        user = (self.get_parameter("username").value or os.environ.get("BOSDYN_CLIENT_USERNAME")
                or creds.get("username"))
        pw = (self.get_parameter("password").value or os.environ.get("BOSDYN_CLIENT_PASSWORD")
              or creds.get("password"))
        sdk = bosdyn.client.create_standard_sdk("cuvslam-rgbd")
        robot = sdk.create_robot(host)
        robot.authenticate(user, pw)
        self.get_logger().info(f"authenticated to robot {host}")
        return robot.ensure_client(ImageClient.default_service_name)

    def _wait_body_from_cam(self) -> Optional[np.ndarray]:
        deadline = time.time() + self.init_timeout
        while rclpy.ok() and time.time() < deadline:
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.body_frame, self.camera_frame, rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=self.tf_timeout))
                return transform_to_matrix(tf)
            except Exception:
                time.sleep(0.25)
        return None

    # ── worker: build rig + tracker, then fetch/track loop ────────────────
    def _run(self):
        try:
            im = self._connect()
        except Exception as e:
            self.get_logger().error(f"BD connect/auth failed: {e}")
            return

        srcs = {s.name: s for s in im.list_image_sources()}
        src = srcs[self.visual_source]
        K = src.pinhole.intrinsics
        fx, fy = K.focal_length.x, K.focal_length.y
        cx, cy = K.principal_point.x, K.principal_point.y
        FULLW, FULLH = src.cols, src.rows
        if self.crop > 0:
            x0 = max(0, min(int(round(cx - self.crop / 2)), FULLW - self.crop))
            y0 = max(0, min(int(round(cy - self.crop / 2)), FULLH - self.crop))
            cx -= x0; cy -= y0; W, H = self.crop, self.crop
        else:
            x0 = y0 = 0; W, H = FULLW, FULLH

        reqs = [build_image_request(self.visual_source, image_format=image_pb2.Image.FORMAT_RAW,
                                    pixel_format=image_pb2.Image.PIXEL_FORMAT_GREYSCALE_U8),
                build_image_request(self.depth_source)]

        # depth scale lives on the ImageResponse (source descriptor reports 0.0)
        DS = self.depth_scale_param or 999.0
        try:
            for ir in im.get_image(reqs):
                if "depth" in ir.source.name and ir.source.depth_scale:
                    DS = ir.source.depth_scale
        except Exception as e:
            self.get_logger().warn(f"depth_scale probe failed ({e}); using {DS}")
        if self.depth_scale_param:
            DS = self.depth_scale_param
        self.get_logger().info(
            f"intrinsics fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f} {W}x{H} "
            f"crop={self.crop} depth_scale={DS} (cuVSLAM divides: m=px/{DS:.0f})")

        body_from_cam = self._wait_body_from_cam()
        if body_from_cam is None:
            self.get_logger().error(
                f"TF {self.body_frame}<-{self.camera_frame} never arrived; cannot build rig. "
                f"Is the driver up with body cameras enabled?")
            return

        cam = vslam.Camera(size=[W, H], principal=[cx, cy], focal=[fx, fy],
                           rig_from_camera=ros_extrinsic_to_cuvslam(body_from_cam),
                           distortion=vslam.Distortion(vslam.Distortion.Model.Pinhole, []))
        rig = vslam.Rig(cameras=[cam], imus=[])
        cfg = vslam.Tracker.OdometryConfig(odometry_mode=vslam.Tracker.OdometryMode.RGBD,
                                           use_gpu=True)
        rs = vslam.Tracker.OdometryRGBDSettings()
        rs.depth_camera_id = 0
        rs.depth_scale_factor = DS                 # raw scale — cuVSLAM divides
        rs.enable_depth_stereo_tracking = False    # single camera
        cfg.rgbd_settings = rs
        try:
            tracker = vslam.Tracker(rig, cfg)
        except Exception as e:
            self.get_logger().error(f"cuVSLAM RGBD Tracker construction failed: {e}")
            return
        self.get_logger().info(
            f"cuVSLAM RGBD tracker started (1 cam, {self.camera_frame}). "
            f"Publishing {self.map_frame}->{self.odom_frame}.")

        while rclpy.ok():
            try:
                resp = im.get_image(reqs)
            except Exception as e:
                self.get_logger().warn(f"get_image error: {e}", throttle_duration_sec=5.0)
                continue
            vis = dep = None
            acq_ns = 0
            for ir in resp:
                sh = ir.shot.image
                if "depth" in ir.source.name:
                    d16 = np.frombuffer(sh.data, dtype=np.uint16).reshape(FULLH, FULLW)
                    dep = np.ascontiguousarray(d16[y0:y0 + H, x0:x0 + W])
                else:
                    v = np.frombuffer(sh.data, dtype=np.uint8).reshape(FULLH, FULLW)
                    vis = np.ascontiguousarray(v[y0:y0 + H, x0:x0 + W])
                    at = ir.shot.acquisition_time
                    acq_ns = int(at.seconds) * 1_000_000_000 + int(at.nanos)
            if vis is None or dep is None:
                continue

            # cuVSLAM timestamp = the image ACQUISITION time (robot clock), exactly
            # like the proven rgbd_vo_test.py. Host-receipt time was the deviation
            # under suspicion for the frozen pose. The TF broadcast still uses host
            # `now()` so map->odom stays on the same timeline as the driver's odom->body.
            ts_ns = acq_ns if acq_ns > 0 else self.get_clock().now().nanoseconds
            stamp = self.get_clock().now().to_msg()
            if ts_ns <= self._last_ts_ns:
                continue            # cuVSLAM requires strictly increasing timestamps
            self._last_ts_ns = ts_ns
            self._depth_cov = float((dep > 0).mean())
            # Stale-frame detection: is BD serving us the same image repeatedly?
            vs = int(vis.sum())
            self._stale = self._stale + 1 if vs == self._prev_vis_sum else 0
            self._prev_vis_sum = vs

            try:
                pose_est, _ = tracker.track(ts_ns, [vis], depths=[dep])
            except Exception as e:
                self.get_logger().error(f"cuVSLAM track() raised: {e}", throttle_duration_sec=2.0)
                continue
            self._track_count += 1

            wfr = getattr(pose_est, "world_from_rig", None)
            if wfr is None:
                self._lost_count += 1
                if self._lost_count % max(1, self.lost_warn_every) == 1:
                    self.get_logger().warn(
                        f"cuVSLAM tracking lost (frame {self._track_count}); holding correction.")
                if self._last_map_from_odom is not None:
                    self._broadcast(self._last_map_from_odom, stamp)
                continue

            map_from_body = cuvslam_pose_to_ros_matrix(wfr.pose)
            self._last_pose_xyz = map_from_body[:3, 3]
            self._dbg_raw_t = tuple(round(float(v), 3) for v in wfr.pose.translation)

            # T(map<-odom) = T(map<-body) . T(body<-odom)
            try:
                tf_ob = self.tf_buffer.lookup_transform(
                    self.odom_frame, self.body_frame, rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=self.tf_timeout))
            except Exception as e:
                self.get_logger().warn(f"TF {self.odom_frame}<-{self.body_frame} failed: {e}",
                                       throttle_duration_sec=5.0)
                continue
            odom_from_body = transform_to_matrix(tf_ob)
            map_from_odom = map_from_body @ np.linalg.inv(odom_from_body)
            self._last_map_from_odom = map_from_odom
            self._broadcast(map_from_odom, stamp)
            if self.publish_odom:
                self._publish_odom(map_from_body, stamp)

    # ── output ───────────────────────────────────────────────────────────
    def _broadcast(self, M: np.ndarray, stamp):
        q = matrix_to_quat(M[:3, :3]); t = M[:3, 3]
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.map_frame
        tf.child_frame_id = self.odom_frame
        tf.transform.translation.x = float(t[0])
        tf.transform.translation.y = float(t[1])
        tf.transform.translation.z = float(t[2])
        tf.transform.rotation.x = float(q[0])
        tf.transform.rotation.y = float(q[1])
        tf.transform.rotation.z = float(q[2])
        tf.transform.rotation.w = float(q[3])
        self.tf_broadcaster.sendTransform(tf)

    def _publish_odom(self, map_from_body: np.ndarray, stamp):
        q = matrix_to_quat(map_from_body[:3, :3]); t = map_from_body[:3, 3]
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.map_frame
        odom.child_frame_id = self.body_frame
        odom.pose.pose.position.x = float(t[0])
        odom.pose.pose.position.y = float(t[1])
        odom.pose.pose.position.z = float(t[2])
        odom.pose.pose.orientation.x = float(q[0])
        odom.pose.pose.orientation.y = float(q[1])
        odom.pose.pose.orientation.z = float(q[2])
        odom.pose.pose.orientation.w = float(q[3])
        self._odom_pub.publish(odom)

    def _log_stats(self):
        now = self.get_clock().now()
        last_t, last_c = self._stats_last
        if last_t is None:
            self._stats_last = (now, self._track_count)
            return
        dt = (now - last_t).nanoseconds * 1e-9
        rate = (self._track_count - last_c) / dt if dt > 0 else 0.0
        self._stats_last = (now, self._track_count)
        xyz = self._last_pose_xyz
        pos = f"body@map=[{xyz[0]:.2f},{xyz[1]:.2f},{xyz[2]:.2f}]" if xyz is not None else "body@map=?"
        self.get_logger().info(
            f"cuVSLAM RGBD: {self._track_count} tracks ({rate:.1f} Hz), {self._lost_count} lost, "
            f"{pos}, raw_t={self._dbg_raw_t}, depth_cov={self._depth_cov*100:.0f}%, "
            f"stale_streak={self._stale}")


def main():
    rclpy.init()
    node = CuvslamRGBDOdometry()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
