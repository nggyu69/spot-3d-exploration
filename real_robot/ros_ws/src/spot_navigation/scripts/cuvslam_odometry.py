#!/usr/bin/env python3
"""
6DOF visual odometry for Spot using NVIDIA cuVSLAM (standalone pycuvslam).

Runs multi-camera visual odometry on Spot's 5 fisheye body cameras and
publishes the 6DOF correction `map -> spot/odom`, REPLACING slam_toolbox in
the `mapper:=cuvslam` mode. Because the existing pointcloud_merger and
cloud_assembler just follow TF (assembler re-projects its buffer via the
latest `map <- spot/odom` on publish), they need ZERO changes — they inherit
full 6DOF correction at camera rate (~15 Hz) instead of the Velodyne-limited
~3 Hz that 2D slam_toolbox could manage.

Why publish `map -> spot/odom` and not `map -> spot/body`:
  The spot_driver OWNS `spot/odom -> spot/body` (leg/kinematic odom, ~24 Hz).
  A TF frame can only have ONE parent, so we must not republish that edge.
  Instead we compute the same correction slam_toolbox would:
      T(map<-odom) = T(map<-body_cuvslam) . T(odom<-body_driver)^-1
  i.e. cuVSLAM gives the true 6DOF body pose, the driver gives odom->body,
  and we publish whatever map->odom makes them consistent.

Coordinate conventions (the load-bearing detail):
  cuVSLAM uses the OpenCV optical convention (x-right, y-down, z-forward) for
  BOTH camera frames and the rig/world frame. ROS bodies use REP-103
  (x-forward, y-left, z-up). We define the cuVSLAM rig frame to be the
  optical-convention twin of `spot/body`, related by the fixed change-of-basis
      C = R(ros_body -> optical) = [[0,-1,0],[0,0,-1],[1,0,0]]
  Every `rig_from_camera` is built as  C . T_ros(body<-cam), and the output
  `world_from_rig` is re-expressed in ROS as  C^-1 . world_from_rig . C.
  All of that lives in exactly two functions (ros_extrinsic_to_cuvslam and
  cuvslam_pose_to_ros_matrix) so the axis math is auditable in one place — if
  the map comes out tilted/mirrored, this is the first suspect.

Spot fisheye notes:
  - Body cameras are FISHEYE but the driver reports plumb_bob CameraInfo with
    ALL-ZERO distortion coeffs (a pinhole approximation). v1 feeds that as-is
    (distortion_model=pinhole). Switching to Distortion.Model.Fisheye with real
    kalibr-equidistant coeffs is the deferred accuracy upgrade.
  - frontleft/frontright are mounted rotated ~90°. We feed image + CameraInfo +
    TF all as-published (rotate90='none'): they are mutually consistent, so the
    physical rotation is already captured by the `<loc>_fisheye` TF extrinsic.
    No pixel rotation needed for VO correctness.
"""

import os
from typing import Dict, List, Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

import message_filters
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry

import tf2_ros

# Quiet, lazy import so `--help`/build doesn't need the GPU. Import errors
# surface clearly at node start (e.g. CUDA libs missing).
import cuvslam as vslam


# ── coordinate conventions ───────────────────────────────────────────────
# Change of basis: express a ROS body-frame vector (x-fwd, y-left, z-up) in
# cuVSLAM/OpenCV optical axes (x-right, y-down, z-fwd).
#   x_opt = -y_ros ; y_opt = -z_ros ; z_opt = +x_ros
R_ROS_TO_CUVSLAM = np.array([[0.0, -1.0, 0.0],
                             [0.0, 0.0, -1.0],
                             [1.0, 0.0, 0.0]], dtype=np.float64)


def _basis_4x4(R: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    return T


C = _basis_4x4(R_ROS_TO_CUVSLAM)        # ROS-body coords -> optical coords
C_INV = _basis_4x4(R_ROS_TO_CUVSLAM.T)  # optical coords  -> ROS-body coords


def transform_to_matrix(t: TransformStamped) -> np.ndarray:
    """geometry_msgs TransformStamped (quat xyzw) -> 4x4 (target_from_source)."""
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
    """3x3 rotation -> quaternion (x, y, z, w). Shepperd's method."""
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
    """ROS body<-cam extrinsic (4x4) -> cuVSLAM rig_from_camera Pose.
    rig == optical twin of spot/body, so rig_from_camera = C . (body<-cam)."""
    M = C @ M_body_from_cam
    q = matrix_to_quat(M[:3, :3])
    t = M[:3, 3]
    return vslam.Pose(rotation=[float(q[0]), float(q[1]), float(q[2]), float(q[3])],
                      translation=[float(t[0]), float(t[1]), float(t[2])])


def cuvslam_pose_to_ros_matrix(pose: "vslam.Pose") -> np.ndarray:
    """cuVSLAM world_from_rig Pose (optical) -> ROS map_from_body 4x4.
    Re-express the optical-convention pose in ROS axes: C^-1 . T . C."""
    q = np.asarray(pose.rotation, dtype=np.float64)   # x, y, z, w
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


class CuvslamOdometry(Node):
    # Spot body cameras, in the fixed rig order used for both the rig and the
    # image bundle passed to track().
    DEFAULT_CAMERAS = ["frontleft", "frontright", "left", "right", "back"]

    def __init__(self):
        super().__init__("cuvslam_odometry")

        self.declare_parameter("camera_list", self.DEFAULT_CAMERAS)
        self.declare_parameter("image_topic_template", "/spot/camera/{cam}/image")
        self.declare_parameter("camera_info_topic_template", "/spot/camera/{cam}/camera_info")
        # Fallback only — the real camera frame is taken from CameraInfo.header.frame_id
        # (driver publishes prefixed frames like "spot/frontleft_fisheye").
        self.declare_parameter("camera_frame_template", "spot/{cam}_fisheye")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("odom_frame", "spot/odom")
        self.declare_parameter("body_frame", "spot/body")
        self.declare_parameter("sync_slop", 0.02)
        self.declare_parameter("sync_queue", 10)
        self.declare_parameter("multicam_mode", "Performance")   # Performance|Precision|Moderate
        # Treat consecutive camera pairs as a stereo pair (what every NVIDIA
        # example does). Enables stereo depth/scale; required for the front pair.
        self.declare_parameter("rectified_stereo", False)
        self.declare_parameter("distortion_model", "pinhole")    # v1: pinhole only
        self.declare_parameter("rotate90_front", "none")         # reserved; v1 supports 'none'
        self.declare_parameter("publish_odometry", True)
        self.declare_parameter("odom_out_topic", "/cuvslam/odometry")
        self.declare_parameter("tf_timeout_sec", 0.2)
        self.declare_parameter("init_timeout_sec", 60.0)
        self.declare_parameter("lost_warn_every", 30)
        self.declare_parameter("verbosity", 0)  # cuVSLAM lib verbosity: 0 off..3 info

        self.camera_list: List[str] = list(self.get_parameter("camera_list").value)
        self.image_tmpl: str = self.get_parameter("image_topic_template").value
        self.info_tmpl: str = self.get_parameter("camera_info_topic_template").value
        self.frame_tmpl: str = self.get_parameter("camera_frame_template").value
        self.map_frame: str = self.get_parameter("map_frame").value
        self.odom_frame: str = self.get_parameter("odom_frame").value
        self.body_frame: str = self.get_parameter("body_frame").value
        self.sync_slop = float(self.get_parameter("sync_slop").value)
        self.sync_queue = int(self.get_parameter("sync_queue").value)
        self.multicam_mode_name: str = self.get_parameter("multicam_mode").value
        self.rectified_stereo = bool(self.get_parameter("rectified_stereo").value)
        self.distortion_model: str = self.get_parameter("distortion_model").value
        self.rotate90_front: str = self.get_parameter("rotate90_front").value
        self.publish_odom = bool(self.get_parameter("publish_odometry").value)
        self.odom_out_topic: str = self.get_parameter("odom_out_topic").value
        self.tf_timeout = float(self.get_parameter("tf_timeout_sec").value)
        self.init_timeout = float(self.get_parameter("init_timeout_sec").value)
        self.lost_warn_every = int(self.get_parameter("lost_warn_every").value)
        vslam.set_verbosity(int(self.get_parameter("verbosity").value))

        if self.distortion_model != "pinhole":
            self.get_logger().warn(
                f"distortion_model='{self.distortion_model}' not implemented in v1; using pinhole"
            )
        if self.rotate90_front != "none":
            self.get_logger().warn(
                f"rotate90_front='{self.rotate90_front}' not implemented in v1; feeding images as-is"
            )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        self._intrinsics: Dict[str, dict] = {}   # cam -> {fx,fy,cx,cy,w,h}
        self._info_subs: Dict[str, object] = {}
        self._tracker: Optional[vslam.Tracker] = None
        self._started = False
        self._last_ts_ns = -1
        self._lost_count = 0
        self._track_count = 0
        self._last_map_from_odom: Optional[np.ndarray] = None
        self._stats_last_time = None
        self._stats_last_count = 0
        self._last_pose_xyz = None
        self._dbg_raw_t = None
        self._dbg_img_std = 0.0

        self._sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=self.sync_queue,
        )

        # One-shot CameraInfo subscribers to grab static intrinsics.
        for cam in self.camera_list:
            topic = self.info_tmpl.format(cam=cam)
            self._info_subs[cam] = self.create_subscription(
                CameraInfo, topic,
                lambda msg, c=cam: self._on_camera_info(c, msg),
                qos_profile=self._sensor_qos,
            )

        self._init_deadline = self.get_clock().now() + rclpy.duration.Duration(seconds=self.init_timeout)
        self._init_timer = self.create_timer(0.5, self._try_start)

        self.get_logger().info(
            f"cuvslam_odometry waiting for {len(self.camera_list)} cameras "
            f"{self.camera_list}; will publish {self.map_frame}->{self.odom_frame}"
        )

    # ── startup ──────────────────────────────────────────────────────────
    def _on_camera_info(self, cam: str, msg: CameraInfo) -> None:
        if cam in self._intrinsics:
            return
        K = msg.k  # row-major 3x3
        fx, fy = float(K[0]), float(K[4])
        if fx <= 0.0 or fy <= 0.0:
            # Driver can emit a degenerate CameraInfo before calibration loads;
            # wait for a valid one rather than building a broken rig.
            self.get_logger().warn(
                f"{cam}: ignoring CameraInfo with non-positive focal (fx={fx}, fy={fy})",
                throttle_duration_sec=5.0)
            return
        frame = msg.header.frame_id or self.frame_tmpl.format(cam=cam)
        self._intrinsics[cam] = {
            "fx": fx, "fy": fy, "cx": float(K[2]), "cy": float(K[5]),
            "w": int(msg.width), "h": int(msg.height), "frame": frame,
        }
        self.get_logger().info(f"got intrinsics for {cam} (frame {frame}): {self._intrinsics[cam]}")
        # Stop listening to this CameraInfo (intrinsics are static).
        sub = self._info_subs.pop(cam, None)
        if sub is not None:
            self.destroy_subscription(sub)

    def _lookup_body_from_cam(self, cam: str) -> Optional[np.ndarray]:
        info = self._intrinsics.get(cam)
        cam_frame = info["frame"] if info and info.get("frame") else self.frame_tmpl.format(cam=cam)
        try:
            tf = self.tf_buffer.lookup_transform(
                self.body_frame, cam_frame, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=self.tf_timeout),
            )
        except Exception:
            return None
        return transform_to_matrix(tf)

    def _try_start(self) -> None:
        if self._started:
            return
        # Need all intrinsics first (they carry each camera's TF frame_id),
        # then the body<-cam extrinsics for those frames.
        have_intr = all(c in self._intrinsics for c in self.camera_list)
        extr = {c: (self._lookup_body_from_cam(c) if c in self._intrinsics else None)
                for c in self.camera_list}
        have_extr = have_intr and all(extr[c] is not None for c in self.camera_list)

        if not (have_intr and have_extr):
            if self.get_clock().now() > self._init_deadline:
                missing_i = [c for c in self.camera_list if c not in self._intrinsics]
                missing_e = [c for c in self.camera_list if extr[c] is None]
                self.get_logger().error(
                    "cuvslam_odometry init TIMED OUT. "
                    f"missing intrinsics: {missing_i} (is the driver up with rgb_cameras:False?); "
                    f"missing TF body<-cam: {missing_e}. Will keep retrying."
                )
                # extend deadline so we keep trying rather than dying
                self._init_deadline = self.get_clock().now() + rclpy.duration.Duration(seconds=self.init_timeout)
            return

        # Build the cuVSLAM rig.
        cameras = []
        for cam in self.camera_list:
            it = self._intrinsics[cam]
            vcam = vslam.Camera(
                size=[it["w"], it["h"]],
                principal=[it["cx"], it["cy"]],
                focal=[it["fx"], it["fy"]],
                rig_from_camera=ros_extrinsic_to_cuvslam(extr[cam]),
                distortion=vslam.Distortion(vslam.Distortion.Model.Pinhole, []),
            )
            cameras.append(vcam)
        rig = vslam.Rig(cameras=cameras, imus=[])

        mode = getattr(vslam.Tracker.MulticameraMode, self.multicam_mode_name,
                       vslam.Tracker.MulticameraMode.Performance)
        if self.rectified_stereo:
            # Match the NVIDIA examples: consecutive cameras form a stereo pair.
            cfg = vslam.Tracker.OdometryConfig(
                rectified_stereo_camera=True,
                enable_final_landmarks_export=True,
                enable_observations_export=True,
                use_gpu=True,
            )
        else:
            cfg = vslam.Tracker.OdometryConfig(
                odometry_mode=vslam.Tracker.OdometryMode.Multicamera,
                multicam_mode=mode,
                use_gpu=True,
            )
        self.get_logger().info(
            f"OdometryConfig: rectified_stereo={self.rectified_stereo}, "
            f"mode={self.multicam_mode_name if not self.rectified_stereo else 'stereo'}")
        try:
            self._tracker = vslam.Tracker(rig, cfg)
        except Exception as e:
            self.get_logger().error(f"cuVSLAM Tracker construction failed: {e}")
            return

        # Switch from init mode to tracking: synchronized image subscribers.
        self._img_subs = [
            message_filters.Subscriber(
                self, Image, self.image_tmpl.format(cam=cam), qos_profile=self._sensor_qos)
            for cam in self.camera_list
        ]
        self._sync = message_filters.ApproximateTimeSynchronizer(
            self._img_subs, queue_size=self.sync_queue, slop=self.sync_slop)
        self._sync.registerCallback(self._on_images)

        if self.publish_odom:
            self._odom_pub = self.create_publisher(Odometry, self.odom_out_topic, 10)

        self._started = True
        self._init_timer.cancel()
        self.create_timer(3.0, self._log_stats)
        self.get_logger().info(
            f"cuVSLAM tracker started: {len(cameras)}-cam {self.multicam_mode_name} rig, "
            f"slop={self.sync_slop}s. Publishing {self.map_frame}->{self.odom_frame} at image rate."
        )

    def _log_stats(self) -> None:
        now = self.get_clock().now()
        if self._stats_last_time is None:
            self._stats_last_time = now
            self._stats_last_count = self._track_count
            return
        dt = (now - self._stats_last_time).nanoseconds * 1e-9
        rate = (self._track_count - self._stats_last_count) / dt if dt > 0 else 0.0
        self._stats_last_time = now
        self._stats_last_count = self._track_count
        xyz = self._last_pose_xyz
        pos = f"body@map=[{xyz[0]:.2f},{xyz[1]:.2f},{xyz[2]:.2f}]" if xyz is not None else "body@map=?"
        self.get_logger().info(
            f"cuVSLAM stats: {self._track_count} tracks ({rate:.1f} Hz), "
            f"{self._lost_count} lost, {pos}, raw_t={self._dbg_raw_t}, img_std={self._dbg_img_std:.1f}")

    # ── tracking ─────────────────────────────────────────────────────────
    @staticmethod
    def _image_to_mono(msg: Image) -> Optional[np.ndarray]:
        enc = msg.encoding
        if enc not in ("mono8", "8UC1"):
            return None
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if msg.step >= msg.width and buf.size >= msg.step * msg.height:
            img = buf[: msg.step * msg.height].reshape(msg.height, msg.step)[:, : msg.width]
        else:
            img = buf[: msg.width * msg.height].reshape(msg.height, msg.width)
        return np.ascontiguousarray(img)

    def _on_images(self, *msgs: Image) -> None:
        images = []
        latest_stamp = None
        for m in msgs:
            img = self._image_to_mono(m)
            if img is None:
                self.get_logger().warn(
                    f"unsupported image encoding '{m.encoding}' on a camera; skipping bundle",
                    throttle_duration_sec=5.0)
                return
            images.append(img)
            s = m.header.stamp
            if latest_stamp is None or (s.sec, s.nanosec) > (latest_stamp.sec, latest_stamp.nanosec):
                latest_stamp = s

        self._dbg_img_std = float(images[0].std()) if images else 0.0
        ts_ns = int(latest_stamp.sec) * 1_000_000_000 + int(latest_stamp.nanosec)
        if ts_ns <= self._last_ts_ns:
            return  # cuVSLAM requires strictly increasing timestamps
        self._last_ts_ns = ts_ns

        try:
            pose_est, _ = self._tracker.track(ts_ns, images)
        except Exception as e:
            self.get_logger().error(f"cuVSLAM track() raised: {e}", throttle_duration_sec=2.0)
            return

        self._track_count += 1
        wfr = getattr(pose_est, "world_from_rig", None)
        if wfr is None:
            self._lost_count += 1
            if self._lost_count % max(1, self.lost_warn_every) == 1:
                self.get_logger().warn(
                    f"cuVSLAM tracking lost (frame {self._track_count}); holding last correction. "
                    f"total lost: {self._lost_count}")
            # Re-broadcast last good correction with a fresh stamp so the TF
            # doesn't go stale and downstream lookups keep working.
            if self._last_map_from_odom is not None:
                self._broadcast_map_from_odom(self._last_map_from_odom, latest_stamp)
            return

        map_from_body = cuvslam_pose_to_ros_matrix(wfr.pose)
        self._last_pose_xyz = map_from_body[:3, 3]
        self._dbg_raw_t = tuple(round(float(v), 3) for v in wfr.pose.translation)

        # Correction: T(map<-odom) = T(map<-body) . T(body<-odom)
        try:
            tf_ob = self.tf_buffer.lookup_transform(
                self.odom_frame, self.body_frame, latest_stamp,
                timeout=rclpy.duration.Duration(seconds=self.tf_timeout))
        except Exception:
            try:
                tf_ob = self.tf_buffer.lookup_transform(
                    self.odom_frame, self.body_frame, rclpy.time.Time(),
                    timeout=rclpy.duration.Duration(seconds=self.tf_timeout))
            except Exception as e:
                self.get_logger().warn(
                    f"TF {self.odom_frame}<-{self.body_frame} lookup failed: {e}",
                    throttle_duration_sec=5.0)
                return
        odom_from_body = transform_to_matrix(tf_ob)
        body_from_odom = np.linalg.inv(odom_from_body)
        map_from_odom = map_from_body @ body_from_odom

        self._last_map_from_odom = map_from_odom
        self._broadcast_map_from_odom(map_from_odom, latest_stamp)

        if self.publish_odom:
            self._publish_odometry(map_from_body, latest_stamp)

    def _broadcast_map_from_odom(self, M: np.ndarray, stamp) -> None:
        q = matrix_to_quat(M[:3, :3])
        t = M[:3, 3]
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

    def _publish_odometry(self, map_from_body: np.ndarray, stamp) -> None:
        q = matrix_to_quat(map_from_body[:3, :3])
        t = map_from_body[:3, 3]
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


def main():
    rclpy.init()
    node = CuvslamOdometry()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
