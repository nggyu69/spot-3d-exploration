#!/usr/bin/env python3
"""
nav2r_cloud_merge.py -- merge /velodyne_points + the 5 Spot body depth cams into ONE
instantaneous cloud in spot/body, feeding the Nav2 obstacle layer via pointcloud_to_laserscan.

WHY (design intent, user-approved -- "merge the depth and lidar first and then convert to
laserscan"):
  * An INSTANTANEOUS merged cloud is immune to the odometry z-drift that corrupts the
    time-accumulated nvblox map -- every point is a live sensor return, never integrated.
  * The 5 body depth cams add LOW-obstacle vision the VLP-16 misses: the lidar's ~1.9 m
    near-blind disk under the robot and its single tilted band skip short obstacles that the
    downward-looking body cams see.

CHAIN (real frames, see HARDWARE_PORT_CHECKLIST.md):
  /velodyne_points (spot/velodyne) --+
  5x /spot/depth_registered/*/image  +--> [this node, crop+merge in spot/body] --> /nav2r_merged_cloud
  5x .../camera_info ----------------+                                              (frame spot/body)
        --> pointcloud_to_laserscan (wide band, target spot/body) --> /scan --> nav_safety + MPPI obstacle_layer

HOW:
  * Depth Image -> XYZ via each cam's CameraInfo intrinsics (16UC1 mm or 32FC1 m), aggressively
    subsampled (every Nth pixel; obstacle marking does not need density).
  * Everything is transformed into spot/body via TF. body<-sensor is a STATIC/rigid transform
    (body-mounted cams + velodyne), so a latest-TF lookup is numerically exact; we still try the
    message stamp first and fall back to latest on extrapolation (the proven pattern).
  * Per-source z-crop, BODY-relative (floor nominal -0.68 m below body):
      - cam points      z in [CAM_Z_MIN, CAM_Z_MAX]   default [-0.50, +0.60]  (~18 cm above floor
                                                        up: catches low obstacles, robust to gait dip)
      - velodyne points z in [LIDAR_Z_MIN, LIDAR_Z_MAX] default [-0.33, +0.60]
  * Publication is DRIVEN OFF velodyne arrival and decimated to ~5 Hz (velodyne ~11.8 Hz). The
    cams are slow (~1.4 Hz each) so the latest converted per-cam points are cached (in body frame)
    and attached to each velodyne tick. Stale cam caches (> CAM_MAX_AGE s) are dropped so a dead
    cam never leaves a ghost obstacle.

All numeric params come from env vars (decimals). CPU-light: numpy-vectorized, no per-pixel loops.

ENV:
  MERGED_CLOUD_TOPIC  /nav2r_merged_cloud     output cloud topic
  CLOUD_TOPIC         /velodyne_points        lidar input (publication driver)
  BASE_FRAME          spot/body               merge/output frame (== TARGET_FRAME)
  DEPTH_CAM_TOPICS    <5 body cam image topics, space- or comma-separated>
  DEPTH_SCALE         0.001                   16UC1 raw -> metres
  DEPTH_CAM_MIN       0.3                     drop depth returns nearer than this (m)
  DEPTH_CAM_MAX       3.0                     drop depth returns farther than this (m)
  CAM_SUBSAMPLE       4                       keep every Nth pixel in u and v (int >= 1)
  CAM_Z_MIN/CAM_Z_MAX     -0.50 / 0.60        cam body-relative z keep band
  LIDAR_Z_MIN/LIDAR_Z_MAX -0.33 / 0.60        velodyne body-relative z keep band
  CAM_MAX_AGE         2.0                     drop a cam's cached points older than this (s)
  PUB_MIN_INTERVAL    0.18                    min seconds between publishes (~5.5 Hz cap)
  TF_TIMEOUT          0.1                     TF lookup timeout (s)
  USE_SIM_TIME        false
"""

import os
import time
from functools import partial

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2, PointField, Image, CameraInfo
import tf2_ros

# ---- env config ----------------------------------------------------------------
MERGED_CLOUD_TOPIC = os.environ.get("MERGED_CLOUD_TOPIC", "/nav2r_merged_cloud")
CLOUD_TOPIC = os.environ.get("CLOUD_TOPIC", "/velodyne_points")
ODOM_FRAME = os.environ.get("ODOM_FRAME", "spot/odom")
CAM_MIN_NEIGHBORS = int(os.environ.get("CAM_MIN_NEIGHBORS", "6"))   # of 8, on subsampled grid
CAM_EDGE_JUMP = float(os.environ.get("CAM_EDGE_JUMP", "0.15"))      # m, reject mixed pixels
BASE_FRAME = os.environ.get("BASE_FRAME", os.environ.get("TARGET_FRAME", "spot/body"))

_DEFAULT_CAMS = (
    "/spot/depth_registered/frontleft/image "
    "/spot/depth_registered/frontright/image "
    "/spot/depth_registered/left/image "
    "/spot/depth_registered/right/image "
    "/spot/depth_registered/back/image"
)
_raw_cams = os.environ.get("DEPTH_CAM_TOPICS", _DEFAULT_CAMS).replace(",", " ")
DEPTH_CAM_TOPICS = [t for t in _raw_cams.split() if t]

DEPTH_SCALE = float(os.environ.get("DEPTH_SCALE", "0.001"))
DEPTH_CAM_MIN = float(os.environ.get("DEPTH_CAM_MIN", "0.3"))
DEPTH_CAM_MAX = float(os.environ.get("DEPTH_CAM_MAX", "3.0"))
CAM_SUBSAMPLE = max(1, int(float(os.environ.get("CAM_SUBSAMPLE", "4"))))
CAM_Z_MIN = float(os.environ.get("CAM_Z_MIN", "-0.50"))
CAM_Z_MAX = float(os.environ.get("CAM_Z_MAX", "0.60"))
LIDAR_Z_MIN = float(os.environ.get("LIDAR_Z_MIN", "-0.33"))
LIDAR_Z_MAX = float(os.environ.get("LIDAR_Z_MAX", "0.60"))
CAM_MAX_AGE = float(os.environ.get("CAM_MAX_AGE", "2.0"))
PUB_MIN_INTERVAL = float(os.environ.get("PUB_MIN_INTERVAL", "0.18"))
TF_TIMEOUT = float(os.environ.get("TF_TIMEOUT", "0.1"))
USE_SIM_TIME = os.environ.get("USE_SIM_TIME", "false").lower() in ("1", "true", "yes")

# PointField datatype -> numpy dtype (ROS sensor_msgs PointField enum)
_PF_TO_NP = {
    1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16,
    5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64,
}


def _quat_to_R(x, y, z, w):
    """Unit-quaternion -> 3x3 rotation matrix."""
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ], dtype=np.float64)


class CloudMerge(Node):
    def __init__(self):
        super().__init__("nav2r_cloud_merge")
        self.set_parameters(
            [rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, USE_SIM_TIME)])

        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)

        # per-cam intrinsics + latest converted body-frame points
        # cams[i] = {topic, info_topic, fx, fy, cx, cy, pts (Nx3 body), mono}
        self.cams = []
        for t in DEPTH_CAM_TOPICS:
            self.cams.append({
                "topic": t,
                "info_topic": t.rsplit("/", 1)[0] + "/camera_info",
                "fx": None, "fy": None, "cx": None, "cy": None,
                "pts": None, "mono": 0.0,
            })

        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                history=HistoryPolicy.KEEP_LAST, depth=5)

        self.pub = self.create_publisher(PointCloud2, MERGED_CLOUD_TOPIC, sensor_qos)
        self.sub_cloud = self.create_subscription(
            PointCloud2, CLOUD_TOPIC, self._on_cloud, sensor_qos)
        self.depth_subs = []
        for i, cam in enumerate(self.cams):
            self.depth_subs.append(self.create_subscription(
                Image, cam["topic"], partial(self._on_depth, idx=i), sensor_qos))
            self.depth_subs.append(self.create_subscription(
                CameraInfo, cam["info_topic"], partial(self._on_caminfo, idx=i), sensor_qos))

        self._last_pub_mono = 0.0
        self._tf_warned = False

        self.get_logger().info(
            f"cloud_merge up: lidar={CLOUD_TOPIC} cams={len(self.cams)} -> {MERGED_CLOUD_TOPIC} "
            f"(frame {BASE_FRAME}); sub={CAM_SUBSAMPLE} cam_z=[{CAM_Z_MIN},{CAM_Z_MAX}] "
            f"lidar_z=[{LIDAR_Z_MIN},{LIDAR_Z_MAX}] pub<=~{1.0 / max(PUB_MIN_INTERVAL, 1e-3):.1f}Hz")

    # ---- TF: T_body_sensor (4x4) or None -----------------------------------
    def _pose(self, frame, stamp):
        """T_base_sensor from TF. Try the message stamp first; fall back to latest on
        extrapolation (body<-sensor is static, so latest is exact)."""
        to = Duration(seconds=TF_TIMEOUT)
        try:
            tf = self.tf_buf.lookup_transform(BASE_FRAME, frame, stamp, timeout=to)
        except Exception:
            try:
                tf = self.tf_buf.lookup_transform(BASE_FRAME, frame, rclpy.time.Time())
            except Exception as e:
                if not self._tf_warned:
                    self.get_logger().warn(f"TF {BASE_FRAME}<-{frame} unavailable: {e}")
                    self._tf_warned = True
                return None
        t = tf.transform.translation
        q = tf.transform.rotation
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = _quat_to_R(q.x, q.y, q.z, q.w)
        T[:3, 3] = [t.x, t.y, t.z]
        return T

    # ---- CameraInfo: latch intrinsics --------------------------------------
    def _on_caminfo(self, msg, idx):
        cam = self.cams[idx]
        if cam["fx"] is not None:
            return
        cam["fx"], cam["fy"] = float(msg.k[0]), float(msg.k[4])
        cam["cx"], cam["cy"] = float(msg.k[2]), float(msg.k[5])
        self.get_logger().info(
            f"caminfo[{idx}] fx={cam['fx']:.1f} fy={cam['fy']:.1f} "
            f"cx={cam['cx']:.1f} cy={cam['cy']:.1f} ({cam['topic']})")

    # ---- Depth Image: convert -> body-frame points, cache ------------------
    def _on_depth(self, msg, idx):
        cam = self.cams[idx]
        if cam["fx"] is None:
            return  # intrinsics not in yet -> drop this early frame
        H, W = int(msg.height), int(msg.width)
        try:
            if msg.encoding == "32FC1":
                raw = np.frombuffer(bytes(msg.data), dtype=np.float32)
                if msg.is_bigendian:
                    raw = raw.byteswap()
                d = raw.reshape(H, W).astype(np.float32, copy=True)
                d[~np.isfinite(d) | (d < 0.0)] = 0.0
            else:  # 16UC1 mm (Spot default)
                raw = np.frombuffer(bytes(msg.data), dtype=np.uint16)
                if msg.is_bigendian:
                    raw = raw.byteswap()
                d = raw.reshape(H, W).astype(np.float32) * DEPTH_SCALE
        except Exception as e:
            self.get_logger().warn(f"depth[{idx}] parse failed: {e}", throttle_duration_sec=5.0)
            return

        s = CAM_SUBSAMPLE
        ds = d[::s, ::s]
        # Evidence filter (same cure as the nvblox /map speckle fix): a pixel survives only if
        # enough of its 8 neighbours (subsampled grid) are valid AND it agrees with them in
        # depth. Kills isolated noise spikes + mixed pixels at edges before they become
        # phantom scan obstacles.
        valid = (ds >= DEPTH_CAM_MIN) & (ds <= DEPTH_CAM_MAX)
        vpad = np.pad(valid, 1)
        dpad = np.pad(np.where(valid, ds, 0.0), 1)
        nb_cnt = np.zeros_like(ds, dtype=np.int16)
        nb_sum = np.zeros_like(ds, dtype=np.float64)
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                if dv == 0 and du == 0:
                    continue
                nb_cnt += vpad[1 + dv:vpad.shape[0] - 1 + dv, 1 + du:vpad.shape[1] - 1 + du]
                nb_sum += dpad[1 + dv:dpad.shape[0] - 1 + dv, 1 + du:dpad.shape[1] - 1 + du]
        with np.errstate(invalid="ignore", divide="ignore"):
            nb_mean = np.where(nb_cnt > 0, nb_sum / np.maximum(nb_cnt, 1), 0.0)
        keep = valid & (nb_cnt >= CAM_MIN_NEIGHBORS) & (np.abs(ds - nb_mean) <= CAM_EDGE_JUMP)
        vs, us = np.nonzero(keep)
        if len(vs) == 0:
            cam["pts"] = None
            cam["mono"] = time.monotonic()
            return
        z = ds[vs, us].astype(np.float64)
        u_full = us.astype(np.float64) * s
        v_full = vs.astype(np.float64) * s
        x = (u_full - cam["cx"]) / cam["fx"] * z
        y = (v_full - cam["cy"]) / cam["fy"] * z
        P_cam = np.stack([x, y, z], axis=1)  # camera-optical XYZ

        T = self._pose(msg.header.frame_id, rclpy.time.Time.from_msg(msg.header.stamp))
        if T is None:
            return
        P_body = P_cam @ T[:3, :3].T + T[:3, 3]  # -> spot/body
        zg = P_body @ self._gravity_axis()  # height along gravity, body-origin-relative
        m = (zg >= CAM_Z_MIN) & (zg <= CAM_Z_MAX)
        cam["pts"] = P_body[m].astype(np.float32) if np.any(m) else None
        cam["mono"] = time.monotonic()


    def _gravity_axis(self):
        """Unit vector of the ODOM (gravity-aligned) z-axis expressed in spot/body coords.
        Crop slabs computed against this axis stay LEVEL when the body pitches/rolls with
        the gait (body-frame z-crops tilt and scoop the floor into the band at range).
        Falls back to body z-axis if TF is unavailable."""
        try:
            tr = self.tf_buffer.lookup_transform(
                ODOM_FRAME, BASE_FRAME, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=TF_TIMEOUT))
            q = tr.transform.rotation
            # third row of rotation matrix from quaternion (odom<-body)
            r3 = np.array([2.0 * (q.x * q.z - q.w * q.y),
                           2.0 * (q.y * q.z + q.w * q.x),
                           1.0 - 2.0 * (q.x * q.x + q.y * q.y)])
            n = np.linalg.norm(r3)
            return r3 / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])
        except Exception:
            return np.array([0.0, 0.0, 1.0])

    # ---- Velodyne cloud: parse, crop, merge, publish -----------------------
    def _on_cloud(self, msg):
        now = time.monotonic()
        if (now - self._last_pub_mono) < PUB_MIN_INTERVAL:
            return  # decimate to ~5 Hz
        parts = []

        lidar_body = self._cloud_to_body(msg)
        if lidar_body is not None and len(lidar_body):
            zc = lidar_body @ self._gravity_axis()  # gravity-aligned height, not body z
            lidar_body = lidar_body[(zc >= LIDAR_Z_MIN) & (zc <= LIDAR_Z_MAX)]
            if len(lidar_body):
                parts.append(lidar_body.astype(np.float32))

        for cam in self.cams:
            p = cam["pts"]
            if p is not None and len(p) and (now - cam["mono"]) <= CAM_MAX_AGE:
                parts.append(p)

        if not parts:
            return
        merged = np.concatenate(parts, axis=0)
        self.pub.publish(self._make_cloud(merged, msg.header.stamp))
        self._last_pub_mono = now

    def _cloud_to_body(self, msg):
        """PointCloud2 -> Nx3 float64 in spot/body (finite points only)."""
        try:
            names, formats, offsets = [], [], []
            for f in msg.fields:
                if f.name in ("x", "y", "z") and f.datatype in _PF_TO_NP:
                    names.append(f.name)
                    formats.append(_PF_TO_NP[f.datatype])
                    offsets.append(f.offset)
            if set(names) != {"x", "y", "z"}:
                return None
            dt = np.dtype({"names": names, "formats": formats,
                           "offsets": offsets, "itemsize": msg.point_step})
            n = int(msg.width) * int(msg.height)
            arr = np.frombuffer(bytes(msg.data), dtype=dt, count=n)
            xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
            xyz = xyz[np.isfinite(xyz).all(axis=1)]
        except Exception as e:
            self.get_logger().warn(f"cloud parse failed: {e}", throttle_duration_sec=5.0)
            return None
        if len(xyz) == 0:
            return None
        if msg.header.frame_id == BASE_FRAME:
            return xyz
        T = self._pose(msg.header.frame_id, rclpy.time.Time.from_msg(msg.header.stamp))
        if T is None:
            return None
        return xyz @ T[:3, :3].T + T[:3, 3]

    def _make_cloud(self, xyz, stamp):
        msg = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = BASE_FRAME
        msg.height = 1
        msg.width = int(len(xyz))
        msg.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * msg.width
        msg.is_dense = True
        msg.data = np.ascontiguousarray(xyz[:, :3], dtype=np.float32).tobytes()
        return msg


def main():
    rclpy.init()
    n = CloudMerge()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
