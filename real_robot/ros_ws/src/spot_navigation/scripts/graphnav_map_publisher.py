#!/usr/bin/env python3
"""
Publish Boston Dynamics' onboard GraphNav 3D map as a latched PointCloud2 for
direct visual A/B against the external nvblox / cloud_assembler maps.

Connects to Spot directly via the stock SDK (hostname/username/password params,
same values as spot_ros_config.yaml) — the driver exposes the live pose but not
the downloaded graph/snapshots, so this node owns its own read-only SDK client
for map data. It does NOT take the robot's lease unless mode:=record.

Modes:
  mode:=localize  Upload an existing .walk map (graph_path param) and localize
                  to it via set_initial_localization_fiducial. Then download
                  the graph + anchoring + waypoint snapshots, decode each
                  waypoint's point cloud, place it via
                  seed_tform_waypoint . waypoint_tform_ko . ko_tform_sensor,
                  and publish the concatenated cloud on
                  /spot/graphnav/map_cloud (latched, frame `map`).
  mode:=record    Start GraphNav recording (StartRecording), then periodically
                  CreateWaypoint + re-download + republish so the cloud grows
                  as you drive. Stops recording on shutdown. Requires lease;
                  coexists with spot_driver (data RPCs need no lease, only
                  StartRecording/CreateWaypoint do). If lease conflict arises,
                  launch the driver without controllable:=True.
  mode:=download  One-shot: download + publish the current onboard map, no
                  recording, no localization. Useful after a tablet Autowalk.

The cloud is published with QoS transient_local (latched) so late RViz
subscribers get the full map. A refresh timer re-downloads + republishes at
refresh_period_sec (default 5 s in record mode, 0 = single-shot in localize/
download mode).
"""

import os
import threading
import time
from typing import Optional, List

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy

from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

# Boston Dynamics SDK
from bosdyn.client import create_standard_sdk
from bosdyn.client.graph_nav import GraphNavClient
from bosdyn.client.recording import GraphNavRecordingServiceClient
from bosdyn.client.lease import LeaseClient, Lease
from bosdyn.api.graph_nav import map_pb2, recording_pb2
from bosdyn.api import geometry_pb2
from bosdyn.client import math_helpers
from bosdyn.client import frame_helpers


def se3_to_matrix(pose) -> np.ndarray:
    """bosdyn SE3Pose (proto or math_helpers) -> 4x4 numpy."""
    if isinstance(pose, geometry_pb2.SE3Pose):
        pose = math_helpers.SE3Pose.from_proto(pose)
    return np.array(pose.to_matrix(), dtype=np.float64)


def get_frame_tform(fts, frame_a: str, frame_b: str) -> Optional[np.ndarray]:
    """T(a<-b) from a FrameTreeSnapshot, or None if not connected."""
    try:
        se3 = frame_helpers.get_a_tform_b(fts, frame_a, frame_b, validate=False)
        return se3_to_matrix(se3)
    except Exception:
        return None


def decode_pointcloud(pc) -> Optional[np.ndarray]:
    """Decode bosdyn.api.PointCloud -> (N,3) float32 xyz, or None.

    Supports ENCODING_XYZ_32F (raw float32 triples). Other encodings
    (XYZ_4SC / XYZ_5SC) are skipped — they are BD-internal compressed
    formats not documented for client-side decode.
    """
    if pc.encoding == pc.ENCODING_XYZ_32F:
        arr = np.frombuffer(pc.data, dtype=np.float32)
    else:
        return None
    if arr.size % 3 != 0:
        return None
    return arr.reshape(-1, 3).astype(np.float32)


def make_cloud_msg(points: np.ndarray, frame_id: str, stamp) -> PointCloud2:
    """Pack (N,3) float32 into a PointCloud2 (xyz only)."""
    msg = PointCloud2()
    msg.header = Header()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = points.shape[0] if points.size else 0
    msg.fields = [
        PointField(name='x', offset=0,  datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4,  datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8,  datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = points.astype(np.float32).tobytes() if points.size else b''
    return msg


class GraphnavMapPublisher(Node):
    def __init__(self):
        super().__init__("graphnav_map_publisher")

        # --- connection params (defaults from the env vars spot_ros2 also reads) ---
        self.declare_parameter("hostname", os.environ.get("SPOT_IP", ""))
        self.declare_parameter("username", os.environ.get("BOSDYN_CLIENT_USERNAME", ""))
        self.declare_parameter("password", os.environ.get("BOSDYN_CLIENT_PASSWORD", ""))
        self.declare_parameter("robot_name", "Spot")

        # --- behaviour ---
        self.declare_parameter("mode", "download")
        self.declare_parameter("graph_path", "")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("cloud_topic", "/spot/graphnav/map_cloud")
        self.declare_parameter("refresh_period_sec", 5.0)
        self.declare_parameter("waypoint_interval_sec", 8.0)
        self.declare_parameter("voxel_downsample", 0.05)
        self.declare_parameter("require_fiducials", True)

        self.hostname = self.get_parameter("hostname").value
        self.username = self.get_parameter("username").value
        self.password = self.get_parameter("password").value
        self.robot_name = self.get_parameter("robot_name").value
        self.mode = self.get_parameter("mode").value
        self.graph_path = self.get_parameter("graph_path").value
        self.map_frame = self.get_parameter("map_frame").value
        self.cloud_topic = self.get_parameter("cloud_topic").value
        self.refresh_period = float(self.get_parameter("refresh_period_sec").value)
        self.waypoint_interval = float(self.get_parameter("waypoint_interval_sec").value)
        self.voxel_ds = float(self.get_parameter("voxel_downsample").value)
        self.require_fiducials = bool(self.get_parameter("require_fiducials").value)

        latched = QoSProfile(depth=1,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=QoSReliabilityPolicy.RELIABLE)
        self.cloud_pub = self.create_publisher(PointCloud2, self.cloud_topic, latched)

        self._robot: Optional[Robot] = None
        self._graph_nav: Optional[GraphNavClient] = None
        self._recording: Optional[GraphNavRecordingServiceClient] = None
        self._lease_client: Optional[LeaseClient] = None
        self._lease: Optional[Lease] = None
        self._recording_started = False
        self._connected = False
        self._lock = threading.Lock()

        self.create_timer(2.0, self._stats)
        threading.Thread(target=self._connect_and_run, daemon=True).start()

    # ---------- BD connection ----------
    def _connect(self) -> bool:
        try:
            sdk = create_standard_sdk(self.robot_name)
            robot = sdk.create_robot(self.hostname)
            robot.authenticate(self.username, self.password)
            robot.sync_with_directory()
            robot.time_sync.waitForSync(10.0)
            self._graph_nav = robot.ensure_client(GraphNavClient.default_service_name)
            if self.mode == "record":
                self._recording = robot.ensure_client(GraphNavRecordingServiceClient.default_service_name)
                self._lease_client = robot.ensure_client(LeaseClient.default_service_name)
            self._robot = robot
            self._connected = True
            self.get_logger().info(f"Connected to {self.hostname} (mode={self.mode})")
            return True
        except Exception as e:
            self.get_logger().error(f"BD connection failed: {e}")
            return False

    def _acquire_lease(self) -> bool:
        try:
            self._lease = self._lease_client.acquire()
            self.get_logger().info("Acquired GraphNav recording lease")
            return True
        except Exception as e:
            self.get_logger().error(
                f"Lease acquire failed (is spot_driver holding it with controllable:=True? "
                f"try without): {e}")
            return False

    def _take_lease_for_data(self):
        """Lease for clear/upload/localize (record mode holds one for its life)."""
        if self._lease is not None:
            return self._lease
        if self._lease_client is None and self._robot is not None:
            self._lease_client = self._robot.ensure_client(LeaseClient.default_service_name)
        try:
            self._lease = self._lease_client.acquire()
            return self._lease
        except Exception as e:
            self.get_logger().warn(f"lease acquire for data op failed: {e}")
            return None

    # ---------- main flow ----------
    def _connect_and_run(self):
        if not self._connect():
            return
        try:
            if self.mode == "localize":
                if not self._do_localize():
                    return
                self._publish_once()
                if self.refresh_period > 0:
                    self.create_timer(self.refresh_period, self._publish_once)
            elif self.mode == "download":
                self._publish_once()
                if self.refresh_period > 0:
                    self.create_timer(self.refresh_period, self._publish_once)
            elif self.mode == "record":
                if not self._start_recording():
                    return
                self._publish_once()
                self.create_timer(self.refresh_period, self._publish_once)
                self.create_timer(self.waypoint_interval, self._record_create_waypoint)
            else:
                self.get_logger().error(f"unknown mode: '{self.mode}' (record | localize | download)")
        except Exception as e:
            self.get_logger().error(f"setup error: {e}")

    # ---------- localize ----------
    def _do_localize(self) -> bool:
        gp = self.graph_path
        if not gp:
            self.get_logger().warn("mode=localize but graph_path empty; localizing to onboard map")
        else:
            try:
                self._graph_nav.clear_graph(lease=self._take_lease_for_data())
                self._upload_walk(gp)
            except Exception as e:
                self.get_logger().error(f"upload failed: {e}")
                return False
        try:
            self._graph_nav.set_initial_localization_fiducial(
                lease=self._take_lease_for_data())
            self.get_logger().info("Set initial localization (fiducial). Drive near an AprilTag or recorded waypoint.")
        except Exception as e:
            self.get_logger().warn(f"set_initial_localization_fiducial failed: {e}")
        return True

    def _upload_walk(self, walk_dir: str):
        """Upload a .walk dir (graph + waypoint/edge snapshots) — mirrors the
        graph_nav_command_line SDK example."""
        graph_path = os.path.join(walk_dir, "graph")
        with open(graph_path, "rb") as f:
            graph = map_pb2.Graph()
            graph.ParseFromString(f.read())
        self._graph_nav.upload_graph(lease=self._take_lease_for_data(), graph=graph)
        ws_dir = os.path.join(walk_dir, "waypoint_snapshots")
        es_dir = os.path.join(walk_dir, "edge_snapshots")
        for wp in graph.waypoints.values():
            if not wp.snapshot_id:
                continue
            p = os.path.join(ws_dir, wp.snapshot_id)
            if not os.path.exists(p):
                continue
            snap = map_pb2.WaypointSnapshot()
            with open(p, "rb") as f:
                snap.ParseFromString(f.read())
            self._graph_nav.upload_waypoint_snapshot(snap, lease=self._take_lease_for_data())
        for e in graph.edges.values():
            if not e.snapshot_id:
                continue
            p = os.path.join(es_dir, e.snapshot_id)
            if not os.path.exists(p):
                continue
            snap = map_pb2.EdgeSnapshot()
            with open(p, "rb") as f:
                snap.ParseFromString(f.read())
            self._graph_nav.upload_edge_snapshot(snap, lease=self._take_lease_for_data())
        self.get_logger().info(f"Uploaded graph from {walk_dir} ({len(graph.waypoints)} waypoints)")

    # ---------- record ----------
    def _start_recording(self) -> bool:
        if not self._acquire_lease():
            return False
        try:
            try:
                self._graph_nav.clear_graph(lease=self._lease)
            except Exception as e:
                self.get_logger().warn(f"clear_graph: {e}")
            env = recording_pb2.RecordingEnvironment(name_prefix="spot_nav_")
            self._recording.start_recording(lease=self._lease, recording_environment=env,
                                            require_fiducials=self.require_fiducials)
            self._recording_started = True
            self.get_logger().info("GraphNav recording started — drive the robot to build the map")
            return True
        except Exception as e:
            self.get_logger().error(f"start_recording failed: {e}")
            return False

    def _record_create_waypoint(self):
        if not self._recording_started:
            return
        try:
            wp_id = self._recording.create_waypoint(lease=self._lease,
                                                    waypoint_name=f"wp_{int(time.time())}")
            self.get_logger().info(f"Created waypoint {wp_id}")
        except Exception as e:
            self.get_logger().warn(f"create_waypoint: {e}", throttle_duration_sec=5.0)

    # ---------- download + assemble + publish ----------
    def _publish_once(self):
        with self._lock:
            try:
                self._download_and_publish()
            except Exception as e:
                self.get_logger().warn(f"map publish failed: {e}", throttle_duration_sec=5.0)

    def _download_and_publish(self):
        graph = self._download_graph()
        if graph is None:
            return
        anchors = {a.id: a for a in graph.anchoring.anchors}
        if not anchors:
            self.get_logger().info("No anchoring yet (map not processed); waiting...",
                                   throttle_duration_sec=10.0)
            return
        all_pts: List[np.ndarray] = []
        n_wp = 0
        for wp_id, wp in graph.waypoints.items():
            anchor = anchors.get(wp_id)
            if anchor is None:
                continue
            seed_t_wp = se3_to_matrix(anchor.seed_tform_waypoint)
            wp_t_ko = se3_to_matrix(wp.waypoint_tform_ko)
            snap = self._download_snapshot(wp.snapshot_id)
            if snap is None or not snap.point_cloud.num_points:
                continue
            pts = decode_pointcloud(snap.point_cloud)
            if pts is None or pts.shape[0] == 0:
                continue
            sensor_frame = snap.point_cloud.source.frame_name_sensor or "body"
            ko_t_sensor = get_frame_tform(snap.point_cloud.source.transforms_snapshot,
                                          "odom", sensor_frame)
            if ko_t_sensor is None:
                ko_t_sensor = get_frame_tform(snap.point_cloud.source.transforms_snapshot,
                                              "body", sensor_frame)
            if ko_t_sensor is None:
                ko_t_sensor = np.eye(4)
            seed_t_sensor = seed_t_wp @ wp_t_ko @ ko_t_sensor
            hom = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])
            world = (seed_t_sensor.astype(np.float32) @ hom.T).T[:, :3]
            all_pts.append(world)
            n_wp += 1
        if not all_pts:
            self.get_logger().info("GraphNav map empty (no waypoint clouds yet)",
                                   throttle_duration_sec=10.0)
            return
        merged = np.concatenate(all_pts, axis=0)
        if self.voxel_ds > 0 and merged.shape[0] > 0:
            merged = self._voxel_downsample(merged, self.voxel_ds)
        stamp = self.get_clock().now().to_msg()
        msg = make_cloud_msg(merged, self.map_frame, stamp)
        self.cloud_pub.publish(msg)
        self.get_logger().info(
            f"Published GraphNav map: {merged.shape[0]} pts from {n_wp} waypoints "
            f"({len(graph.waypoints)} total)")

    def _download_graph(self) -> Optional[map_pb2.Graph]:
        try:
            resp = self._graph_nav.download_graph()
            return resp.graph
        except Exception as e:
            self.get_logger().warn(f"download_graph: {e}", throttle_duration_sec=10.0)
            return None

    def _download_snapshot(self, snap_id: str) -> Optional[map_pb2.WaypointSnapshot]:
        if not snap_id:
            return None
        try:
            return self._graph_nav.download_waypoint_snapshot(
                snap_id, download_images=False, do_not_download_point_cloud=False)
        except Exception as e:
            self.get_logger().debug(f"snapshot {snap_id} failed: {e}")
            return None

    def _voxel_downsample(self, pts: np.ndarray, voxel: float) -> np.ndarray:
        keys = np.floor(pts / voxel).astype(np.int64)
        _, idx = np.unique(keys, axis=0, return_index=True)
        return pts[np.sort(idx)]

    # ---------- lifecycle ----------
    def _stats(self):
        if not self._connected:
            self.get_logger().info("graphnav_map_publisher: connecting to robot...",
                                   throttle_duration_sec=10.0)

    def destroy_node(self):
        try:
            if self._recording_started and self._recording is not None:
                self._recording.stop_recording(lease=self._lease)
                self.get_logger().info("GraphNav recording stopped")
        except Exception:
            pass
        try:
            if self._lease is not None and self._lease_client is not None:
                self._lease_client.return_lease(self._lease)
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = GraphnavMapPublisher()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
