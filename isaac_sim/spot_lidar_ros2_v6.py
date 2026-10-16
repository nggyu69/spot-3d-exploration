# Spot quadruped + Velodyne VLP-16 (RTX lidar) + ROS 2 PointCloud2,
# /cmd_vel teleop, /clock, and TF.
#
# Isaac Sim 6.1 port of spot_lidar_ros2.py (the 5.1 driver). Same topics, frames, rates,
# env knobs and policy path; only the API changes 6.1 forces. Launched by
# run_isaac_stack_v6.sh, which bind-mounts this file and spot_policy_v51.py into the
# isaac-sim:6.1.0 container:
#   /isaac-sim/python.sh /isaac-sim/spot_lidar_ros2_v6.py
#
# Topics published:
#   /Spot/Velodyne_Puck/point_cloud  sensor_msgs/PointCloud2  (frame: velodyne)
#   /Spot/depth/<cam>/image           sensor_msgs/Image        32FC1, METRES (frame: <cam>_optical)
#   /Spot/depth/<cam>/camera_info     sensor_msgs/CameraInfo
#       for <cam> in front_left, front_right, left, right, back
#   /clock                            rosgraph_msgs/Clock
#   /tf                               tf2_msgs/TFMessage       (odom -> base_link,
#                                     base_link -> {velodyne, 5x <cam>_optical})
#
# Topics subscribed:
#   /cmd_vel                          geometry_msgs/Twist      (linear.x, linear.y, angular.z)

import math
import os

from isaacsim import SimulationApp

HEADLESS = os.environ.get("SPOT_HEADLESS", "0") == "1"
MAX_FRAMES = int(os.environ.get("SPOT_MAX_FRAMES", "0"))
LIDAR_CONFIG = os.environ.get("SPOT_LIDAR_CONFIG", "Example_Rotary")
CMD_VEL_TOPIC = os.environ.get("SPOT_CMD_VEL_TOPIC", "/cmd_vel")
LIDAR_TOPIC = os.environ.get("SPOT_LIDAR_TOPIC", "/Spot/Velodyne_Puck/point_cloud")
LIDAR_FRAME = os.environ.get("SPOT_LIDAR_FRAME", "velodyne")
BASE_FRAME = os.environ.get("SPOT_BASE_FRAME", "base_link")
ODOM_FRAME = os.environ.get("SPOT_ODOM_FRAME", "odom")
SPAWN_YAW = float(os.environ.get("SPOT_SPAWN_YAW", "0.0"))
LIN_SCALE = float(os.environ.get("SPOT_LIN_SCALE", "1.0"))
ANG_SCALE = float(os.environ.get("SPOT_ANG_SCALE", "1.0"))
# EMA smoothing for the finite-differenced odom twist. Matches odom_vel_shim.py alpha 0.3,
# which this in-source fix makes redundant.
ODOM_VEL_ALPHA = float(os.environ.get("SPOT_ODOM_VEL_ALPHA", "0.3"))


def _env_int(name, default):
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _env_float(name, default):
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


# --- body depth cameras (S1) -------------------------------------------------------------
# Five RTX depth cameras approximating the real Spot's body cameras. Each publishes a
# sensor_msgs/Image (32FC1, METRES -- do NOT set depth_scale downstream), a CameraInfo, and
# a base_link -> <name>_optical TF. Off with SPOT_DEPTH_CAMS=0.
DEPTH_CAMS_ON = os.environ.get("SPOT_DEPTH_CAMS", "1").strip().lower() not in ("0", "false", "no")
DEPTH_NS = os.environ.get("SPOT_DEPTH_NS", "").strip() or "/Spot/depth"
DEPTH_HFOV_DEG = _env_float("SPOT_DEPTH_HFOV", 87.0)
# frameSkipCount on the ROS2 camera helpers: 0 publishes every rendered frame. With the
# five cameras attached the render loop settles near 34 fps, so 2 (every 3rd frame) gives
# ~10 Hz per camera -- twice the >=5 Hz gate at a third of the DDS load. Rendering cost is
# unaffected (the render product renders either way); this only throttles serialisation
# and transport.
DEPTH_SKIP = _env_int("SPOT_DEPTH_SKIP", 2)

# 320x240 measured markedly better than 424x240: render rate 34.2 vs 24.9 fps, depth
# ~10 vs ~5.5 Hz, lidar 2.7 vs 1.8 Hz -- and the squarer frame widens VFOV from 56.5 to
# 70.9 deg at the same HFOV, which is exactly the downward coverage these cameras exist
# to provide. Fewer pixels and a better frustum; see the S1 results in
# handoff/spot/realbot_port/isaac_stack_integration_plan.md.
_res_raw = os.environ.get("SPOT_DEPTH_RES", "").strip() or "320x240"
try:
    DEPTH_W, DEPTH_H = [int(v) for v in _res_raw.lower().split("x")]
except ValueError:
    DEPTH_W, DEPTH_H = 424, 240

# name, (x, y, z) in base_link metres, yaw about +Z (deg, +left), pitch DOWN (deg).
# base_link sits at the body centre; the Spot body shell is ~0.9 m long and ~0.22 m wide,
# so these place each camera just inside the shell surface and tilt it at the floor to fill
# the VLP-16's ~1.9 m near-blind disk. The real robot's front pair is also rolled ~90 deg
# (portrait); that is deliberately NOT reproduced here -- it buys nothing for TSDF fusion
# and makes the TF/coverage check harder to read.
DEPTH_CAM_SPECS = [
    ("front_left",  (0.44,  0.075, 0.02),   30.0, 30.0),
    ("front_right", (0.44, -0.075, 0.02),  -30.0, 30.0),
    ("left",        (0.03,  0.110, 0.02),   90.0, 25.0),
    ("right",       (0.03, -0.110, 0.02),  -90.0, 25.0),
    ("back",        (-0.44, 0.000, 0.02),  180.0, 25.0),
]


def _qmul(a, b):
    """Hamilton product of two (x, y, z, w) quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _cam_optical_quat(yaw_deg, pitch_down_deg):
    """base_link -> <cam>_optical rotation as (x, y, z, w).

    Composed as R_z(yaw) * R_y(pitch_down) * R_link_to_optical, where the last term is the
    standard ROS camera-link-to-optical rotation (rpy -90, 0, -90): optical +Z looks along
    the camera's forward axis, +X is image-right, +Y is image-down.
    """
    hz = math.radians(yaw_deg) * 0.5
    hy = math.radians(pitch_down_deg) * 0.5
    q_yaw = (0.0, 0.0, math.sin(hz), math.cos(hz))
    q_pitch = (0.0, math.sin(hy), 0.0, math.cos(hy))
    q_link_to_optical = (-0.5, 0.5, -0.5, 0.5)
    return _qmul(_qmul(q_yaw, q_pitch), q_link_to_optical)

simulation_app = SimulationApp({"headless": HEADLESS})

import carb
import numpy as np
import omni
import omni.graph.core as og
import omni.kit.commands
import omni.replicator.core as rep
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.core.utils.prims import define_prim
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux
# 6.x turned isaacsim.robot.policy.examples' SpotFlatTerrainPolicy into a stub that raises;
# this is the 5.1 class, vendored unchanged.
from spot_policy_v51 import SpotFlatTerrainPolicy

enable_extension("isaacsim.ros2.bridge")
simulation_app.update()


SPOT_PRIM = "/World/Spot"
SPOT_BODY = "/World/Spot/body"
LIDAR_MOUNT = SPOT_BODY + "/lidar"          # Xform at body + 0.3 m
LIDAR_PRIM = LIDAR_MOUNT + "/sensor"        # the OmniLidar prim itself
# True 16-beam VLP-16 OmniLidar USD, converted from the shipped Velodyne_VLP16.json via
# tools/isaacsim.sensors.rtx/convert_lidar_json_to_usda.py. If absent, fall back to the
# dense ~456k-pt default RTX lidar. 6.1 does not ship it; the launcher mounts
# Velodyne_VLP16_v6.usda = the 5.1 file plus omni:sensor:Core:patternFiringRateHz = 18000,
# because 6.x reads the firing rate from that attribute instead of reportRateBaseHz
# (unauthored it defaults to 36 kHz and the model rejects the 34.56 us fire times).
VLP16_USD = os.environ.get(
    "SPOT_LIDAR_USD",
    "/isaac-sim/Velodyne_VLP16_v6.usda",
)


class _EMAActionFilter:
    """Wraps a policy module (stock net or SPOT_POLICY_PT override) and applies an
    exponential moving average low-pass filter to its raw action output:
        a_filt = alpha * a_raw + (1 - alpha) * a_filt_prev
    Called once per control step by PolicyController._compute_action (i.e. at the
    _decimation-gated rate, not every physics step), so this is the applied action's
    actual control-step granularity. alpha=1.0 is an identity passthrough.
    """

    def __init__(self, module, alpha):
        self._module = module
        self._alpha = alpha
        self._state = None

    def __call__(self, obs):
        raw = self._module(obs)
        if self._state is None:
            self._state = raw.clone()
        else:
            self._state = self._alpha * raw + (1.0 - self._alpha) * self._state
        return self._state

    def __getattr__(self, name):
        # Forward anything else (e.g. .eval(), .to()) to the wrapped module.
        return getattr(self._module, name)


class SpotRunner:
    def __init__(self, physics_dt=1 / 200.0, render_dt=1 / 60.0):
        self._world = World(stage_units_in_meters=1.0, physics_dt=physics_dt, rendering_dt=render_dt)

        assets_root_path = get_assets_root_path()
        if assets_root_path is None:
            carb.log_error("Could not find Isaac Sim assets folder")
            simulation_app.close()
            raise SystemExit(1)

        # Environment stage. Default = Simple_Warehouse (from the asset root). Override with
        # SPOT_ENV_USD to reference a LOCAL usd (e.g. /isaac-sim/ramp_world_check.usd) — this
        # sidesteps the warehouse's heavy/cold material-shader compile that hangs a fresh
        # container, and lets the test matrix run directly in the ramp world.
        env_usd = os.environ.get("SPOT_ENV_USD", "").strip()
        if env_usd:
            env_prim = define_prim("/World/Env", "Xform")
            env_prim.GetReferences().AddReference(env_usd)
            print(f"[spot_lidar_ros2] Environment stage: {env_usd} (local override)")
        else:
            env_prim = define_prim("/World/Warehouse", "Xform")
            env_prim.GetReferences().AddReference(
                assets_root_path + "/Isaac/Environments/Simple_Warehouse/warehouse.usd"
            )
            print("[spot_lidar_ros2] Environment stage: Simple_Warehouse (default)")

        if not HEADLESS:
            dome = UsdLux.DomeLight.Define(omni.usd.get_context().get_stage(), "/World/GuiDomeLight")
            dome.CreateIntensityAttr(1000.0)
            dome.CreateColorAttr(Gf.Vec3f(0.85, 0.90, 1.0))

        spawn = self._resolve_spawn(stage=omni.usd.get_context().get_stage())
        self._spawn = spawn
        print(f"[dbg] creating SpotFlatTerrainPolicy at spawn={spawn} (loads spot.usd + RL policy .pt)...", flush=True)
        self._spot = SpotFlatTerrainPolicy(
            prim_path=SPOT_PRIM,
            name="Spot",
            position=np.array(spawn),
            orientation=np.array(
                [math.cos(SPAWN_YAW * 0.5), 0.0, 0.0, math.sin(SPAWN_YAW * 0.5)]
            ),
        )
        print(f"[dbg] SpotFlatTerrainPolicy constructed OK (yaw={SPAWN_YAW:.3f} rad)", flush=True)

        # Optional policy swap. SPOT_POLICY_PT = path to a TorchScript policy with the same
        # 48-dim obs / 12-dim action contract as the shipped flat policy (e.g. an Isaac Lab
        # rough-terrain export); unset = the stock flat policy the constructor just loaded.
        # Only the network is replaced -- decimation, dt, render_interval, gains and limits
        # stay as parsed from the stock spot_env.yaml, which is what the rough policy was
        # trained against (decimation 10, dt 0.002). The train-time params/env.yaml is an
        # Isaac Lab config dump with a different schema and must NOT be substituted here.
        policy_pt = os.environ.get("SPOT_POLICY_PT", "").strip()
        if policy_pt:
            import torch

            print(f"[dbg] SPOT_POLICY_PT set -> loading override policy {policy_pt}", flush=True)
            self._spot.policy = torch.jit.load(policy_pt)
            print(
                f"[dbg] override policy loaded OK (decimation={self._spot._decimation}, "
                f"dt={self._spot._dt}, action_scale={self._spot._action_scale})",
                flush=True,
            )
        else:
            print("[dbg] SPOT_POLICY_PT unset -> stock flat-terrain policy", flush=True)

        # Optional EMA low-pass filter on the policy's raw action output. Unset/empty =
        # OFF, bit-identical to today. Set to alpha in (0, 1] to smooth joint commands at
        # teleop time; alpha=1.0 is an identity passthrough. Wraps whichever policy is
        # active (stock or SPOT_POLICY_PT), so it applies uniformly either way.
        ema_env = os.environ.get("SPOT_ACTION_EMA", "").strip()
        ema_alpha = None
        if ema_env:
            try:
                parsed_alpha = float(ema_env)
            except ValueError:
                parsed_alpha = None
            if parsed_alpha is not None and 0.0 < parsed_alpha <= 1.0:
                ema_alpha = parsed_alpha
            else:
                print(
                    f"[dbg] SPOT_ACTION_EMA={ema_env!r} invalid (need a float alpha with "
                    "0 < alpha <= 1); running unfiltered",
                    flush=True,
                )
        if ema_alpha is not None:
            self._spot.policy = _EMAActionFilter(self._spot.policy, ema_alpha)
            print(f"[dbg] Action EMA filter: ON (alpha={ema_alpha})", flush=True)
        else:
            print("[dbg] Action EMA filter: OFF", flush=True)

        self._base_command = np.zeros(3)
        self._needs_reset = False
        self._first_step = True

    def _resolve_spawn(self, stage):
        # Spawn priority: SPOT_SPAWN_XYZ env ("x,y,z") > a "SpawnMarker" prim in the env
        # USD (its world translation + 0.6 m drop) > default (0,0,0.8). Lets the hardened
        # ramp world dictate a safe on-floor spawn so Spot never starts off an edge.
        env_xyz = os.environ.get("SPOT_SPAWN_XYZ", "").strip()
        if env_xyz:
            try:
                x, y, z = [float(v) for v in env_xyz.split(",")]
                print(f"[dbg] spawn from SPOT_SPAWN_XYZ={env_xyz}", flush=True)
                return [x, y, z]
            except Exception as e:
                print(f"[dbg] bad SPOT_SPAWN_XYZ ({e}); falling through", flush=True)
        try:
            for prim in stage.Traverse():
                if "SpawnMarker" in prim.GetName() or prim.GetName() == "SpawnMarker":
                    t = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
                    spawn = [float(t[0]), float(t[1]), float(t[2]) + 0.6]
                    print(f"[dbg] spawn from SpawnMarker prim {prim.GetPath()} -> {spawn}", flush=True)
                    return spawn
        except Exception as e:
            print(f"[dbg] SpawnMarker lookup failed ({e}); using default", flush=True)
        return [0.0, 0.0, 0.8]

    def attach_lidar(self):
        stage = omni.usd.get_context().get_stage()
        if os.path.isfile(VLP16_USD):
            # TRUE 16-beam VLP-16 (~28k pts/scan). Velodyne isn't in Isaac 5.1's
            # SUPPORTED_LIDAR_CONFIGS, so the config-name path falls back to a dense
            # ~456k-pt default that overloads the downstream CPU pipeline. Instead
            # reference our converted OmniLidar USD: a typeless DefinePrim + AddReference
            # inherits its OmniLidar type + omni:sensor:Core:* (16-beam) attributes.
            mount = stage.DefinePrim(LIDAR_MOUNT, "Xform")
            UsdGeom.Xformable(mount).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.3))
            lidar_prim = stage.DefinePrim(LIDAR_PRIM)
            lidar_prim.GetReferences().AddReference(VLP16_USD)
            # 6.x ignores ROS2RtxLidarHelper.fullScan; a full rotation per message now comes
            # from this sensor attribute (what IsaacSensorCreateRtxLidar sets). Unset, the
            # helper publishes one render frame's slice of the rotation.
            if lidar_prim.HasAttribute("omni:sensor:Core:accumulateOutputs"):
                lidar_prim.GetAttribute("omni:sensor:Core:accumulateOutputs").Set(True)
            else:
                lidar_prim.CreateAttribute(
                    "omni:sensor:Core:accumulateOutputs", Sdf.ValueTypeNames.Bool
                ).Set(True)
            lidar_path = LIDAR_PRIM
            print(f"[spot_lidar_ros2] VLP-16 OmniLidar referenced from {VLP16_USD}")
        else:
            # Fallback: dense ~456k-pt default RTX lidar via the create command.
            _, sensor = omni.kit.commands.execute(
                "IsaacSensorCreateRtxLidar", path="/lidar", parent=SPOT_BODY,
                config=LIDAR_CONFIG, translation=(0.0, 0.0, 0.3),
                orientation=Gf.Quatd(1.0, 0.0, 0.0, 0.0),
            )
            lidar_path = str(sensor.GetPath())
            print(f"[spot_lidar_ros2] VLP-16 USD not found; using dense default '{LIDAR_CONFIG}'")

        # Render product drives the RTX lidar pipeline. Isaac Sim 5.1 removed the
        # "RtxLidarROS2PublishPointCloud" replicator writer; PointCloud2 is published
        # via the isaacsim.ros2.bridge.ROS2RtxLidarHelper OmniGraph node (build_ros_graph).
        render_product = rep.create.render_product(lidar_path, [1, 1], name="SpotLidar")
        self._render_product_path = render_product.path
        self._lidar_path = lidar_path

    def attach_depth_cameras(self):
        """Create the five body depth cameras and their render products.

        Each camera prim carries the optical-frame rotation composed with a 180 deg roll
        about X: USD cameras look down local -Z with +Y up, so that extra roll makes the
        prim's parent frame coincide with the ROS optical frame (+Z forward, +Y down).
        The TF published for <name>_optical is therefore the optical rotation alone.
        """
        self._depth_cams = []
        if not DEPTH_CAMS_ON:
            print("[spot_lidar_ros2] depth cameras: DISABLED (SPOT_DEPTH_CAMS=0)")
            return

        stage = omni.usd.get_context().get_stage()
        # Aperture and focal length share units, so only their ratio sets the FOV.
        # Vertical aperture follows the pixel aspect so square pixels come out square.
        focal = 10.0
        h_aperture = 2.0 * focal * math.tan(math.radians(DEPTH_HFOV_DEG) * 0.5)
        v_aperture = h_aperture * (float(DEPTH_H) / float(DEPTH_W))
        vfov_deg = math.degrees(2.0 * math.atan(v_aperture / (2.0 * focal)))
        q_roll_x_180 = (1.0, 0.0, 0.0, 0.0)

        for name, (px, py, pz), yaw_deg, pitch_deg in DEPTH_CAM_SPECS:
            q_opt = _cam_optical_quat(yaw_deg, pitch_deg)
            q_prim = _qmul(q_opt, q_roll_x_180)

            cam_path = f"{SPOT_BODY}/depth_{name}"
            cam = UsdGeom.Camera.Define(stage, cam_path)
            xf = UsdGeom.Xformable(cam.GetPrim())
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(px, py, pz))
            xf.AddOrientOp().Set(Gf.Quatf(q_prim[3], Gf.Vec3f(q_prim[0], q_prim[1], q_prim[2])))
            cam.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)
            cam.CreateFocalLengthAttr().Set(focal)
            cam.CreateHorizontalApertureAttr().Set(h_aperture)
            cam.CreateVerticalApertureAttr().Set(v_aperture)
            # Near plane well inside nvblox's depth_cam_min_range (0.3); far plane beyond
            # its depth_cam_max_range (3.0) so the clip never truncates a usable return.
            cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 12.0))

            rp = rep.create.render_product(cam_path, (DEPTH_W, DEPTH_H), name=f"SpotDepth_{name}")
            self._depth_cams.append(
                {
                    "name": name,
                    "frame": f"{name}_optical",
                    "prim": cam_path,
                    "rp": rp.path,
                    "translation": [px, py, pz],
                    "rotation": [q_opt[0], q_opt[1], q_opt[2], q_opt[3]],
                }
            )

        topics = ",".join(f"{DEPTH_NS}/{c['name']}/image" for c in self._depth_cams)
        print(
            f"[spot_lidar_ros2] depth cameras: {len(self._depth_cams)} @ {DEPTH_W}x{DEPTH_H}, "
            f"HFOV={DEPTH_HFOV_DEG:.1f} deg VFOV={vfov_deg:.1f} deg, frameSkip={DEPTH_SKIP}"
        )
        print(f"[spot_lidar_ros2] DEPTH_CAM_TOPICS={topics}")

    def build_ros_graph(self):
        # Action graph:
        #   OnTick -> SubTwist (/cmd_vel)
        #   OnTick -> PubClock (/clock, sim time)
        #   OnTick -> TFOdomBase (raw, dynamic, odom -> base_link, set from body pose each step)
        #   OnTick -> TFBaseLidar (raw, static, base_link -> velodyne)
        keys = og.Controller.Keys
        graph_path = "/ROS_Spot"

        # Per depth camera: an Image publisher (32FC1 metres), a CameraInfo publisher, and a
        # raw base_link -> <name>_optical transform. All three tick off the same OnTick.
        cam_nodes, cam_values, cam_connect = [], [], []
        for cam in getattr(self, "_depth_cams", []):
            n_img = f"Depth_{cam['name']}"
            n_info = f"DepthInfo_{cam['name']}"
            n_tf = f"TFDepth_{cam['name']}"
            cam_nodes += [
                (n_img, "isaacsim.ros2.bridge.ROS2CameraHelper"),
                (n_info, "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
                (n_tf, "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"),
            ]
            cam_values += [
                (f"{n_img}.inputs:topicName", f"{DEPTH_NS}/{cam['name']}/image"),
                (f"{n_img}.inputs:frameId", cam["frame"]),
                (f"{n_img}.inputs:type", "depth"),
                (f"{n_img}.inputs:renderProductPath", cam["rp"]),
                (f"{n_img}.inputs:frameSkipCount", DEPTH_SKIP),
                (f"{n_info}.inputs:topicName", f"{DEPTH_NS}/{cam['name']}/camera_info"),
                (f"{n_info}.inputs:frameId", cam["frame"]),
                (f"{n_info}.inputs:renderProductPath", cam["rp"]),
                (f"{n_info}.inputs:frameSkipCount", DEPTH_SKIP),
                (f"{n_tf}.inputs:topicName", "/tf"),
                (f"{n_tf}.inputs:parentFrameId", BASE_FRAME),
                (f"{n_tf}.inputs:childFrameId", cam["frame"]),
                (f"{n_tf}.inputs:translation", cam["translation"]),
                (f"{n_tf}.inputs:rotation", cam["rotation"]),
            ]
            cam_connect += [
                ("OnTick.outputs:tick", f"{n_img}.inputs:execIn"),
                ("OnTick.outputs:tick", f"{n_info}.inputs:execIn"),
                ("OnTick.outputs:tick", f"{n_tf}.inputs:execIn"),
                ("Context.outputs:context", f"{n_img}.inputs:context"),
                ("Context.outputs:context", f"{n_info}.inputs:context"),
                ("Context.outputs:context", f"{n_tf}.inputs:context"),
                ("ReadSimTime.outputs:simulationTime", f"{n_tf}.inputs:timeStamp"),
            ]

        og.Controller.edit(
            {"graph_path": graph_path, "evaluator_name": "execution"},
            {
                keys.CREATE_NODES: [
                    ("OnTick", "omni.graph.action.OnPlaybackTick"),
                    ("Context", "isaacsim.ros2.bridge.ROS2Context"),
                    ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                    ("SubTwist", "isaacsim.ros2.bridge.ROS2SubscribeTwist"),
                    ("PubClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
                    ("TFOdomBase", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"),
                    ("TFBaseLidar", "isaacsim.ros2.bridge.ROS2PublishRawTransformTree"),
                    ("PubOdom", "isaacsim.ros2.bridge.ROS2PublishOdometry"),
                    ("RtxLidar", "isaacsim.ros2.bridge.ROS2RtxLidarHelper"),
                ] + cam_nodes,
                keys.SET_VALUES: [
                    ("SubTwist.inputs:topicName", CMD_VEL_TOPIC),
                    ("PubClock.inputs:topicName", "/clock"),

                    # RTX lidar -> PointCloud2 (Isaac 5.1 helper node). fullScan=True
                    # accumulates a full rotation per message (vs a thin per-frame slice).
                    ("RtxLidar.inputs:topicName", LIDAR_TOPIC),
                    ("RtxLidar.inputs:frameId", LIDAR_FRAME),
                    ("RtxLidar.inputs:type", "point_cloud"),
                    ("RtxLidar.inputs:renderProductPath", self._render_product_path),
                    ("RtxLidar.inputs:fullScan", True),

                    ("TFOdomBase.inputs:topicName", "/tf"),
                    ("TFOdomBase.inputs:parentFrameId", ODOM_FRAME),
                    ("TFOdomBase.inputs:childFrameId", BASE_FRAME),

                    ("TFBaseLidar.inputs:topicName", "/tf"),
                    ("TFBaseLidar.inputs:parentFrameId", BASE_FRAME),
                    ("TFBaseLidar.inputs:childFrameId", LIDAR_FRAME),
                    # Lidar mounted +0.3 m above body, no rotation. Quaternion is IJKR.
                    ("TFBaseLidar.inputs:translation", [0.0, 0.0, 0.3]),
                    ("TFBaseLidar.inputs:rotation", [0.0, 0.0, 0.0, 1.0]),

                    ("PubOdom.inputs:topicName", "/odom"),
                    ("PubOdom.inputs:odomFrameId", ODOM_FRAME),
                    ("PubOdom.inputs:chassisFrameId", BASE_FRAME),
                    ("PubOdom.inputs:publishRawVelocities", True),
                ] + cam_values,
                keys.CONNECT: [
                    ("OnTick.outputs:tick", "SubTwist.inputs:execIn"),
                    ("OnTick.outputs:tick", "PubClock.inputs:execIn"),
                    ("OnTick.outputs:tick", "TFOdomBase.inputs:execIn"),
                    ("OnTick.outputs:tick", "TFBaseLidar.inputs:execIn"),
                    ("OnTick.outputs:tick", "PubOdom.inputs:execIn"),
                    ("OnTick.outputs:tick", "RtxLidar.inputs:execIn"),

                    ("Context.outputs:context", "RtxLidar.inputs:context"),
                    ("Context.outputs:context", "SubTwist.inputs:context"),
                    ("Context.outputs:context", "PubClock.inputs:context"),
                    ("Context.outputs:context", "TFOdomBase.inputs:context"),
                    ("Context.outputs:context", "TFBaseLidar.inputs:context"),
                    ("Context.outputs:context", "PubOdom.inputs:context"),

                    ("ReadSimTime.outputs:simulationTime", "PubClock.inputs:timeStamp"),
                    ("ReadSimTime.outputs:simulationTime", "TFOdomBase.inputs:timeStamp"),
                    ("ReadSimTime.outputs:simulationTime", "TFBaseLidar.inputs:timeStamp"),
                    ("ReadSimTime.outputs:simulationTime", "PubOdom.inputs:timeStamp"),
                ] + cam_connect,
            },
        )

        # Cache attribute handles for fast read/write in the physics step.
        self._twist_lin = og.Controller.attribute(graph_path + "/SubTwist.outputs:linearVelocity")
        self._twist_ang = og.Controller.attribute(graph_path + "/SubTwist.outputs:angularVelocity")
        self._tf_translation = og.Controller.attribute(graph_path + "/TFOdomBase.inputs:translation")
        self._tf_rotation = og.Controller.attribute(graph_path + "/TFOdomBase.inputs:rotation")
        self._odom_position = og.Controller.attribute(graph_path + "/PubOdom.inputs:position")
        self._odom_orientation = og.Controller.attribute(graph_path + "/PubOdom.inputs:orientation")
        self._odom_lin = og.Controller.attribute(graph_path + "/PubOdom.inputs:linearVelocity")
        self._odom_ang = og.Controller.attribute(graph_path + "/PubOdom.inputs:angularVelocity")
        try:
            self._odom_rawvel = og.Controller.attribute(
                graph_path + "/PubOdom.inputs:publishRawVelocities")
        except Exception:
            self._odom_rawvel = None
        self._prev_pos = None
        self._prev_quat = None
        # Odom-twist diagnostics (see the twist block in _on_physics_step).  The old code
        # swallowed every exception here with a bare `except: pass`, which is how a
        # permanently-zero twist went unnoticed for a whole stage.  Counted + logged now.
        self._odom_twist_ok = 0
        self._odom_exc_counts = {}
        self._odom_exc_last = {}
        # Sim-time accumulator + time of the last REAL pose change.  The velocity must be
        # differenced over the interval between pose updates (render rate), not over one
        # physics substep -- see the long comment in the twist block.
        self._sim_t = 0.0
        self._prev_t = 0.0
        self._odom_vel_ema = None

        self._stage = omni.usd.get_context().get_stage()
        self._body_prim = self._stage.GetPrimAtPath(SPOT_BODY)

    def setup_physics_callback(self):
        self._world.add_physics_callback("spot_step", callback_fn=self._on_physics_step)

    def _log_odom_exc(self, where):
        """Rate-limited, traceback-carrying report for odom pose/twist failures.

        The whole point of this helper is that these exceptions are never silent again.
        First occurrence prints a full traceback; after that one line every 5 s carrying
        the running count, so a persistently-throwing .set() is obvious in the boot log
        instead of masquerading as a working-but-zero twist.
        """
        import time as _time
        import traceback as _traceback
        n = self._odom_exc_counts.get(where, 0) + 1
        self._odom_exc_counts[where] = n
        now = _time.monotonic()
        last = self._odom_exc_last.get(where, 0.0)
        if n == 1:
            print("[odom][ERROR] %s block raised (occurrence 1) -- twist/pose may be "
                  "degraded:\n%s" % (where, _traceback.format_exc()), flush=True)
            self._odom_exc_last[where] = now
        elif now - last >= 5.0:
            print("[odom][ERROR] %s block still raising: %d occurrences, last=%s"
                  % (where, n, _traceback.format_exc().strip().splitlines()[-1]), flush=True)
            self._odom_exc_last[where] = now

    def _on_physics_step(self, step_size):
        if self._first_step:
            print("[dbg] first physics step: calling self._spot.initialize()...", flush=True)
            self._spot.initialize()
            print("[dbg] self._spot.initialize() done", flush=True)
            self._first_step = False
            return
        if self._needs_reset:
            self._world.reset(True)
            self._needs_reset = False
            self._first_step = True
            return

        # Pull latest /cmd_vel into base_command [vx, vy, yaw_rate].
        try:
            lin = self._twist_lin.get()
            ang = self._twist_ang.get()
            self._base_command[0] = float(lin[0]) * LIN_SCALE
            self._base_command[1] = float(lin[1]) * LIN_SCALE
            self._base_command[2] = float(ang[2]) * ANG_SCALE
        except Exception:
            pass

        # Push current Spot body pose into the odom->base_link raw TF node and /odom.
        try:
            xform = UsdGeom.Xformable(self._body_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = xform.ExtractTranslation()
            q = xform.ExtractRotationQuat()
            i, j, k = q.GetImaginary()
            w = q.GetReal()
            pos = [float(t[0]), float(t[1]), float(t[2])]
            quat = [float(i), float(j), float(k), float(w)]
            self._tf_translation.set(pos)
            self._tf_rotation.set(quat)
            self._odom_position.set(pos)
            self._odom_orientation.set(quat)
        except Exception:
            self._log_odom_exc("pose")
            pos = quat = None

        # ---- ODOM TWIST -- REAL ROOT CAUSE, measured 2026-08-15 -------------------------
        # Plan section 9.2 blamed a swallowed exception (bare `except: pass` skipping the
        # `self._prev_pos = pos` update).  That diagnosis is WRONG and this code disproves
        # it: with the block instrumented, `twist_ok` climbs every step and `exc={}` -- no
        # exception is ever raised -- yet the published twist stays zero.
        #
        # The actual mechanism, from an in-callback read-back:
        #     set lin=[0.000,0.000,0.000] -> readback [0.0,0.0,0.0]
        #     pos set=[1.303,0.111,0.516] readback [1.303,0.111,0.516]   rawVel=True
        # The attribute write works perfectly (position round-trips exactly).  The COMPUTED
        # velocity is genuinely 0.000 while position is visibly advancing 0.051 -> 1.303.
        #
        # Why: this callback runs at the PHYSICS rate (200 Hz, step_size = 1/200) but
        # `ComputeLocalToWorldTransform` only refreshes once per RENDER frame (~30 Hz).  So
        # roughly six of every seven physics substeps observe an IDENTICAL pose and
        # correctly finite-difference it to exactly zero; the seventh sees the whole jump.
        # The ROS2 graph's OnTick samples the attribute once per render and therefore reads
        # whichever value was written last -- overwhelmingly one of the zeros.  Dividing a
        # per-render displacement by a per-physics-step dt is wrong in both directions at
        # once (zero six times, then ~7x too large once).
        #
        # Fix: difference pose only when it has ACTUALLY changed, against the sim time of
        # the last change (not step_size), and never overwrite a good sample with a zero one
        # on an unchanged substep.  An EMA (same alpha 0.3 as odom_vel_shim.py, which this
        # replaces) smooths the remaining per-render quantisation.
        self._sim_t += float(step_size)
        if pos is not None and quat is not None:
            try:
                moved = (self._prev_pos is None or
                         abs(pos[0] - self._prev_pos[0]) > 1e-9 or
                         abs(pos[1] - self._prev_pos[1]) > 1e-9 or
                         abs(pos[2] - self._prev_pos[2]) > 1e-9)
                dt = self._sim_t - self._prev_t
                if (self._prev_pos is not None and self._prev_quat is not None and
                        moved and dt > 1e-6):
                    world_vx = (pos[0] - self._prev_pos[0]) / dt
                    world_vy = (pos[1] - self._prev_pos[1]) / dt
                    world_vz = (pos[2] - self._prev_pos[2]) / dt
                    # Rotate world-frame velocity into body frame using quaternion conjugate.
                    qi, qj, qk, qw = quat
                    # v_body = q^-1 * v_world * q  (for unit quat, q^-1 = (-i,-j,-k,w))
                    # Use rotation matrix from quaternion.
                    xx, yy, zz = qi * qi, qj * qj, qk * qk
                    xy, xz, yz = qi * qj, qi * qk, qj * qk
                    wx, wy, wz = qw * qi, qw * qj, qw * qk
                    # Inverse rotation (transpose of rotation matrix).
                    vx_body = (1 - 2 * (yy + zz)) * world_vx + 2 * (xy + wz) * world_vy + 2 * (xz - wy) * world_vz
                    vy_body = 2 * (xy - wz) * world_vx + (1 - 2 * (xx + zz)) * world_vy + 2 * (yz + wx) * world_vz
                    vz_body = 2 * (xz + wy) * world_vx + 2 * (yz - wx) * world_vy + (1 - 2 * (xx + yy)) * world_vz
                    # Approximate yaw rate from quaternion delta (ignore roll/pitch for ground robot).
                    pq = self._prev_quat
                    # Relative quat r = q * pq^-1; yaw rate ~ 2*r.z / dt for small angles
                    rx = qi * pq[3] - qj * pq[2] + qk * pq[1] - qw * pq[0]
                    ry = qi * pq[2] + qj * pq[3] - qk * pq[0] - qw * pq[1]
                    rz = -qi * pq[1] + qj * pq[0] + qk * pq[3] - qw * pq[2]
                    wx_b, wy_b, wz_b = 2.0 * rx / dt, 2.0 * ry / dt, 2.0 * rz / dt
                    # EMA over per-render samples (replaces odom_vel_shim.py's alpha 0.3).
                    a = ODOM_VEL_ALPHA
                    s = self._odom_vel_ema
                    if s is None:
                        s = [vx_body, vy_body, vz_body, wx_b, wy_b, wz_b]
                    else:
                        for idx, val in enumerate((vx_body, vy_body, vz_body,
                                                   wx_b, wy_b, wz_b)):
                            s[idx] = a * val + (1.0 - a) * s[idx]
                    self._odom_vel_ema = s
                    self._odom_lin.set([s[0], s[1], s[2]])
                    self._odom_ang.set([s[3], s[4], s[5]])
                    self._odom_twist_ok += 1
                    vx_body, vy_body, vz_body = s[0], s[1], s[2]
                    # IMMEDIATE read-back, in the same callback as the write.  Distinguishes
                    # "the write never sticks" from "the graph resets inputs after eval".
                    if self._odom_twist_ok % 600 == 0:
                        try:
                            print("[odom][probe] set lin=[%.3f,%.3f,%.3f] -> readback %s | "
                                  "pos set=%s readback %s | rawVel=%s"
                                  % (vx_body, vy_body, vz_body,
                                     list(self._odom_lin.get()),
                                     [round(v, 3) for v in pos],
                                     [round(v, 3) for v in self._odom_position.get()],
                                     self._odom_rawvel.get()
                                     if self._odom_rawvel is not None else "n/a"),
                                  flush=True)
                        except Exception as exc:
                            print("[odom][probe] readback failed: %s" % exc, flush=True)
            except Exception:
                self._log_odom_exc("twist")
            finally:
                # Advance the reference ONLY on a real pose change.  Advancing it every
                # substep is what collapsed dt to a single physics step and produced the
                # zero samples; holding it across unchanged substeps makes dt the true
                # inter-render interval.  Kept in a finally so one bad sample costs one
                # sample, never the whole stream (the failure shape 9.2 feared, even though
                # that is not what actually happened).
                try:
                    if self._prev_pos is None or moved:
                        self._prev_pos = pos
                        self._prev_quat = quat
                        self._prev_t = self._sim_t
                except NameError:
                    self._prev_pos = pos
                    self._prev_quat = quat
                    self._prev_t = self._sim_t

        self._spot.forward(step_size, self._base_command)

    def run(self):
        frame = 0
        while simulation_app.is_running():
            self._world.step(render=True)
            if self._world.is_stopped():
                self._needs_reset = True
            frame += 1
            # Odom-twist health, every ~600 render frames.  Makes the .pre-odomfix failure
            # mode (twist_ok stuck at 0 while pose publishes fine) visible in the boot log.
            if frame % 600 == 0:
                # Read the attribute BACK.  twist_ok counts successful .set() calls, which
                # tells us the write did not raise -- not that the value stuck or that the
                # graph consumed it.  Distinguishing those two is the whole diagnosis.
                try:
                    rb_lin = list(self._odom_lin.get())
                    rb_ang = list(self._odom_ang.get())
                except Exception as exc:
                    rb_lin = rb_ang = "readback-failed: %s" % exc
                print("[odom] twist_ok=%d exc=%s readback lin=%s ang=%s"
                      % (self._odom_twist_ok, self._odom_exc_counts or "{}",
                         rb_lin, rb_ang), flush=True)
            if MAX_FRAMES and frame >= MAX_FRAMES:
                print(f"[spot_lidar_ros2] Reached MAX_FRAMES={MAX_FRAMES}, exiting.")
                break


def main():
    print("[dbg] main: constructing SpotRunner...", flush=True)
    runner = SpotRunner()
    print("[dbg] main: SpotRunner done; first update...", flush=True)
    simulation_app.update()
    print("[dbg] main: calling world.reset()...", flush=True)
    runner._world.reset()
    print("[dbg] main: world.reset() done", flush=True)
    simulation_app.update()
    if not HEADLESS:
        # Frame the robot where it actually spawned. The old fixed eye/target at (7, -7)
        # was ramp_world's RampC and leaves Spot off-screen in any other environment.
        # SPOT_CAM_EYE="x,y,z" overrides the viewpoint; the target is always the spawn.
        tx, ty, tz = runner._spawn
        eye_env = os.environ.get("SPOT_CAM_EYE", "").strip()
        if eye_env:
            eye = [float(v) for v in eye_env.split(",")]
        else:
            eye = [tx - 4.0, ty - 4.0, tz + 3.0]
        set_camera_view(
            eye=eye,
            target=[tx, ty, tz],
            camera_prim_path="/OmniverseKit_Persp",
        )
        print(f"[dbg] GUI camera eye={eye} target={[tx, ty, tz]}", flush=True)
        simulation_app.update()
    print("[dbg] main: attach_lidar()...", flush=True)
    runner.attach_lidar()
    simulation_app.update()
    print("[dbg] main: attach_depth_cameras()...", flush=True)
    runner.attach_depth_cameras()
    simulation_app.update()
    print("[dbg] main: build_ros_graph()...", flush=True)
    runner.build_ros_graph()
    simulation_app.update()
    print("[dbg] main: setup_physics_callback()...", flush=True)
    runner.setup_physics_callback()
    simulation_app.update()
    print("[dbg] main: entering run loop (physics stepping begins)", flush=True)
    print(f"[spot_lidar_ros2] Lidar config: {LIDAR_CONFIG}")
    print(f"[spot_lidar_ros2] PointCloud2 topic: {LIDAR_TOPIC} (frame={LIDAR_FRAME})")
    print(f"[spot_lidar_ros2] Subscribing to {CMD_VEL_TOPIC} (Twist) for teleop")
    print(f"[spot_lidar_ros2] Publishing /clock and /tf ({ODOM_FRAME} -> {BASE_FRAME} -> {LIDAR_FRAME})")
    runner.run()
    # Kit 110's SimulationApp.close() aborts with "Destroying busy TaskGroup!" (SIGABRT), which
    # would turn every clean MAX_FRAMES exit into a crash exit code. Stop the timeline and
    # leave without the teardown; the container is discarded anyway.
    try:
        import omni.timeline
        omni.timeline.get_timeline_interface().stop()
        simulation_app.update()
    except Exception:
        pass
    print("[spot_lidar_ros2] exiting (os._exit(0), skipping SimulationApp.close)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
