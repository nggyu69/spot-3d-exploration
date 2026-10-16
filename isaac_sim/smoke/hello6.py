import sys, time
t0 = time.time()
headless = "--headless" in sys.argv
cam = "--camera" in sys.argv
from isaacsim import SimulationApp
app = SimulationApp({"headless": headless})
print(f"HELLO6 app up in {time.time()-t0:.1f}s headless={headless}", flush=True)

import numpy as np
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid
import omni.usd
from pxr import UsdLux

world = World(stage_units_in_meters=1.0)
world.scene.add_default_ground_plane()
stage = omni.usd.get_context().get_stage()
light = UsdLux.DistantLight.Define(stage, "/World/Sun")
light.CreateIntensityAttr(3000.0)
world.scene.add(DynamicCuboid(prim_path="/World/Cube", name="cube",
                              position=np.array([0.0, 0.0, 1.0]), scale=np.array([0.5, 0.5, 0.5])))
world.reset()

camera = None
if cam:
    from isaacsim.sensors.camera import Camera
    camera = Camera(prim_path="/World/Cam", position=np.array([0.0, 0.0, 5.0]),
                    frequency=30, resolution=(640, 480),
                    orientation=__import__("isaacsim.core.utils.rotations", fromlist=["x"]).euler_angles_to_quat(np.array([0, 90, 0]), degrees=True))
    camera.initialize()
    camera.add_distance_to_image_plane_to_frame()

t1 = time.time()
first = None
n = 0
got_depth = 0
for i in range(600):
    world.step(render=True)
    n += 1
    if first is None:
        first = time.time() - t1
        print(f"HELLO6 first frame after {first:.2f}s", flush=True)
    if camera is not None and i >= 20 and got_depth < 10:
        d = camera.get_current_frame().get("distance_to_image_plane")
        if d is not None and getattr(d, "size", 0) > 0:
            got_depth += 1
            finite = d[np.isfinite(d)]
            print(f"HELLO6 depth frame {got_depth}: shape={d.shape} finite={finite.size} "
                  f"min={finite.min() if finite.size else 'nan'} max={finite.max() if finite.size else 'nan'}", flush=True)
        if got_depth >= 10:
            break
print(f"HELLO6 OK {n} frames in {time.time()-t1:.1f}s cube_z={world.scene.get_object('cube').get_world_pose()[0][2]:.3f} depth_frames={got_depth}", flush=True)
app.close()
