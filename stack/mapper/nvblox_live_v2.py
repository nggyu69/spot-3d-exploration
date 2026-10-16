#!/usr/bin/env python3
"""nvblox_live.py — LIVE GPU TSDF mesh (+ESDF) from a streaming LiDAR PointCloud2 via nvblox.

Streaming sibling of nvblox_map.py (offline). Each incoming PointCloud2 (sensor frame) is
projected into nvblox's exact (NE x NA) Lidar range image, integrated at the sensor->world pose
looked up from TF, and the running mesh is re-extracted and published on a timer. Built for the
Webots Spot sim (/Spot/Velodyne_Puck/point_cloud, frames odom/base_link) but topic/frames are
params, so it also runs on the real robot.

Run inside nvblox_venv with ROS sourced + CUDA_HOME set (see run_nvblox_live.sh).

Publishes (all in --target_frame, default 'odom'):
  ~/mesh_cloud  sensor_msgs/PointCloud2   mesh vertices, height-coloured (light, always on)
  ~/mesh        visualization_msgs/Marker TRIANGLE_LIST surface (guarded by --max_marker_tris)
  ~/esdf_cloud  sensor_msgs/PointCloud2   ESDF voxels (dist-coloured) — only if --esdf_period > 0

Design notes (honour the project's hard-won gotchas):
  * NEVER block on TF in a callback. Clouds are queued; a drain timer integrates them once the
    transform is available (cloud_assembler pattern). Age-out by arrival time.
  * All CUDA work (integrate + mesh + esdf) stays on the main thread via a single-threaded
    executor + timers, so there is no torch/CUDA context race.
"""
import os
import time
from collections import deque
import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2, PointField, Image, CameraInfo
from sensor_msgs_py import point_cloud2 as pc2
from visualization_msgs.msg import Marker
from nav_msgs.msg import OccupancyGrid, Odometry
import tf2_ros
import matplotlib.cm as cm

from nvblox_torch.mapper import Mapper
from nvblox_torch.sensor import Sensor
from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType

# Grid-level despeckle (opt-in): 3D connected-component labelling of the occupied grid to
# clear tiny mid-air phantom clusters. scipy.ndimage.label is the fast path; a pure-torch
# BFS fallback runs if scipy is unavailable so the feature never hard-fails an import.
try:
    from scipy import ndimage as _sp_ndimage
    _HAVE_SCIPY = True
except Exception:
    _sp_ndimage = None
    _HAVE_SCIPY = False


def quat_to_R(x, y, z, w):
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w),     s * (x * z + y * w)],
        [s * (x * y + z * w),     1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w),     s * (y * z + x * w),     1 - s * (x * x + y * y)],
    ])


def _pack_rgb(rgb01):
    """Pack an (N,3) float[0..1] colour array into the float32 'rgb' field (PCL convention)."""
    rgb = (np.clip(rgb01, 0, 1) * 255).astype(np.uint32)
    packed = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    return packed.view(np.float32)          # reinterpret bits, no copy/loop


def height_rgb(z):
    if len(z) == 0:
        return np.zeros(0, dtype=np.float32)
    lo, hi = np.percentile(z, 2), np.percentile(z, 98)
    t = np.clip((z - lo) / (hi - lo + 1e-9), 0, 1)
    return _pack_rgb(cm.turbo(t)[:, :3])


def dist_rgb(d, vmax):
    t = np.clip(d / max(vmax, 1e-3), 0, 1)
    return _pack_rgb(cm.viridis(t)[:, :3])


XYZRGB_FIELDS = [
    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
]

# Frontier voxels for the 3D explorer: XYZ + per-voxel gain (count of UNKNOWN
# 6-neighbours, 1..6) carried in 'intensity'. nvblox_explorer.py consumes this.
XYZI_FIELDS = [
    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
]

# Support-surface cells for the Walkable Goal Filter (nvblox_explorer.py WGF gates).
# One point per XY column with a valid support surface: x,y = cell centre (map frame),
# z = surface height, walk = 1.0/0.0 walkability verdict, head = headroom above surface (m, capped 3.0).
SF_FIELDS = [
    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name='walk', offset=12, datatype=PointField.FLOAT32, count=1),
    PointField(name='head', offset=16, datatype=PointField.FLOAT32, count=1),
]


# ---------------------------------------------------------------------- WGF surface math
# Module-level pure functions (torch only, no self/ROS) so the synthetic sanity test can
# AST-extract and run the REAL code instead of a copy.

def sf_shift_x(H, d):
    """H shifted by d cells along axis 0 (x), edge-filled with NaN (no wraparound)."""
    out = torch.full_like(H, float('nan'))
    if d > 0:
        out[:-d, :] = H[d:, :]
    elif d < 0:
        out[-d:, :] = H[:d, :]
    else:
        out = H.clone()
    return out


def sf_shift_y(H, d):
    """H shifted by d cells along axis 1 (y), edge-filled with NaN (no wraparound)."""
    out = torch.full_like(H, float('nan'))
    if d > 0:
        out[:, :-d] = H[:, d:]
    elif d < 0:
        out[:, -d:] = H[:, :d]
    else:
        out = H.clone()
    return out


def sf_compute(unknown, occupied, grid, res, nz, slope_max_deg, step_max, rough_max,
               slope_stencil):
    """Per-XY-column support surface + walkability (WGF work package A core).

    Support surface of a column := the LOWEST z index that is occupied, whose 2 voxels
    immediately above are not occupied, and whose first voxel above is observed free (so a
    tabletop is never the surface -- the floor under it is, while one-sided noise is rejected).
    Columns with no such z emit has_surface=False (air/no-floor).
    headroom := distance from the surface to the first occupied voxel above it (free AND
    unknown both count as clearance), capped at 3.0.
    Walkability from the height map H(x,y): slope, step (adjacent |dH|), roughness
    (residual vs 3x3 local mean); <2 available 4-neighbours -> walk=0.

    slope_stencil: half-width in cells of the slope central difference. The height map is
    z-quantized to `res`, so a +-1 stencil reads atan(0.5)=26.6 deg at every quantization
    step edge of ANY ramp shallower than 45 deg (kills legit ramps); +-2 averages the
    staircase down to atan(1/4)=14 deg worst-case, below the 20 deg default threshold.

    Returns (has_surface, z2d, x2d, y2d, headroom, walk) -- all (nx,ny) tensors.
    """
    dev = grid.device
    nx, ny = occupied.shape[0], occupied.shape[1]
    big = nz  # sentinel: "no occupied voxel in this column at/above this index"
    z_idx = torch.arange(nz, device=dev).view(1, 1, nz).expand(nx, ny, nz)

    # ---- lowest valid support-surface index per column ------------------------------------
    occ_p1 = torch.zeros_like(occupied)
    occ_p1[:, :, :-1] = occupied[:, :, 1:]
    occ_p2 = torch.zeros_like(occupied)
    occ_p2[:, :, :-2] = occupied[:, :, 2:]
    # A support crossing needs observed free clearance immediately above it. An isolated
    # occupied voxel followed by unknown space is an under-observed phantom, not a floor;
    # retaining the lowest candidate otherwise preserves the tabletop-under-floor rule.
    unknown_p1 = torch.ones_like(unknown)
    unknown_p1[:, :, :-1] = unknown[:, :, 1:]
    is_surface = occupied & (~occ_p1) & (~occ_p2) & (~unknown_p1)
    idx_or_big = torch.where(is_surface, z_idx, torch.full_like(z_idx, big))
    lowest_idx = idx_or_big.min(dim=2).values                # (nx,ny)
    has_surface = lowest_idx < big
    li = lowest_idx.clamp(max=nz - 1).unsqueeze(-1)           # (nx,ny,1) safe gather index

    # ---- headroom: distance from surface to first occupied voxel above it -----------------
    occ_idx = torch.where(occupied, z_idx, torch.full_like(z_idx, big))
    suffix_min = occ_idx.flip(dims=[2]).cummin(dim=2).values.flip(dims=[2])  # min(occ_idx[k:])
    next_above = torch.full_like(suffix_min, big)
    next_above[:, :, :-1] = suffix_min[:, :, 1:]              # first occupied idx strictly above k
    next_idx_at_surface = torch.gather(next_above, 2, li).squeeze(-1)        # (nx,ny)
    headroom = torch.where(
        next_idx_at_surface < big,
        (next_idx_at_surface.float() - lowest_idx.float()) * res,
        torch.full_like(lowest_idx, 3.0, dtype=torch.float32))
    headroom = torch.clamp(headroom, max=3.0)

    # ---- height map + walkability (slope / step / roughness) -------------------------------
    z2d = torch.gather(grid[..., 2], 2, li).squeeze(-1)       # (nx,ny) surface z
    x2d = grid[:, :, 0, 0]                                    # (nx,ny), x const along y by construction
    y2d = grid[:, :, 0, 1]                                    # (nx,ny), y const along x by construction
    H = z2d.clone()
    H[~has_surface] = float('nan')

    Hxp, Hxm = sf_shift_x(H, 1), sf_shift_x(H, -1)
    Hyp, Hym = sf_shift_y(H, 1), sf_shift_y(H, -1)
    vxp, vxm = ~torch.isnan(Hxp), ~torch.isnan(Hxm)
    vyp, vym = ~torch.isnan(Hyp), ~torch.isnan(Hym)
    n4 = vxp.float() + vxm.float() + vyp.float() + vym.float()
    enough_neighbors = n4 >= 2

    def _central_diff(Hc, Hp, Hm, vp, vm, span):
        d = torch.zeros_like(Hc)
        both = vp & vm
        d[both] = (Hp[both] - Hm[both]) / (2 * span)
        only_p = vp & ~vm
        d[only_p] = (Hp[only_p] - Hc[only_p]) / span
        only_m = ~vp & vm
        d[only_m] = (Hc[only_m] - Hm[only_m]) / span
        return d                                              # 0 where neither neighbour exists

    s = max(1, int(slope_stencil))
    Hxps, Hxms = sf_shift_x(H, s), sf_shift_x(H, -s)
    Hyps, Hyms = sf_shift_y(H, s), sf_shift_y(H, -s)
    dHdx = _central_diff(H, Hxps, Hxms, ~torch.isnan(Hxps), ~torch.isnan(Hxms), s * res)
    dHdy = _central_diff(H, Hyps, Hyms, ~torch.isnan(Hyps), ~torch.isnan(Hyms), s * res)
    grad_mag = torch.sqrt(dHdx * dHdx + dHdy * dHdy)
    slope_deg = torch.rad2deg(torch.atan(grad_mag))
    slope_ok = slope_deg <= slope_max_deg

    diffs = torch.stack([torch.abs(H - Hxp), torch.abs(H - Hxm),
                          torch.abs(H - Hyp), torch.abs(H - Hym)], dim=0)
    diffs = torch.nan_to_num(diffs, nan=0.0)                  # missing neighbour -> no step contribution
    step_max_diff = diffs.max(dim=0).values
    step_ok = step_max_diff <= step_max

    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    stack = [H]
    for dx, dy in offsets:
        sh = H
        if dx != 0:
            sh = sf_shift_x(sh, dx)
        if dy != 0:
            sh = sf_shift_y(sh, dy)
        stack.append(sh)
    stack_t = torch.stack(stack, dim=0)                       # (9,nx,ny)
    valid_t = ~torch.isnan(stack_t)
    count_valid = valid_t.sum(dim=0).float().clamp(min=1)
    mean3 = torch.nan_to_num(stack_t, nan=0.0).sum(dim=0) / count_valid
    roughness = torch.abs(H - mean3)
    rough_ok = roughness <= rough_max

    walk = has_surface & enough_neighbors & slope_ok & step_ok & rough_ok
    return has_surface, z2d, x2d, y2d, headroom, walk


def support_surface_mesh(x2d, y2d, z2d, has_surface, step_max):
    """Triangulate a regular support-height grid without bridging unsafe steps.

    Every valid support column becomes one vertex, including columns whose WGF
    walkability verdict is false. A three-corner partial cell emits one triangle;
    a complete cell emits two along the lower-height-jump diagonal. Every edge is
    a 4/8-neighbour grid edge and must satisfy ``step_max``.
    """
    arrays = [np.asarray(value) for value in (x2d, y2d, z2d, has_surface)]
    if any(value.ndim != 2 for value in arrays):
        raise ValueError("support surface inputs must be 2-D grids")
    if any(value.shape != arrays[0].shape for value in arrays[1:]):
        raise ValueError("support surface input shapes do not match")
    if not np.isfinite(step_max) or step_max < 0.0:
        raise ValueError("step_max must be finite and non-negative")

    x, y, z, surface = arrays
    valid = surface.astype(bool) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    vertex_index = np.full(valid.shape, -1, dtype=np.int64)
    vertex_index[valid] = np.arange(int(valid.sum()), dtype=np.int64)
    vertices = np.column_stack((x[valid], y[valid], z[valid])).astype(np.float64)
    faces = []

    def edge_ok(left, right):
        return abs(float(z[left]) - float(z[right])) <= step_max

    def add_triangle(corners):
        if all(edge_ok(corners[i], corners[(i + 1) % 3]) for i in range(3)):
            faces.append(tuple(int(vertex_index[corner]) for corner in corners))

    nx, ny = valid.shape
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            # Counter-clockwise in +z when x is the first grid dimension.
            corners = ((ix, iy), (ix + 1, iy),
                       (ix + 1, iy + 1), (ix, iy + 1))
            present = [corner for corner in corners if valid[corner]]
            if len(present) == 3:
                add_triangle(present)
            elif len(present) == 4:
                if abs(float(z[corners[0]]) - float(z[corners[2]])) <= abs(
                        float(z[corners[1]]) - float(z[corners[3]])):
                    add_triangle((corners[0], corners[1], corners[2]))
                    add_triangle((corners[0], corners[2], corners[3]))
                else:
                    add_triangle((corners[0], corners[1], corners[3]))
                    add_triangle((corners[1], corners[2], corners[3]))

    return vertices, np.asarray(faces, dtype=np.int32).reshape(-1, 3)


def spawnfill_support_grid(grid, robot_xyz, radius, stand_height, rim_max_delta,
                           feather_width, step_max):
    """Fill and flatten the support disk proven walkable by the standing robot.

    The fill height comes from the median observed surface just outside the disk,
    falling back to body z minus standing height. Existing samples inside the
    footprint are flattened too: those are the noisy hole rim that otherwise
    becomes lethal. A narrow outside annulus is clamped toward the flat patch so
    the triangulator cannot reconnect it through one large height jump.
    """
    x2d, y2d, z2d, has_surface = (np.array(value, copy=True) for value in grid)
    if x2d.ndim != 2 or any(value.shape != x2d.shape
                            for value in (y2d, z2d, has_surface)):
        raise ValueError("spawnfill support-grid inputs must be matching 2-D arrays")
    values = (radius, stand_height, rim_max_delta, feather_width, step_max)
    if not all(np.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError("spawnfill distances must be finite and non-negative")
    robot = np.asarray(robot_xyz, dtype=np.float64)
    if robot.shape != (3,) or not np.isfinite(robot).all():
        raise ValueError("spawnfill robot pose must be finite xyz")

    finite_xy = np.isfinite(x2d) & np.isfinite(y2d)
    valid = has_surface.astype(bool) & finite_xy & np.isfinite(z2d)
    distance = np.hypot(x2d - robot[0], y2d - robot[1])
    disk = finite_xy & (distance <= radius + 1e-9)
    fill_region = finite_xy & (distance <= radius + feather_width + 1e-9)

    # Estimate the local grid pitch without assuming the configured frontier
    # resolution survived floating-point serialization exactly.
    spacings = []
    for values_1d in (x2d[:, 0], y2d[0, :]):
        delta = np.abs(np.diff(values_1d.astype(np.float64)))
        spacings.extend(delta[np.isfinite(delta) & (delta > 1e-9)].tolist())
    resolution = float(np.median(spacings)) if spacings else max(radius, 0.1)
    annulus_width = max(feather_width, resolution)
    height_samples = valid & (distance > radius) & (
        distance <= radius + annulus_width)
    if height_samples.any():
        fill_z = float(np.median(z2d[height_samples]))
        height_source = "neighbor_median"
    else:
        fill_z = float(robot[2] - stand_height)
        height_source = "robot_stand_height"

    synthetic = fill_region & ~valid
    filled = int(synthetic.sum())
    adjusted = int((fill_region & valid &
                    (np.abs(z2d - fill_z) > 1e-9)).sum())
    has_surface[fill_region] = True
    z2d[fill_region] = fill_z

    flat_radius = radius + feather_width
    feather = valid & (distance > flat_radius) & (
        distance <= flat_radius + feather_width)
    if feather.any() and feather_width > 0.0:
        # The radial allowance grows from zero at the disk edge. Its total is
        # capped by the explicit rim limit and its per-cell rise by half the
        # support triangulator's maximum step.
        rise_per_m = min(
            rim_max_delta / feather_width,
            np.tan(np.deg2rad(15.0)),
            (0.5 * step_max) / max(resolution, 1e-9))
        allowance = np.minimum(
            rim_max_delta,
            np.maximum(0.0, distance - flat_radius) * rise_per_m)
        original = z2d[feather].copy()
        z2d[feather] = fill_z + np.clip(
            original - fill_z, -allowance[feather], allowance[feather])
        adjusted += int(np.count_nonzero(np.abs(z2d[feather] - original) > 1e-9))

    stats = {
        "filled": filled,
        "adjusted": adjusted,
        "fill_z": fill_z,
        "height_source": height_source,
        "disk_cells": int(disk.sum()),
        "bootstrap_cells": int(fill_region.sum()),
    }
    return (x2d, y2d, z2d, has_surface), stats


def export_support_surface_snapshot(grid, step_max, target, spawnfill=None):
    """Triangulate and atomically write one CPU support-grid snapshot."""
    started = time.monotonic()
    stats = None
    if spawnfill is not None:
        grid, stats = spawnfill_support_grid(
            grid, spawnfill[0], spawnfill[1], spawnfill[2], spawnfill[3],
            spawnfill[4], step_max)
    vertices, triangles = support_surface_mesh(*grid, step_max)
    if not len(triangles):
        return (False, target, len(vertices), 0,
                time.monotonic() - started, stats)

    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(triangles))
    directory = os.path.dirname(target)
    os.makedirs(directory, exist_ok=True)
    temporary = target[:-4] + '.tmp.ply'
    try:
        ok = o3d.io.write_triangle_mesh(
            temporary, mesh, write_ascii=False, compressed=False,
            write_vertex_normals=False, write_vertex_colors=False,
            write_triangle_uvs=False, print_progress=False)
        if not ok:
            raise RuntimeError("Open3D returned false")
        os.replace(temporary, target)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return (True, target, len(vertices), len(triangles),
            time.monotonic() - started, stats)


def _nearest_axis_idx(axis, q):
    """Nearest index into an ascending 1-D `axis` for each query value in `q` (both numpy).

    The support-surface and costmap grids are regular and axis-aligned, so per-axis nearest
    lookup is exact. Returns an int index array shaped like `q`."""
    n = axis.shape[0]
    if n == 1:
        return np.zeros_like(q, dtype=np.int64)
    j = np.clip(np.searchsorted(axis, q), 1, n - 1)
    use_left = (q - axis[j - 1]) <= (axis[j] - q)
    return np.where(use_left, j - 1, j).astype(np.int64)


def nn_resample_support_height(sf_x, sf_y, sf_z, sf_has, xs, ys, tol):
    """Nearest-neighbour resample a support-surface height map H onto a costmap grid.

    sf_compute emits H at fr_res (~0.10 m); the costmap grid is finer (map_res ~0.05 m) over
    approximately the SAME XY AABB. Both are regular axis-aligned grids, so a per-axis nearest
    index lookup is exact and O(nx+ny). A costmap column is 'known' only when its nearest
    support cell (a) lies within `tol` in BOTH x and y -- guarding the costmap AABB overhanging
    the support AABB, which would otherwise anchor an edge column to a far-away floor -- AND
    (b) has_surface there. Pure NumPy so the synthetic unit test can AST-extract and run it.

    sf_x, sf_y, sf_z, sf_has: (sx,sy) numpy arrays == self.support_surface_grid (x2d/y2d/z2d/
        has_surface). xs,ys: (nx,),(ny,) costmap column-centre world coords.
    Returns H (nx,ny) float32 and known (nx,ny) bool.
    """
    nx, ny = xs.shape[0], ys.shape[0]
    sx, sy = sf_z.shape
    if sx == 0 or sy == 0:
        return np.zeros((nx, ny), np.float32), np.zeros((nx, ny), bool)
    ax = np.asarray(sf_x)[:, 0]              # support x-axis (const along y by construction)
    ay = np.asarray(sf_y)[0, :]              # support y-axis (const along x by construction)
    ix = _nearest_axis_idx(ax, np.asarray(xs))      # (nx,)
    iy = _nearest_axis_idx(ay, np.asarray(ys))      # (ny,)
    H = np.asarray(sf_z)[np.ix_(ix, iy)].astype(np.float32)          # (nx,ny)
    has = np.asarray(sf_has)[np.ix_(ix, iy)].astype(bool)           # (nx,ny)
    xgate = (np.abs(ax[ix] - np.asarray(xs)) <= tol)[:, None]        # (nx,1)
    ygate = (np.abs(ay[iy] - np.asarray(ys)) <= tol)[None, :]        # (1,ny)
    known = has & xgate & ygate
    return H, known


def support_height_at_points(sf_x, sf_y, sf_z, sf_has, px, py, tol):
    """Per-POINT nearest-neighbour lookup of the support-surface height H(x,y).

    Same exact-nearest logic as nn_resample_support_height, but for a scattered point cloud
    instead of a regular grid, so the lidar ingest can ask "how high is the mapped ground
    directly under this return?". Returns (h, known) both shaped (n,); `known` is False where
    the nearest support cell is farther than `tol` in x or y, or has no surface there.
    Pure NumPy so the synthetic unit test can AST-extract and run it."""
    n = px.shape[0]
    sx, sy = np.asarray(sf_z).shape
    if n == 0 or sx == 0 or sy == 0:
        return np.zeros(n, np.float32), np.zeros(n, bool)
    ax = np.asarray(sf_x)[:, 0]
    ay = np.asarray(sf_y)[0, :]
    ix = _nearest_axis_idx(ax, np.asarray(px))
    iy = _nearest_axis_idx(ay, np.asarray(py))
    h = np.asarray(sf_z)[ix, iy].astype(np.float32)
    known = (np.asarray(sf_has)[ix, iy].astype(bool)
             & (np.abs(ax[ix] - np.asarray(px)) <= tol)
             & (np.abs(ay[iy] - np.asarray(py)) <= tol))
    return h, known


def floor_relative_costmap_grid(sdf, valid, base_z, top_z, z_off, obstacle_thresh,
                                known_floor=None, free_if_known_floor=False):
    """Pure reducer: per-column occupancy over a floor-relative z band. All-NumPy so the
    synthetic unit test AST-extracts and exercises the REAL decision code (no torch/ROS).

    sdf   (nx,ny,K): ESDF distance sampled at absolute z = base_z[...,None] + z_off[None,None,:].
    valid (nx,ny,K): True where that sample was observed (not the ESDF unknown sentinel).
    base_z(nx,ny)  : band bottom absolute z per column (H+cm_floor_zlo for a known local floor,
                     else the fallback body-band bottom).
    top_z (nx,ny)  : band top absolute z per column (H+cm_floor_zhi / fallback body-band top).
    z_off (K,)     : shared relative offsets (0..max band width, voxel step) added to base_z;
                     offsets past a given column's own band top are dropped by the in-band gate.
    A column is occupied iff an observed, in-band sample has ESDF dist <= obstacle_thresh.
    Returns int8 (nx,ny): -1 unknown, 0 free (observed, clear), 100 occupied. This mirrors the
    fixed/body-relative _publish_costmap reduction (observed=any valid in band, occ=min<=thresh).

    KNOWN-FLOOR-IMPLIES-FREE (free_if_known_floor=True, default OFF -> bit-identical to the
    shipped reduction). A column whose SUPPORT SURFACE is well observed (known_floor True, i.e.
    sf_compute reconstructed a walkable height H there) but whose band above that floor holds no
    positively-observed OCCUPIED sample is classified FREE instead of UNKNOWN. Rationale: the
    five body depth cameras (3 m range, mounted at body height and pitched down) look AT terrain
    surfaces, they never look THROUGH the air 0.3-0.8 m above a dune crest, so crest columns keep
    a fully-unobserved band and stay UNKNOWN forever while their floor is mapped perfectly --
    A* then detours around traversable dunes. Observing the floor of a column is itself evidence
    that the line of sight to that floor was clear, so the air above it is not arbitrary unknown.
    OBSERVED-OCCUPIED ALWAYS WINS: occ is applied last, so a real obstacle standing on a known
    floor is still marked 100. Unknown columns with NO known floor (never-visited ground, the
    fringe beyond the support surface) stay UNKNOWN -- this does not invent free space where the
    robot has not looked at the ground."""
    zabs = np.asarray(base_z)[..., None] + np.asarray(z_off)[None, None, :]
    inband = zabs <= (np.asarray(top_z)[..., None] + 1e-6)          # drop offsets past band top
    use = np.asarray(valid) & inband
    observed = use.any(axis=2)
    sdf_v = np.where(use, np.asarray(sdf), 1e6)
    dmin = sdf_v.min(axis=2)
    occ = observed & (dmin <= obstacle_thresh)
    grid = np.full(np.asarray(sdf).shape[:2], -1, dtype=np.int8)
    grid[observed] = 0
    if free_if_known_floor and known_floor is not None:
        kf = np.asarray(known_floor).astype(bool)
        if kf.shape == grid.shape:
            grid[kf] = 0                       # known floor, no observed obstacle -> FREE
    grid[occ] = 100                            # observed-occupied always wins
    return grid


def median_filter_support_height(sf_z, sf_has, k):
    """Robustify the support-surface height map H against isolated bad columns before the
    floor-relative band anchors to it. A single under-estimated H (below-floor ghost voxel
    winning a column) pulls that column's band bottom within obstacle_thresh of the REAL
    floor, so the floor itself marks the costmap (measured on hardware 2026-07-24: 18% of
    /map speckle columns had H(nn) - H(neighbourhood median) < -0.15). A (2k+1)^2 median
    over valid neighbours follows the majority surface, so real steps/curbs survive while
    outlier columns snap back. Only cells with >= 3 valid samples in the window are
    replaced. Pure NumPy (AST-extractable for the synthetic suite). k=0 -> unchanged."""
    if k <= 0:
        return sf_z
    z = np.asarray(sf_z)
    has = np.asarray(sf_has).astype(bool)
    sx, sy = z.shape
    if sx == 0 or sy == 0:
        return sf_z
    out = z.astype(np.float32).copy()
    pz = np.full((sx + 2 * k, sy + 2 * k), np.nan, np.float32)
    pz[k:k + sx, k:k + sy] = np.where(has, z, np.nan)
    windows = [pz[dx:dx + sx, dy:dy + sy]
               for dx in range(2 * k + 1) for dy in range(2 * k + 1)]
    st = np.stack(windows, axis=0)                      # (win, sx, sy)
    enough = np.isfinite(st).sum(axis=0) >= 3
    apply = has & enough
    if apply.any():
        out[apply] = np.nanmedian(st[:, apply], axis=0)
    return out


def max_fill_support_height(sf_z, sf_has, k, step_max=0.0):
    """Crest-speckle guard. Returns (z, has) after a (2k+1)^2 MAX-and-FILL over valid support
    neighbours. k=0 -> inputs returned unchanged. Pure NumPy (AST-extractable for the suite).

    Two effects, both aimed at the OCCUPIED speckle that appears on the STEEPEST crests:

    1. FILL (the load-bearing one). sf_compute refuses a support height where the local slope,
       step or roughness exceeds its gates -- i.e. exactly on the steepest crest cells. Those
       columns reach _publish_costmap_floor_relative with known=False and therefore fall back to
       the BODY-relative band, whose bottom is body_z+cm_body_zlo (0.51-0.38 = 0.13 m absolute on
       the Isaac Spot). A 0.2-0.35 m dune crest sits INSIDE that fallback band, so the crest
       marks ITSELF occupied -- the map reports an obstacle where there is only ground. Filling
       H from the tallest valid neighbour keeps those columns on the floor-relative band, where
       the crest is the floor rather than an obstacle standing on it.
    2. MAX (the smaller one). Where H IS known, anchor to the neighbourhood maximum, so a
       smoothed/under-estimated H at a peak cannot pull the band bottom down within
       obstacle_thresh of the real surface. Flat ground is unchanged (max of equals).

    Both effects move the anchor UP only, and band bottom and top ride up together, so the band
    width -- what counts as an obstacle standing above the floor -- is unchanged.

    STEP-CONTINUITY GATE (step_max > 0, and the reason this function has a third argument).
    Lifting the anchor onto a neighbour is only legitimate when the neighbour is the SAME
    surface. Measured live on dune_world 2026-08-15: with an ungated fill, 140 of 360 cells of
    the authored 0.40 m boundary CURB flipped from OCCUPIED to FREE, because the curb's own
    narrow top registers a support surface and the columns beside it inherited H=0.40, lifting
    the band to [0.70, 1.20] -- clean over the top of the obstacle. A window that straddles a
    real step therefore does NOT fill: where (max - min) of the valid neighbours exceeds
    step_max (pass sf_step_max, the same 0.15 m gate sf_compute uses to decide a step is not
    walkable), the column keeps its own value and its own known/unknown status, so a low
    obstacle keeps marking itself through the body-relative fallback band. A dune crest spans
    at most ~3-4 cm inside a k=1 window at fr_res 0.10 under the 20 deg slope cap, so terrain
    is unaffected by the gate. step_max <= 0 disables the gate (ungated fill)."""
    if k <= 0:
        return sf_z, sf_has
    z = np.asarray(sf_z)
    has = np.asarray(sf_has).astype(bool)
    sx, sy = z.shape
    if sx == 0 or sy == 0:
        return sf_z, sf_has
    pz = np.full((sx + 2 * k, sy + 2 * k), np.nan, np.float32)
    pz[k:k + sx, k:k + sy] = np.where(has, z, np.nan)
    windows = [pz[dx:dx + sx, dy:dy + sy]
               for dx in range(2 * k + 1) for dy in range(2 * k + 1)]
    st = np.stack(windows, axis=0)                      # (win, sx, sy)
    any_valid = np.isfinite(st).any(axis=0)
    out = z.astype(np.float32).copy()
    out_has = has.copy()
    apply = any_valid
    if step_max > 0.0 and any_valid.any():
        wmax = np.full(any_valid.shape, np.nan, np.float32)
        wmin = np.full(any_valid.shape, np.nan, np.float32)
        wmax[any_valid] = np.nanmax(st[:, any_valid], axis=0)
        wmin[any_valid] = np.nanmin(st[:, any_valid], axis=0)
        apply = any_valid & ((wmax - wmin) <= step_max + 1e-6)
    if apply.any():
        out[apply] = np.nanmax(st[:, apply], axis=0)
        out_has[apply] = True
    return out, out_has


def seal_known_floor_unknown(unknown, occupied, seal_vox, seal_col=None):
    """LAYER-CONSISTENCY counterpart of cm_free_if_known_floor, applied to the FRONTIER layer.

    Return the UNKNOWN mask with "air directly above already-mapped ground" removed, so that
    air neither passes the frontier test nor contributes gain.

    WHY. The five body depth cameras (3 m, mounted low) look AT a dune crest and never THROUGH
    the air above it, so a crest column's air band stays UNKNOWN forever while the crest
    surface itself maps perfectly. Every observed-FREE voxel ringing that column then satisfies
    (ucnt > 0) and the frontier layer draws dense arcs INSIDE the area /map already calls free.
    Those frontiers are UNCLEARABLE by cameras -- the robot can stand right on the crest and the
    band above it is still never swept -- so an explorer is permanently attracted to goals it
    can never retire (frontier count never converges, goal churn, wasted path).

    RULE. An UNKNOWN voxel stops counting as unexplored when its own column holds an
    OBSERVED-OCCUPIED voxel within `seal_vox` cells BELOW it: the ground under that air is
    already mapped, so the air is a sensor-geometry hole, not an exploration target. Unknown
    space with NO mapped floor beneath it (beyond the map edge, in a doorway, on the far side
    of a dune, in an obstacle's ground-level shadow) is untouched -- those frontiers survive.

    Backend-agnostic: works on numpy bool arrays and torch bool tensors alike (shifted OR,
    no python loop over voxels). z is the last axis and increases with index, so "below" is a
    smaller k. seal_vox <= 0 returns `unknown` unchanged (flag OFF is bit-identical).

    V2 GATE (`seal_col`, default None = v1 behaviour). The rule above is TOO BROAD on its own,
    and expsmall1 proved it live: `occupied` includes ordinary swept FLOOR, and the five low
    body cameras map the floor considerably further out than they resolve the column above it,
    so at the exploration boundary the floor under the FORWARD FRONTIER RING is already mapped
    and v1 seals the ring itself (frontier emission -96.8 %, WGF out=0, robot parked at 22.5 %
    coverage, and -- because the residual is mixed rather than all-air -- the explorer's
    endgame latch can never fire either). `seal_col` is an (nx, ny) bool per-COLUMN gate that
    restricts where the vertical rule is allowed to act: only columns that are deep INSIDE the
    mapped region (interior_floor) or are a LOCAL MAXIMUM of the ground (local_max_crest) may
    seal. See seal_col_gate(), which computes it. Because the gate only ever REMOVES sealing,
    v2's sealed set is a strict subset of v1's -- every safety property of v1 (notably: an
    occupied voxel ABOVE an unknown one never seals it) is inherited unchanged.

    Two invariants are deliberate and unit-tested:
      * seal_vox <= 0 returns `unknown` bit-identical (flag OFF path, v1 and v2 alike);
      * seal_col all-True reduces v2 EXACTLY to v1, which keeps every v1 test meaningful.
    """
    if seal_vox <= 0:
        return unknown
    occ = occupied if seal_col is None else (occupied & seal_col[:, :, None])
    floor_below = occ & (~occ)                    # all-False, same backend/device/shape/dtype
    for s in range(1, int(seal_vox) + 1):
        floor_below[:, :, s:] |= occ[:, :, :-s]
    return unknown & (~floor_below)


def _emin(a, b):
    """Elementwise min, backend-agnostic and EXACT on integers (no abs(), no 0.5 factor, so
    int dtypes stay int and no float rounding is introduced). numpy and torch alike."""
    return a - (a - b) * (a > b)


def _emax(a, b):
    """Elementwise max, backend-agnostic and exact on integers. See _emin()."""
    return a + (b - a) * (b > a)


def _sep_pool2d(a, r, want_max):
    """Separable (2r+1)x(2r+1) min/max pool of a 2D array. Cells OUTSIDE the array simply do
    not participate (only in-range slices are combined) -- callers pre-load invalid columns
    with an out-of-band sentinel so 'invalid' and 'outside' behave identically. Two 1-D passes,
    2r slice ops each, no python loop over cells. numpy arrays and torch tensors alike."""
    comb = _emax if want_max else _emin
    if r <= 0:
        return a + (a * 0)                        # fresh copy, dtype/backend preserved
    acc = a + (a * 0)
    for s in range(1, r + 1):                     # x pass; all reads come from the untouched `a`
        acc[:-s] = comb(acc[:-s], a[s:])
        acc[s:] = comb(acc[s:], a[:-s])
    b = acc
    acc = b + (b * 0)
    for s in range(1, r + 1):                     # y pass; all reads come from the untouched `b`
        acc[:, :-s] = comb(acc[:, :-s], b[:, s:])
        acc[:, s:] = comb(acc[:, s:], b[:, :-s])
    return acc


def _sep_erode2d(m, r):
    """Separable boolean erosion of a 2D mask over a (2r+1)^2 window: True iff EVERY cell in the
    window is True. Cells outside the array count as FALSE (the outer r rows/cols are cleared
    explicitly), which is the CONSERVATIVE direction -- a column near the query-box edge is
    never called 'interior' on the strength of neighbours we did not sample. r <= 0 is the
    identity. numpy arrays and torch tensors alike."""
    if r <= 0:
        return m & m                              # fresh copy
    acc = m & m
    for s in range(1, r + 1):
        acc[:-s] &= m[s:]
        acc[s:] &= m[:-s]
    b = acc
    acc = b & b
    for s in range(1, r + 1):
        acc[:, :-s] &= b[:, s:]
        acc[:, s:] &= b[:, :-s]
    acc[:r] = False                               # window overhangs the box -> not interior
    acc[-r:] = False
    acc[:, :r] = False
    acc[:, -r:] = False
    return acc


def seal_col_gate(occupied, res, interior_radius, relief_min, rise_tol, relief_radius):
    """V2 per-COLUMN gate for seal_known_floor_unknown(). Returns
    (seal_col, known, interior, crest), each an (nx, ny) bool of the same backend as `occupied`.

        seal_col = interior_floor  OR  local_max_crest

    WHY A COLUMN GATE AT ALL. v1's vertical rule ("mapped ground within fr_seal_depth below")
    cannot tell the two populations apart, because BOTH have mapped floor below them:
      (A) air ~0.5 m over floor deep INSIDE the swept region -- the cameras looked AT that floor
          and can never look THROUGH the air above it, so it is unclearable by construction.
          expsmall0 ended with 1 042 of these and the explorer churned on them forever.
      (B) air at the same height over mapped floor but at the EDGE of the mapped region, where
          the floor mapping stops just ahead. This is the forward frontier ring -- the thing
          that drives exploration. v1 sealed it and the robot parked.
    Only their SURROUNDINGS differ, so the discriminator has to be interiority, not height.

    GROUND HEIGHT. Per column, the ground index is the HIGHEST occupied voxel in that column
    (z = last axis, index increases upward), obtained with a suffix-OR by binary lifting:
    `sfx[k] = OR(occupied[k:])` is monotone in k, so `sfx.sum(2) - 1` IS that index -- one
    reduction, log2(nz) shifted ORs, no argmax (torch has no bool argmax) and no per-cell loop.
    Highest-rather-than-lowest is deliberate: a WALL column is occupied from its base to its
    top, and it is the TOP the cameras see and the top above which the air is unclearable
    (sec 3.4 of the design note). `known(i, j)` = the column holds any occupied voxel at all.

    interior_floor: EVERY column within `interior_radius` has a mapped ground height (boolean
    erosion of `known`). Deep inside -> True -> the air is sealed, which kills population (A)
    over FLAT ground and crest alike -- and flat ground is 83.6 % of it, so a relief/crest test
    ALONE would leave five sixths of the termination problem unsolved. At the sensor horizon
    the floor just ahead is unmapped -> False -> population (B) SURVIVES. That is the exact
    condition v1 lacked. interior_radius must exceed the gap between "floor mapped" and "column
    resolved" at the horizon yet stay well under the 3 m camera range; 1.25 m by default.

    local_max_crest: h - min(W) >= relief_min AND max(W) - h <= rise_tol over window radius
    `relief_radius`. It retains v1's original motivating case -- crest air near the exploration
    edge, where interior_floor is False but the air is still unclearable. The SECOND clause is
    load-bearing and is the ramp answer: a bare "raised" test (h - min only) fires MID-RAMP,
    seals the air over the ramp and kills the very frontiers that carry the robot UP it, which
    would reintroduce the expsmall1 failure on ramp_world. Mid-ramp there is always more ramp
    higher up inside the window, so max - h is large and the test fails; a ramp's TOP LANDING
    and a wall top ARE local maxima and do seal, which is correct.

    Both reductions are taken over VALID (mapped) columns only: invalid columns are loaded with
    an out-of-band sentinel, so neither the arena boundary nor an unmapped hole can poison the
    reference and make an ordinary floor column read as raised.

    UNITS. The gate reasons in integer voxel-INDEX units (exact; see _emin), so relief_min and
    rise_tol are quantized to `res`: at res 0.10 the 0.15 m default needs >= 1.5 voxels, i.e. a
    real 0.20 m step -- consistent with the 0.20 m crest band of interest. interior_radius <= 0
    degenerates interior_floor to plain `known` (v1-like); relief_radius <= 0 disables the crest
    path (min = max = h). Pure function, no torch/ROS symbols: AST-extractable by the suite."""
    sfx = occupied | (occupied & (~occupied))     # fresh copy of occupied, backend-agnostic
    nz = sfx.shape[2]
    step = 1
    while step < nz:                              # suffix-OR by binary lifting: sfx[k] |= sfx[k+step]
        nxt = sfx | (sfx & (~sfx))                # write into a FRESH array: an in-place |= across
        nxt[:, :, :-step] |= sfx[:, :, step:]     # overlapping views of one tensor is not defined
        sfx = nxt                                 # for torch (numpy alone buffers the overlap)
        step *= 2
    known = sfx[:, :, 0] & sfx[:, :, 0]           # fresh (nx,ny) bool: column holds any occupied
    hidx = sfx.sum(2) - 1                         # highest occupied z index; -1 where unmapped
    r_int = int(round(float(interior_radius) / float(res)))
    interior = _sep_erode2d(known, r_int)
    r_rel = int(round(float(relief_radius) / float(res)))
    big = 1000000                                 # int sentinel: exact, cannot be a real z index
    hmin = _sep_pool2d(hidx * known + big * (~known), r_rel, False)
    hmax = _sep_pool2d(hidx * known - big * (~known), r_rel, True)
    relief_vox = float(relief_min) / float(res)
    rise_vox = float(rise_tol) / float(res)
    crest = known & ((hidx - hmin) >= relief_vox) & ((hmax - hidx) <= rise_vox)
    return (interior | crest), known, interior, crest


def remove_small_occ_clusters(grid, max_cluster):
    """2D analogue of the 3D grid despeckle, applied to the published costmap: clear every
    8-connected OCCUPIED component with <= max_cluster cells (occupied -> free; the column
    WAS observed). Safe for thin real structure at map_res 0.05: even a chair leg thickens
    to a multi-cell blob because every column within obstacle_thresh of the surface marks.
    Isolated 1-2 cell islands are integration noise (churn-measured on hardware). scipy
    label when present, BFS fallback otherwise. max_cluster=0 -> unchanged."""
    if max_cluster <= 0:
        return grid
    occ = grid == 100
    if not occ.any():
        return grid
    try:
        from scipy import ndimage as _sp
        lab, n = _sp.label(occ, structure=np.ones((3, 3), bool))
        if n == 0:
            return grid
        sizes = np.bincount(lab.ravel())
        kill = np.zeros(n + 1, bool)
        kill[1:] = sizes[1:n + 1] <= max_cluster
        grid[kill[lab]] = 0
        return grid
    except ImportError:
        pass
    seen = np.zeros(occ.shape, bool)
    for (r, c) in np.argwhere(occ):
        if seen[r, c]:
            continue
        comp = [(r, c)]; seen[r, c] = True; stack = [(r, c)]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < occ.shape[0] and 0 <= xx < occ.shape[1] \
                       and occ[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx)); comp.append((yy, xx))
        if len(comp) <= max_cluster:
            for (y, x) in comp:
                grid[y, x] = 0
    return grid


class NvbloxLive(Node):
    def __init__(self):
        super().__init__('nvblox_live')
        gp = self.declare_parameter
        self.cloud_topic = gp('cloud_topic', '/Spot/Velodyne_Puck/point_cloud').value
        self.target_frame = gp('target_frame', 'odom').value
        self.vox = float(gp('voxel', 0.05).value)
        # Webots Velodyne Puck publishes 16 layers x 3600 columns.  The measured
        # layer centers span +/-15.099987 deg (30.199974 deg total), rather than
        # the nominal VLP-16 30 deg span.  Keep all values parameterized for real
        # VLP-16 deployments, but make the Webots layout the safe default here.
        self.NA = int(gp('na', 3600).value)
        self.NE = int(gp('ne', 16).value)
        self.VFOV = float(gp('vfov', 0.527089).value)
        self.MINR = float(gp('min_range', 1.0).value)
        # LiDAR-only projective integration cap.  This is deliberately separate from
        # nvblox's generic projective cap so the near-field camera range is unchanged.
        self.lidar_max_integ_dist = float(gp('lidar_max_integ_dist', 10.0).value)
        # CEILING CROP: drop returns more than this many metres ABOVE the sensor before
        # integration (the velodyne mount is yaw-only, so sensor-frame z is true vertical).
        # Sensor sits ~0.7 m off the floor, so 1.5 ~= 2.2 m floor height. Set huge (1e9) to disable.
        self.max_height = float(gp('max_height', 1.5).value)
        self.mesh_period = float(gp('mesh_period', 1.0).value)
        self.mesh_export_path = str(gp('mesh_export_path', '').value)
        self.mesh_export_period = max(1.0, float(gp('mesh_export_period', 10.0).value))
        # The standing marching-cubes exporter remains the default. The alternative
        # support-surface path is opt-in for final23 bring-up and offline validation.
        self.mesh_export_mode = str(
            gp('mesh_export_mode', 'marching_cubes').value).strip().lower()
        self.mesh_spawnfill_enable = bool(
            gp('mesh_spawnfill_enable', False).value)
        self.mesh_spawnfill_radius = max(
            0.0, float(gp('mesh_spawnfill_radius', 0.6).value))
        self.mesh_spawnfill_stand_height = max(
            0.0, float(gp('mesh_spawnfill_stand_height', 0.52).value))
        self.mesh_spawnfill_rim_max_delta = min(
            0.25, max(0.0, float(gp('mesh_spawnfill_rim_max_delta', 0.25).value)))
        self.mesh_spawnfill_feather_width = max(
            0.0, float(gp('mesh_spawnfill_feather_width', 0.4).value))
        self.mesh_spawnfill_base_frame = str(
            gp('mesh_spawnfill_base_frame', 'base_link').value)
        self.last_mesh_export = 0.0
        if self.mesh_export_path and not self.mesh_export_path.lower().endswith('.ply'):
            raise ValueError("mesh_export_path must end in .ply")
        if self.mesh_export_mode not in ('marching_cubes', 'support_surface'):
            raise ValueError(
                "mesh_export_mode must be 'marching_cubes' or 'support_surface'")
        if self.mesh_spawnfill_enable and self.mesh_export_mode != 'support_surface':
            raise ValueError(
                "mesh_spawnfill_enable requires mesh_export_mode=support_surface")
        self.support_export_executor = None
        self.support_export_future = None
        if self.mesh_export_path and self.mesh_export_mode == 'support_surface':
            from concurrent.futures import ThreadPoolExecutor
            self.support_export_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix='support-surface-export')
        self.esdf_period = float(gp('esdf_period', 0.0).value)   # 0 = off
        self.max_age = float(gp('max_age', 1.0).value)
        self.max_queue = int(gp('max_queue', 30).value)
        self.max_marker_tris = int(gp('max_marker_tris', 400000).value)
        self.esdf_zoff = float(gp('esdf_height', 1.0).value)

        # 2D OccupancyGrid (nav2 global map) from an ESDF z-slice. 0=off.
        self.map_frame = gp('map_frame', 'map').value
        self.map_topic = gp('map_topic', '/map').value
        self.costmap_period = float(gp('costmap_period', 0.0).value)   # 0 = off
        self.map_res = float(gp('map_res', 0.05).value)
        self.cm_zlo = float(gp('cm_zlo', 0.3).value)        # obstacle band low  (map/odom z)
        self.cm_zhi = float(gp('cm_zhi', 0.8).value)        # obstacle band high (map/odom z)
        # Optional for world-coordinate multi-level simulation: move the Nav2
        # obstacle slice with the robot body. Defaults off for the Spot backend.
        self.cm_body_relative = bool(gp('cm_body_relative', False).value)
        self.cm_body_zlo = float(gp('cm_body_zlo', 0.025).value)
        self.cm_body_zhi = float(gp('cm_body_zhi', 0.525).value)
        # FLOOR-relative obstacle band (v2 variant): anchor the slice to the LOCAL support
        # surface H(x,y) from sf_compute, not a fixed or body z. Floor and the obstacles above
        # it are written in the SAME odometry drift epoch, so their relative height is drift-
        # immune and Spot's standing-vs-walking body height stops mattering. Off => every
        # existing mode/behaviour is byte-equivalent. Overrides cm_body_relative when true.
        self.cm_floor_relative = bool(gp('cm_floor_relative', False).value)
        self.cm_floor_zlo = float(gp('cm_floor_zlo', 0.30).value)   # band low  above local floor H(x,y)
        self.cm_floor_zhi = float(gp('cm_floor_zhi', 0.80).value)   # band high above local floor H(x,y)
        # 0=off; 1 => 3x3 median on the support H before band anchoring (H-outlier floor-leak fix)
        self.cm_h_median_k = int(gp('cm_h_median_k', 0).value)
        # crest fixes (both default-OFF => published grid bit-identical to the shipped mapper)
        self.cm_h_max_k = int(gp('cm_h_max_k', 0).value)          # 0 = off; crest-speckle guard
        self.cm_h_max_step = float(                               # step-continuity gate (m)
            gp('cm_h_max_step', 0.15).value)                      # <=0 = ungated (unsafe)
        self.cm_free_if_known_floor = bool(
            gp('cm_free_if_known_floor', False).value)            # known floor + no obstacle=FREE
        # 0=off; clear occupied 8-connected islands <= N cells from the published grid
        self.cm_despeckle_max_cluster = int(gp('cm_despeckle_max_cluster', 0).value)
        self.obstacle_thresh = float(gp('obstacle_thresh', 0.15).value)  # ESDF dist <= -> occupied
        self.cm_max_cells = int(gp('cm_max_cells', 6_000_000).value)

        # 3D FRONTIER voxels for nvblox_explorer.py (true-3D NBV). 0 = off.
        # A frontier voxel = observed-FREE voxel (ESDF dist >= fr_clearance, i.e. safe
        # standoff from any surface) that has >=1 UNKNOWN 6-neighbour. Gain per voxel =
        # number of unknown neighbours (1..6). Unknown is detected in full 3D, but only
        # voxels inside the navigable z-band [fr_zlo,fr_zhi] (map z) are emitted as goal
        # candidates, so Spot is never sent to a ceiling/floor frontier it can't reach.
        self.frontier_period = float(gp('frontier_period', 0.0).value)   # 0 = off
        self.frontier_topic = gp('frontier_topic', '~/frontier_voxels').value
        self.fr_res = float(gp('fr_res', 0.10).value)              # frontier query grid step (>= vox)
        self.fr_clearance = float(gp('fr_clearance', 0.4).value)   # m standoff from surfaces
        self.fr_zlo = float(gp('fr_zlo', 0.2).value)               # navigable band low  (map z)
        self.fr_zhi = float(gp('fr_zhi', 1.2).value)               # navigable band high (map z)
        self.fr_max_cells = int(gp('fr_max_cells', 8_000_000).value)
        # Count only HORIZONTAL (x/y) unknown neighbours for the frontier test + gain.
        # The VLP-16 has a narrow vertical FOV (~30 deg), so the unobserved cone directly
        # above/below the sensor travels WITH the robot -> free voxels at body height border
        # that overhead-unknown and become perpetual "frontiers on top of the robot". Ignoring
        # the +-z neighbour kills those self-shadow frontiers; only genuine horizontal map
        # boundaries (doorways, corridor ends) survive. gain is then 1..4 (was 1..6).
        self.fr_horiz_only = bool(gp('fr_horiz_only', True).value)
        # FLOOR-RELATIVE band (stair / multi-level support, Option A). Instead of a fixed
        # map-z slab [fr_zlo,fr_zhi] (which is tied to the STARTING floor and which stairs
        # climb straight out of), find the floor under each (x,y) column and accept body-height
        # free space ABOVE that local floor: [floor+fr_above_lo, floor+fr_above_hi]. On flat
        # ground floor~=0 so this is identical to the old band; on stairs the band follows the
        # steps up, so the leading unexplored step becomes a horizontal-neighbour frontier.
        # Needs a TALLER query window [fr_zmin,fr_zmax] (map z) so the climb is in view.
        self.fr_floor_relative = bool(gp('fr_floor_relative', True).value)
        self.fr_zmin = float(gp('fr_zmin', -0.5).value)            # query window low  (map z)
        self.fr_zmax = float(gp('fr_zmax', 2.5).value)             # query window high (map z, ~1 storey)
        # Frontier GOALS stay at navigable body height above the local floor — the floor surface
        # itself is never a goal. (Mapping is independent: nvblox integrates the floor into the
        # TSDF/mesh/ESDF regardless of this band; the band only gates where exploration goals go.)
        # fr_above_lo can be set 0/negative to reach toward/below the floor for down-stairs, but
        # that also needs a lower fr_clearance and is OFF by default.
        self.fr_above_lo = float(gp('fr_above_lo', 0.2).value)     # band low above local floor
        self.fr_above_hi = float(gp('fr_above_hi', 1.2).value)     # band high above local floor
        self.fr_surf_thresh = float(gp('fr_surf_thresh', 0.15).value)  # ESDF dist <= -> a surface (floor)
        # ROBOT-RELATIVE always-on band. The fixed map-z slab [fr_zlo,fr_zhi] is fragile to the
        # map origin: rtabmap anchors map-z 0 at the BODY pose at startup (~0.5 m above the floor),
        # so [0.2,1.2] map-z is really ~0.7-1.7 m above the floor -- fine in a tall lab, but up
        # against the ceiling in a low basement, where free space borders the ceiling (not unknown)
        # -> 0 frontiers. Centering the always-on band on the robot's actual body z (from TF) fixes
        # this and mirrors the explorer's nav-height gate. Falls back to [fr_zlo,fr_zhi] if TF misses.
        self.fr_base_frame = gp('fr_base_frame', 'spot/body').value
        self.fr_body_below = float(gp('fr_body_below', 0.5).value)   # always-on band reaches this far BELOW body z
        self.fr_body_above = float(gp('fr_body_above', 0.8).value)   # always-on band reaches this far ABOVE body z

        # OCCLUSION CULL (default off). The frontier pool otherwise fills with UNOBSERVABLE
        # unknown boundaries: free voxels that border unknown space sitting DIRECTLY under a
        # solid slab (wall foot, furniture lip, floor under a table). No sensor pose can ever
        # observe unknown space behind solid matter, so those frontiers never close -- they form
        # permanent junk clusters mid-map that hijack goal selection. Cull them at EMISSION so no
        # downstream consumer (clustering, disk-gain, scoring) ever sees them. Uses ONLY the
        # occupied grid already computed in _publish_frontiers -- no extra map queries.
        #  occl_above_m: drop a frontier voxel if its column holds an OCCUPIED voxel within this
        #    many metres ABOVE it. Kept TIGHT (0.20 m) so genuine doorway/overhang frontiers with
        #    real clearance above survive -- only matter DIRECTLY on top marks it unobservable.
        #  occl_side (voxels): if >0, additionally drop frontier voxels laterally within this many
        #    voxels of occupied in the SAME z-slab (buried inside/against a wall). 0 = off.
        self.occl_cull = bool(gp('occl_cull', False).value)
        self.occl_above_m = float(gp('occl_above_m', 0.20).value)
        self.occl_side = int(gp('occl_side', 0).value)
        self.occl_below_m = float(gp('occl_below_m', 0.0).value)

        # KNOWN-FLOOR FRONTIER SEAL (default off) -- the frontier-layer twin of
        # cm_free_if_known_floor. Without it the two layers tell OPPOSITE stories over a dune
        # crest: /map publishes the column FREE (known floor, no observed obstacle) while the
        # frontier layer still rings the crest with magenta arcs, because the air band above
        # the crest is UNKNOWN and the free voxels beside it border it. Those interior
        # frontiers are unclearable by the body cameras, so the explorer chases goals it can
        # never retire. With the seal ON, an UNKNOWN voxel whose own column has mapped ground
        # within fr_seal_depth BELOW it stops counting as unexplored (frontier test AND gain).
        # See seal_known_floor_unknown(); genuine unknown-beyond-the-floor is unaffected.
        self.fr_seal_known_floor = bool(gp('fr_seal_known_floor', False).value)
        self.fr_seal_depth = float(gp('fr_seal_depth', 1.00).value)   # metres of column looked at
        # SEAL V2 (fr_seal_v2, default off -> the v1 rule above, bit-identical). v1 measured
        # live on expsmall1 is TOO BROAD: `occupied` includes ordinary swept floor and the low
        # body cameras map the floor further out than they resolve the column above it, so the
        # FORWARD FRONTIER RING at the sensor horizon has mapped floor under it and v1 seals the
        # ring itself (emission -96.8 %, WGF out=0, robot parked at 22.5 % coverage, endgame
        # latch permanently disabled by the mixed residual). v2 keeps the identical vertical
        # rule but gates it per COLUMN on interiority OR local-max crest -- see seal_col_gate().
        self.fr_seal_v2 = bool(gp('fr_seal_v2', False).value)
        self.fr_seal_interior_radius = float(gp('fr_seal_interior_radius', 1.25).value)  # m
        self.fr_seal_relief_min = float(gp('fr_seal_relief_min', 0.15).value)            # m
        self.fr_seal_rise_tol = float(gp('fr_seal_rise_tol', 0.10).value)                # m
        self.fr_seal_relief_radius = float(gp('fr_seal_relief_radius', 2.00).value)      # m

        # GRID DESPECKLE (default off). Stereo depth noise seeds single false OCCUPIED voxels in
        # mid-air; nothing carves them while the robot is elsewhere, and on revisit they reinforce
        # neighbours and grow into rogue clusters. Image-level denoise cannot stop the survivors;
        # this periodic grid-level pass 3D connected-component labels the OCCUPIED grid already
        # extracted for the frontier funnel (26-connectivity) and CLEARS every component with
        # <= despeckle_max_cluster voxels. SAFETY: thin real structure (chair/table legs) forms
        # vertical z-runs (z = dim 2, last axis) that connect down into the floor sheet, so with
        # 26-connectivity they land in LARGE components and survive; only small isolated islands
        # are removed. This is a DERIVED-PRODUCT filter: the nvblox TSDF exposes no clean per-voxel
        # clear (Mapper.clear/.decay are whole-map), so the cleaned `occupied` tensor feeds the
        # frontier band, occlusion cull and support-surface export -- it stops phantom specks from
        # seeding false frontiers / corrupting the walkable surface, but does NOT edit the TSDF
        # mesh/costmap. Recommended real value: despeckle_max_cluster:=6 despeckle_period_s:=5.0.
        self.despeckle_max_cluster = int(gp('despeckle_max_cluster', 0).value)   # 0 = off
        self.despeckle_period_s = float(gp('despeckle_period_s', 5.0).value)
        self._last_despeckle_mono = 0.0
        self._fr_sealed = 0            # diagnostic: unknown voxels sealed on the last frontier tick
        self._fr_seal_cols = (0, 0, 0, 0)   # diagnostic: (known, interior, crest, seal) column counts

        # SUPPORT SURFACE (Walkable Goal Filter, work package A). Per-XY-column lowest valid
        # support surface + walkability (slope/step/roughness) + headroom, published on the same
        # 1 Hz frontier timer, reusing the unknown/sdf query grid already sampled above. Consumed
        # by nvblox_explorer.py's WGF gates. See PLAN_custom_explorer_walkable_goals.md sec 4/5.
        self.sf_enable = bool(gp('sf_enable', True).value)
        self.sf_slope_max_deg = float(gp('sf_slope_max_deg', 20.0).value)  # max walkable slope
        self.sf_step_max = float(gp('sf_step_max', 0.15).value)            # max |H(cell)-H(nbr)| (m)
        self.sf_rough_max = float(gp('sf_rough_max', 0.08).value)          # max 3x3 mean residual (m); must exceed res/2 z-quantization noise
        self.sf_slope_stencil = int(gp('sf_slope_stencil', 2).value)       # slope central-diff half-width (cells); see sf_compute()

        # ---- OPTIONAL: fuse depth CAMERA(S) into the SAME TSDF (near-field fill) -------------
        # depth_cam_topics = comma-separated registered-depth image topics ('' => off, lidar-only).
        # Each Spot body depth is a rectified PINHOLE image (camera_info plumb_bob, D=0), so
        # nvblox's Sensor.from_camera models it exactly (the fisheye is reprojected away by the
        # driver's depth_registered_mode:=from_nodelets). Per-camera pose comes from TF via the
        # image header frame; intrinsics from each camera's CameraInfo. All 5 body cams:
        #   /spot/depth_registered/{frontleft,frontright,left,right,back}/image
        topics_raw = gp('depth_cam_topics', '').value
        self.depth_scale = float(gp('depth_scale', 0.001).value)          # 16UC1 mm -> m
        self.depth_cam_min = float(gp('depth_cam_min_range', 0.3).value)
        self.depth_cam_max = float(gp('depth_cam_max_range', 3.0).value)  # stereo err ~ z^2 -> cut early
        # ceiling crop in WORLD frame (the lidar crop is sensor-frame z; the camera's z is the
        # optical axis, so crop by world height above the camera instead). Reuses max_height.
        self.depth_cam_crop_ceiling = bool(gp('depth_cam_crop_ceiling', True).value)
        # --- DENOISE (Spot stereo depth: flying pixels at edges + isolated speckle). nvblox's
        # inverse-square TSDF weighting already averages out zero-mean jitter; these remove the
        # STRUCTURED artifacts TSDF averaging can't. All per-image, cheap, and individually gated.
        # 1) flying-pixel/discontinuity cull: drop a pixel whose depth jumps > this (m) vs a
        #    4-neighbour (stereo edge flyers straddle fg/bg). 0 = off.
        self.depth_edge_max_jump = float(gp('depth_edge_max_jump', 0.15).value)
        # 2) speckle cull: drop a valid pixel with fewer than this many valid 8-neighbours. 0 = off.
        self.depth_min_valid_neighbors = int(gp('depth_min_valid_neighbors', 3).value)
        # 3) OPTIONAL edge-preserving bilateral smooth (valid-aware normalized cv2). 0 = off (slower).
        self.depth_bilateral_sigma = float(gp('depth_bilateral_sigma', 0.0).value)
        self.depth_cams = []              # per-camera: topic, info topic, lazy Sensor + intrinsics
        for t in [s.strip() for s in topics_raw.split(',') if s.strip()]:
            self.depth_cams.append({'topic': t, 'info': t.rsplit('/', 1)[0] + '/camera_info',
                                    'sensor': None, 'fx': None, 'fy': None, 'cx': None, 'cy': None})
        self.depth_subs = []              # keep subscription handles alive
        self.dq = deque()                 # (arrival_time, depth Image msg, cam_index)
        self.n_cam = 0

        # --- YAW-RATE GATE (real-robot): skip DEPTH-CAMERA frames while the robot yaws
        # fast. Camera-only TSDF under rotate-in-place deposits spurious above-body
        # floaters (near-zero parallax -> no free-carving; smear ~ yaw rate). Gating out
        # fast-spin frames removes them cheaply (~1 Hz cams; surfaces re-observed once the
        # robot stops/translates). Applies to CAMERAS ONLY, never the lidar path.
        # yaw_gate_rads = 0.0 => DISABLED (default; sim/replay behaviour unchanged).
        # See depth_floater_forensics.md fix (b1).
        self.yaw_gate_rads = float(gp('yaw_gate_rads', 0.0).value)
        self.yaw_gate_odom_topic = gp('yaw_gate_odom_topic', '/spot/odometry').value
        self._yaw_abs = 0.0               # latest |twist.twist.angular.z| (rad/s)
        self._yaw_mono = None            # monotonic arrival time of that sample
        self.n_yaw_gated = 0             # depth frames skipped by the gate

        # --- TRANSLATION GATE (real-robot): skip DEPTH-CAMERA frames while the robot is
        # NOT translating. Camera-only TSDF self-cleans only under camera translation
        # (parallax free-carving); during dwells stereo speckle accumulates uncarved ->
        # floaters (clean map under continuous teleop, floaters during autonomy dwells,
        # measured on real Spot). Skip a depth frame if the robot moved < trans_gate_m
        # (XY, same odom source as the yaw gate) since the LAST INTEGRATED cam frame, BUT
        # integrate at least one frame every trans_gate_max_skip_s so a parked robot never
        # goes fully blind (dynamic obstacles must still appear). CAMERAS ONLY, never lidar.
        # trans_gate_m = 0.0 => DISABLED (default; sim/replay behaviour unchanged).
        self.trans_gate_m = float(gp('trans_gate_m', 0.0).value)
        self.trans_gate_max_skip_s = float(gp('trans_gate_max_skip_s', 10.0).value)
        self._odom_xy = None             # latest (x, y) from the gate odom source
        # PER-CAMERA baselines (keyed by cam topic): a global baseline lets whichever
        # camera arrives first after each threshold crossing monopolize integration
        # (observed 2026-07-21: front cam mapped, back cam starved). Each camera asks
        # "has MY viewpoint moved trans_gate_m since MY last integrated frame".
        self._last_integ_xy = {}         # cam topic -> odom (x,y) at its last integration
        self._last_integ_mono = {}       # cam topic -> monotonic time of that integration
        self.n_trans_gated = 0           # depth frames skipped by the translation gate

        # --- LIDAR Z-SPLIT (real-robot): the velodyne erases/doubles the FLOOR under motion
        # (grazing incidence) but is fine + long-range for WALLS/structure. When nonzero,
        # drop lidar points whose MAP-frame z is below (robot body z + lidar_z_min_rel_body)
        # before integration, so the depth cameras own the floor band exclusively and the
        # lidar contributes structure + range. Body z from TF (fr_base_frame); TF miss =>
        # integrate the cloud unfiltered (never blind). 0.0 => DISABLED (default, no filter).
        self.lidar_z_min_rel_body = float(gp('lidar_z_min_rel_body', 0.0).value)
        # --- LIDAR SURFACE-RELATIVE FLOOR GATE (default off) ------------------------------
        # A BODY-relative z-split is the wrong confinement on undulating terrain: body_z rides
        # up and down with the dunes, so a fixed body offset admits far-field grazing returns
        # that land BELOW the true surface (visible in RViz as false voxels UNDER the ground)
        # and, worse, sink the support surface the costmap band anchors to. This gate is
        # measured against the MAPPED GROUND instead: drop a lidar point whose map-frame z is
        # below H(x,y) + lidar_z_min_rel_floor, where H is the latest support surface. Points
        # over columns with NO support surface yet are KEPT (never blind -- that is exactly the
        # unexplored space the lidar is there to reach). 0.0 => DISABLED.
        self.lidar_z_min_rel_floor = float(gp('lidar_z_min_rel_floor', 0.0).value)
        self._lidar_floorgate_dropped = 0   # cumulative points dropped by the surface gate
        self._lidar_zsplit_kept = 0      # cumulative lidar points kept by the z-split
        self._lidar_zsplit_total = 0     # cumulative lidar points seen by the z-split

        # nvblox Lidar projection constants (verbatim from nvblox_map.py / lidar_impl.h)
        self.rppe = self.VFOV / (self.NE - 1)
        self.rppa = 2 * np.pi / self.NA
        self.start_polar = np.pi / 2 - (self.VFOV / 2 + self.rppe / 2)
        self.start_az = -np.pi - self.rppa / 2

        self.mapper = Mapper(self.vox, ProjectiveIntegratorType.TSDF)
        # nvblox selects this sensor-specific field for Sensor.from_lidar frames;
        # camera frames continue to use their own projective-integrator settings.
        mapper_params = self.mapper.params()
        projective_params = mapper_params.get_projective_integrator_params()
        projective_params.lidar_projective_integrator_max_integration_distance_m = self.lidar_max_integ_dist
        mapper_params.set_projective_integrator_params(projective_params)
        self.sensor = Sensor.from_lidar(self.NA, self.NE, self.VFOV, self.MINR)

        self.tf_buf = tf2_ros.Buffer(cache_time=rclpy.duration.Duration(seconds=20))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)

        self.q = deque()                 # (arrival_time, msg)
        self.last_stamp = None
        self.n_integrated = 0
        self.dirty = False               # new frames since last mesh publish
        self.support_surface_grid = None  # latest CPU x/y/z/has_surface grids
        self.support_surface_robot_xyz = None

        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                history=HistoryPolicy.KEEP_LAST, depth=5)
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self.sub = self.create_subscription(PointCloud2, self.cloud_topic, self._on_cloud, sensor_qos)
        from functools import partial
        for i, cam in enumerate(self.depth_cams):
            self.depth_subs.append(self.create_subscription(
                Image, cam['topic'], partial(self._on_depth, idx=i), sensor_qos))
            self.depth_subs.append(self.create_subscription(
                CameraInfo, cam['info'], partial(self._on_caminfo, idx=i), sensor_qos))
        self.yaw_gate_sub = None
        if (self.yaw_gate_rads > 0.0 or self.trans_gate_m > 0.0) and self.depth_cams:
            self.yaw_gate_sub = self.create_subscription(
                Odometry, self.yaw_gate_odom_topic, self._on_yaw_odom, sensor_qos)
        self.pub_mesh_cloud = self.create_publisher(PointCloud2, '~/mesh_cloud', latched)
        self.pub_mesh = self.create_publisher(Marker, '~/mesh', latched)
        self.pub_esdf = self.create_publisher(PointCloud2, '~/esdf_cloud', latched)
        self.pub_map = self.create_publisher(OccupancyGrid, self.map_topic, latched)
        self.pub_frontiers = self.create_publisher(PointCloud2, self.frontier_topic, latched)
        self.pub_support_surface = self.create_publisher(
            PointCloud2, '/nvblox_live/support_surface', latched)

        self.create_timer(0.02, self._drain)             # integrate queued clouds
        self.create_timer(self.mesh_period, self._publish_mesh)
        if self.esdf_period > 0:
            self.create_timer(self.esdf_period, self._publish_esdf)
        if self.costmap_period > 0:
            self.create_timer(self.costmap_period, self._publish_costmap)
        if self.frontier_period > 0:
            self.create_timer(self.frontier_period, self._publish_frontiers)
        if self.support_export_executor is not None:
            self.create_timer(0.2, self._poll_support_surface_export)

        self.get_logger().info(
            f"nvblox_live up: topic={self.cloud_topic} -> map in '{self.target_frame}' "
            f"@ voxel {self.vox} m, lidar {self.NE}x{self.NA} VFOV {self.VFOV:.3f} minr {self.MINR} "
            f"max_integ {self.lidar_max_integ_dist:.2f} maxH {self.max_height}")
        if self.costmap_period > 0:
            self.get_logger().info(
                f"  costmap ON: {self.map_topic} (frame {self.map_frame}) every {self.costmap_period}s, "
                f"res {self.map_res} m, ESDF slice "
                + (f"body+[{self.cm_body_zlo},{self.cm_body_zhi}]" if self.cm_body_relative
                   else f"z[{self.cm_zlo},{self.cm_zhi}]")
                + f" occ<= {self.obstacle_thresh}")
        if self.frontier_period > 0:
            if self.fr_floor_relative:
                banddesc = (f"band = body-relative [rz-{self.fr_body_below},rz+{self.fr_body_above}] "
                            f"(TF {self.target_frame}<-{self.fr_base_frame}; fallback map-z "
                            f"[{self.fr_zlo},{self.fr_zhi}]) UNION floor-relative "
                            f"(surface {self.fr_above_lo}-{self.fr_above_hi} m below), z-window "
                            f"[{self.fr_zmin},{self.fr_zmax}]")
            else:
                banddesc = (f"body-relative nav band [rz-{self.fr_body_below},rz+{self.fr_body_above}] "
                            f"(fallback map-z [{self.fr_zlo},{self.fr_zhi}])")
            self.get_logger().info(
                f"  frontiers ON: {self.frontier_topic} every {self.frontier_period}s, "
                f"clearance {self.fr_clearance} m, {banddesc}, horiz_only={self.fr_horiz_only}")
            if self.fr_seal_known_floor:
                self.get_logger().info(
                    f"  FRONTIER KNOWN-FLOOR SEAL ON: unknown voxels with mapped ground within "
                    f"{self.fr_seal_depth:.2f} m below them do not count as unexplored "
                    f"(kills unclearable interior frontiers over dune crests)")
                if self.fr_seal_v2:
                    self.get_logger().info(
                        f"  FRONTIER SEAL V2 ON (column-gated): seal only where the column is "
                        f"INTERIOR (all ground mapped within {self.fr_seal_interior_radius:.2f} m) "
                        f"OR a LOCAL-MAX CREST (relief_min={self.fr_seal_relief_min:.2f} m, "
                        f"rise_tol={self.fr_seal_rise_tol:.2f} m over radius "
                        f"{self.fr_seal_relief_radius:.2f} m) -- depth={self.fr_seal_depth:.2f} m "
                        f"unchanged; the forward frontier ring at the sensor horizon SURVIVES "
                        f"(v1 destroyed it)")
                else:
                    self.get_logger().warn(
                        "  FRONTIER SEAL V2 OFF: running the v1 depth-only rule, which sealed "
                        "the forward frontier ring and parked the robot on expsmall1")
            if self.sf_enable:
                self.get_logger().info(
                    f"  support surface ON: /nvblox_live/support_surface every {self.frontier_period}s, "
                    f"slope_max={self.sf_slope_max_deg} deg, step_max={self.sf_step_max} m, "
                    f"rough_max={self.sf_rough_max} m")
        if self.depth_cams:
            self.get_logger().info(
                f"  depth CAMERA fusion ON: {len(self.depth_cams)} cam(s) -> same TSDF, "
                f"range [{self.depth_cam_min},{self.depth_cam_max}] m, crop_ceiling={self.depth_cam_crop_ceiling}; "
                f"denoise: edge_jump={self.depth_edge_max_jump} min_neighbors={self.depth_min_valid_neighbors} "
                f"bilateral={self.depth_bilateral_sigma}")
            for i, cam in enumerate(self.depth_cams):
                self.get_logger().info(f"    cam[{i}] {cam['topic']}")
            if self.yaw_gate_rads > 0.0:
                self.get_logger().info(
                    f"    yaw-rate gate ON: skip depth frames when |yaw| > "
                    f"{self.yaw_gate_rads} rad/s (odom {self.yaw_gate_odom_topic}; "
                    f"stale >1s = integrate)")
            if self.trans_gate_m > 0.0:
                self.get_logger().info(
                    f"    translation gate ON: skip depth frames until robot moves "
                    f"{self.trans_gate_m} m (XY, odom {self.yaw_gate_odom_topic}); "
                    f"force-integrate every {self.trans_gate_max_skip_s}s")
        if self.cm_free_if_known_floor:
            self.get_logger().info(
                "  costmap KNOWN-FLOOR-IMPLIES-FREE ON: a column with a known support height and "
                "no observed obstacle in its band publishes FREE instead of UNKNOWN "
                "(observed-occupied still wins)")
        if self.cm_h_max_k > 0:
            self.get_logger().info(
                f"  costmap CREST GUARD ON: support height MAX-filled and hole-FILLED over a "
                f"{2 * self.cm_h_max_k + 1}^2 window (cm_h_max_k={self.cm_h_max_k}, "
                f"step gate {self.cm_h_max_step} m); steep-crest columns keep the "
                f"floor-relative band instead of dropping to the body band")
        if self.lidar_z_min_rel_floor != 0.0:
            self.get_logger().info(
                f"  lidar SURFACE-RELATIVE FLOOR GATE ON: drop lidar points below the mapped "
                f"support surface{self.lidar_z_min_rel_floor:+g} m (sub-ground grazing artifacts)")
        if self.lidar_z_min_rel_body != 0.0:
            self.get_logger().info(
                f"  lidar Z-SPLIT ON: drop lidar points below body_z{self.lidar_z_min_rel_body:+g} m "
                f"(map frame, body TF {self.fr_base_frame}); cameras own the floor band, lidar keeps walls")
        if self.mesh_export_path:
            self.get_logger().info(
                f"  mesh export ON: {self.mesh_export_path} every "
                f"{self.mesh_export_period:.1f}s mode={self.mesh_export_mode} "
                f"spawnfill={self.mesh_spawnfill_enable} (atomic binary PLY)")

    # ---- ingest ----------------------------------------------------------
    def _on_cloud(self, msg):
        self.q.append((time.monotonic(), msg))
        while len(self.q) > self.max_queue:
            self.q.popleft()

    def _on_depth(self, msg, idx):
        self.dq.append((time.monotonic(), msg, idx))
        while len(self.dq) > self.max_queue:
            self.dq.popleft()

    def _on_yaw_odom(self, msg):
        """Cache latest |yaw rate| + XY position for the depth-camera integration gates."""
        self._yaw_abs = abs(float(msg.twist.twist.angular.z))
        self._yaw_mono = time.monotonic()
        p = msg.pose.pose.position
        self._odom_xy = (float(p.x), float(p.y))

    def _yaw_gated(self, now):
        """True => skip this depth-camera frame (robot yawing faster than the gate).
        A stale yaw sample (>1 s old) is treated as SAFE-TO-INTEGRATE so an odom
        hiccup never freezes mapping (warn, throttled). Gate off (<=0) => never skip."""
        if self.yaw_gate_rads <= 0.0:
            return False
        if self._yaw_mono is None or (now - self._yaw_mono) > 1.0:
            self.get_logger().warn(
                "yaw-gate: no fresh odom yaw (>1s stale) -> integrating depth ungated",
                throttle_duration_sec=5.0)
            return False
        return self._yaw_abs > self.yaw_gate_rads

    def _trans_gated(self, now, cam_key):
        """True => skip this depth-camera frame: THIS camera's viewpoint has translated
        < trans_gate_m (XY, same odom source as the yaw gate) since ITS last INTEGRATED
        frame (per-camera baseline — a global one starves all but the first-arriving cam).
        Force a frame every trans_gate_max_skip_s per camera (parked robot never goes
        fully blind). Stale/absent odom XY (>1s) => SAFE-TO-INTEGRATE. Off (<=0) => never."""
        if self.trans_gate_m <= 0.0:
            return False
        last_mono = self._last_integ_mono.get(cam_key)
        # backstop: never blind for longer than max_skip (dynamic obstacles must appear)
        if last_mono is not None and (now - last_mono) >= self.trans_gate_max_skip_s:
            return False
        if self._yaw_mono is None or (now - self._yaw_mono) > 1.0:
            return False                     # no fresh odom -> integrate (never freeze)
        last_xy = self._last_integ_xy.get(cam_key)
        if self._odom_xy is None or last_xy is None:
            return False                     # no baseline yet -> integrate (seeds it)
        dx = self._odom_xy[0] - last_xy[0]
        dy = self._odom_xy[1] - last_xy[1]
        return (dx * dx + dy * dy) < (self.trans_gate_m * self.trans_gate_m)

    def _lidar_z_split(self, P, T, stamp):
        """Drop lidar points below (robot body z + lidar_z_min_rel_body) in the map frame,
        so the depth cameras own the floor band (velodyne erases/doubles the floor at grazing
        incidence) while the lidar keeps walls/structure + range. Body z from TF
        (fr_base_frame); TF miss => integrate unfiltered (never blind). Returns sensor-frame
        P (unchanged for _range_img), filtered by each point's map-frame z."""
        Tb = self._pose(self.fr_base_frame, stamp)
        if Tb is None:
            self.get_logger().warn(
                "lidar z-split: no body TF -> integrating lidar cloud unfiltered",
                throttle_duration_sec=5.0)
            return P
        z_thresh = float(Tb[2, 3]) + self.lidar_z_min_rel_body
        world_z = P @ T[2, :3] + T[2, 3]     # map-frame z of each sensor-frame point
        keep = world_z >= z_thresh
        self._lidar_zsplit_kept += int(keep.sum())
        self._lidar_zsplit_total += len(P)
        return P[keep]

    def _lidar_floor_gate(self, P, T):
        """Drop lidar returns that fall BELOW the already-mapped ground under them.

        Surface-relative counterpart of _lidar_z_split. The support surface (fr_res grid,
        refreshed on the frontier timer) gives H(x,y) per column; a return whose map-frame z is
        below H + lidar_z_min_rel_floor is a grazing-incidence artifact, not structure. Columns
        with no support surface yet are untouched, so the lidar still reaches unexplored space.
        No support grid at all (first seconds) => pass everything through."""
        if self.support_surface_grid is None:
            return P
        sf_x, sf_y, sf_z, sf_has = self.support_surface_grid
        wx = P @ T[0, :3] + T[0, 3]
        wy = P @ T[1, :3] + T[1, 3]
        wz = P @ T[2, :3] + T[2, 3]
        h, known = support_height_at_points(sf_x, sf_y, sf_z, sf_has, wx, wy,
                                            max(self.fr_res, self.vox))
        drop = known & (wz < (h + self.lidar_z_min_rel_floor))
        self._lidar_floorgate_dropped += int(drop.sum())
        return P[~drop]

    def _on_caminfo(self, msg, idx):
        cam = self.depth_cams[idx]
        if cam['sensor'] is not None:
            return                                   # build once (intrinsics are static)
        cam['fx'], cam['fy'] = float(msg.k[0]), float(msg.k[4])
        cam['cx'], cam['cy'] = float(msg.k[2]), float(msg.k[5])
        cam['sensor'] = Sensor.from_camera(fu=cam['fx'], fv=cam['fy'], cu=cam['cx'], cv=cam['cy'],
                                           width=int(msg.width), height=int(msg.height))
        self.get_logger().info(
            f"  depth cam[{idx}] sensor built: {msg.width}x{msg.height} "
            f"fx={cam['fx']:.1f} fy={cam['fy']:.1f} cx={cam['cx']:.1f} cy={cam['cy']:.1f} ({cam['topic']})")

    def _denoise_depth(self, d):
        """Remove STRUCTURED stereo artifacts (nvblox's TSDF averaging handles zero-mean jitter).
        In-place friendly; 0.0 = invalid throughout. Border pixels use wrap-around neighbours
        (np.roll) — negligible effect at the image edge."""
        # 1) flying-pixel / discontinuity cull: a valid pixel that jumps > edge_max_jump vs any
        #    valid 4-neighbour is on a depth edge (where stereo flyers live) -> drop it.
        if self.depth_edge_max_jump > 0.0:
            valid = d > 0
            drop = np.zeros_like(valid)
            for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
                nb = np.roll(d, sh, axis=ax)
                nbv = np.roll(valid, sh, axis=ax)
                drop |= valid & nbv & (np.abs(d - nb) > self.depth_edge_max_jump)
            d[drop] = 0.0
        # 2) speckle cull: valid pixel with < min_valid_neighbors valid 8-neighbours -> isolated.
        if self.depth_min_valid_neighbors > 0:
            valid = (d > 0)
            vi = valid.astype(np.float32)
            cnt = (np.roll(vi, 1, 0) + np.roll(vi, -1, 0) + np.roll(vi, 1, 1) + np.roll(vi, -1, 1)
                   + np.roll(np.roll(vi, 1, 0), 1, 1) + np.roll(np.roll(vi, 1, 0), -1, 1)
                   + np.roll(np.roll(vi, -1, 0), 1, 1) + np.roll(np.roll(vi, -1, 0), -1, 1))
            d[valid & (cnt < self.depth_min_valid_neighbors)] = 0.0
        # 3) optional edge-preserving bilateral (valid-aware: normalise by a filtered validity mask
        #    so invalid 0s don't bleed into real depth).
        if self.depth_bilateral_sigma > 0.0:
            import cv2
            m = (d > 0).astype(np.float32)
            num = cv2.bilateralFilter(d, 5, self.depth_bilateral_sigma, 5.0)
            den = cv2.bilateralFilter(m, 5, self.depth_bilateral_sigma, 5.0)
            out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
            out[d <= 0] = 0.0
            d = out
        return d

    def _depth_to_m(self, msg, T, cam):
        """Depth Image -> (H,W) float32 metres: range-clamp -> denoise -> world-frame
        ceiling-crop. Invalid/removed pixels are 0.0 (nvblox skips depth <= 0)."""
        H, W = int(msg.height), int(msg.width)
        try:
            if msg.encoding == '32FC1':
                raw = np.frombuffer(bytes(msg.data), dtype=np.float32)
                if msg.is_bigendian:
                    raw = raw.byteswap()
                d = raw.reshape(H, W).astype(np.float32, copy=True)
                d[~np.isfinite(d) | (d < 0.0)] = 0.0
            else:
                raw = np.frombuffer(bytes(msg.data), dtype=np.uint16)
                if msg.is_bigendian:
                    raw = raw.byteswap()
                d = raw.reshape(H, W).astype(np.float32) * self.depth_scale
        except Exception as e:
            self.get_logger().warn(f"depth parse failed: {e}")
            return None
        d[(d < self.depth_cam_min) | (d > self.depth_cam_max)] = 0.0
        d = self._denoise_depth(d)
        if self.depth_cam_crop_ceiling and cam['fx']:
            vs, us = np.nonzero(d > 0)
            if len(vs):
                z = d[vs, us].astype(np.float64)
                x = (us.astype(np.float64) - cam['cx']) / cam['fx'] * z
                y = (vs.astype(np.float64) - cam['cy']) / cam['fy'] * z
                Pw = np.stack([x, y, z], 1) @ T[:3, :3].T + T[:3, 3]   # camera-optical -> world
                hi = Pw[:, 2] > (float(T[2, 3]) + self.max_height)     # above (camera height + maxH)
                d[vs[hi], us[hi]] = 0.0
        return d if np.any(d > 0) else None

    def _range_img(self, P):
        r = np.linalg.norm(P, axis=1)
        m = np.isfinite(r) & (r >= self.MINR)   # drop inf "no-return" points + any NaN
        m &= (P[:, 2] <= self.max_height)        # CEILING CROP: drop returns too high above the sensor
        P, r = P[m], r[m]
        if len(r) == 0:
            return None
        polar = np.arccos(np.clip(P[:, 2] / r, -1, 1))
        az = np.arctan2(P[:, 1], P[:, 0])
        vf = (polar - self.start_polar) / self.rppe
        uf = (az - self.start_az) / self.rppa
        uf[uf >= self.NA] -= self.NA
        v = np.floor(vf).astype(np.int64)
        u = np.floor(uf).astype(np.int64)
        ok = (v >= 0) & (v < self.NE) & (u >= 0) & (u < self.NA)
        img = np.full(self.NE * self.NA, np.inf, dtype=np.float32)
        np.minimum.at(img, v[ok] * self.NA + u[ok], r[ok].astype(np.float32))
        img[~np.isfinite(img)] = 0.0
        return img.reshape(self.NE, self.NA)

    def _pose(self, frame, stamp):
        """T_world_sensor (4x4) from TF, or None if not yet available."""
        if not self.tf_buf.can_transform(self.target_frame, frame, stamp):
            return None
        tf = self.tf_buf.lookup_transform(self.target_frame, frame, stamp)
        t = tf.transform.translation
        q = tf.transform.rotation
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = quat_to_R(q.x, q.y, q.z, q.w)
        T[:3, 3] = [t.x, t.y, t.z]
        return T

    def _drain(self):
        now = time.monotonic()
        while self.q:
            arr, msg = self.q[0]
            if now - arr > self.max_age:        # too stale, give up on it
                self.q.popleft()
                continue
            frame = msg.header.frame_id.lstrip('/')
            stamp = rclpy.time.Time.from_msg(msg.header.stamp)
            T = self._pose(frame, stamp)
            if T is None:
                break                            # wait for TF; keep order
            self.q.popleft()
            if (msg.header.stamp.sec, msg.header.stamp.nanosec) == self.last_stamp:
                continue                         # dedup duplicate publishers
            self.last_stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
            try:
                arrp = pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
                P = np.stack([arrp['x'], arrp['y'], arrp['z']], axis=-1).astype(np.float64)
            except Exception as e:
                self.get_logger().warn(f"cloud parse failed: {e}")
                continue
            if self.lidar_z_min_rel_body != 0.0:   # structure-only lidar: cams own the floor
                P = self._lidar_z_split(P, T, stamp)
                if len(P) == 0:
                    continue
            if self.lidar_z_min_rel_floor != 0.0:  # surface-relative: drop sub-ground returns
                P = self._lidar_floor_gate(P, T)
                if len(P) == 0:
                    continue
            img = self._range_img(P)
            if img is None:
                continue
            self.mapper.add_depth_frame(torch.from_numpy(img).cuda(),
                                        torch.from_numpy(T.astype(np.float32)), self.sensor)
            self.n_integrated += 1
            self.dirty = True
        # ---- depth camera queue (all cams fused into the SAME TSDF as the lidar) ----
        if self.depth_cams:
            self._drain_depth(now)

    def _drain_depth(self, now):
        while self.dq:
            arr, msg, idx = self.dq[0]
            if now - arr > self.max_age:             # too stale, drop
                self.dq.popleft()
                continue
            cam = self.depth_cams[idx]
            if cam['sensor'] is None:
                self.dq.popleft()                    # CameraInfo not in yet -> drop this early frame
                continue
            frame = msg.header.frame_id.lstrip('/')
            stamp = rclpy.time.Time.from_msg(msg.header.stamp)
            T = self._pose(frame, stamp)
            if T is None:
                break                                # wait for TF; keep order
            self.dq.popleft()
            if self._yaw_gated(now):          # robot yawing too fast -> skip (cameras only)
                self.n_yaw_gated += 1
                continue
            if self._trans_gated(now, cam['topic']):  # this cam dwelling (no parallax) -> skip
                self.n_trans_gated += 1
                continue
            d = self._depth_to_m(msg, T, cam)
            if d is None:
                continue
            self.mapper.add_depth_frame(torch.from_numpy(d).cuda(),
                                        torch.from_numpy(T.astype(np.float32)), cam['sensor'])
            self.n_cam += 1
            self.n_integrated += 1
            self.dirty = True
            if self.trans_gate_m > 0.0:       # record THIS camera's baseline pose/time
                self._last_integ_mono[cam['topic']] = now
                if self._odom_xy is not None:
                    self._last_integ_xy[cam['topic']] = self._odom_xy

    # ---- outputs ---------------------------------------------------------
    def _stamp(self):
        return self.get_clock().now().to_msg()

    def _publish_mesh(self):
        if not self.dirty or self.n_integrated == 0:
            return
        self.dirty = False
        self.mapper.update_color_mesh()
        mesh = self.mapper.get_color_mesh().to_open3d()
        V = np.asarray(mesh.vertices)
        Tr = np.asarray(mesh.triangles)
        if len(V) == 0:
            return
        now = time.monotonic()
        if (self.mesh_export_path and
                now - self.last_mesh_export >= self.mesh_export_period):
            if self.mesh_export_mode == 'support_surface':
                self._queue_support_surface_export(now)
            else:
                self._export_mesh(mesh, len(V), len(Tr), now)
        hdr_stamp = self._stamp()
        # 1) light vertex cloud (always)
        rgb = height_rgb(V[:, 2])
        data = np.column_stack([V.astype(np.float32), rgb]).astype(np.float32)
        msg = pc2.create_cloud(self._mk_header(hdr_stamp), XYZRGB_FIELDS, data)
        self.pub_mesh_cloud.publish(msg)
        # 2) triangle-list marker (guarded — heavy for big maps)
        if 0 < len(Tr) <= self.max_marker_tris:
            self._publish_marker(V, Tr, rgb, hdr_stamp)
        self.get_logger().info(
            f"mesh: {len(V)} verts {len(Tr)} tris from {self.n_integrated} frames"
            + (f" ({self.n_cam} cam)" if self.depth_cams else "")
            + (f", yaw-gated {self.n_yaw_gated} frames" if self.yaw_gate_rads > 0.0 else "")
            + (f", trans-gated {self.n_trans_gated} frames" if self.trans_gate_m > 0.0 else "")
            + (f", lidar z-split kept {self._lidar_zsplit_kept}/{self._lidar_zsplit_total} pts"
               if self.lidar_z_min_rel_body != 0.0 and self._lidar_zsplit_total > 0 else "")
            + (f", lidar floor-gate dropped {self._lidar_floorgate_dropped} sub-ground pts"
               if self.lidar_z_min_rel_floor != 0.0 else ""),
            throttle_duration_sec=5.0)

    def _export_mesh(self, mesh, vertices, triangles, now):
        """Atomically rewrite a PLY snapshot for mesh_map's Assimp loader."""
        import open3d as o3d

        target = os.path.abspath(os.path.expanduser(self.mesh_export_path))
        directory = os.path.dirname(target)
        os.makedirs(directory, exist_ok=True)
        temporary = target[:-4] + '.tmp.ply'
        self.last_mesh_export = now
        try:
            ok = o3d.io.write_triangle_mesh(
                temporary, mesh, write_ascii=False, compressed=False,
                write_vertex_normals=False, write_vertex_colors=False,
                write_triangle_uvs=False, print_progress=False)
            if not ok:
                raise RuntimeError("Open3D returned false")
            os.replace(temporary, target)
            self.get_logger().info(
                f"mesh export: {target} ({vertices} verts, {triangles} tris)")
        except Exception as exc:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            self.get_logger().error(f"mesh export failed: {exc}")

    def _queue_support_surface_export(self, now):
        """Submit at most one support-grid export without blocking ROS callbacks."""
        if (self.support_export_executor is None or
                now - self.last_mesh_export < self.mesh_export_period):
            return
        self._poll_support_surface_export()
        if self.support_export_future is not None:
            return
        if self.support_surface_grid is None:
            self.get_logger().warn(
                "support-surface mesh export waiting for support grid",
                throttle_duration_sec=5.0)
            return

        snapshot = tuple(np.array(value, copy=True)
                         for value in self.support_surface_grid)
        spawnfill = None
        if self.mesh_spawnfill_enable:
            if self.support_surface_robot_xyz is None:
                self.get_logger().warn(
                    "support-surface spawnfill waiting for base pose",
                    throttle_duration_sec=5.0)
                return
            spawnfill = (
                tuple(self.support_surface_robot_xyz), self.mesh_spawnfill_radius,
                self.mesh_spawnfill_stand_height,
                self.mesh_spawnfill_rim_max_delta,
                self.mesh_spawnfill_feather_width)
        target = os.path.abspath(os.path.expanduser(self.mesh_export_path))
        self.last_mesh_export = now
        self.support_export_future = self.support_export_executor.submit(
            export_support_surface_snapshot, snapshot, self.sf_step_max, target,
            spawnfill)

    def _poll_support_surface_export(self):
        future = self.support_export_future
        if future is None or not future.done():
            return
        self.support_export_future = None
        try:
            ok, target, vertices, triangles, elapsed, stats = future.result()
        except Exception as exc:
            self.get_logger().error(f"support-surface mesh export failed: {exc}")
            return
        if not ok:
            self.get_logger().warn(
                f"support-surface mesh has {vertices} vertices but no triangles",
                throttle_duration_sec=5.0)
            return
        self.get_logger().info(
            f"mesh export: {target} ({vertices} verts, {triangles} tris, "
            f"{elapsed:.3f}s background)"
            + (f" spawnfill={stats['filled']} filled/{stats['adjusted']} adjusted "
               f"z={stats['fill_z']:.3f} source={stats['height_source']}"
               if stats is not None else ""))

    def _publish_marker(self, V, Tr, rgb, stamp):
        from std_msgs.msg import ColorRGBA
        from geometry_msgs.msg import Point
        cols = cm.turbo(np.clip((V[:, 2] - np.percentile(V[:, 2], 2)) /
                                (np.percentile(V[:, 2], 98) - np.percentile(V[:, 2], 2) + 1e-9), 0, 1))
        m = Marker()
        m.header = self._mk_header(stamp)
        m.ns = 'nvblox_mesh'
        m.id = 0
        m.type = Marker.TRIANGLE_LIST
        m.action = Marker.ADD
        m.scale.x = m.scale.y = m.scale.z = 1.0
        m.pose.orientation.w = 1.0
        flat = Tr.reshape(-1)
        m.points = [Point(x=float(V[i, 0]), y=float(V[i, 1]), z=float(V[i, 2])) for i in flat]
        m.colors = [ColorRGBA(r=float(cols[i, 0]), g=float(cols[i, 1]), b=float(cols[i, 2]), a=1.0) for i in flat]
        self.pub_mesh.publish(m)

    def _publish_esdf(self):
        if self.n_integrated == 0:
            return
        self.mapper.update_esdf()
        from nvblox_torch.mapper import QueryType
        from nvblox_torch.constants import constants
        layer = self.mapper.tsdf_layer_view()
        mn, mx = layer.get_block_limits()
        bdim = layer.block_dim_in_voxels
        amin = (mn * bdim).tolist()
        amax = ((mx + 1) * bdim).tolist()
        xs = torch.arange(int(amin[0]), int(amax[0]) + 1)
        ys = torch.arange(int(amin[1]), int(amax[1]) + 1)
        zs = torch.arange(int(amin[2]), int(amax[2]) + 1)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')
        grid = (torch.stack([gx, gy, gz], dim=-1).float() + 0.5) * self.vox
        sdf = self.mapper.query_differentiable_layer(
            QueryType.ESDF, grid.reshape(-1, 3).cuda()).reshape(grid.shape[:-1]).detach().cpu()
        gridc = grid.cpu()
        valid = (sdf != constants.esdf_unknown_distance()).numpy()
        pts = gridc.numpy().reshape(-1, 3)
        sv = sdf.numpy().reshape(-1)
        mvalid = valid.reshape(-1) & (sv >= 0)
        pts, sv = pts[mvalid], sv[mvalid]
        if len(pts) == 0:
            return
        rgb = dist_rgb(sv, vmax=2.0)
        data = np.column_stack([pts.astype(np.float32), rgb]).astype(np.float32)
        self.pub_esdf.publish(pc2.create_cloud(self._mk_header(self._stamp()), XYZRGB_FIELDS, data))

    def _publish_costmap(self):
        """2D nav_msgs/OccupancyGrid for nav2's global static_layer, from an ESDF z-slice.
        For each (x,y) column we query the ESDF over a robot-height band [cm_zlo,cm_zhi] and reduce:
          occupied (100) if min dist over the band <= obstacle_thresh (a surface passes through),
          free (0) if the column was observed but clear, unknown (-1) if never observed.
        The floor (z~0) is excluded by starting the band above it, so only walls/obstacles mark."""
        if self.cm_floor_relative:
            return self._publish_costmap_floor_relative()   # v2: local-floor-anchored band
        if self.n_integrated == 0:
            return
        self.mapper.update_esdf()
        from nvblox_torch.mapper import QueryType
        from nvblox_torch.constants import constants
        layer = self.mapper.tsdf_layer_view()
        mn, mx = layer.get_block_limits()
        bdim = layer.block_dim_in_voxels
        amin = (mn * bdim).tolist()
        amax = ((mx + 1) * bdim).tolist()
        x0, y0 = amin[0] * self.vox, amin[1] * self.vox
        x1, y1 = (amax[0] + 1) * self.vox, (amax[1] + 1) * self.vox
        nx = max(1, int(round((x1 - x0) / self.map_res)))
        ny = max(1, int(round((y1 - y0) / self.map_res)))
        zlo, zhi = self.cm_zlo, self.cm_zhi
        if self.cm_body_relative:
            try:
                tf = self.tf_buf.lookup_transform(
                    self.target_frame, self.fr_base_frame, rclpy.time.Time())
                body_z = tf.transform.translation.z
                zlo = body_z + self.cm_body_zlo
                zhi = body_z + self.cm_body_zhi
            except tf2_ros.TransformException:
                self.get_logger().warn(
                    f"costmap body-relative slice missing TF "
                    f"{self.target_frame}<-{self.fr_base_frame}; using fixed z slice",
                    throttle_duration_sec=5.0)
        zs = torch.arange(zlo, zhi + 1e-6, self.vox)
        if nx * ny * max(1, zs.numel()) > self.cm_max_cells:
            self.get_logger().warn(
                f"costmap query {nx}x{ny}x{zs.numel()} exceeds cm_max_cells; skipping",
                throttle_duration_sec=10.0)
            return
        dev = 'cuda'
        xs = x0 + (torch.arange(nx, device=dev) + 0.5) * self.map_res
        ys = y0 + (torch.arange(ny, device=dev) + 0.5) * self.map_res
        zs = zs.to(dev)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')   # (nx,ny,nz)
        pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
        sdf = self.mapper.query_differentiable_layer(QueryType.ESDF, pts).reshape(nx, ny, zs.numel()).detach()
        valid = sdf != constants.esdf_unknown_distance()
        observed = valid.any(dim=2)                              # (nx,ny) seen at any height
        sdf_v = torch.where(valid, sdf, torch.full_like(sdf, 1e6))
        dmin = sdf_v.min(dim=2).values                           # nearest surface in the band
        occ = observed & (dmin <= self.obstacle_thresh)
        grid = torch.full((nx, ny), -1, dtype=torch.int8, device=dev)
        grid[observed] = 0
        grid[occ] = 100
        data = grid.t().reshape(-1).cpu().numpy()                # row-major: data[y*nx + x]
        g = OccupancyGrid()
        g.header.stamp = self._stamp()
        g.header.frame_id = self.map_frame
        g.info.resolution = float(self.map_res)
        g.info.width = int(nx)
        g.info.height = int(ny)
        g.info.origin.position.x = float(x0)
        g.info.origin.position.y = float(y0)
        g.info.origin.orientation.w = 1.0
        g.data = data.astype(np.int8).tolist()
        self.pub_map.publish(g)
        self.get_logger().info(
            f"map: {nx}x{ny}@{self.map_res}m  occ={int(occ.sum())} free={int((grid==0).sum())}",
            throttle_duration_sec=5.0)

    def _publish_costmap_floor_relative(self):
        """Floor-relative variant of _publish_costmap (cm_floor_relative=True).

        Marks a column occupied iff solid/near-surface ESDF content sits in
        [H(x,y)+cm_floor_zlo, H(x,y)+cm_floor_zhi], where H is that column's OWN support-
        surface height. Because the floor and the obstacles standing on it are written in the
        same odometry drift epoch, their relative height is drift-immune -- old-drift floor
        sheets never enter the band -- and Spot's standing(0.68 m)-vs-walking body height stops
        moving the band. H comes from the support-surface grid sf_compute already produces every
        frontier tick (fr_res, ~1 Hz -> fresher than this 2 s costmap tick), resampled nearest-
        neighbour onto the finer costmap grid. Columns with NO known support height (support grid
        absent, or unexplored fringe beyond it) FALL BACK to the body-relative band for that
        column -- the best anchor available there -- so edges still get obstacle marking. The
        band-decision math lives in module-level floor_relative_costmap_grid() (pure NumPy, unit-
        tested)."""
        if self.n_integrated == 0:
            return
        self.mapper.update_esdf()
        from nvblox_torch.mapper import QueryType
        from nvblox_torch.constants import constants
        layer = self.mapper.tsdf_layer_view()
        mn, mx = layer.get_block_limits()
        bdim = layer.block_dim_in_voxels
        amin = (mn * bdim).tolist()
        amax = ((mx + 1) * bdim).tolist()
        x0, y0 = amin[0] * self.vox, amin[1] * self.vox
        x1, y1 = (amax[0] + 1) * self.vox, (amax[1] + 1) * self.vox
        nx = max(1, int(round((x1 - x0) / self.map_res)))
        ny = max(1, int(round((y1 - y0) / self.map_res)))
        # ---- fallback body-relative band, used where the local floor H is unknown ----------
        fb_lo, fb_hi = self.cm_zlo, self.cm_zhi
        try:
            tf = self.tf_buf.lookup_transform(
                self.target_frame, self.fr_base_frame, rclpy.time.Time())
            body_z = tf.transform.translation.z
            fb_lo = body_z + self.cm_body_zlo
            fb_hi = body_z + self.cm_body_zhi
        except tf2_ros.TransformException:
            self.get_logger().warn(
                f"costmap floor-relative fallback TF missing "
                f"{self.target_frame}<-{self.fr_base_frame}; unknown-floor columns use fixed z slice",
                throttle_duration_sec=5.0)
        # ---- per-column band bottom/top: floor-anchored where H known, else fallback --------
        xs_np = x0 + (np.arange(nx) + 0.5) * self.map_res
        ys_np = y0 + (np.arange(ny) + 0.5) * self.map_res
        base_z = np.full((nx, ny), fb_lo, dtype=np.float32)
        top_z = np.full((nx, ny), fb_hi, dtype=np.float32)
        known = np.zeros((nx, ny), dtype=bool)
        if self.support_surface_grid is not None:
            sf_x, sf_y, sf_z, sf_has = self.support_surface_grid
            if self.cm_h_median_k > 0:
                sf_z = median_filter_support_height(sf_z, sf_has, self.cm_h_median_k)
            if self.cm_h_max_k > 0:
                sf_z, sf_has = max_fill_support_height(
                    sf_z, sf_has, self.cm_h_max_k, step_max=self.cm_h_max_step)
            H, known = nn_resample_support_height(
                sf_x, sf_y, sf_z, sf_has, xs_np, ys_np, tol=max(self.fr_res, self.vox))
            base_z[known] = H[known] + self.cm_floor_zlo
            top_z[known] = H[known] + self.cm_floor_zhi
        # ---- shared relative z offsets (count is independent of per-column floor height) ----
        band_w = max(self.cm_floor_zhi - self.cm_floor_zlo,
                     self.cm_body_zhi - self.cm_body_zlo,
                     self.cm_zhi - self.cm_zlo, self.vox)
        n_off = max(1, int(round(band_w / self.vox)) + 1)
        if nx * ny * n_off > self.cm_max_cells:
            self.get_logger().warn(
                f"floor-relative costmap query {nx}x{ny}x{n_off} exceeds cm_max_cells; skipping",
                throttle_duration_sec=10.0)
            return
        dev = 'cuda'
        z_off = torch.arange(n_off, device=dev).float() * self.vox
        base_t = torch.from_numpy(base_z).to(dev)
        xs_t = torch.from_numpy(xs_np.astype(np.float32)).to(dev)
        ys_t = torch.from_numpy(ys_np.astype(np.float32)).to(dev)
        gx = xs_t.view(nx, 1, 1).expand(nx, ny, n_off)
        gy = ys_t.view(1, ny, 1).expand(nx, ny, n_off)
        gz = base_t.view(nx, ny, 1) + z_off.view(1, 1, n_off)       # per-column floor-anchored z
        pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
        sdf = self.mapper.query_differentiable_layer(
            QueryType.ESDF, pts).reshape(nx, ny, n_off).detach()
        valid = (sdf != constants.esdf_unknown_distance())
        grid_np = floor_relative_costmap_grid(
            sdf.cpu().numpy(), valid.cpu().numpy(), base_z, top_z,
            z_off.cpu().numpy(), self.obstacle_thresh,
            known_floor=known, free_if_known_floor=self.cm_free_if_known_floor)
        grid_np = remove_small_occ_clusters(grid_np, self.cm_despeckle_max_cluster)
        data = grid_np.T.reshape(-1)                                # row-major: data[y*nx + x]
        g = OccupancyGrid()
        g.header.stamp = self._stamp()
        g.header.frame_id = self.map_frame
        g.info.resolution = float(self.map_res)
        g.info.width = int(nx)
        g.info.height = int(ny)
        g.info.origin.position.x = float(x0)
        g.info.origin.position.y = float(y0)
        g.info.origin.orientation.w = 1.0
        g.data = data.astype(np.int8).tolist()
        self.pub_map.publish(g)
        self.get_logger().info(
            f"map(floor-rel): {nx}x{ny}@{self.map_res}m  occ={int((grid_np == 100).sum())} "
            f"free={int((grid_np == 0).sum())} known-floor={int(known.sum())}/{nx * ny}",
            throttle_duration_sec=5.0)

    def _cc_label_torch(self, occ):
        """Pure-torch fallback 26-connectivity labelling (used only if scipy is absent).
        Seeds each occupied voxel with a unique id, then propagates the per-neighbourhood max
        id via 3x3x3 max-pool restricted to occupied cells until the id field is stable. Equal
        ids => same component. Monotonic (ids only grow), so a stable sum => converged."""
        dev = occ.device
        idx = torch.arange(1, occ.numel() + 1, device=dev, dtype=torch.float32).reshape(occ.shape)
        x = torch.where(occ, idx, torch.zeros_like(idx))[None, None]     # (1,1,nx,ny,nz)
        occf = occ[None, None].float()
        prev = -1.0
        for _ in range(512):                                            # cap iterations (diameter-bounded)
            x = torch.nn.functional.max_pool3d(x, kernel_size=3, stride=1, padding=1) * occf
            s = float(x.sum())
            if s == prev:
                break
            prev = s
        return x[0, 0]                                                   # float label per voxel (0 = bg)

    def _despeckle_occupied(self, occupied, res):
        """Opt-in grid-level despeckle: 3D connected-component label the OCCUPIED grid
        (26-connectivity) and CLEAR every component with <= despeckle_max_cluster voxels.
        Rate-limited to once per despeckle_period_s; reuses the already-extracted `occupied`
        tensor (no new map query). Derived-product filter only (see param comment); returns the
        cleaned occupied tensor (same device/dtype). No-op when disabled or not yet due."""
        if self.despeckle_max_cluster <= 0:
            return occupied
        now = time.monotonic()
        if now - self._last_despeckle_mono < self.despeckle_period_s:
            return occupied
        self._last_despeckle_mono = now
        if not bool(occupied.any()):
            return occupied
        K = self.despeckle_max_cluster
        try:
            if _HAVE_SCIPY:
                occ_np = occupied.detach().cpu().numpy()
                structure = np.ones((3, 3, 3), dtype=np.uint8)          # full 26-connectivity
                labels, n = _sp_ndimage.label(occ_np, structure=structure)
                if n == 0:
                    return occupied
                sizes = np.bincount(labels.ravel())                     # sizes[0] = background
                small = np.nonzero((np.arange(sizes.size) > 0) & (sizes <= K))[0]
                if small.size == 0:
                    return occupied
                remove = torch.from_numpy(np.isin(labels, small)).to(occupied.device)
                m = int(small.size)
            else:
                lab = self._cc_label_torch(occupied)                    # float labels on-device
                vals, counts = torch.unique(lab, return_counts=True)
                keep_small = (vals > 0) & (counts <= K)
                small_vals = vals[keep_small]
                if small_vals.numel() == 0:
                    return occupied
                remove = torch.isin(lab, small_vals)
                m = int(small_vals.numel())
        except Exception as e:
            self.get_logger().warn(f"despeckle: skipped (labelling error: {e})",
                                   throttle_duration_sec=10.0)
            return occupied
        n_vox = int(remove.sum())
        if n_vox == 0:
            return occupied
        occupied = occupied & (~remove)
        self.get_logger().info(
            f"despeckle: cleared {n_vox} voxels in {m} clusters (<={K} vox)",
            throttle_duration_sec=max(1.0, self.despeckle_period_s))
        return occupied

    def _publish_frontiers(self):
        """3D frontier voxels for the true-3D explorer (nvblox_explorer.py).

        Queries the ESDF on an fr_res grid over the mapped XY AABB, but only across the
        navigable z-band (the full vertical AABB at voxel res is ~10 M cells -> too heavy;
        the gain/goal only care about reachable space). Classifies free / occupied / unknown,
        emits observed-FREE voxels (ESDF dist >= fr_clearance) that border UNKNOWN. Per-voxel
        gain = number of unknown 6-neighbours; only candidates inside [fr_zlo,fr_zhi] are
        published as goals (one extra fr_res layer is queried each side for neighbour context)."""
        if self.n_integrated == 0:
            return
        self.mapper.update_esdf()
        from nvblox_torch.mapper import QueryType
        from nvblox_torch.constants import constants
        layer = self.mapper.tsdf_layer_view()
        mn, mx = layer.get_block_limits()
        bdim = layer.block_dim_in_voxels
        amin = (mn * bdim).tolist()
        amax = ((mx + 1) * bdim).tolist()
        x0, y0 = amin[0] * self.vox, amin[1] * self.vox
        x1, y1 = (amax[0] + 1) * self.vox, (amax[1] + 1) * self.vox
        # robot body z in the map frame -> centre the always-on band on it (see fr_base_frame).
        rz = None
        try:
            tf = self.tf_buf.lookup_transform(self.target_frame, self.fr_base_frame, rclpy.time.Time())
            rz = float(tf.transform.translation.z)
        except Exception:
            rz = None
        if rz is not None:
            fixed_lo, fixed_hi = rz - self.fr_body_below, rz + self.fr_body_above
        else:
            fixed_lo, fixed_hi = self.fr_zlo, self.fr_zhi   # fallback: fixed map-z band
        if self.fr_floor_relative:
            zq0, zq1 = self.fr_zmin, self.fr_zmax          # tall window; band is per-column floor-relative
        else:
            zq0, zq1 = fixed_lo - self.fr_res, fixed_hi + self.fr_res   # fixed band + 1 ctx layer
        if rz is not None:                                  # ensure the robot-relative band is IN the window
            zq0 = min(zq0, fixed_lo - self.fr_res)
            zq1 = max(zq1, fixed_hi + self.fr_res)
        res = max(self.fr_res, self.vox)
        nx = max(1, int(round((x1 - x0) / res)))
        ny = max(1, int(round((y1 - y0) / res)))
        nz = max(1, int(round((zq1 - zq0) / res)))
        if nx * ny * nz > self.fr_max_cells:
            self.get_logger().warn(
                f"frontier query {nx}x{ny}x{nz} exceeds fr_max_cells; skipping "
                f"(raise fr_res or fr_max_cells)", throttle_duration_sec=10.0)
            return
        dev = 'cuda'
        xs = x0 + (torch.arange(nx, device=dev).float() + 0.5) * res
        ys = y0 + (torch.arange(ny, device=dev).float() + 0.5) * res
        zs = zq0 + (torch.arange(nz, device=dev).float() + 0.5) * res
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')
        grid = torch.stack([gx, gy, gz], dim=-1)                 # (nx,ny,nz,3)
        sdf = self.mapper.query_differentiable_layer(
            QueryType.ESDF, grid.reshape(-1, 3)).reshape(nx, ny, nz).detach()
        stamp = self._stamp()
        unknown = sdf == constants.esdf_unknown_distance()
        # occupied(cell) := observed AND within fr_surf_thresh of a surface. Shared definition:
        # reused below both for the floor-relative frontier band and the support-surface pass
        # (WGF work package A) -- do not recompute/redefine per consumer.
        occupied = (~unknown) & (sdf <= self.fr_surf_thresh)
        # grid-level despeckle (opt-in): strip tiny mid-air phantom clusters from the OCCUPIED
        # grid BEFORE any consumer (support surface, frontier band, occlusion cull) reads it.
        occupied = self._despeckle_occupied(occupied, res)
        if self.sf_enable:
            self._publish_support_surface(unknown, occupied, grid, res, nx, ny, nz, stamp)
        free = (~unknown) & (sdf >= self.fr_clearance)          # observed + safe standoff
        # unknown unknown-neighbour count via shifted adds (no python loop over voxels).
        # x/y (dims 0,1) = horizontal; z (dim 2) = vertical. With fr_horiz_only the z term is
        # skipped so the lidar's vertical blind cone above/below the robot stops making frontiers.
        # KNOWN-FLOOR SEAL (opt-in): air above already-mapped ground is a sensor-geometry
        # hole, not unexplored space -- drop it from BOTH the frontier test and the gain, so
        # the frontier layer agrees with the costmap's known-floor rule over dune crests.
        u_unknown = unknown
        if self.fr_seal_known_floor:
            seal_vox = max(1, int(round(self.fr_seal_depth / res)))
            seal_col = None
            if self.fr_seal_v2:
                # per-column gate: interiority OR local-max crest. Computed once per cycle from
                # the SAME despeckled `occupied` grid every other consumer reads.
                seal_col, sc_known, sc_int, sc_crest = seal_col_gate(
                    occupied, res, self.fr_seal_interior_radius,
                    max(self.fr_seal_relief_min, 1.5 * res),   # scale the floor with voxel size
                    self.fr_seal_rise_tol, self.fr_seal_relief_radius)
                self._fr_seal_cols = (int(sc_known.sum()), int(sc_int.sum()),
                                      int(sc_crest.sum()), int(seal_col.sum()))
            u_unknown = seal_known_floor_unknown(unknown, occupied, seal_vox, seal_col)
            self._fr_sealed = int(unknown.sum()) - int(u_unknown.sum())
        u = u_unknown.float()
        ucnt = torch.zeros_like(u)
        ucnt[:-1] += u[1:];  ucnt[1:] += u[:-1]                 # x neighbours
        ucnt[:, :-1] += u[:, 1:];  ucnt[:, 1:] += u[:, :-1]     # y neighbours
        if not self.fr_horiz_only:
            ucnt[:, :, :-1] += u[:, :, 1:];  ucnt[:, :, 1:] += u[:, :, :-1]   # z neighbours
        if self.fr_floor_relative:
            # UNION of two bands so we NEVER lose frontiers when the floor is unobserved:
            #  (1) fixed map-z band [fr_zlo,fr_zhi] -- needs NO floor observation. The VLP-16
            #      can't see the floor within ~2.5 m (lowest beam -15deg + min_range), so in a
            #      small/enclosed room the floor under the robot is never mapped; a
            #      floor-relative-ONLY band then goes EMPTY (the basement "0 frontiers" bug).
            #  (2) per-voxel floor-relative -- ADDS stair/multi-level frontiers wherever a tread
            #      IS observed fr_above_lo..fr_above_hi below a free voxel, so the band rides up
            #      each step. Shifted-OR over the floor-depth window. (occupied computed above.)
            lo_idx = max(1, int(round(self.fr_above_lo / res)))
            hi_idx = max(lo_idx, int(round(self.fr_above_hi / res)))
            band = (gz >= fixed_lo) & (gz <= fixed_hi)             # (1) always-on body-relative band
            for s in range(lo_idx, hi_idx + 1):
                band[:, :, s:] |= occupied[:, :, :-s]               # (2) observed floor-relative
        else:
            band = (gz >= fixed_lo) & (gz <= fixed_hi)
        frontier = free & (ucnt > 0) & band
        # ---- OCCLUSION CULL (opt-in): drop frontier voxels that no sensor pose can ever observe
        # -- unknown boundaries sitting directly under/inside solid matter. Uses ONLY the occupied
        # grid already computed above (z increases with the k index, so "above" = larger k). A
        # frontier voxel is culled if an OCCUPIED voxel lies within occl_above_m ABOVE it in its
        # column; with occl_side>0, also if occupied lies within occl_side voxels laterally in the
        # same z-slab. Shifted-OR over the window -- no python loop over voxels, no map queries.
        occl_note = ""
        if self.occl_cull:
            n_before = int(frontier.sum())
            above_idx = max(1, int(round(self.occl_above_m / res)))
            occ_block = torch.zeros_like(occupied)
            for s in range(1, above_idx + 1):
                occ_block[:, :, :-s] |= occupied[:, :, s:]     # occupied within s voxels ABOVE
            if self.occl_side > 0:
                for s in range(1, self.occl_side + 1):
                    occ_block[:-s] |= occupied[s:]             # -x lateral neighbour occupied
                    occ_block[s:] |= occupied[:-s]             # +x
                    occ_block[:, :-s] |= occupied[:, s:]       # -y
                    occ_block[:, s:] |= occupied[:, :-s]       # +y
            if self.occl_below_m > 0.0:
                # Rim-riders: junk frontier voxels HOVER a few cm over wall/box TOPS
                # (occupied just below), while legit band frontiers float >=~0.35 m
                # above the floor. Tight below-check kills rims, spares floor band.
                below_idx = max(1, int(round(self.occl_below_m / res)))
                for s in range(1, below_idx + 1):
                    occ_block[:, :, s:] |= occupied[:, :, :-s]  # occupied within s voxels BELOW
            frontier = frontier & (~occ_block)
            n_removed = n_before - int(frontier.sum())
            occl_note = (f" | occl-cull: removed {n_removed} frontier voxels "
                         f"(occupied within {self.occl_above_m:.2f}m above"
                         f"{f', {self.occl_side}vox side' if self.occl_side > 0 else ''}"
                         f"{f', {self.occl_below_m:.2f}m below' if self.occl_below_m > 0.0 else ''})")
        # ---- diagnostic funnel (throttled): the basement "0 frontiers" case is otherwise silent.
        # Distinguishes the failure modes: clearance starvation (few 'free', maxESDF < clearance in
        # a cramped space), band misalignment (free-borders-unknown exist but NONE fall in the band),
        # fully-enclosed (free is large but nothing borders unknown at body height).
        free_border = free & (ucnt > 0)
        osdf = sdf[~unknown]
        maxd = float(osdf.max()) if osdf.numel() else float('nan')
        fbz_desc = "-"
        if int(free_border.sum()) > 0:
            fbz = grid[..., 2][free_border]
            fbz_desc = f"{float(fbz.min()):.2f}/{float(fbz.median()):.2f}/{float(fbz.max()):.2f}"
        self.get_logger().info(
            f"fr funnel: rz={('%.2f' % rz) if rz is not None else 'NA'} band[{fixed_lo:.2f},{fixed_hi:.2f}] "
            f"grid {nx}x{ny}x{nz} obs={int((~unknown).sum())} unk={int(unknown.sum())} "
            f"| free(>={self.fr_clearance})={int(free.sum())} maxESDF={maxd:.2f} "
            f"| free&band={int((free & band).sum())} | free-borders-unk={int(free_border.sum())} "
            f"(z lo/med/hi={fbz_desc}) => emit={int(frontier.sum())}{occl_note}"
            f"{f' | known-floor seal: {self._fr_sealed} unknown voxels not counted' if self.fr_seal_known_floor else ''}"
            f"{f' | seal-v2 cols known={self._fr_seal_cols[0]} interior={self._fr_seal_cols[1]} crest={self._fr_seal_cols[2]} seal={self._fr_seal_cols[3]}' if (self.fr_seal_known_floor and self.fr_seal_v2) else ''}",
            throttle_duration_sec=5.0)
        sel = torch.nonzero(frontier, as_tuple=False)
        if sel.numel() == 0:
            # publish an EMPTY cloud so the explorer can latch "no reachable frontiers"
            self.pub_frontiers.publish(pc2.create_cloud(self._mk_header(stamp), XYZI_FIELDS,
                                                        np.zeros((0, 4), dtype=np.float32)))
            self.get_logger().info("frontiers: 0 (no reachable frontier voxels)",
                                   throttle_duration_sec=5.0)
            return
        fpts = grid[frontier]                                    # (M,3)
        gain = ucnt[frontier]                                    # (M,)
        data = np.column_stack([fpts.cpu().numpy().astype(np.float32),
                                gain.cpu().numpy().astype(np.float32)]).astype(np.float32)
        self.pub_frontiers.publish(pc2.create_cloud(self._mk_header(stamp), XYZI_FIELDS, data))
        self.get_logger().info(
            f"frontiers: {len(data)} voxels, gain sum {float(gain.sum()):.0f}",
            throttle_duration_sec=5.0)

    def _publish_support_surface(self, unknown, occupied, grid, res, nx, ny, nz, stamp):
        """Walkable Goal Filter, work package A: publish the per-column support surface.

        Reuses the unknown/occupied/grid tensors already sampled in `_publish_frontiers` for
        the SAME query grid (no re-query). All math lives in the module-level sf_compute()
        (AST-extractable by the synthetic sanity test, so the test always runs the REAL
        code); this wrapper only packs and publishes the cloud. See the WGF spec 'Shared
        interface contract' for the exact semantics."""
        has_surface, z2d, x2d, y2d, headroom, walk = sf_compute(
            unknown, occupied, grid, res, nz, self.sf_slope_max_deg, self.sf_step_max,
            self.sf_rough_max, self.sf_slope_stencil)

        self.support_surface_grid = tuple(
            value.detach().cpu().numpy()
            for value in (x2d, y2d, z2d, has_surface))
        if self.mesh_spawnfill_enable:
            try:
                tf = self.tf_buf.lookup_transform(
                    self.target_frame, self.mesh_spawnfill_base_frame,
                    rclpy.time.Time())
                translation = tf.transform.translation
                self.support_surface_robot_xyz = (
                    float(translation.x), float(translation.y),
                    float(translation.z))
            except Exception as exc:
                self.support_surface_robot_xyz = None
                self.get_logger().warn(
                    f"spawnfill TF unavailable {self.target_frame}<-"
                    f"{self.mesh_spawnfill_base_frame}: {type(exc).__name__}",
                    throttle_duration_sec=5.0)
        if self.support_export_executor is not None:
            self._queue_support_surface_export(time.monotonic())

        # ---- pack + publish (one point per valid column) ---------------------------------------
        mask = has_surface
        n_pts = int(mask.sum())
        if n_pts == 0:
            self.pub_support_surface.publish(pc2.create_cloud(self._mk_map_header(stamp), SF_FIELDS,
                                                                np.zeros((0, 5), dtype=np.float32)))
            return
        out = torch.stack([x2d[mask], y2d[mask], z2d[mask],
                            walk[mask].float(), headroom[mask]], dim=1)
        data = out.cpu().numpy().astype(np.float32)
        self.pub_support_surface.publish(pc2.create_cloud(self._mk_map_header(stamp), SF_FIELDS, data))
        self.get_logger().info(
            f"support surface: {n_pts} cells, walkable={int(walk.sum())}",
            throttle_duration_sec=5.0)

    def _mk_map_header(self, stamp):
        """Header for the support-surface cloud: frame `map` per the WGF interface contract
        (self.map_frame, same param _publish_costmap already labels its OccupancyGrid with;
        defaults to 'map' regardless of target_frame, which the mapper itself is integrated in)."""
        from std_msgs.msg import Header
        h = Header()
        h.stamp = stamp
        h.frame_id = self.map_frame
        return h

    def _mk_header(self, stamp):
        from std_msgs.msg import Header
        h = Header()
        h.stamp = stamp
        h.frame_id = self.target_frame
        return h


def main():
    rclpy.init()
    node = NvbloxLive()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
