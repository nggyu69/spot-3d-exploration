# dune_world_small — build & validation report

**Built:** 2026-08-17 · **WORLD_VERSION** 1 · **SEED** `20260863` · verdict **PASS** (13/13 host
geometry checks, all USD stage assertions).

Purpose: replace the 24×24 m `dune_world` test arena, where a 60-sim-min episode (~2.8 h wall)
was needed before explorer problems showed up, with a **14 × 10 m walled arena** that should
reach full coverage in roughly **10–15 sim-min** (~30–40 min wall at the 0.36× sim rate).
Area drops 576 m² → **140 m²**, a 4.1× reduction.

---

## 1. Files and md5s (host ≡ container, verified both sides)

| File | md5 | Size | Host path | Container path |
|---|---|---|---|---|
| `dune_world_small.py` | `bdcf3bea9511d2987fc1226635ad001e` | 41 KB | `~/Code/Projects/master_project/spot_isaac/dune_world_small.py` | `isaac-sim:/isaac-sim/dune_world_small.py` |
| `dune_world_small.usd` | `243f5a7ef59c510f4b771a788cc75a3b` | 1.54 MB | …`/spot_isaac/dune_world_small.usd` | `isaac-sim:/isaac-sim/dune_world_small.usd` |
| `dune_small_ztrue.npy` | `4a82f970b9241213938ba9268c3bc961` | 65 KB | …`/spot_isaac/dune_small_ztrue.npy` | `isaac-sim:/isaac-sim/dune_small_ztrue.npy` |
| `dune_small_ztrue.json` | `b9dc413362e2d8fc3c663494d6cc7a47` | 2.4 KB | …`/spot_isaac/dune_small_ztrue.json` | `isaac-sim:/isaac-sim/dune_small_ztrue.json` |

Archived validation output (host only):

| File | md5 |
|---|---|
| `dune_world_small_author.log` (in-container `./python.sh` run: plan + geometry report + USD validation) | `c2a7183298caf0ea30636b9ed632d1bc` |
| `dune_world_small_host_report.log` (host `--report` run) | `e5afd11d5fffccfe5ed519899c488464` |

The `.py` is host-canonical and was `docker cp`'d in; the `.usd` / `.npy` / `.json` were authored
**inside** the `isaac-sim` container by `./python.sh` (so `pxr` matches the runtime) and copied
back out. No container was created, removed or recreated; no existing file was modified.

**Determinism:** the PLAN block and the 49-line GEOMETRY REPORT are **byte-identical** between the
host run (CPython + numpy 2.4.6) and the container run (Isaac python + numpy 1.26.0). `diff`
reports no differences.

---

## 2. Design — what was kept, what changed

Inherited unchanged from `dune_world.py` (which was **not** modified):

* analytic height field; raised-cosine **compact-support** mounds `w(r)=0.5*(1+cos(πr))`, so each
  mound feathers to zero height *and* zero slope at its own border;
* **SOFT-MAX p-norm merge** (`SOFT_MAX_P = 4.0`) — never a sum;
* **ONE continuous triangle mesh** for the terrain top (C0/C1 by construction: a dune vertex *is*
  a flat-ground vertex, so no lip, no step, no z-fighting);
* slope-guard rebuild loop measured off the **authored triangles**;
* exact-triangle-mesh **static** colliders (`approximation="none"`), **no rigid bodies**;
* `SpawnMarker` prim convention (`spot_lidar_ros2.py` finds it by name and drops Spot 0.6 m above);
* flat floor top at **z = 0**, Z-up, metres; friction 1.0/1.0, restitution 0;
* same material/colour scheme (flat apron gray → sand gradient, green spawn disc) and the same
  sun rig (DistantLight, intensity 350, −62°/−128°).

Changed:

1. **Arena** 24×24 m → **14×10 m usable**.
2. **Layout**: the centre-plaza-with-radial-lanes design is gone. It is now a **flat rectangular
   pad on the west side** (spawn lives there) plus **one contiguous dune field** filling the rest.
   The lane system was **deleted outright**, not reduced — over a 14 m span the 4 m pad plus the
   0.9 m flat perimeter ring already provide the flat routes, and carved lanes would consume most
   of the remaining dune area.
3. **Dunes**: 7 (was dozens). Placement is now a **target count per amplitude band** instead of
   saturation dart-throwing, and every mound after the first must **chain** to an already-placed
   one (centre distance ≤ `CHAIN_MAX·(b_i+b_j)`, using the *short* semi-axis so support overlap is
   guaranteed in the worst direction) → a single connected massif, verified by flood fill.
4. **Walls on all 4 sides** replace the single-radius curb ring; same 0.40 m × 0.20 m static-box
   construction.
5. **Rectangular grid** (149 × 109 vertices) at a **0.10 m** pitch (was square 221² at 0.118 m).
   The slab hugs the walls — only 0.20 m of terrain beyond the outer wall face — **deliberately**:
   a wide apron behind a 0.40 m wall would be visible to the depth cameras over the top of it and
   would seed frontiers in territory the robot can never reach.

**Seed choice.** `SEED` was picked by scanning 20260800–20260899 on dune-field *spread* (running
`plan_dunes()` only). `20260863` centres the massif at (0.83, 0.03) with a 7.4 × 7.5 m support span
and the largest total mound area of the batch. The obvious date seed 20260817 produced a
south-biased field (centroid y = −0.84, y-span 6.3 m) that left the whole northern strip
featureless. The rationale is recorded in the source next to the constant.

---

## 3. Geometry — measured, not asserted

### Arena and slab

| Quantity | Value |
|---|---|
| Usable arena (inside wall inner faces) | **14.0 × 10.0 m = 140 m²**, x ∈ [−7.0, 7.0], y ∈ [−5.0, 5.0] |
| Terrain slab | 14.8 × 10.8 m, thickness 0.20 m (bottom face z = −0.20) |
| Grid | 148 × 108 cells @ **0.1000 m**; 149 × 109 vertices |
| Mesh | **16 245 points, 31 973 faces** (31 968 top triangles + 4 side quads + 1 bottom quad) |
| World bbox (from the saved stage) | min (−7.40, −5.40, −0.20) → max (7.40, 5.40, 0.40) |
| Slab rim max \|z\| | 0.000000 m (so the side quads are exactly planar) |

### Flat pad and spawn

| Quantity | Value |
|---|---|
| Flat pad | x ∈ [−7.0, −3.0], y ∈ [−5.0, 5.0] → **4.0 × 10.0 m = 40 m²** |
| Pad max \|z\| | **0.000000 m** (dead flat, 4 141 grid cells) — re-confirmed on the saved stage |
| Spawn point | **(−5.0, 0.0)**, `SpawnMarker` at (−5, 0, 0.15) → Spot spawns at **z = 0.75** |
| Spawn flat disc | r = **3.0 m** (spec floor 2.5), max \|z\| 0.000000 m, max slope 0.000° |
| Spawn → nearest dune support | **3.32 m** (measured by radial ray-march over the analytic field) |
| Spawn → walls | W 2.00 m · E 12.00 m · S 5.00 m · N 5.00 m |

### Walls

0.40 m high, 0.20 m thick, static colliders, colour `(0.20, 0.22, 0.28)` dark slate — deliberately
distinct from the `(0.42, 0.44, 0.47)` floor gray. **0.40 m is the measured-proven height** that
registers 100 % OCCUPIED in `/map` and is seen by the depth cameras; it was not lowered.

| Wall | x range | y range | height |
|---|---|---|---|
| `WallSouth` | [−7.20, 7.20] | [−5.20, −5.00] | 0.40 |
| `WallNorth` | [−7.20, 7.20] | [ 5.00, 5.20] | 0.40 |
| `WallWest` | [−7.20, −7.00] | [−5.00, 5.00] | 0.40 |
| `WallEast` | [ 7.00, 7.20] | [−5.00, 5.00] | 0.40 |

North/South run the full outer width and West/East fill between them, so both corner squares are
covered. **Gap check:** the entire perimeter band between the inner and outer rectangles was
sampled on a 0.02 m lattice — **24 400 / 24 400 points covered, 0 gaps**. Every wall's bbox top was
re-measured on the saved stage at 0.40 m and every wall carries a `CollisionAPI`.

### Dune field

7 mounds, amplitude bands 2 @ 0.28–0.36, 2 @ 0.20–0.27, 2 @ 0.14–0.19, 1 @ 0.10–0.13 m.
Slope guard converged in **1 pass** with a 0.9756 amplitude rescale.

| Quantity | Value |
|---|---|
| **Max slope (authored triangles)** | **15.92°** — ceiling 18.0°, rebuild target 16.0° |
| Max slope (analytic field) | 15.62° |
| Max slope re-measured on the saved USD | **15.93°**, 0 triangles over the ceiling |
| Cells over ceiling | 0 / 15 984 |
| **Crest heights (m)** | **0.337, 0.293, 0.250, 0.244, 0.153, 0.144, 0.112** |
| **Crests ≥ 0.20 m** | **4** (requirement ≥ 2) — crest band well exercised |
| Vertices ≥ 0.20 m on the saved stage | 598 |
| Dune support coverage | 24.8 % of the usable area (18.6 % above 3 cm of relief) |
| **Connectivity** | **1** 4-connected component, 3 529 cells — one contiguous massif |
| Support confined to | x ≤ 6.1 m, \|y\| ≤ 4.1 m → 0.9 m flat ring at every wall |
| Max seam step at a dune↔flat boundary | 0.0033 m (limit 0.0100), over 216 boundary vertices |
| Max slope at a boundary vertex | 4.22° |

Mound table (post-rescale):

| centre (x, y) | h (m) | axes a/b (m) | footprint (m) | yaw | lone slope |
|---|---|---|---|---|---|
| ( 1.57, −1.41) | 0.293 | 2.38 / 1.65 | 4.76 × 3.29 | 92.0° | 15.6° |
| ( 2.80, 1.02) | 0.337 | 2.45 / 1.89 | 4.91 × 3.78 | 67.0° | 15.6° |
| ( 0.19, 0.67) | 0.251 | 1.82 / 1.41 | 3.64 × 2.82 | 117.9° | 15.6° |
| (−0.24, −1.34) | 0.244 | 1.94 / 1.37 | 3.89 × 2.74 | 30.2° | 15.6° |
| ( 1.09, 2.48) | 0.144 | 1.21 / 0.85 | 2.41 × 1.70 | 15.1° | 14.9° |
| ( 1.28, 1.43) | 0.153 | 1.22 / 0.86 | 2.43 × 1.72 | 76.2° | 15.6° |
| (−0.88, −2.66) | 0.113 | 1.07 / 0.85 | 2.13 × 1.70 | 171.6° | 11.8° |

---

## 4. Validation results

### Host `--report` (13 checks) — all PASS

```
[PASS] max triangle slope <= 18.0 deg      [PASS] flat pad is dead flat
[PASS] seam step < 0.01 m                  [PASS] spawn disc flat
[PASS] dune field is ONE contiguous massif [PASS] spawn clearance >= 3.0 m
[PASS] dune count in 5-8                   [PASS] wall perimeter has ZERO gaps
[PASS] crests >= 0.20 m: 4 >= 2            [PASS] wall height == 0.40 m
[PASS] all crests <= 0.36 m                [PASS] slab rim is flat
[PASS] all crests >= 0.09 m                VERDICT: PASS
```

### In-container USD validation (`./python.sh /isaac-sim/dune_world_small.py`) — PASS

* up-axis **Z**, meters-per-unit **1.0**, defaultPrim `/World`.
* **gprim count = 6**: `WallSouth`, `WallNorth`, `WallWest`, `WallEast`, `Terrain/DuneField`,
  `SpawnMarker`. Asserted exactly 6.
* **gprims without a collider = `['/World/SpawnMarker']` only** — asserted; every non-marker prim
  carries `UsdPhysics.CollisionAPI`.
* **prims with `RigidBodyAPI`: none** — asserted (fully static world).
* **collision == visual** for the terrain: `approximation = "none"` (exact triangle mesh) **and**
  `subdivisionScheme = "none"` on the single authored mesh, so the rendered surface *is* the
  collision surface. Both asserted.
* mesh point/face counts match the planner exactly (16 245 / 31 973).
* max triangle slope from the stage 15.93°, 0 over ceiling; stage dune range 0.000–0.337 m.
* stage spawn-disc max \|z\| 0.000000 m; stage flat-pad max \|z\| 0.000000 m.
* every wall bbox top = 0.40 m and has a collider.
* `SpawnMarker` present at (−5, 0, 0.15) → Spot spawns at z = 0.75.

Full transcripts: `dune_world_small_author.log`, `dune_world_small_host_report.log`.

---

## 5. Ground-truth height field

`dune_small_ztrue.npy` — **float32, shape (149, 109)**, `z[i,j]` with
`x = −7.4 + i·0.10`, `y = −5.4 + j·0.10`. Same index convention as `dune_ztrue.npy`.
Verified after export: min 0.0000, max 0.3367 m; 3 529 cells > 0; 598 cells ≥ 0.20 m;
max \|z\| over the spawn disc and over the flat pad both exactly 0.0.

**`crest_probe.py` needs a small patch before it can score this world.** It hardcodes a *square*
grid — `HALF = 13.0` and `cell = 2·HALF/(shape[0]−1)` — which is wrong here on both counts
(rectangular extents, different half-sizes). The extents are published in the sidecar
`dune_small_ztrue.json`:

```json
{"shape": [149, 109], "cell": 0.1, "half_x": 7.4, "half_y": 5.4,
 "origin_xy": [-7.4, -5.4],
 "index_convention": "z[i,j]; x = origin_x + i*cell, y = origin_y + j*cell"}
```

The sidecar also carries seed, amp_scale, max_slope_deg, z_max, pad/spawn/wall geometry and the
full 7-mound parameter list. Feeding `half_x`/`half_y`/`cell` into `truth_at()` (and the two other
places `crest_probe.py` re-derives `cell` from `HALF`) is the whole change. **`crest_probe.py` was
not modified** — it is not mine to edit and it is still the live instrument for the 24×24 world.
The `.npy`/`.json` have also not yet been copied into `spot_container:/root/`; that is a Phase-2
step.

---

## 6. Proposed Phase-2 launch env

`run_isaac_stack.sh` selects both the world and the policy from the environment
(lines 33–34) and passes them into the container on both the `docker exec` and the driver
invocation (lines 131–132, 160–161):

```bash
SPOT_POLICY_PT="${SPOT_POLICY_PT:-/isaac-sim/policy_stage1d.pt}"   # stage-1d IS the default
SPOT_ENV_USD="${SPOT_ENV_USD:-/isaac-sim/ramp_world.usd}"          # must be overridden
```

**Confirmed: stage-1d is already the deployed default**, so `SPOT_POLICY_PT` only needs to be
passed for explicitness. `SPOT_ENV_USD` does need overriding (it defaults to `ramp_world.usd`).

Proposed Phase-2 step 1:

```bash
cd ~/Code/Projects/master_project/spot_isaac
SPOT_ENV_USD=/isaac-sim/dune_world_small.usd \
SPOT_POLICY_PT=/isaac-sim/policy_stage1d.pt \
SPOT_HEADLESS=0 \
./run_isaac_stack.sh
```

Defaults that carry through unchanged and are what we want: `DISPLAY=:1`, `ROS_DOMAIN_ID=0`,
`RMW_IMPLEMENTATION=rmw_fastrtps_cpp`, `FASTDDS_XML=/isaac-sim/fastdds_udp_only.xml`,
`SPOT_DEPTH_CAMS=1`, `SPOT_LIDAR_CONFIG=Velodyne_VLP16`, `SYNC_DRIVER=1` (re-cp's
`spot_lidar_ros2.py` on every launch). Episode prefix for the rest of the chain: `expsmall0`.

**Not launched.** Nothing beyond the pure-USD authoring run has been started.

---

## 7. Known trade-offs

* **Dune coverage is 24.8 % of the arena, not ~50 %.** "5–8 mounds" and "the dune field occupies
  the rest of the arena" cannot both hold: seven ellipses of this size class total ~53 m² of
  footprint before overlap, against ~100 m² of non-pad area. The mound count was treated as the
  binding constraint. The flat remainder is a walkable surround, not dead space.
* **`crest_probe.py` is not yet compatible** — see §5. One small edit, on whoever owns that file.
* Sim rate ≈ 0.36× wall is unchanged; the episode-length win comes purely from the 4.1× area cut,
  so the 10–15 sim-min estimate is a *projection from area*, not a measurement. It gets tested for
  real in Phase 2.
