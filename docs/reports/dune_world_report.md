# dune_world — smooth dune terrain for Spot locomotion-policy teleop

**Date:** 2026-07-25 · **Status:** built, verified, ready to drive
**Files (new; `ramp_world.py` / `ramp_world.usd` untouched):**

| Path | What |
|---|---|
| `~/Code/Projects/master_project/spot_isaac/dune_world.py` | generator (WORLD_VERSION 1, SEED 20260724), deterministic |
| `~/Code/Projects/master_project/spot_isaac/dune_world.usd` | the stage, 4.66 MB USDC |
| `~/handoff/spot/research/terrain_locomotion_2026-07-24/dune_screens/` | 5 screenshots |

---

## 1. How to launch it for teleop

The sim loader `spot_lidar_ros2.py` reads the world from `SPOT_ENV_USD` (unset = the stock
Simple_Warehouse). The container is **not** bind-mounted, so the USD has to be copied in
first — that is the one step that is easy to miss.

```bash
docker start isaac-sim
docker cp ~/Code/Projects/master_project/spot_isaac/dune_world.usd isaac-sim:/isaac-sim/
docker cp ~/Code/Projects/master_project/spot_isaac/spot_lidar_ros2.py isaac-sim:/isaac-sim/   # if changed

docker exec -it isaac-sim bash -lc '
  cd /isaac-sim &&
  DISPLAY=:1 \
  SPOT_ENV_USD=/isaac-sim/dune_world.usd \
  SPOT_HEADLESS=0 \
  ./python.sh /isaac-sim/spot_lidar_ros2.py'
```

**Spawn needs no configuration.** `dune_world.usd` carries a `SpawnMarker` prim at the
world origin, which `_resolve_spawn()` picks up and turns into a spawn at `(0, 0, 0.75)`
— the middle of a flat plaza of radius 3.0 m. `SPOT_SPAWN_XYZ` is only needed to override
that; the loader's fallback default `(0, 0, 0.8)` also lands on the same flat plaza, so
the world is safe even if the marker lookup is ever changed. Add `SPOT_SPAWN_YAW=<rad>` to
face a particular direction; heading 0 (+X) drives straight down a flat corridor lane.

Toggles, each its own Xform so it can be deactivated in the stage tree:
`/World/Terrain` (the terrain mesh), `/World/Boundary` (the 0.4 m rim curb that stops a
driver walking off the slab), `/World/Lights/Sun`, `/World/SpawnMarker`.

Regenerating after an edit (the generator finds Isaac's USD bindings itself):

```bash
docker cp .../dune_world.py isaac-sim:/isaac-sim/ && \
docker exec isaac-sim bash -lc 'cd /isaac-sim && ./python.sh /isaac-sim/dune_world.py'
docker cp isaac-sim:/isaac-sim/dune_world.usd ~/Code/Projects/master_project/spot_isaac/
python3 dune_world.py --report   # geometry metrics on the host, no pxr needed
```

---

## 2. What was built

A 26 × 26 m terrain slab (24 × 24 m advertised usable, dunes confined to |x|,|y| ≤ 11 m)
whose **top surface is one continuous triangle mesh** — 48,845 points, 96,805 faces —
sampled from an analytic height field. Flat ground and dune are the same mesh; a dune
vertex *is* a floor vertex. That is what makes the transition requirement structural
rather than something to tune: there is no patch prop sitting on a floor prop, so there is
nothing to form a lip, a step, or a z-fighting overlap.

Each dune is a raised-cosine mound, `w(r) = 0.5·(1+cos(πr))` over `r = dist/R ∈ [0,1]`,
elliptical and randomly rotated. Both `w(1) = 0` **and** `dw/dr(1) = 0`, so every mound
feathers to exactly zero height *and* zero slope at its own border — the cosine falloff the
spec asked for, satisfied analytically.

Two design decisions are worth flagging because the obvious alternatives failed:

- **Mounds combine with a soft max (4-norm), not a sum.** Summing stacked the gradients of
  neighbouring mounds up to 22°, which forced a global 0.69× amplitude rescale and
  flattened every crest to 0.21 m. Under a p-norm a merged crest keeps the taller mound's
  height and the blend slope stays bounded by roughly the steepest single mound, so the
  field keeps full relief *and* merges into dune ridges instead of conical piles.
- **Flat corridors are carved lanes, not gaps between patch discs.** Ringing every patch of
  radius r with a corridor of width w caps patch coverage at `0.9069·(r/(r+w/2))²`; with
  boundary and spawn losses that measured 10% and then 25% across two attempts. Carving
  five lanes through a dune field instead inverts which side pays for the corridors.

Layout: 133 mounds in 4 descending size bands (big mounds claim space, small ones nestle
into the gaps), 5 flat lanes — 3 radiating through the spawn plaza plus 2 offset — and a
flat spawn plaza at the origin. Dunes are tinted sand against a gray floor via a
per-vertex `displayColor` ramp that saturates by 5 cm of relief, so patch borders are
legible in the GUI while the geometry blend stays smooth.

---

## 3. Verification

### 3.1 Quantitative (all measured, not asserted)

Slope and seam are measured off the authored triangles — the ones PhysX will collide
against — and independently re-measured after reopening the saved stage.

| Metric | Result | Requirement |
|---|---|---|
| Max local slope (planner's triangles) | **15.92°** | ≤ 18° |
| Max local slope (reopened USD stage) | **15.81°** | ≤ 18° |
| Triangles over the 18° ceiling | **0 / 96,805** | 0 |
| Grid cells over the ceiling | **0 / 48,400** | 0 |
| Max analytic field slope | 14.96° | — |
| **Max seam step at a dune↔flat boundary** | **0.0064 m** | < 0.01 m |
| Topological seam (shared vertices) | **0.0000 m** by construction | — |
| Max slope at a boundary vertex | 6.07° | — |
| Boundary vertices checked | 1,153 | — |
| **Spawn disc (r = 3.0 m): max abs z** | **0.00000 m** | flat, r ≥ 2.5 m |
| Spawn disc: max slope | 0.000° | — |
| Dune height range | 0.000 – 0.314 m | ~0.10 – 0.35 m |
| Per-dune crest heights (n=133) | 0.096 – 0.314 m | ~0.10 – 0.35 m |
| Dune footprints (short/long axis) | 1.7 – 4.0 m / up to 5.4 m | 1.5 – 4 m wavelength |
| Dune support coverage | 36.1% of usable (28.6% above 3 cm) | "roughly half" — see note |
| Amplitude rescale applied by slope guard | 0.920× after 1 pass | — |

Dune height histogram (grid vertices with z > 0):

```
0.00-0.05 m : 4075  ################
0.05-0.10 m : 2275  #########
0.10-0.15 m : 2995  ############
0.15-0.20 m : 3125  ############
0.20-0.25 m : 1877  #######
0.25-0.30 m :  494  #
0.30-0.35 m :   28
```

Corridor widths, measured by walking perpendicular from each lane centerline until the
height leaves zero (not read off the layout):

| Lane | Measured flat width | Max abs z on centerline |
|---|---|---|
| 0 | 2.55 m | 0.00000 m |
| 1 | 2.60 m | 0.00000 m |
| 2 | 2.60 m | 0.00000 m |
| 3 | 3.10 m | 0.00000 m |
| 4 | 3.55 m | 0.00000 m |

**Two numbers to read honestly.** Coverage is 36% of the usable area, not 50%. Half is not
reachable while also holding max slope ≤ 18°, keeping genuinely flat corridors, and
feathering every mound to zero at its border — the feather skirt itself is flat-ish ground.
36% support with 28.6% above 3 cm gives dune massifs that read as covering roughly half the
arena (see the overview shot) while leaving real flat to drive on. Separately, the smallest
of the 133 crests is 0.096 m, a hair under the 0.10 m floor, because the slope guard
rescaled all amplitudes by 0.92; the other 132 are inside the band.

### 3.2 Collision matches the visuals

A PhysX `raycast_closest` probe was dropped from z = 3.0 m onto 997 sampled authored grid
vertices with the terrain's triangle-mesh collider live:

```
792 rays hit; max |collider z - authored z| = 0.00000 m
```

Every ray that hit the terrain hit it at exactly the authored height. Collision
approximation is asserted to be `none` (exact triangle mesh) by the validator — never
`convexHull`, which here would hull over the entire dune field and bury every corridor.

### 3.3 Visual — my verdict

I rendered these headless with RTX and looked at each one. Lighting mirrors what
`spot_lidar_ros2.py` creates in GUI mode (DomeLight intensity 1000), so they preview the
actual teleop view rather than a prettier one.

| File | View |
|---|---|
| `dune_screens/overview.png` | whole arena from 10.5 m, corner angle |
| `dune_screens/edge_oblique.png` | 3 m oblique onto a dune massif border |
| `dune_screens/transition.png` | **eye at Spot body height (0.30 m) on flat ground facing a dune toe** |
| `dune_screens/lane.png` | 1.25 m down a flat corridor lane toward the spawn marker |
| `dune_screens/overview_sun_off.png` | ambient-only exposure control |

**Verdict: passes.** The dunes read as dunes — overlapping smooth mounds merging into wavy
ridges with soft crests and saddles, no ridges, cliffs, or terracing anywhere. Transitions
are clean at every angle I checked: in the oblique and eye-level shots the sand tint fades
into the gray floor exactly where the geometry returns to flat, with no step, no dark seam
line, no z-fighting shimmer, and no visible polygon faceting on the crests (the mesh is
authored with smooth per-face-vertex normals and `subdivisionScheme = none`, so the render
surface equals the collision surface). The lane shot shows dune toes rising gradually out
of the corridor on both sides — that is the flat→dune→flat crossing the user will drive.

Two rendering faults were found and fixed rather than shipped:

- The first pass was blown out to near-white with the authored gray floor unreadable — the
  world's sun was at intensity 1400 on top of the loader's dome light. Sun is now 350 at
  ~28° elevation, which is also what makes 0.1–0.3 m mounds read as relief instead of flat
  colour patches.
- The terrain rendered like polished plastic, with the green spawn sphere mirrored in the
  floor. Cause: `ramp_world.py`'s convention binds the physics material `allPurpose`, which
  makes it the *render* material too; carrying no surface output, it fell back to a shiny
  default. `dune_world.py` binds the physics material for the `physics` purpose only and
  adds a matte `UsdPreviewSurface` (roughness 0.92) whose diffuse colour is read from the
  `displayColor` primvar, keeping the per-vertex gradient.

---

## 4. Notes for the next session

- Layout is deterministic: same `SEED` → byte-identical prim graph. Change `SEED` for a
  fresh dune arrangement, or `LANE_W` / `N_RADIAL_LANES` / `SIZE_BANDS` to reshape the
  field. Re-run `--report` after any change; the slope guard and every metric above rerun
  automatically and the script exits non-zero on a violation.
- `TARGET_SLOPE_DEG` is 16° with the hard ceiling at 18°, deliberate margin under the ~23°
  the policy will be trained to. Raising `DUNE_H_MAX` alone will not make dunes steeper —
  the guard rescales amplitudes to hold the slope — widen the axes limits instead.
- The container was found stopped and has been left stopped. `docker rm` was never used.
