# Frontier known-floor seal — v2 design note

**Status:** design only. No code changed. Implementation needs a separate ack.
**Author context:** written after the expsmall0 (seal OFF) / expsmall1 (seal v1 ON) A/B on
`dune_world_small`. Baseline suite `test_floor_band.py` currently **56 PASS / 0 FAIL** against
`nvblox_live_v2.py` md5 `b87143eb3aa73930ed2b48d52c77e7a3` (host copy and deployed copy are
md5-identical; the suite runs host-side and parses the source by AST).

---

## 1. What v1 does, and exactly why it failed

`seal_known_floor_unknown(unknown, occupied, seal_vox)` is a shifted-OR:

```python
floor_below = occupied & (~occupied)          # all-False, backend-agnostic
for s in range(1, int(seal_vox) + 1):
    floor_below[:, :, s:] |= occupied[:, :, :-s]
return unknown & (~floor_below)
```

**Rule:** an UNKNOWN voxel stops counting as unexplored if *any* OCCUPIED voxel lies within
`seal_vox` cells below it.

The docstring's safety argument is that "unknown space with NO mapped floor beneath it … is
untouched". That is true, but the surviving set is far smaller than the argument assumes,
because **`occupied` includes ordinary swept floor**. The five body cameras (3 m range, mounted
low) map the *floor* considerably further out than they resolve the *column* above it. So at the
exploration boundary on flat ground the floor beneath the forward frontier ring is already
mapped — and v1 seals the entire ring.

Measured on expsmall1 (same world, same seed, same everything but the flag):

| quantity | seal OFF (expsmall0) | seal v1 ON (expsmall1) |
|---|---|---|
| unknown voxels sealed / cycle | — | 35 747 |
| `free-borders-unk` | 853 | **30** (−96.5 %) |
| frontier voxels emitted | 527 | **17** (−96.8 %) |
| WGF selectable goals (`out=`) | flowing | **0** |
| robot path | 1 328 m | **0.58 m** (parked from t_sim ≈ 34) |
| support cells | 13 522 | **3 048** (22.5 % of control) |
| arena unknown at end | **0.000 %** | **45.1 %** |

v1 is not a tuning problem. `FR_SEAL_DEPTH` only sets how far down it looks; on flat ground the
floor is *right there*, so any depth ≥ 1 voxel erases the ring. The rule itself is wrong.

---

## 2. The number that reshapes the design

The obvious fix — "only seal where the ground below is locally RAISED (a crest)" — is what the
v1 docstring actually describes, and it is **necessary but far from sufficient**.

From the expsmall0 end-of-run frontier classification:

```
interior frontiers                         1 042  (99.8 % of 1 044)
  … over ground h ≥ 0.15 m (crest-like)      171  (16.4 %)
  … over ground h < 0.15 m (FLAT ground)     871  (83.6 %)
median height above authored terrain        0.55 m   (z range 0.45–0.75 m)
```

**83.6 % of the unclearable interior air the seal exists to kill sits over FLAT ground, not over
crests.** A relief/crest test alone would therefore leave five sixths of the termination problem
unsolved, and the episode would still never terminate.

So the discriminator cannot be relief alone. What actually separates the two populations is
**interiority**:

* **(A) seal-worthy** — air ~0.5 m above floor that is mapped, deep inside the explored region,
  surrounded by mapped floor. The cameras looked *at* that floor and can never look *through*
  the air above it. Unclearable by construction.
* **(B) must survive** — air at the same height above mapped floor, but at the *edge* of the
  mapped region, where the floor mapping stops just ahead. This is the forward frontier ring,
  and it is the thing that drives exploration.

Both have mapped floor below. Only their surroundings differ.

---

## 3. Proposed v2 rule

Seal an UNKNOWN voxel `v` in column `c` iff:

```
mapped_ground_within_depth_below(v, fr_seal_depth)
AND ( interior_floor(c, R_int)  OR  local_max_crest(c) )
```

### 3.1 `interior_floor(c, R_int)` — the primary discriminator

True when **every** column within radius `R_int` of `c` has a mapped ground height. Equivalently:
no unmapped-floor column within `R_int`.

* Deep inside the explored region → all neighbours mapped → **True** → air sealed. Kills the 871
  flat-ground interior frontiers *and* the 171 crest ones.
* At the sensor horizon → floor mapping ends just ahead → some neighbour unmapped → **False** →
  **the forward ring survives**. This is precisely the condition v1 lacked.
* Beyond a doorway / behind an obstacle's ground shadow → floor below is unmapped, so the depth
  condition already fails → survives regardless.

`R_int` default **1.25 m**. Rationale: it must exceed the distance between "floor mapped" and
"column resolved" at the sensor horizon (a fraction of the 3.0 m camera range) but stay well
under the range itself so interior regions still qualify. Tunable `fr_seal_interior_radius`.

Implementation: a boolean `floor_known(i,j)` map, then a **min-pool (erosion)** over a
`(2R_int/res + 1)` window — separable, two 1-D passes, no Python loop over voxels, same
backend-agnostic style as v1.

### 3.2 `local_max_crest(c)` — the complement

True when the column's ground height `h` is a **local maximum**, not merely raised:

```
h - min(h over window W) >= relief_min
AND max(h over window W) - h <= rise_tol
```

This retains v1's original motivating case (crest air near the exploration edge, where
`interior_floor` is False but the air is still unclearable).

**Why a local *maximum* and not merely "raised" — this is the ramp answer.** A ramp is raised
relative to its downhill side, so a bare `h - min >= relief_min` test fires mid-ramp, seals the
air above the ramp, and kills the frontiers that would carry the robot *up* it — reintroducing
the expsmall1 failure on `ramp_world`. The second clause fixes it: mid-ramp there is always more
ramp higher up within the window, so `max - h` is large and the test fails. A ramp's **top
landing** *is* a local max and does seal — which is correct, since the air above a landing the
cameras have already seen is genuinely unclearable.

Parameters:

* `relief_min` default **0.15 m**. Floor: support-surface error is RMS 0.058 m / p95 |e| 0.099 m
  (measured, expsmall0), so 0.15 m clears the noise band. Ceiling: the crest band of interest
  starts at 0.20 m and authored dunes run 0.10–0.34 m, so 0.15 m catches every crest that
  matters. Express as `max(fr_seal_relief_min, 1.5 * fr_res)` so it scales with voxel size
  (1.5 × 0.10 m = 0.15 m at the current resolution — the default is self-consistent).
* `rise_tol` default **0.10 m** (≈ 1 voxel). Smaller than `relief_min` so a genuine plateau
  passes while any real continuing slope fails.
* Window `W` radius default **2.0 m**. Must exceed the widest dune half-footprint or a broad
  mound reads as flat: `dune_world_small` uses short semi-axis `b ∈ [0.85, 2.00] m`
  (`AXIS_MAX = 2.00`), so 2.0 m is the matching scale. Tunable `fr_seal_relief_radius`.

Reference statistic: **min-pool** for the lower bound and **max-pool** for the upper, both
separable. A low percentile (10–25th) is the robustness upgrade if single-voxel depth outliers
prove troublesome, at meaningfully higher cost; the existing grid-despeckle pass should make the
strict min adequate. Reductions must be taken over **valid (mapped) columns only** — at the arena
boundary the window overhangs unmapped space, and letting that poison the min/max would make
every boundary column look like a crest.

### 3.3 Interaction with `fr_seal_depth`

`fr_seal_depth` keeps its exact v1 meaning and its exact v1 kernel: the vertical reach for
"is there mapped ground below this voxel". v2 adds an **independent per-column gate** on top:

```python
seal_col = interior_floor | local_max_crest        # (nx, ny) bool, computed once per cycle
floor_below = shifted_OR(occupied & seal_col[:, :, None], seal_vox)
u_unknown   = unknown & ~floor_below
```

Two properties worth preserving deliberately:

* `seal_vox <= 0` still returns `unknown` **bit-identical** (flag OFF path unchanged).
* With `seal_col` all-True, v2 reduces **exactly** to v1 — which makes v1 a testable special case
  and keeps every existing seal test meaningful.

### 3.4 Wall tops and the 0.45–0.75 m band

* **Wall tops** (0.40 m high, 0.20 m thick): a wall-top column is a local max (`min` = arena floor
  at 0, `max` = the wall itself) → sealed. Correct and wanted — the cameras see the wall top, the
  air above it is unclearable, and it lies outside the usable arena. Requires the valid-column
  masking of §3.2 or the boundary window overhang corrupts the reference.
* **The 0.45–0.75 m z band** (where the control's residual frontiers actually sat, median 0.55 m
  above terrain): with `fr_seal_depth = 1.0 m` the ground 0.45–0.75 m below is inside the reach,
  so these are still sealed by v2 **via `interior_floor`** — including the 871 flat-ground ones
  that a crest-only rule would miss. This is the whole point of §3.1.
* **Sub-`relief_min` mounds** (0.10–0.13 m crests): not sealed by `local_max_crest`. They are
  still caught by `interior_floor` once the robot has swept around them. Air over a 0.12 m bump
  at the exploration edge survives one extra pass — acceptable, and arguably correct.

---

## 4. Predicted A/B outcome

| metric | seal OFF | seal v1 | seal v2 (predicted) |
|---|---|---|---|
| forward frontier ring at horizon | alive | **destroyed** | alive |
| interior air frontiers at end | 1 042 | 0 | ~0 |
| arena unknown at end | 0.000 % | 45.1 % | 0.000 % |
| support cells | 13 522 | 3 048 | ≈ 13 522 |
| explorer latches EXPLORATION COMPLETE | eligible (see §6) | **never** | yes |

The falsifiable claim: v2 should reproduce the control's coverage curve to within noise
(saturation at t_sim ≈ 500) while driving end-of-run interior frontiers to ≈ 0.

---

## 5. Unit tests to add (all 56 existing checks must stay green)

Add a section **K. frontier known-floor seal v2 (interiority + crest gating)** to
`test_floor_band.py`, alongside the existing section J. Section J must be left untouched and keep
passing — with `seal_col` all-True, v2 degenerates to v1, so J remains a valid characterisation
of the inner kernel.

**Backwards compatibility**
1. `seal_vox <= 0` returns the unknown mask bit-identical (v2 OFF path).
2. With every column marked seal-eligible, v2 output **equals** v1 output on section J's fixtures.
3. Seal never invents unknown: `(sealed & ~unknown).sum() == 0`.

**The regression that motivated v2 — must fail on v1, pass on v2**
4. *Flat pad at the sensor horizon:* flat mapped floor out to column `x0`, unmapped beyond, air
   unknown above. **v1 seals the ring; v2 must NOT** — assert the free voxels adjacent to that air
   still register as frontiers, and assert the surviving count matches the seal-OFF count exactly.
5. *Interior flat ground:* same flat floor, but mapped in all directions around the column. v2
   **must** seal (this is the 871-voxel population).
6. Boundary between 4 and 5: sweep the column position from interior to edge and assert the seal
   decision flips exactly once, at `R_int`.

**Crest / relief**
7. Isolated mound of height ≥ `relief_min`: air above it sealed even when `interior_floor` is
   False (near the edge).
8. Mound of height < `relief_min`: **not** sealed by the crest path.
9. Broad mound wider than the window: still detected (guards against choosing `W` too small).

**Ramps — the sharp edge case**
10. *Mid-ramp must NOT seal:* a monotonic ramp; assert every mid-slope column fails
    `local_max_crest` because `max - h > rise_tol`. This is the test that stops v2 reintroducing
    the expsmall1 failure on `ramp_world`.
11. *Ramp top landing MUST seal:* the plateau at the top is a local max → sealed.
12. Ramp with a noisy voxel one cell above mid-slope does not flip the decision (`rise_tol`
    robustness).

**Walls / boundary**
13. Wall-top column (0.40 m, 0.20 m thick) is sealed.
14. Window overhanging unmapped space at the arena boundary does not make an ordinary floor
    column look raised (valid-column masking).

**Overhang invariant (inherited from J, must not regress)**
15. An OCCUPIED voxel *above* an unknown voxel never seals it, under both gates.

**Backend parity**
16. numpy bool array and torch bool tensor give identical results for every case above (v1's
    backend-agnostic contract).

Target: **56 existing + ~16 new = ~72 checks, 0 FAIL.**

---

## 6. Note on the endgame latch (relevant to whether v2 can ever terminate)

`visitmark3_endgame_decision()` gates completion on `ready = stable and all_air`, where
`all_air = (total == 0) or (air / total >= endgame_air_fraction)`, default **0.985**.

* **expsmall0 (seal OFF):** final `air-weight: total=1049 air=1049 full=0` → ratio **1.000** ≥
  0.985, and support was stable at ~13 524. It was **eligible** to latch; only the bounded retry
  sequence stood between it and `EXPLORATION COMPLETE`.
* **expsmall1 (seal v1):** final `air=7/17` → ratio **0.412** ≪ 0.985 → `all_air` **False** →
  `ready` False → `action='wait'` **every cycle, forever**. It can never latch.

So v1 does not merely stall the robot, it also permanently disables the completion latch. Any v2
must be checked against `all_air`: if the seal leaves a *mixed* residual frontier population
(part air, part ground) it will block termination just as v1 did. v2's `interior_floor` path
drives the interior population to ≈ 0, which should leave `total == 0` — the other way
`all_air` is satisfied — so this is expected to be fine, but it is worth asserting explicitly in
the A/B rather than assuming.
