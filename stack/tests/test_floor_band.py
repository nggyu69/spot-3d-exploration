#!/usr/bin/env python3
"""Synthetic sanity test for the floor-relative costmap band (nvblox_live_v2.py).

Runs as plain python -- NO ROS graph, NO torch. It AST-extracts the two module-level pure
functions from nvblox_live_v2.py (same technique test_nvblox_explorer_ast.py uses for
sf_compute, so the test always exercises the REAL decision code) and drives them with
synthetic grids:

  * a flat floor at several odometry-drift offsets            -> floor NEVER marked
  * a 0.35 m box standing on the floor                        -> box marked
  * a walking-dip epoch mix (floors at 0.0 / 0.68 / 0.45 m)   -> mix clean, box still marked
  * the fallback body-relative band for unknown-floor columns -> wall marked, empty clear
  * nearest-neighbour support-height resample onto a finer grid + the AABB-overhang gate

Exit code 0 = all pass.
"""
import ast
import sys
import numpy as np

# REPO COPY: default was the author's host path; now the deployed /root copy.
SRC = (sys.argv[1] if len(sys.argv) > 1
       else "/root/nvblox_live_v2.py")
WANT = ("_nearest_axis_idx", "nn_resample_support_height", "floor_relative_costmap_grid",
        "max_fill_support_height", "seal_known_floor_unknown",
        "support_height_at_points",
        "_emin", "_emax", "_sep_pool2d", "_sep_erode2d", "seal_col_gate")

# ---- AST-extract the pure functions (no import of the ROS/torch-heavy module) --------------
tree = ast.parse(open(SRC).read(), SRC)
ns = {"np": np}
found = set()
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in WANT:
        mod = ast.Module(body=[node], type_ignores=[])
        exec(compile(mod, SRC, "exec"), ns)
        found.add(node.name)
missing = set(WANT) - found
assert not missing, f"could not AST-extract {missing} from {SRC}"
nn_resample = ns["nn_resample_support_height"]
reducer = ns["floor_relative_costmap_grid"]
max_fill = ns["max_fill_support_height"]
seal = ns["seal_known_floor_unknown"]
support_at = ns["support_height_at_points"]
seal_gate = ns["seal_col_gate"]

VOX = 0.05
FLOOR_ZLO, FLOOR_ZHI = 0.30, 0.80
BODY_ZLO, BODY_ZHI = -0.38, 0.12          # the run_map_real.sh tuned body band
THRESH = 0.15
BAND_W = max(FLOOR_ZHI - FLOOR_ZLO, BODY_ZHI - BODY_ZLO, VOX)
N_OFF = max(1, int(round(BAND_W / VOX)) + 1)
Z_OFF = np.arange(N_OFF) * VOX

fails = []


def check(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        fails.append(name)


def build(columns, body_z=0.68):
    """columns: list of dicts {H: float|None, solids: [z...], observed: bool(=True)}.
    Returns (sdf, valid, base_z, top_z) shaped (n,1,K) exactly as the node builds them:
    floor-anchored band where H is known, else the body-relative fallback band."""
    n = len(columns)
    base_z = np.empty((n, 1), np.float32)
    top_z = np.empty((n, 1), np.float32)
    sdf = np.empty((n, 1, N_OFF), np.float32)
    valid = np.empty((n, 1, N_OFF), bool)
    fb_lo, fb_hi = body_z + BODY_ZLO, body_z + BODY_ZHI
    for i, c in enumerate(columns):
        if c["H"] is None:
            base_z[i, 0], top_z[i, 0] = fb_lo, fb_hi
        else:
            base_z[i, 0], top_z[i, 0] = c["H"] + FLOOR_ZLO, c["H"] + FLOOR_ZHI
        obs = c.get("observed", True)
        for k in range(N_OFF):
            z = base_z[i, 0] + Z_OFF[k]
            solids = c["solids"]
            sdf[i, 0, k] = min((abs(z - s) for s in solids), default=1e6)
            valid[i, 0, k] = obs
    return sdf, valid, base_z, top_z


# ---- A. flat floor, several drift epochs: floor never marked --------------------------------
print("A. flat floor across drift offsets (floor must stay FREE)")
drifts = [-0.5, 0.0, 0.7, 1.3]
sdf, valid, base_z, top_z = build([{"H": d, "solids": [d]} for d in drifts])
gA = reducer(sdf, valid, base_z, top_z, Z_OFF, THRESH)
check("no floor column marked occupied", not (gA == 100).any())
check("every observed floor column is free(0)", (gA == 0).all())

# ---- B. box + sub-band content on the floor ------------------------------------------------
print("B. 0.35 m box marked; floor + low content (beyond ESDF skirt) NOT marked")
# The band is [H+0.30, H+0.80]; obstacle_thresh gives it a ~0.15 m ESDF skirt below the floor,
# so content must sit MORE than obstacle_thresh below 0.30 to be excluded (same skirt the
# fixed/body costmap has). 0.10 m above the floor = 0.20 m below the band -> clear of the skirt.
cols = [
    {"H": 0.0, "solids": [0.0, 0.35]},     # box top at 0.35 in [0.30,0.80] -> occ
    {"H": 0.0, "solids": [0.0, 0.10]},     # 0.10 (>thresh below band low 0.30) -> free
    {"H": 0.0, "solids": [0.0]},           # bare floor -> free
    {"H": 0.0, "solids": [0.0, 0.35, 0.70]},  # tall wall -> occ
]
sdf, valid, base_z, top_z = build(cols)
gB = reducer(sdf, valid, base_z, top_z, Z_OFF, THRESH)
check("0.35 m box -> occupied", gB[0, 0] == 100)
check("0.10 m content (below band + skirt) -> free", gB[1, 0] == 0)
check("bare floor -> free", gB[2, 0] == 0)
check("tall wall -> occupied", gB[3, 0] == 100)

# ---- C. walking-dip epoch mix: floors at different drift epochs, all clean ------------------
print("C. walking-dip epoch mix (floors 0.0 / 0.68 / 0.45) clean; box still marked")
cols = [
    {"H": 0.0, "solids": [0.0]},           # epoch 1 floor
    {"H": 0.68, "solids": [0.68]},         # standing epoch floor
    {"H": 0.45, "solids": [0.45]},         # walking-dip epoch floor
    {"H": 0.45, "solids": [0.45, 0.80]},   # box (0.35 above the dip floor) -> occ
]
sdf, valid, base_z, top_z = build(cols)
gC = reducer(sdf, valid, base_z, top_z, Z_OFF, THRESH)
check("no floor across the epoch mix marked", not (gC[:3] == 100).any())
check("all three epoch floors free", (gC[:3, 0] == 0).all())
check("box on the walking-dip floor -> occupied", gC[3, 0] == 100)

# ---- D. fallback body-relative band (unknown floor columns) --------------------------------
print("D. fallback body band for unknown-floor columns (body_z=0.68 -> band [0.30,0.80])")
cols = [
    {"H": None, "solids": [0.6]},              # wall inside fallback band -> occ
    {"H": None, "solids": []},                 # observed, nothing in band -> free
    {"H": None, "solids": [], "observed": False},  # never observed -> unknown
]
sdf, valid, base_z, top_z = build(cols, body_z=0.68)
gD = reducer(sdf, valid, base_z, top_z, Z_OFF, THRESH)
check("wall in fallback band -> occupied", gD[0, 0] == 100)
check("clear fallback column -> free", gD[1, 0] == 0)
check("unobserved fallback column -> unknown(-1)", gD[2, 0] == -1)

# ---- E. nearest-neighbour support-height resample + AABB-overhang gate ----------------------
print("E. nn_resample_support_height (coarse 0.10 support -> fine 0.05 costmap)")
sx = np.array([0.05, 0.15, 0.25, 0.35])        # support x-axis (0.10 step)
sy = np.array([0.05, 0.15, 0.25])              # support y-axis
sf_x = np.repeat(sx[:, None], sy.size, axis=1)
sf_y = np.repeat(sy[None, :], sx.size, axis=0)
sf_z = np.array([[0.0, 0.1, 0.2],
                 [0.0, 0.1, 0.2],
                 [0.5, 0.5, 0.5],
                 [0.5, 0.5, 0.5]], np.float32)
sf_has = np.ones((4, 3), bool)
sf_has[1, 1] = False                            # a support hole
# costmap grid: finer, mostly within extent, last x column overhangs the support AABB
xs = np.array([0.05, 0.10, 0.15, 0.30, 0.90])   # 0.90 is far past support max 0.35
ys = np.array([0.05, 0.12, 0.25])
H, known = nn_resample(sf_x, sf_y, sf_z, sf_has, xs, ys, tol=0.10)
check("resampled H picks nearest support cell (col0 -> 0.0)", abs(H[0, 0] - 0.0) < 1e-6)
check("resampled H picks nearest support cell (x=0.30 -> 0.5 row)", abs(H[3, 0] - 0.5) < 1e-6)
check("support hole propagates to known=False", not known[1, 1])
check("overhanging costmap column (x=0.90) -> known=False", not known[4].any())
check("in-extent columns known=True where has_surface", known[0, 0] and known[3, 2])

# ---- F. empty support grid degrades to all-unknown-floor (caller then uses fallback) -------
print("F. empty support grid -> known all False")
He, ke = nn_resample(np.zeros((0, 0)), np.zeros((0, 0)), np.zeros((0, 0)),
                     np.zeros((0, 0), bool), xs, ys, tol=0.10)
check("empty support grid -> no known columns", not ke.any())

# ---- G. FIX B: known-floor-implies-free (cm_free_if_known_floor) ---------------------------
print("G. known-floor-implies-free flag (default OFF must be bit-identical)")
# The dune-crest case: floor mapped (H known), band above it NEVER observed by the 3 m cams.
cols = [
    {"H": 0.25, "solids": [0.25], "observed": False},   # crest: known floor, unobserved band
    {"H": 0.00, "solids": [0.0], "observed": False},    # flat: known floor, unobserved band
    {"H": 0.25, "solids": [0.25, 0.65], "observed": True},   # obstacle 0.40 above the crest
    {"H": None, "solids": [], "observed": False},       # no floor known, nothing seen
]
sdfG, validG, baseG, topG = build(cols)
knownG = np.array([[True], [True], [True], [False]])
gOFF_nokf = reducer(sdfG, validG, baseG, topG, Z_OFF, THRESH)
gOFF = reducer(sdfG, validG, baseG, topG, Z_OFF, THRESH,
               known_floor=knownG, free_if_known_floor=False)
gON = reducer(sdfG, validG, baseG, topG, Z_OFF, THRESH,
              known_floor=knownG, free_if_known_floor=True)
check("flag OFF == legacy 6-arg call (bit-identical)", (gOFF == gOFF_nokf).all())
check("flag OFF: unobserved crest band stays UNKNOWN", gOFF[0, 0] == -1)
check("flag ON: known-floor crest -> FREE", gON[0, 0] == 0)
check("flag ON: known-floor flat -> FREE", gON[1, 0] == 0)
check("flag ON: observed obstacle on a known floor still OCCUPIED", gON[2, 0] == 100)
check("flag ON: column with NO known floor stays UNKNOWN", gON[3, 0] == -1)
# and it must never turn an observed-occupied column free, nor invent free off the support grid
gON_allknown = reducer(sdfG, validG, baseG, topG, Z_OFF, THRESH,
                       known_floor=np.ones((4, 1), bool), free_if_known_floor=True)
check("flag ON: occupancy is unchanged by widening known_floor",
      (gON_allknown == 100).sum() == (gOFF == 100).sum())
check("flag ON with known_floor=None is a no-op",
      (reducer(sdfG, validG, baseG, topG, Z_OFF, THRESH,
               known_floor=None, free_if_known_floor=True) == gOFF).all())

# ---- H. crest guard: max_fill_support_height (cm_h_max_k) ----------------------------------
print("H. max_fill_support_height (crest-speckle guard)")
zc = np.array([[0.00, 0.00, 0.00],
               [0.00, 0.30, 0.00],
               [0.00, 0.00, 0.00]], np.float32)
hc = np.ones((3, 3), bool)
hc[1, 1] = False                                  # steep crest cell rejected by sf_compute
z0, h0 = max_fill(zc, hc, 0)
check("k=0 returns inputs untouched", z0 is zc and h0 is hc)
z1, h1 = max_fill(zc, hc, 1)
check("hole at the crest is filled (known=True)", bool(h1[1, 1]))
check("filled H takes the neighbourhood MAX", abs(float(z1[1, 1]) - 0.0) < 1e-6)
# a real crest: the peak is known but under-estimated relative to its uphill neighbour
zu = np.array([[0.00, 0.10, 0.20],
               [0.00, 0.10, 0.26],
               [0.00, 0.10, 0.20]], np.float32)
z2, h2 = max_fill(zu, np.ones((3, 3), bool), 1)
check("known H lifted to neighbourhood max", abs(float(z2[1, 1]) - 0.26) < 1e-6)
check("anchor only ever moves UP", bool((z2 >= zu - 1e-6).all()))
check("flat ground unchanged by the max filter",
      abs(float(max_fill(np.zeros((5, 5), np.float32), np.ones((5, 5), bool), 1)[0].max())) < 1e-6)
# an isolated column with no valid neighbour anywhere stays unknown
hz = np.zeros((3, 3), bool)
z3, h3 = max_fill(zc, hz, 1)
check("all-unknown support grid stays all-unknown", not h3.any())
check("empty support grid tolerated", max_fill(np.zeros((0, 0), np.float32),
                                               np.zeros((0, 0), bool), 1)[0].size == 0)

# ---- H2. step-continuity gate: the 0.40 m curb the live dune run caught -------------------
print("H2. step gate stops the fill from lifting the band over a real low obstacle")
# apron at 0.0, a 2-cell curb whose narrow top registers a support surface at 0.40, and one
# curb column sf_compute refused (the hole an ungated fill would inherit 0.40 into).
zk = np.array([[0.00, 0.00, 0.00, 0.40, 0.40],
               [0.00, 0.00, 0.00, 0.40, 0.40],
               [0.00, 0.00, 0.00, 0.40, 0.40]], np.float32)
hk = np.ones((3, 5), bool)
hk[1, 3] = False                                   # the refused curb column
zg, hg = max_fill(zk, hk, 1, 0.15)                 # gated (sf_step_max)
zu2, hu2 = max_fill(zk, hk, 1, 0.0)                # ungated -- the bug the curb run found
check("ungated fill leaks the curb height into the apron edge",
      abs(float(zu2[1, 2]) - 0.40) < 1e-6)
check("gated fill leaves the apron edge at floor height", abs(float(zg[1, 2])) < 1e-6)
check("gated fill leaves the straddling hole UNKNOWN (body band still marks it)",
      not bool(hg[1, 3]))
check("gated fill still lifts a continuous surface",
      abs(float(max_fill(np.array([[0.20, 0.24, 0.26]], np.float32),
                         np.ones((1, 3), bool), 1, 0.15)[0][0, 1]) - 0.26) < 1e-6)
# a dune crest hole (neighbourhood spread well under the step gate) must still fill
zd = np.array([[0.22, 0.24, 0.23],
               [0.25, 0.00, 0.26],
               [0.24, 0.25, 0.23]], np.float32)
hd = np.ones((3, 3), bool)
hd[1, 1] = False
zdg, hdg = max_fill(zd, hd, 1, 0.15)
check("dune-crest hole still fills under the gate", bool(hdg[1, 1]))
check("dune-crest hole takes the crest height", abs(float(zdg[1, 1]) - 0.26) < 1e-6)

# ---- I. end-to-end: the crest-speckle path both flags are aimed at --------------------------
print("I. end-to-end crest column: fallback body band self-marks a 0.30 m crest")
# body_z 0.51 (Isaac Spot standing) -> fallback band [0.13, 0.63] contains a 0.30 m crest.
BODY_Z_ISAAC = 0.51
cols = [{"H": None, "solids": [0.30]}]            # crest surface, support-surface hole
sdfI, validI, baseI, topI = build(cols, body_z=BODY_Z_ISAAC)
gI = reducer(sdfI, validI, baseI, topI, Z_OFF, THRESH)
check("crest with NO known floor -> falsely OCCUPIED via the body band", gI[0, 0] == 100)
# with the guard, the same column has H filled from its flat/crest neighbours and reads floor
cols = [{"H": 0.30, "solids": [0.30]}]
sdfI2, validI2, baseI2, topI2 = build(cols, body_z=BODY_Z_ISAAC)
gI2 = reducer(sdfI2, validI2, baseI2, topI2, Z_OFF, THRESH)
check("same crest anchored on its own floor -> FREE, not occupied", gI2[0, 0] == 0)

# ---- J. FRONTIER known-floor seal (layer consistency with FIX B) ----------------------------
print("J. frontier known-floor seal: unclearable crest air stops counting as unexplored")
# 3D masks, z = last axis, index increases upward. Two columns, 8 z-cells @ 0.10 m:
#   col 0 = a mapped dune crest: occupied at k=1, UNKNOWN air k=2..7   (unclearable hole)
#   col 1 = genuinely unexplored ground: nothing occupied, UNKNOWN k=0..7
nxJ, nyJ, nzJ = 2, 1, 8
unkJ = np.zeros((nxJ, nyJ, nzJ), bool)
occJ = np.zeros((nxJ, nyJ, nzJ), bool)
occJ[0, 0, 1] = True                # crest surface
unkJ[0, 0, 2:] = True               # air above the crest -- never observed
unkJ[1, 0, :] = True                # unexplored column, no floor mapped
sealed = seal(unkJ, occJ, 10)       # 1.0 m / 0.10 m res
check("seal OFF (seal_vox=0) returns the unknown mask unchanged",
      bool((seal(unkJ, occJ, 0) == unkJ).all()))
check("air above a mapped crest is sealed (not unexplored)",
      not bool(sealed[0, 0, 2:].any()))
check("unknown with NO mapped floor below is untouched",
      bool(sealed[1, 0, :].all()))
check("seal never invents unknown", bool((sealed & ~unkJ).sum() == 0))
# depth window: with a 2-cell window only the air just above the crest is sealed
shallow = seal(unkJ, occJ, 2)
check("shallow window seals only within its depth", bool(shallow[0, 0, 2]) is False
      and bool(shallow[0, 0, 4]))
# an occupied voxel ABOVE unknown must NOT seal it (overhang, not floor)
unkK = np.zeros((1, 1, 4), bool); occK = np.zeros((1, 1, 4), bool)
unkK[0, 0, 1] = True; occK[0, 0, 3] = True
check("occupied ABOVE unknown does not seal it (overhang stays a frontier)",
      bool(seal(unkK, occK, 10)[0, 0, 1]))
# the frontier consequence: a free voxel beside sealed air loses its unknown neighbour
def ucnt_xy(u):
    c = np.zeros_like(u, dtype=np.int32)
    c[:-1] += u[1:].astype(np.int32); c[1:] += u[:-1].astype(np.int32)
    return c
freeJ = np.zeros((nxJ, nyJ, nzJ), bool)
freeJ[:] = ~unkJ & ~occJ
check("before the seal the free voxel beside the crest air IS a frontier",
      bool((freeJ & (ucnt_xy(unkJ) > 0)).any()))
# make a 3-column world: mapped-crest air | free lane | mapped floor, so the only unknown
# neighbour of the lane is the crest air; sealing it must retire that frontier.
unkL = np.zeros((3, 1, 8), bool); occL = np.zeros((3, 1, 8), bool)
occL[0, 0, 1] = True; unkL[0, 0, 2:] = True          # crest column
occL[1, 0, 0] = True; occL[2, 0, 0] = True           # mapped floor under the lane
freeL = ~unkL & ~occL
n_before = int((freeL & (ucnt_xy(unkL) > 0)).sum())
n_after = int((freeL & (ucnt_xy(seal(unkL, occL, 10)) > 0)).sum())
check(f"seal retires the interior frontier ring ({n_before} -> {n_after})",
      n_before > 0 and n_after == 0)

# ---- K. lidar SURFACE-relative floor gate (sub-ground grazing returns) ----------------------
print("K. support_height_at_points: per-return ground height for the lidar floor gate")
sxK = np.array([[0.0, 0.0], [0.5, 0.5]], np.float32)      # x2d (const along y)
syK = np.array([[0.0, 0.5], [0.0, 0.5]], np.float32)      # y2d (const along x)
szK = np.array([[0.00, 0.30], [0.00, 0.30]], np.float32)  # a 0.30 m dune ridge at y=0.5
shK = np.ones((2, 2), bool)
hK, knK = support_at(sxK, syK, szK, shK, np.array([0.02, 0.48, 9.0]),
                     np.array([0.48, 0.02, 9.0]), 0.10)
check("nearest support cell picked per point", abs(float(hK[0]) - 0.30) < 1e-6
      and abs(float(hK[1])) < 1e-6)
check("point outside the support AABB is NOT known", not bool(knK[2]))
shK2 = shK.copy(); shK2[0, 1] = False
check("column without a surface is NOT known", not bool(support_at(sxK, syK, szK, shK2,
      np.array([0.02]), np.array([0.48]), 0.10)[1][0]))
check("empty query tolerated", support_at(sxK, syK, szK, shK, np.zeros(0), np.zeros(0), 0.1)[0].size == 0)
# the gate decision itself: a return 0.25 m under the mapped ridge is dropped, one above is kept
wz = np.array([0.05, 0.35])
h2, kn2 = support_at(sxK, syK, szK, shK, np.array([0.02, 0.02]), np.array([0.48, 0.48]), 0.10)
drop = kn2 & (wz < (h2 + 0.0))
check("sub-ground return dropped, above-ground return kept",
      bool(drop[0]) and not bool(drop[1]))
# unmapped ground must stay: that is the unexplored space the lidar exists to reach
h3, kn3 = support_at(sxK, syK, szK, shK, np.array([9.0]), np.array([9.0]), 0.10)
check("return over unmapped ground survives the gate", not bool((kn3 & (np.array([-5.0]) < h3))[0]))

# ---- L. FRONTIER seal v2: per-column interiority + local-max-crest gating -------------------
# The regression this section exists for: v1 (section J's rule) is depth-only, and because
# `occupied` includes ordinary swept FLOOR it also seals the FORWARD FRONTIER RING at the sensor
# horizon. Measured live on expsmall1: frontier emission -96.8 %, WGF out=0, robot parked after
# 0.58 m at 22.5 % coverage, endgame latch permanently disabled. v2 keeps the identical vertical
# kernel and gates it per column. Section J is untouched and still passes: with seal_col all-True
# v2 degenerates exactly to v1, so J remains a valid characterisation of the inner kernel.
print("L. frontier seal v2: interiority + local-max crest gating")

L_RES = 0.10
L_R_INT = 1.25            # interiority radius (m)   -> 12 cells at 0.10 m
L_RELIEF = 0.15           # crest relief floor (m)   -> 1.5 voxels
L_RISE = 0.10             # crest rise tolerance (m) -> 1.0 voxel
L_RELIEF_R = 2.00         # crest window radius (m)  -> 20 cells
L_SEALVOX = 10            # fr_seal_depth 1.0 m / 0.10 m
R_INT_CELLS = int(round(L_R_INT / L_RES))


def occ_from_h(hmap, nz, solid=False):
    """(nx,ny) int ground index map (-1 = column with NO mapped ground) -> (nx,ny,nz) occupied.
    solid=False puts the single surface voxel at h (a TSDF shell, i.e. terrain); solid=True
    fills 0..h (a wall, which is what proves the gate reads the column TOP, not its base)."""
    nx, ny = hmap.shape
    occ = np.zeros((nx, ny, nz), bool)
    for i in range(nx):
        for j in range(ny):
            h = int(hmap[i, j])
            if h < 0:
                continue
            if solid:
                occ[i, j, :h + 1] = True
            else:
                occ[i, j, h] = True
    return occ


def gate_of(occ, r_int=L_R_INT, relief=L_RELIEF, rise=L_RISE, relief_r=L_RELIEF_R):
    return seal_gate(occ, L_RES, r_int, relief, rise, relief_r)


# --- backwards compatibility ---------------------------------------------------------------
# reuse section J's fixtures verbatim (unkJ/occJ/unkL/occL are still in scope)
allTrueJ = np.ones(unkJ.shape[:2], bool)
allTrueL = np.ones(unkL.shape[:2], bool)
check("v2 OFF path: seal_vox<=0 with a gate returns the unknown mask bit-identical",
      bool((seal(unkJ, occJ, 0, allTrueJ) == unkJ).all()))
check("seal_col all-True reduces v2 EXACTLY to v1 (J fixture)",
      bool((seal(unkJ, occJ, L_SEALVOX, allTrueJ) == seal(unkJ, occJ, L_SEALVOX)).all()))
check("seal_col all-True reduces v2 EXACTLY to v1 (J 3-column fixture)",
      bool((seal(unkL, occL, L_SEALVOX, allTrueL) == seal(unkL, occL, L_SEALVOX)).all()))
check("seal_col all-False seals nothing",
      bool((seal(unkJ, occJ, L_SEALVOX, np.zeros(unkJ.shape[:2], bool)) == unkJ).all()))

# --- the regression that motivated v2: flat pad at the sensor horizon -----------------------
# The fixture reproduces the actual sensor geometry that broke v1: the low body cameras map the
# FLOOR further out than they resolve the COLUMN above it, so between the free-air horizon and
# the floor horizon there is a strip of columns with mapped ground and UNRESOLVED air.
#   i <  34 : floor at k=0, observed FREE k=1..3, UNKNOWN k=4..11  (swept interior; the unknown
#             band is the real 0.45-0.75 m population -- 871 of expsmall0's 1 042 residuals)
#   34..39  : floor at k=0, UNKNOWN k=1..11                        (floor mapped, column not --
#                                                                   THIS is the forward ring)
#   i >= 40 : nothing mapped at all, UNKNOWN everywhere            (beyond the floor horizon)
NXH = NYH = 60
NZH = 12
X0 = 40                                  # floor horizon
XF = 34                                  # free-air (resolved-column) horizon
hmapH = np.full((NXH, NYH), -1, np.int32)
hmapH[:X0, :] = 0
occH = occ_from_h(hmapH, NZH)
freeH = np.zeros((NXH, NYH, NZH), bool)
freeH[:XF, :, 1:4] = True
unkH = ~occH & ~freeH
gH, knH, intH, crH = gate_of(occH)
v2H = seal(unkH, occH, L_SEALVOX, gH)
v1H = seal(unkH, occH, L_SEALVOX)
offH = seal(unkH, occH, 0)

hb = slice(X0 - R_INT_CELLS, X0)          # the mapped columns nearest the horizon
check("flat pad AT THE HORIZON: v2 does NOT seal the forward ring",
      bool((v2H[hb, :, 1:11] == offH[hb, :, 1:11]).all()))
check("...and the same ring IS destroyed by v1 (the test fails against v1 semantics)",
      int(v1H[hb, :, 1:11].sum()) == 0 and int(offH[hb, :, 1:11].sum()) > 0)
check("horizon columns are not flagged interior", not bool(intH[hb, :].any()))
check("flat ground at the horizon is not a crest either", not bool(crH[hb, :].any()))
# free voxels beside that air must still register as frontiers (the exploration driver)
def ucnt_xy3(u):
    c = np.zeros(u.shape, np.int32)
    c[:-1] += u[1:].astype(np.int32);  c[1:] += u[:-1].astype(np.int32)
    c[:, :-1] += u[:, 1:].astype(np.int32);  c[:, 1:] += u[:, :-1].astype(np.int32)
    return c
fr_off = int((freeH & (ucnt_xy3(offH) > 0)).sum())
fr_v2 = int((freeH & (ucnt_xy3(v2H) > 0)).sum())
fr_v1 = int((freeH & (ucnt_xy3(v1H) > 0)).sum())
check(f"the FORWARD FRONTIER RING survives v2 and is destroyed by v1 "
      f"(free voxels bordering unknown: off={fr_off} v2={fr_v2} v1={fr_v1})",
      fr_v2 == fr_off and fr_off > 0 and fr_v1 == 0)

# interior flat ground -- the 871-voxel population a crest-only rule would miss
check("INTERIOR flat ground: the unresolved air band over mapped floor IS sealed by v2",
      bool(unkH[20, 30, 4:11].all()) and not bool(v2H[20, 30, 4:11].any()))
check("interior seal comes from interiority, not relief (flat ground has no crest anywhere)",
      bool(intH[20, 30]) and not bool(crH.any()))
# the decision must flip exactly ONCE as the column walks from interior out to the horizon
sweep = [bool(gH[i, 30]) for i in range(R_INT_CELLS, X0 + 6)]
flips = sum(1 for a, b in zip(sweep, sweep[1:]) if a != b)
first_false = R_INT_CELLS + sweep.index(False)
check(f"seal decision flips exactly once walking interior->horizon (at i={first_false}, "
      f"expected {X0 - R_INT_CELLS})", flips == 1 and first_false == X0 - R_INT_CELLS)
check("v2's sealed set is a strict SUBSET of v1's (the gate can only remove sealing)",
      bool((v2H >= v1H).all()) and int(v2H.sum()) > int(v1H.sum()))

# --- crest / relief -------------------------------------------------------------------------
# 2x2 m grid: the interiority radius (12 cells) exceeds half the grid, so interior is EMPTY by
# construction and anything sealed here was sealed by the crest path alone.
NXM = NYM = 20
hmapM = np.zeros((NXM, NYM), np.int32)
hmapM[9:12, 9:12] = 3                                  # 0.30 m mound
occM = occ_from_h(hmapM, 12)
gM, knM, intM, crM = gate_of(occM)
sealM = seal(~occM, occM, L_SEALVOX, gM)
check("small-grid fixture has NO interior columns (isolates the crest path)",
      not bool(intM.any()))
check("isolated 0.30 m mound near the edge: air above it IS sealed via the crest path",
      bool(crM[10, 10]) and not bool(sealM[10, 10, 4:11].any()))
hmapM2 = np.zeros((NXM, NYM), np.int32)
hmapM2[9:12, 9:12] = 1                                 # 0.10 m -- under relief_min (1.5 vox)
crM2 = gate_of(occ_from_h(hmapM2, 12))[3]
check("mound below relief_min is NOT sealed by the crest path", not bool(crM2.any()))
# a broad mound must still be detected -- and would NOT be with too small a window
NXB = NYB = 60
hmapB = np.zeros((NXB, NYB), np.int32)
hmapB[15:46, 15:46] = 3                                # 3.1 m wide plateau (half-width 1.5 m)
occB = occ_from_h(hmapB, 12)
check("broad mound (half-width 1.5 m) still reads as a crest at W=2.0 m",
      bool(gate_of(occB)[3][30, 30]))
check("...and does NOT at W=0.5 m (guards against choosing the window too small)",
      not bool(gate_of(occB, relief_r=0.5)[3][30, 30]))

# --- ramps: the sharp edge case -------------------------------------------------------------
# monotonic ramp rising 1 voxel per 4 cells (0.10 m per 0.40 m) up to a landing at i>=44.
NXR, NYR, NZR = 60, 30, 16
hmapR = np.zeros((NXR, NYR), np.int32)
for i in range(NXR):
    hmapR[i, :] = min(i // 4, 11)
occR = occ_from_h(hmapR, NZR)
gR, knR, intR, crR = gate_of(occR)
mid = slice(4, 37)                                     # >= 2 voxels of rise still above them
check("MID-RAMP never satisfies local_max_crest (max-h > rise_tol) -- this is the check that "
      "stops v2 reintroducing the expsmall1 failure on ramp_world", not bool(crR[mid, :].any()))
check("ramp TOP LANDING is a local max and IS sealed", bool(crR[55, 15]))
# one noise voxel a single cell above the landing must not flip the landing decision
hmapRn = hmapR.copy()
hmapRn[50, :] = 12
crRn = gate_of(occ_from_h(hmapRn, NZR))[3]
check("a 1-voxel noise column above the landing does not break the landing crest (rise_tol)",
      bool(crRn[55, 15]))
check("...and does not turn mid-ramp into a crest either", not bool(crRn[mid, :].any()))

# --- walls / boundary -----------------------------------------------------------------------
NXW = NYW = 40
hmapW = np.zeros((NXW, NYW), np.int32)
hmapW[20:22, :] = 4                                    # 0.40 m wall, 0.20 m thick
occW = occ_from_h(hmapW, 12, solid=True)               # SOLID column: base to top occupied
gW, knW, intW, crW = gate_of(occW)
sfxW = occW.copy()
for k in range(occW.shape[2] - 2, -1, -1):
    sfxW[:, :, k] |= sfxW[:, :, k + 1]
check("ground index reads the column TOP, not its base (solid wall -> 4, not 0)",
      int(sfxW.sum(2)[20, 20]) - 1 == 4 and int(sfxW.sum(2)[10, 20]) - 1 == 0)
check("wall-top column is sealed (crest path)", bool(crW[20, 20]) and bool(gW[20, 20]))
check("flat ground BESIDE the wall is not a crest", not bool(crW[25, 20]))

# valid-column masking: a window overhanging unmapped space must not make flat floor look raised.
# relief is deliberately dropped to 0.05 m (0.5 voxel) -- WITHOUT masking, the -1 sentinel index
# of an unmapped column would read as 1 voxel of relief and every boundary column would fire.
hmapE = np.full((60, 60), -1, np.int32)
hmapE[10:, :] = 0
crE = gate_of(occ_from_h(hmapE, 12), relief=0.05)[3]
check("window overhanging unmapped space does not fake relief on flat floor "
      "(valid-column masking)", not bool(crE.any()))

# --- overhang invariant, inherited from J and required under both gates ----------------------
unkO = np.zeros((1, 1, 4), bool); occO = np.zeros((1, 1, 4), bool)
unkO[0, 0, 1] = True; occO[0, 0, 3] = True
check("occupied ABOVE unknown never seals it -- gate all-True (v1 kernel)",
      bool(seal(unkO, occO, L_SEALVOX, np.ones((1, 1), bool))[0, 0, 1]))
check("occupied ABOVE unknown never seals it -- computed gate",
      bool(seal(unkO, occO, L_SEALVOX, gate_of(occO)[0])[0, 0, 1]))
check("seal v2 never invents unknown", bool((v2H & ~unkH).sum() == 0))

# --- backend parity: numpy vs torch ---------------------------------------------------------
try:
    import torch
except Exception as _e:                                # noqa: BLE001
    torch = None
if torch is None:
    check("backend parity numpy vs torch (torch NOT importable here -- run in-container)", False)
else:
    parity_ok = True
    detail = []
    for tag, occ_np, unk_np in (("horizon", occH, unkH), ("mound", occM, ~occM),
                                ("broad", occB, ~occB), ("ramp", occR, ~occR),
                                ("wall", occW, ~occW), ("overhang", occO, unkO)):
        occ_t = torch.from_numpy(np.ascontiguousarray(occ_np))
        unk_t = torch.from_numpy(np.ascontiguousarray(unk_np))
        g_np = gate_of(occ_np)
        g_t = seal_gate(occ_t, L_RES, L_R_INT, L_RELIEF, L_RISE, L_RELIEF_R)
        for name, a, b in zip(("seal_col", "known", "interior", "crest"), g_np, g_t):
            if not bool((torch.from_numpy(np.ascontiguousarray(a)) == b).all()):
                parity_ok = False
                detail.append(f"{tag}.{name}")
        s_np = seal(unk_np, occ_np, L_SEALVOX, g_np[0])
        s_t = seal(unk_t, occ_t, L_SEALVOX, g_t[0])
        if not bool((torch.from_numpy(np.ascontiguousarray(s_np)) == s_t).all()):
            parity_ok = False
            detail.append(f"{tag}.sealed")
    check(f"backend parity: numpy and torch agree on every v2 fixture"
          f"{'' if parity_ok else ' -- MISMATCH ' + ','.join(detail)}", parity_ok)


print()
if fails:
    print(f"RESULT: FAIL ({len(fails)} check(s): {fails})")
    sys.exit(1)
print("RESULT: all checks PASS")
