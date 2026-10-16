#!/usr/bin/env python3
"""Regression test for the endgame SPAN-GUARD defect and the latchfix variant.

Runs as plain python -- no ROS, no torch. AST-extracts `visitmark3_endgame_decision` from
BOTH the protected original and the latchfix variant and asserts the fix in BOTH directions:
the jittered-history case must FAIL against the original's predicate and PASS against the
variant's. Every other function must be byte-identical between the two files.

THE DEFECT (original, nvblox_explorer.py line 411-414):

    samples = [(float(t), float(c)) for t, c in support_history
               if now - float(t) <= float(support_window)]
    if samples and now - min(t for t, _ in samples) >= float(support_window):

Line 412 admits ONLY samples with `now - t <= W`. Therefore `now - min(t)` -- which IS the
maximum of `now - t` over exactly that set -- is `<= W` BY CONSTRUCTION, while line 414
demands `>= W`. The two are simultaneously satisfiable only at EXACT equality, i.e. only if
some sample's timestamp is exactly W seconds before `now` to float precision. Under discrete
sampling the achieved span falls short by ~one sample interval, forever, so `stable` can
never become True and NO episode can ever latch EXPLORATION COMPLETE.

WHY 31 EXISTING TESTS MISSED IT: every fixture in test_nvblox_explorer_ast_v3.py hand-builds
`history = [(0.0, ...), (240.0, ...), (480.0, ...)]` and calls with `now = 480.0`, so
`now - min(t) == 480.0 == W` EXACTLY -- the single measure-zero case that passes. Live, the
history is appended at the frontier-callback rate off a jittered sim clock and never lands on
the boundary. Measured on expsmall2 (2026-08-17): support flat at 13,335 cells for >1,000
sim-s, air ratio 3/3 = 1.000, yet `done=False` for the entire episode.

THE FIX (variant): line 414 compares against `float(support_window) * 0.99`. `samples` is
left untouched, so the 0.75%-deviation stability test at 415-417 still averages exactly the
intended W-second window; only the "do we have enough history" guard gains one sample
interval of slack (4.8 s at W=480).

Usage:  python3 test_endgame_latchfix.py [ORIGINAL.py] [VARIANT.py]
Exit code 0 = all pass.
"""
import ast
import random
import sys

ORIG = sys.argv[1] if len(sys.argv) > 1 else "/root/nvblox_explorer.py"
VAR = sys.argv[2] if len(sys.argv) > 2 else "/root/nvblox_explorer_latchfix.py"

W = 480.0
FN = "visitmark3_endgame_decision"

fails = []


def check(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        fails.append(name)


def load(path, name=FN):
    """AST-extract one module-level function, exec'd in isolation (no ROS/torch import)."""
    tree = ast.parse(open(path).read(), path)
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
            return ns[name]
    raise AssertionError(f"{name} not found in {path}")


orig = load(ORIG)
var = load(VAR)


def decide(fn, history, now, candidates=(), visited=(), air=1000, total=1000, **kw):
    """Call with the node's real defaults; candidates empty reproduces expsmall2's end state
    (cluster-derive total=0 -> no candidate tiles -> the 'done' branch at line 442)."""
    return fn(now, history, total, air, set(candidates), set(visited), set(), set(),
              False, set(), set(), set(), False, W, 0.0075, 0.985, **kw)


def plateau_history(now, dt=1.0, jitter=0.0, span=900.0, cells=13335, seed=7):
    """A genuinely-stable support plateau sampled backwards from `now`, then pruned exactly
    the way the node prunes it (deque cutoff = now - W - max(5, 2*replan_period))."""
    rng = random.Random(seed)
    ts, t = [], now
    while t > now - span:
        ts.append(t)
        t -= dt + (rng.uniform(-jitter, jitter) if jitter else 0.0)
    ts.reverse()
    cutoff = now - W - 5.0
    return [(t, cells) for t in ts if t >= cutoff]


print("A. the exact-boundary fixture the existing suite uses (both must agree)")
# test_nvblox_explorer_ast_v3.py's shape verbatim: now == 480.0, a sample at t == 0.0
exact = [(0.0, 10000), (240.0, 10002), (480.0, 9999)]
o_exact = decide(orig, exact, 480.0)
v_exact = decide(var, exact, 480.0)
check("original latches on the exact-boundary history (why the bug stayed hidden)",
      o_exact['ready'] and o_exact['action'] == 'done')
check("variant behaves IDENTICALLY where the original already worked",
      v_exact == o_exact)

print("\nB. realistic jittered history -- the regression (must FAIL on v1, PASS on variant)")
NOW = 5000.0
jit = plateau_history(NOW, dt=1.0, jitter=0.02)
o_jit = decide(orig, jit, NOW)
v_jit = decide(var, jit, NOW)
check(f"history genuinely spans >= W ({len(jit)} samples, "
      f"{NOW - min(t for t, _ in jit):.1f}s of raw history)",
      NOW - min(t for t, _ in jit) >= W)
check("ORIGINAL never becomes ready on jittered history -- THE DEFECT",
      o_jit['ready'] is False and o_jit['action'] == 'wait')
check("VARIANT becomes ready and latches 'done' on the same history -- THE FIX",
      v_jit['ready'] is True and v_jit['action'] == 'done')

print("\nC. the defect is systematic, not a seed artifact")
o_ready = v_ready = 0
cycles = 0
for seed in range(40):
    for jitter in (0.001, 0.01, 0.05, 0.2):
        h = plateau_history(NOW, dt=1.0, jitter=jitter, seed=seed)
        cycles += 1
        o_ready += bool(decide(orig, h, NOW)['ready'])
        v_ready += bool(decide(var, h, NOW)['ready'])
check(f"original ready on 0/{cycles} jittered histories (got {o_ready})", o_ready == 0)
check(f"variant ready on {cycles}/{cycles} jittered histories (got {v_ready})",
      v_ready == cycles)
# quantify the shortfall: it is ~one sample interval, exactly as the algebra predicts
h = plateau_history(NOW, dt=1.0, jitter=0.02)
span = NOW - min(t for t, _ in h if NOW - t <= W)
check(f"achieved in-window span {span:.4f}s falls short of W={W} by ~one sample interval "
      f"(deficit {W - span:.4f}s)", 0.0 < (W - span) <= 1.5)

print("\nD. the fix must not make the latch fire when it genuinely should not")
growing = [(NOW - 480.0 + i, 10000 + 40 * i) for i in range(481)]   # support still climbing
check("variant does NOT latch while support is still growing (deviation gate holds)",
      decide(var, growing, NOW)['action'] == 'wait')
check("variant does NOT latch when the residual is not all-air (air gate holds)",
      decide(var, jit, NOW, air=900, total=1000)['action'] == 'wait')
check("variant does NOT latch on an empty history",
      decide(var, [], NOW)['action'] == 'wait')
check("variant still honours a too-short history (only 100 s of samples)",
      decide(var, plateau_history(NOW, span=100.0), NOW)['action'] == 'wait')

print("\nE. nothing but the span guard changed")
to = ast.parse(open(ORIG).read(), ORIG)
tv = ast.parse(open(VAR).read(), VAR)
fo = {n.name: ast.unparse(n) for n in to.body if isinstance(n, ast.FunctionDef)}
fv = {n.name: ast.unparse(n) for n in tv.body if isinstance(n, ast.FunctionDef)}
check("variant defines exactly the same module-level functions",
      set(fo) == set(fv))
differing = sorted(k for k in fo if fo[k] != fv.get(k))
check(f"exactly ONE module-level function differs, and it is {FN} (got {differing})",
      differing == [FN])
wgf = sorted(k for k in fo if 'wgf' in k or 'gate' in k or 'cluster' in k or 'project' in k)
check(f"every WGF / gate / cluster function is byte-identical ({len(wgf)} checked)",
      all(fo[k] == fv[k] for k in wgf))
do = fo[FN].split("\n")
dv = fv[FN].split("\n")
delta = [(a, b) for a, b in zip(do, dv) if a != b]
check("the single differing function differs on exactly ONE line",
      len(do) == len(dv) and len(delta) == 1)
check("and that line is the span guard, changed only by the * 0.99 factor",
      len(delta) == 1 and delta[0][1] == delta[0][0].replace(
          "float(support_window)", "float(support_window) * 0.99"))

print()
if fails:
    print(f"RESULT: FAIL ({len(fails)} check(s): {fails})")
    sys.exit(1)
print("RESULT: all checks PASS")
