#!/usr/bin/env python3
"""Synthetic checks for median_filter_support_height + remove_small_occ_clusters
(AST-extracted from nvblox_live_v2.py so the real deployed code is exercised)."""
import ast, sys
import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else '/root/nvblox_live_v2.py'
tree = ast.parse(open(SRC).read())
ns = {'np': np}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in (
            'median_filter_support_height', 'remove_small_occ_clusters'):
        exec(compile(ast.Module([node], []), SRC, 'exec'), ns)
mf = ns['median_filter_support_height']
rm = ns['remove_small_occ_clusters']

fails = 0
def check(name, cond):
    global fails
    print(('PASS' if cond else 'FAIL'), name)
    if not cond:
        fails += 1

# --- median filter ---
z = np.zeros((10, 10), np.float32); has = np.ones((10, 10), bool)
z[5, 5] = -0.40                       # isolated below-floor outlier
out = mf(z, has, 1)
check('outlier snapped to majority', abs(out[5, 5]) < 1e-6)
check('flat field untouched', np.allclose(out[0, 0], 0.0))
check('k=0 no-op returns input unchanged', mf(z, has, 0) is z)

step = np.zeros((10, 10), np.float32); step[:, 5:] = 0.50   # real 0.5 m step
outs = mf(step, np.ones((10, 10), bool), 1)
check('real step preserved (low side)', abs(outs[5, 4] - 0.0) < 1e-6)
check('real step preserved (high side)', abs(outs[5, 6] - 0.50) < 1e-6)

hs = np.ones((10, 10), bool); hs[4:7, 4:7] = False; hs[5, 5] = True
z2 = np.zeros((10, 10), np.float32); z2[5, 5] = -0.40
out2 = mf(z2, hs, 1)
check('lonely cell (<3 valid nbrs) kept as-is', abs(out2[5, 5] + 0.40) < 1e-6)
check('unknown cells untouched', abs(out2[4, 4] - 0.0) < 1e-6)

# --- 2D despeckle ---
g = np.full((20, 20), -1, np.int8)
g[2:18, 2:18] = 0
g[3, 3] = 100                          # 1-cell island
g[10, 10] = 100; g[10, 11] = 100       # 2-cell island
g[14:17, 5:8] = 100                    # 9-cell real blob
gi = g.copy()
out3 = rm(g.copy(), 2)
check('1-cell island cleared to free', out3[3, 3] == 0)
check('2-cell island cleared to free', out3[10, 10] == 0 and out3[10, 11] == 0)
check('9-cell blob kept', (out3[14:17, 5:8] == 100).all())
check('unknown stays unknown', out3[0, 0] == -1)
check('max_cluster=0 no-op', (rm(gi.copy(), 0) == gi).all())
# diagonal-connected pair counts as one 8-conn component of 2 -> cleared at 2
g4 = np.full((8, 8), 0, np.int8); g4[2, 2] = 100; g4[3, 3] = 100
check('diagonal pair = one component, cleared', (rm(g4.copy(), 2) == 0).all())
# same but max_cluster=1 keeps it
g5 = np.full((8, 8), 0, np.int8); g5[2, 2] = 100; g5[3, 3] = 100
o5 = rm(g5.copy(), 1)
check('diagonal pair survives max_cluster=1', o5[2, 2] == 100 and o5[3, 3] == 100)

print(f"{'ALL PASS' if fails == 0 else str(fails) + ' FAILURES'}")
sys.exit(1 if fails else 0)
