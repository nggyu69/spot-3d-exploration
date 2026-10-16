#!/usr/bin/env python3
"""Quantify the /map crest defect from an episode's probe artifacts (plan section 13.7).

Usage: python3 crest_map_defect.py <prefix>          # e.g. expdune2
Reads  <base>/<prefix>/<prefix>_{metrics,footprint,goalplace,candplace}.jsonl
Prints the four instrument blocks (a)-(d). Read-only, no ROS.
"""
import json, sys, statistics as st, os
from collections import Counter

# REPO COPY: archive root is EPISODE_ARCHIVE (one sub-dir per episode prefix); was the author's host path.
BASE = os.environ.get("EPISODE_ARCHIVE", os.path.join(os.getcwd(), "episodes"))
pfx = sys.argv[1] if len(sys.argv) > 1 else "expdune2"
D = os.path.join(BASE, pfx)
load = lambda n: [json.loads(l) for l in open(os.path.join(D, f"{pfx}_{n}.jsonl")) if l.strip()]

m, f, g = load("metrics"), load("footprint"), load("goalplace")
try:
    c = [r for r in load("candplace") if r.get("green_disc_n")]
except FileNotFoundError:
    c = []

print(f"== {pfx}: /map crest defect ==")
print(f"(a) support-surface z envelope {min(r['support_z'][0] for r in m):.2f} .. "
      f"{max(r['support_z'][1] for r in m):.2f} m")
uq, uq_last = {}, {}
for r in g:
    uq.setdefault(tuple(r["xyz"]), r)   # first sighting: /map as it was when the goal was chosen
    uq_last[tuple(r["xyz"])] = r        # last sighting: /map after the robot approached
print("    unique-goal support-z histogram:",
      dict(sorted(Counter(round(k[2], 2) for k in uq).items())),
      f"  (n={len(uq)}, none >= +0.20 means the crest band got zero goals)")

rad = lambda r: (r["robot"][0] ** 2 + r["robot"][1] ** 2) ** 0.5
print("(b) /map state under the robot's own footprint (traversable by construction)")
for nm, s in (("home |xy|<4", [r for r in f if rad(r) < 4]),
              ("dune field |xy|>=4", [r for r in f if rad(r) >= 4])):
    if not s:
        continue
    pu = [100 * r["map_fp_unknown"] / r["map_fp_cells"] for r in s]
    any_u = sum(1 for r in s if r["map_fp_unknown"] > 0)
    print(f"    {nm:20} n={len(s):3d}  mean UNKNOWN {st.mean(pu):5.1f}%  "
          f"any-unknown {any_u} ({100*any_u/len(s):.0f}%)  worst {max(pu):.0f}%")

print("(c) 1 m disc around targets:")
print("    issued goals   all %d recs: free %.1f%% unknown %.1f%% occ %.1f%%" % (
    len(g), *[100 * st.mean(r[k] for r in g) for k in ("disc_free", "disc_unknown", "disc_occ")]))
for lbl, dd in (("unique, FIRST sighting", uq), ("unique, LAST sighting ", uq_last)):
    print("    %s %d: free %.1f%% unknown %.1f%% occ %.1f%%" % (
        lbl, len(dd), *[100 * st.mean(r[k] for r in dd.values()) for k in ("disc_free", "disc_unknown", "disc_occ")]))
if c:
    tot = sum(r["green_disc_n"] for r in c)
    vals = [100 * sum(r[k] * r["green_disc_n"] for r in c) / tot
            for k in ("green_disc_free", "green_disc_unknown", "green_disc_occ")]
    print(f"    green cands    {tot} sampled: free {vals[0]:.1f}% unknown {vals[1]:.1f}% occ {vals[2]:.1f}%")

L = m[-1]; mp = L["map"]; tot = mp["free"] + mp["occ"] + mp["unknown"]
print("(d) end state: support %d walkable %d (%.1f%%) | /map free %d occ %d unknown %d (%.1f%% of bounds)" % (
    L["support_cells"], L["walkable_cells"], 100 * L["walkable_cells"] / L["support_cells"],
    mp["free"], mp["occ"], mp["unknown"], 100 * mp["unknown"] / tot))
occ_k = [(r["t_sim"], 100 * r["map"]["occ"] / max(1, r["map"]["free"] + r["map"]["occ"])) for r in m]
print("    occupied as %% of KNOWN cells: min %.1f max %.1f (non-monotonic = stale grazing marks)" % (
    min(v for _, v in occ_k[1:]), max(v for _, v in occ_k)))
occs = [r["map"]["occ"] for r in m]
print("    raw occ count: peak %d -> final %d" % (max(occs), occs[-1]))
