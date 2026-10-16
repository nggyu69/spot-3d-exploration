"""Side-by-side numbers for expsmall3 (Isaac 5.1) vs expsmall4v6 (Isaac 6.1) from mirrored artifacts."""
import glob
import os
import json
import re
import statistics

# REPO COPY: archive root is EPISODE_ARCHIVE (one sub-dir per episode prefix); was the author's host path.
B = os.environ.get("EPISODE_ARCHIVE", os.path.join(os.getcwd(), "episodes"))
STAMP = re.compile(r"\[(\d{10}\.\d+)\]")


def wall_to_sim(prefix, d):
    pts = []
    for line in open(f"{d}/{prefix}.metrics.log"):
        m = re.search(r"\[(\d{10}\.\d+)\].*t=\d+s sim=(\d+)s", line)
        if m:
            pts.append((float(m.group(1)), float(m.group(2))))

    def f(w):
        for (w0, s0), (w1, s1) in zip(pts, pts[1:]):
            if w0 <= w <= w1:
                return s0 + (s1 - s0) * (w - w0) / (w1 - w0)
        return None
    return f


def grep(paths, pat):
    out = []
    for p in paths:
        for line in open(p, errors="replace"):
            if re.search(pat, line):
                out.append((p.split("/")[-1], line.rstrip()))
    return out


def run(prefix):
    d = f"{B}/{prefix}"
    recs = [json.loads(l) for l in open(f"{d}/{prefix}_metrics.jsonl") if l.strip()]
    final = recs[-1]
    unk_final = final["map"]["unknown"]
    comp = next(r for r in recs if r["map"]["unknown"] <= unk_final * 1.02)
    w2s = wall_to_sim(prefix, d)
    latch = grep([f"{d}/{prefix}.explorer.log"], "EXPLORATION COMPLETE")
    latch_sim = None
    if latch:
        latch_sim = w2s(float(STAMP.search(latch[0][1]).group(1)))
    after = [r for r in recs if latch_sim is not None and r["t_sim"] > latch_sim + 1]
    goals_after = (after[-1]["unique_goals"] - after[0]["unique_goals"]) if len(after) > 1 else 0
    wp_after = (after[-1]["wp_explorer"] - after[0]["wp_explorer"]) if len(after) > 1 else 0
    # support plateau start: first sample within 1% of final support
    sup_plateau = next(r["t_sim"] for r in recs if r["support_cells"] >= final["support_cells"] * 0.99)
    wgf = json.load(open(f"{d}/{prefix}_wgf_report.json"))
    logs = sorted(glob.glob(f"{d}/*.log"))
    tf_err = grep(logs, r"(?i)extrapolat|lookup would require|TF_OLD_DATA|Could not transform|tf.*timeout")
    stuck = grep([p for p in logs if "nav_safety" in p], r"STUCK event")
    scan_to = grep([p for p in logs if "nav_safety" in p], r"(?i)scan.*(stale|timeout|missing|no scan)")
    errs = {}
    for p in logs:
        n = sum(1 for l in open(p, errors="replace") if re.search(r"\[ERROR\]|Traceback", l))
        if n:
            errs[p.split("/")[-1]] = n
    # camera fusion: cumulative frames from "mesh: ... from N frames (N cam), yaw-gated Y frames, trans-gated T frames"
    mesh = []
    for line in open(f"{d}/{prefix}map.nvblox.log", errors="replace"):
        m = re.search(r"\[(\d{10}\.\d+)\].*mesh: .* from (\d+) frames .*yaw-gated (\d+) frames, trans-gated (\d+) frames", line)
        if m:
            mesh.append((float(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    fus = None
    if len(mesh) > 2:
        (w0, i0, y0, t0), (w1, i1, y1, t1) = mesh[0], mesh[-1]
        s0, s1 = w2s(w0), w2s(w1)
        if s0 is not None and s1 is not None and s1 > s0:
            fus = dict(arriving_per_sim_s=round((i1 + y1 + t1 - i0 - y0 - t0) / (s1 - s0), 1),
                       integrated_per_sim_s=round((i1 - i0) / (s1 - s0), 2),
                       integrated_total=i1, window_sim=(round(s0), round(s1)))
        elif s1 is None:
            # mesh log runs past the metrics log; use wall rate
            fus = dict(note="wall-rate", arriving_per_wall_s=round((i1 + y1 + t1 - i0 - y0 - t0) / (w1 - w0), 1))
    # odom twist while walking isn't logged directly; use cmd stats from metrics + stuck events.
    gs = final["goal_status"]
    return dict(
        map_completion_sim=comp["t_sim"], unknown_final=unk_final,
        latch_sim=round(latch_sim, 1) if latch_sim else None,
        support_plateau_sim=sup_plateau,
        latch_minus_plateau=round(latch_sim - sup_plateau, 1) if latch_sim else None,
        support_final=final["support_cells"], walkable_final=final["walkable_cells"],
        free=final["map"]["free"], occ=final["map"]["occ"], frontier_final=final["frontier_voxels"],
        path_m=final["path_len"], t_sim_end=final["t_sim"],
        goals=gs, unique_goals=final["unique_goals"], wp_explorer=final["wp_explorer"], gate=final["gate"],
        escape=final["escape"], goals_after_latch=goals_after, wp_after_latch=wp_after,
        validator=f'{wgf["goals_pass"]}/{wgf["goals_total"]} fail={wgf["goals_fail"]} unverifiable={wgf["goals_unverifiable"]}',
        tf_errors=len(tf_err), tf_err_samples=[l[1][:160] for l in tf_err[:3]],
        stuck_events=len(stuck), scan_timeouts=len(scan_to), error_lines=errs, fusion=fus,
    )


for p in ("expsmall3", "expsmall4v6"):
    print("=====", p)
    for k, v in run(p).items():
        print(f"  {k}: {v}")
