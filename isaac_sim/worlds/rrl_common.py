"""Shared prim plan + USD authoring for the RoboCup Rescue 2026 world generators.

A plan is a flat list of prim dicts in world coordinates (meters, Z-up). Kinds:
  box    axis-aligned block: xmin,xmax, ymin,ymax, zmin,zmax
  obox   oriented block: c=(x,y,z) centre, size=(lx,ly,lz), rot=(rx,ry,rz) degrees,
         applied as USD rotateXYZ (X first, then Y, then Z, about the block centre)
  cyl    cylinder: c, r, h, axis "X"|"Y"|"Z", optional rot=(rx,ry,rz) degrees
  mesh   closed triangle/quad mesh: points=[(x,y,z)...], faces=[(i,j,k[,l])...] (outward CCW)
  marker visual sphere, NO collider: x,y,z (base), r
Every non-marker prim gets a static collider (meshes: triangle mesh, approximation "none")
bound to one physics material; nothing gets a rigid body. Paths must be unique and live
under /World; parent Xforms are created automatically.
"""

import os

STATIC_FRICTION = 1.0
DYNAMIC_FRICTION = 1.0
RESTITUTION = 0.0


def box(path, x0, x1, y0, y1, z0, z1, color):
    return dict(kind="box", path=path, xmin=x0, xmax=x1, ymin=y0, ymax=y1, zmin=z0, zmax=z1,
                color=color)


def obox(path, c, size, rot, color):
    return dict(kind="obox", path=path, c=tuple(c), size=tuple(size), rot=tuple(rot), color=color)


def cyl(path, c, r, h, color, axis="Z", rot=(0.0, 0.0, 0.0)):
    return dict(kind="cyl", path=path, c=tuple(c), r=r, h=h, axis=axis, rot=tuple(rot), color=color)


def mesh(path, points, faces, color):
    return dict(kind="mesh", path=path, points=[tuple(p) for p in points],
                faces=[tuple(f) for f in faces], color=color)


def marker(path, x, y, z, r, color):
    return dict(kind="marker", path=path, x=x, y=y, z=z, r=r, color=color)


def offset_prims(prims, dx, dy, dz=0.0):
    """Translate a plan in place (e.g. a module authored in its local frame -> hall frame)."""
    for p in prims:
        k = p["kind"]
        if k == "box":
            p.update(xmin=p["xmin"] + dx, xmax=p["xmax"] + dx, ymin=p["ymin"] + dy,
                     ymax=p["ymax"] + dy, zmin=p["zmin"] + dz, zmax=p["zmax"] + dz)
        elif k in ("obox", "cyl"):
            x, y, z = p["c"]
            p["c"] = (x + dx, y + dy, z + dz)
        elif k == "mesh":
            p["points"] = [(x + dx, y + dy, z + dz) for x, y, z in p["points"]]
        elif k == "marker":
            p.update(x=p["x"] + dx, y=p["y"] + dy, z=p["z"] + dz)
    return prims


def print_plan(prims, title=""):
    counts = {}
    for p in prims:
        counts[p["kind"]] = counts.get(p["kind"], 0) + 1
    print(f"{title}{len(prims)} prims {counts}")
    for p in prims:
        k = p["kind"]
        if k == "box":
            print(f"  [box ] {p['path']:<44} x[{p['xmin']:6.2f},{p['xmax']:6.2f}] "
                  f"y[{p['ymin']:6.2f},{p['ymax']:6.2f}] z[{p['zmin']:5.2f},{p['zmax']:5.2f}]")
        elif k == "obox":
            print(f"  [obox] {p['path']:<44} c=({p['c'][0]:6.2f},{p['c'][1]:6.2f},{p['c'][2]:5.2f}) "
                  f"size={tuple(round(v, 3) for v in p['size'])} rot={p['rot']}")
        elif k == "cyl":
            print(f"  [cyl ] {p['path']:<44} c=({p['c'][0]:6.2f},{p['c'][1]:6.2f},{p['c'][2]:5.2f}) "
                  f"r={p['r']} h={p['h']} axis={p['axis']}")
        elif k == "mesh":
            print(f"  [mesh] {p['path']:<44} {len(p['points'])} pts {len(p['faces'])} faces")
        else:
            print(f"  [mark] {p['path']:<44} ({p['x']:.2f},{p['y']:.2f},{p['z']:.2f})")


def _color(gprim, color):
    from pxr import Gf, Vt
    gprim.CreateDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*color)]))


def _collide(prim, material, is_mesh=False):
    from pxr import UsdPhysics, UsdShade
    UsdPhysics.CollisionAPI.Apply(prim)
    if is_mesh:
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("none")
    UsdShade.MaterialBindingAPI(prim).Bind(material)


def author_usd(prims, out_path):
    """Write a plan to a new USD file (overwrites)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    paths = [p["path"] for p in prims]
    dup = sorted({x for x in paths if paths.count(x) > 1})
    if dup:
        raise ValueError(f"duplicate prim paths: {dup[:10]}")
    if os.path.exists(out_path):
        os.remove(out_path)
    stage = Usd.Stage.CreateNew(out_path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    groups = set()
    for p in paths:
        parts = p.strip("/").split("/")
        groups.update("/" + "/".join(parts[:n]) for n in range(2, len(parts)))
    for g in sorted(groups):
        UsdGeom.Xform.Define(stage, g)
    mat = UsdShade.Material.Define(stage, "/World/StaticMaterial")
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(STATIC_FRICTION)
    api.CreateDynamicFrictionAttr(DYNAMIC_FRICTION)
    api.CreateRestitutionAttr(RESTITUTION)
    for p in prims:
        k = p["kind"]
        if k in ("box", "obox"):
            g = UsdGeom.Cube.Define(stage, p["path"])
            g.CreateSizeAttr(2.0)
            g.CreateExtentAttr([(-1, -1, -1), (1, 1, 1)])
            x = UsdGeom.Xformable(g)
            if k == "box":
                c = ((p["xmin"] + p["xmax"]) / 2, (p["ymin"] + p["ymax"]) / 2, (p["zmin"] + p["zmax"]) / 2)
                size = (p["xmax"] - p["xmin"], p["ymax"] - p["ymin"], p["zmax"] - p["zmin"])
                x.AddTranslateOp().Set(Gf.Vec3d(*c))
            else:
                size = p["size"]
                x.AddTranslateOp().Set(Gf.Vec3d(*p["c"]))
                x.AddRotateXYZOp().Set(Gf.Vec3f(*p["rot"]))
            x.AddScaleOp().Set(Gf.Vec3f(*(v / 2.0 for v in size)))
            _color(g, p["color"])
            _collide(g.GetPrim(), mat)
        elif k == "cyl":
            g = UsdGeom.Cylinder.Define(stage, p["path"])
            g.CreateAxisAttr(p.get("axis", "Z"))
            g.CreateRadiusAttr(p["r"])
            g.CreateHeightAttr(p["h"])
            r, h = p["r"], p["h"]
            ext = {"X": (h / 2, r, r), "Y": (r, h / 2, r), "Z": (r, r, h / 2)}[p.get("axis", "Z")]
            g.CreateExtentAttr([tuple(-v for v in ext), ext])
            x = UsdGeom.Xformable(g)
            x.AddTranslateOp().Set(Gf.Vec3d(*p["c"]))
            if any(p.get("rot", (0, 0, 0))):
                x.AddRotateXYZOp().Set(Gf.Vec3f(*p["rot"]))
            _color(g, p["color"])
            _collide(g.GetPrim(), mat)
        elif k == "mesh":
            g = UsdGeom.Mesh.Define(stage, p["path"])
            g.CreatePointsAttr([Gf.Vec3f(*v) for v in p["points"]])
            g.CreateFaceVertexCountsAttr([len(f) for f in p["faces"]])
            g.CreateFaceVertexIndicesAttr([i for f in p["faces"] for i in f])
            xs, ys, zs = zip(*p["points"])
            g.CreateExtentAttr([(min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))])
            _color(g, p["color"])
            _collide(g.GetPrim(), mat, is_mesh=True)
        elif k == "marker":
            g = UsdGeom.Sphere.Define(stage, p["path"])
            g.CreateRadiusAttr(p["r"])
            g.CreateExtentAttr([(-p["r"],) * 3, (p["r"],) * 3])
            UsdGeom.Xformable(g).AddTranslateOp().Set(Gf.Vec3d(p["x"], p["y"], p["z"] + p["r"]))
            _color(g, p["color"])
        else:
            raise ValueError(f"unknown prim kind {k!r} at {p['path']}")
    stage.GetRootLayer().Save()


def world_bboxes(out_path):
    """{path: ((xmin,ymin,zmin),(xmax,ymax,zmax))} for every gprim of a saved stage."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(out_path)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    out = {}
    for pr in stage.Traverse():
        if pr.IsA(UsdGeom.Gprim):
            r = cache.ComputeWorldBound(pr).ComputeAlignedRange()
            out[pr.GetPath().pathString] = (tuple(r.GetMin()), tuple(r.GetMax()))
    return out


def basic_checks(out_path, prims, check):
    """Units, prim count, collider coverage (markers excepted), no rigid bodies.
    `check(name, ok, detail)` records each result."""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(out_path)
    gprims = [pr for pr in stage.Traverse() if pr.IsA(UsdGeom.Gprim)]
    markers = {p["path"] for p in prims if p["kind"] == "marker"}
    check("stage units", UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1.0,
          f"up={UsdGeom.GetStageUpAxis(stage)} mpu={UsdGeom.GetStageMetersPerUnit(stage)}")
    check("prim count", len(gprims) == len(prims), f"{len(gprims)} gprims / {len(prims)} planned")
    missing = [pr.GetPath().pathString for pr in gprims if pr.GetPath().pathString not in markers
               and not pr.HasAPI(UsdPhysics.CollisionAPI)]
    check("collider coverage", not missing, f"missing={missing[:5]}" if missing else "all non-marker gprims")
    rb = [pr.GetPath().pathString for pr in stage.Traverse() if pr.HasAPI(UsdPhysics.RigidBodyAPI)]
    check("no rigid bodies", not rb, str(rb[:5]) if rb else "")


def import_pxr_or_kit():
    """Import pxr; fall back to a headless Isaac SimulationApp. Returns the app (or None)."""
    try:
        import pxr  # noqa: F401
        return None
    except ImportError:
        from isaacsim import SimulationApp
        return SimulationApp({"headless": True})
