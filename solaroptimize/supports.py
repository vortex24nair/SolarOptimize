"""Support structures down to the base (z = 0), like supports in 3D printing.

Generators
----------
``"grid"``     PySLM ``GridBlockSupportGenerator``: a sparse truss lattice under every overhang
``"block"``    PySLM ``BlockSupportGenerator``: solid blocks under every overhang
``"columns"``  built-in: round columns from each overhanging surface down to whatever lies
               below (another surface or the base); needs no extra libraries

PySLM (https://github.com/drlukeparry/pyslm, LGPL-2.1) is an open-source library for
additive-manufacturing build preparation. Its support generator detects overhangs
(faces whose downward normal is within ``overhang_angle`` of straight down), projects
them down onto the part or the build plate with OpenGL height maps, and builds block or
truss-grid support volumes. Install it with ``pip install 'solaroptimize[supports]'``. It
needs an OpenGL context: on a desktop this works out of the box; on a headless Linux box
run under ``xvfb-run``.

Supports shade the panels. During optimisation (``Supports.aware``) they are approximated
by vertical rods under every overhanging surface (fast, and they enter the soft-shadow
gradient). After optimisation ``generate_supports`` builds the real support mesh and
``evaluate_design(..., supports=...)`` ray-traces it exactly, with the support material's
transmittance applied each time a ray passes through a support wall.
"""
from __future__ import annotations

import builtins
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from . import geometry as geo
from .materials import PRESETS, Material


@dataclass
class Supports:
    """Support settings (part of a ``Scene``)."""

    enabled: bool = False
    generator: str = "grid"          # "grid" | "block" | "columns"
    overhang_angle: float = 45.0     # degrees from straight down that still needs support
    material: Material = field(default_factory=lambda: Material(**PRESETS["PETG (natural)"].to_dict()))
    column_width: float = 0.02       # columns generator + optimisation-time approximation (m)
    grid_spacing: float = 0.06       # truss grid spacing (m)
    truss_width: float = 0.003       # truss wall thickness (m)
    resolution: float = 0.01         # PySLM ray-projection resolution (m)
    panel_thickness: float = 0.005   # slab thickness used to build the solid model (m)
    anchors: int = 3                 # legs from a connected structure to the base (separate: one per surface)
    aware: bool = True               # include approximate support shading while optimising

    def to_dict(self):
        d = asdict(self)
        d["material"] = self.material.to_dict()
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        mat = Material.from_dict(d.pop("material", PRESETS["PETG (natural)"].to_dict()))
        return cls(material=mat, **{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ------------------------------------------------------------- overhangs
def overhang_mask(params, overhang_angle):
    """Surfaces whose downward-facing side is within ``overhang_angle`` of straight down."""
    n, _, _ = geo.frames(params)
    return np.abs(n[:, 2]) >= math.cos(math.radians(overhang_angle)) - 1e-12


def drop_points(params, side):
    """Support attachment points: 2x2 grid on each surface (N,4,3)."""
    _, u, v = geo.frames(params)
    off = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * side / 4
    return params[:, None, :3] + off[None, :, 0:1] * u[:, None] + off[None, :, 1:2] * v[:, None]


def first_hit_below(points, params, side, skip):
    """Height of the first surface straight below each point (0 = the base)."""
    from .light import LightSamples
    from .model import Rays

    P = len(points)
    down = np.broadcast_to([0.0, 0.0, -1.0], (P, 3))
    n, u, v = geo.frames(params)
    c = params[:, :3]
    denom = down @ n.T
    num = ((c[None] - points[:, None]) * n[None]).sum(-1)
    small = np.abs(denom) < 1e-9
    t = num / np.where(small, 1.0, denom)
    hit = points[:, None] + t[..., None] * down[:, None] - c[None]
    inside = (np.abs((hit * u[None]).sum(-1)) < side / 2) & (np.abs((hit * v[None]).sum(-1)) < side / 2)
    ok = ~small & (t > 1e-6) & inside
    ok[np.arange(P), skip] = False
    t = np.where(ok, t, np.inf).min(1)
    return np.where(np.isfinite(t), points[:, 2] - t, 0.0)


def anchor_points(params, side, n_anchors=3, connected=True):
    """Where the legs that hold the structure up start: (points (K,3), owner panel (K,)).

    Separate surfaces each get a leg under their lowest corner. A connected structure gets
    ``n_anchors`` legs: the lowest corner overall, then farthest-point sampling in plan view
    that prefers low corners (a tripod by default).
    """
    if len(params) == 0:
        return np.zeros((0, 3)), np.zeros(0, int)
    cor = geo.corners(params, side)
    low = cor[np.arange(len(params)), cor[:, :, 2].argmin(1)]          # lowest corner per surface
    low = low + (params[:, None, :3][:, 0] - low) * 0.05                # pull 5 % inwards, onto the surface
    if not connected:
        return low, np.arange(len(params))
    k = int(min(max(1, n_anchors), len(params)))
    zmin, span = low[:, 2].min(), max(np.ptp(low[:, :2], 0).max(), 1e-9)
    chosen = [int(low[:, 2].argmin())]
    while len(chosen) < k:
        dxy = np.linalg.norm(low[:, None, :2] - low[None, chosen, :2], axis=-1).min(1) / span
        score = dxy - (low[:, 2] - zmin) / span
        score[chosen] = -np.inf
        chosen.append(int(score.argmax()))
    idx = np.array(chosen)
    return low[idx], idx


def _rods_down(pts, owner, params, side):
    zb = first_hit_below(pts, params, side, owner)
    top, bot = pts.copy(), pts.copy()
    bot[:, 2] = zb
    keep = top[:, 2] - bot[:, 2] > 1e-4
    return top[keep], bot[keep], owner[keep]


def approx_struts(params, side, sup: Supports, connected=True):
    """Vertical rods standing in for the supports during optimisation (anchors + overhang supports)."""
    from .model import Struts

    if len(params) == 0:
        return None
    tau = sup.material.transmittance
    parts = []
    ap, ao = anchor_points(params, side, sup.anchors, connected)
    t, b, o = _rods_down(ap, ao, params, side)
    if len(t):
        parts.append(Struts(t, b, sup.column_width / 2, 1 - tau, sup.material.reflectance,
                            np.stack([o, np.full(len(o), -1)], 1)))
    mask = overhang_mask(params, sup.overhang_angle)
    if not mask.any():
        return Struts.concat(parts)
    # one rod under the centre of every overhanging surface (cheap enough to sit in the
    # gradient loop): a thin rod for columns, a fat partly transparent one for blocks/grids
    idx = np.nonzero(mask)[0]
    top, bot, owner = _rods_down(params[idx, :3].copy(), idx, params, side)
    if sup.generator == "columns":
        radius, opacity = sup.column_width, 1 - tau          # stands in for 4 columns
    else:
        radius = side * 0.35
        if sup.generator == "block":
            opacity = 1 - tau
        else:  # truss grid: a ray crosses ~ (2 r / spacing) sheet walls
            walls = max(1.0, 2 * radius / max(sup.grid_spacing, 1e-6))
            opacity = 1 - tau ** walls
    parts.append(Struts(top, bot, radius, opacity, sup.material.reflectance,
                        np.stack([owner, np.full(len(owner), -1)], 1)))
    return Struts.concat(parts)
    idx = np.nonzero(mask)[0]
    pts = drop_points(params[idx], side).reshape(-1, 3)
    owner = np.repeat(idx, 4)
    zb = first_hit_below(pts, params, side, owner)
    top = pts.copy()
    bot = pts.copy()
    bot[:, 2] = zb
    keep = top[:, 2] - bot[:, 2] > 1e-4
    tau = sup.material.transmittance
    if sup.generator == "columns":
        radius, opacity = sup.column_width / 2, 1 - tau
    else:  # a block (or truss lattice) under a quarter of the surface
        radius = side / 4
        walls = 1.0 if sup.generator == "block" else max(1.0, (side / 2) / max(sup.grid_spacing, 1e-6))
        opacity = 1 - tau ** walls if sup.generator == "grid" else 1 - tau
        if sup.generator == "grid":
            fill = min(1.0, 2 * sup.truss_width / max(sup.grid_spacing, 1e-6) * walls)
            opacity = opacity * min(1.0, 0.5 + fill)
    owners = np.stack([owner, np.full(len(owner), -1)], 1)
    parts.append(Struts(top[keep], bot[keep], radius, opacity, sup.material.reflectance, owners[keep]))
    return Struts.concat(parts)


# ---------------------------------------------------------- solid model
def solid_model(params, side, connectors=None, connector_width=0.02, thickness=0.005):
    """Closed trimesh of the design: surfaces as slabs behind their front face, connectors as prisms."""
    import trimesh

    n, u, v = geo.frames(params)
    meshes = []
    for i in range(len(params)):
        box = trimesh.creation.box((side, side, thickness))
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2] = u[i], v[i], n[i]
        T[:3, 3] = params[i, :3] - n[i] * thickness / 2
        box.apply_transform(T)
        meshes.append(box)
    if connectors is not None:
        for a, b in zip(connectors["a"], connectors["b"]):
            L = np.linalg.norm(b - a)
            if L < 1e-6:
                continue
            meshes.append(trimesh.creation.cylinder(radius=connector_width / 2, segment=np.array([a, b]), sections=8))
    return trimesh.util.concatenate(meshes) if meshes else trimesh.Trimesh()


# ------------------------------------------------------ PySLM integration
class SupportBackendError(RuntimeError):
    """PySLM is installed but cannot open an OpenGL context."""


_patched = False


def _patch_pyslm():
    """Small compatibility shims for PySLM 0.6 (see docs/METHOD.md, 'Supports')."""
    global _patched
    if _patched:
        return
    from pyslm.support import render
    import pyslm.support.gridBlockSupport as gbs

    def project(mesh, resolution=0.05, flipDir=False, bbox=None):
        out = None
        if mesh is not None and len(mesh.faces):
            c = render.Canvas(mesh, resolution, flipDir, bbox)
            c.rgb = None
            c.show(visible=True)
            for _ in range(10):  # pyglet/egl backends draw asynchronously
                c.app.process_events()
                if c.rgb is not None:
                    break
            if c.rgb is None:
                class _E:
                    physical_size = c.physical_size
                if not hasattr(c, "finalSize"):
                    c.on_resize(_E)
                c.on_draw(None)
            out = None if c.rgb is None else c.rgb[:, :, 1]
            c.close()
        if out is None:  # nothing to project (e.g. no surface below): an empty height map
            ext = np.diff(bbox, axis=0).flatten() / resolution
            out = np.zeros((builtins.int(ext[1]), builtins.int(ext[0])), np.float32)
        return out

    render.projectHeightMap = project

    def _int(x=0, *a):  # numpy >= 2 refuses int() on 1-element arrays
        if not a and isinstance(x, np.ndarray):
            return builtins.int(x.reshape(-1)[0])
        return builtins.int(x, *a)

    gbs.int = _int

    # PySLM triangulates support walls with a hard-coded 4 mm^2 maximum triangle area, which
    # gives millions of faces at metre scale. Our surfaces are planar, so a coarser mesh is
    # exact; the area limit follows ``_tri_area`` (set per call from the resolution).
    from pyslm.support import geometry as sgeo
    orig_tri = sgeo.triangulatePolygonFromPaths

    def tri(exterior, interiors, triangle_args="pa4.000", *a, **k):
        if isinstance(triangle_args, str) and triangle_args.startswith("pa"):
            triangle_args = "pa{:.3f}".format(_tri_area[0])
        return orig_tri(exterior, interiors, triangle_args, *a, **k)

    sgeo.triangulatePolygonFromPaths = tri
    gbs.geometry.triangulatePolygonFromPaths = tri
    _patched = True


_tri_area = [400.0]


def _pyslm_supports(mesh_m, sup: Supports):
    import trimesh
    try:
        import pyslm
        import pyslm.support as ps
    except ImportError as e:
        raise ImportError("PySLM supports need: pip install 'solaroptimize[supports]' "
                          "(or use generator='columns')") from e
    _patch_pyslm()
    S = 1000.0  # PySLM tolerances are tuned for millimetres
    _tri_area[0] = max(4.0, (2 * sup.resolution * S) ** 2)
    mm = mesh_m.copy()
    mm.apply_scale(S)
    part = pyslm.Part("solaroptimize")
    part.setGeometryByMesh(mm)
    part.dropToPlatform = False
    if sup.generator == "grid":
        gen = ps.GridBlockSupportGenerator()
        gen.gridSpacing = [sup.grid_spacing * S] * 2
    else:
        gen = ps.BlockSupportGenerator()
    gen.rayProjectionResolution = sup.resolution * S
    gen.innerSupportEdgeGap = 1.0
    gen.outerSupportEdgeGap = 1.0
    gen.minimumAreaThreshold = 25.0
    gen.simplifyPolygonFactor = 0.5
    gen.triangulationSpacing = (2 * sup.resolution * S) ** 2   # max triangle area, mm^2
    try:
        blocks = gen.identifySupportRegions(part, sup.overhang_angle, True)
    except RuntimeError as e:
        if "backend" in str(e).lower():
            raise SupportBackendError(
                "PySLM needs an OpenGL window to project supports. On a desktop install a backend "
                "(pip install pyglet, or PyQt6); on a headless Linux machine run under `xvfb-run`. "
                f"Original error: {e}") from e
        raise
    meshes = []
    for blk in blocks:
        if sup.generator == "grid":
            blk.trussWidth = sup.truss_width * S
            blk.gridSpacing = [sup.grid_spacing * S] * 2
            blk.useUpperSupportTeeth = blk.useLowerSupportTeeth = False
            blk.useSupportSkin = blk.useSupportBorder = False
            g = blk.geometry()
        else:
            g = blk.supportVolume
        if g is not None and len(g.faces):
            g = g.copy()
            g.apply_scale(1 / S)
            meshes.append(g)
    return meshes


def prism_arrays(a, b, radius, sections=10):
    """(vertices, faces) of closed round rods from a[i] to b[i], in pure numpy."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    radius = np.broadcast_to(np.asarray(radius, float), (len(a),))
    V, F = [], []
    ang = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    for p, q, r in zip(a, b, radius):
        ax = q - p
        L = np.linalg.norm(ax)
        if L < 1e-9:
            continue
        ax = ax / L
        t = np.cross(ax, [0, 0, 1] if abs(ax[2]) < 0.9 else [1, 0, 0])
        t /= np.linalg.norm(t)
        w = np.cross(ax, t)
        ring = r * (np.cos(ang)[:, None] * t + np.sin(ang)[:, None] * w)
        base = sum(len(v) for v in V)
        V.append(np.vstack([p + ring, q + ring, p, q]))
        k = np.arange(sections)
        k2 = (k + 1) % sections
        bot_c, top_c = base + 2 * sections, base + 2 * sections + 1
        side = np.concatenate([np.stack([base + k, base + k2, base + sections + k2], 1),
                               np.stack([base + k, base + sections + k2, base + sections + k], 1)])
        caps = np.concatenate([np.stack([np.full(sections, bot_c), base + k2, base + k], 1),
                               np.stack([np.full(sections, top_c), base + sections + k, base + sections + k2], 1)])
        F.append(np.concatenate([side, caps]))
    if not V:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.vstack(V), np.vstack(F)


def _support_rods(params, side, sup: Supports, connected):
    """Legs (always) + columns under overhangs (``columns`` generator), as exact round rods."""
    from .model import Struts

    tau, rho, r = sup.material.transmittance, sup.material.reflectance, sup.column_width / 2
    ap, ao = anchor_points(params, side, sup.anchors, connected)
    tops, bots, owners = [], [], []
    t, b, o = _rods_down(ap, ao, params, side)
    tops.append(t); bots.append(b); owners.append(o)
    if sup.generator == "columns":
        mask = overhang_mask(params, sup.overhang_angle)
        if mask.any():
            idx = np.nonzero(mask)[0]
            t, b, o = _rods_down(drop_points(params[idx], side).reshape(-1, 3), np.repeat(idx, 4), params, side)
            tops.append(t); bots.append(b); owners.append(o)
    t, b, o = np.vstack(tops), np.vstack(bots), np.concatenate(owners)
    if len(t) == 0:
        return None
    return Struts(t, b, r, 1 - tau, rho, np.stack([o, np.full(len(o), -1)], 1))


@dataclass
class SupportResult:
    """Generated supports for a design.

    ``rods`` (legs and columns) are exact round rods and need no mesh library. ``meshes`` are
    PySLM truss-grid / block supports (trimesh objects, metres).
    """

    generator: str
    meshes: list
    material: Material
    seconds: float = 0.0
    wall_thickness: float = 0.003    # thickness of PySLM truss sheets (zero-thickness walls in the mesh)
    rods: object = None              # model.Struts

    def mesh_arrays(self):
        """(vertices, faces) of everything (rods as 10-sided prisms) without needing trimesh."""
        V, F, n = [], [], 0
        for m in self.meshes:
            V.append(np.asarray(m.vertices)); F.append(np.asarray(m.faces) + n); n += len(m.vertices)
        if self.rods is not None and len(self.rods):
            v, f = prism_arrays(self.rods.a, self.rods.b, self.rods.radius)
            V.append(v); F.append(f + n)
        if not V:
            return np.zeros((0, 3)), np.zeros((0, 3), int)
        return np.vstack(V), np.vstack(F)

    @property
    def mesh(self):
        """Everything as one trimesh (needs trimesh)."""
        import trimesh
        v, f = self.mesh_arrays()
        return trimesh.Trimesh(v, f, process=False)

    def groups(self):
        """PySLM meshes for exact ray casting: [(mesh, mode)], closed solids or open sheets."""
        if not self.meshes:
            return []
        import trimesh
        closed = [m for m in self.meshes if m.is_watertight]
        sheets = [m for m in self.meshes if not m.is_watertight]
        out = []
        if closed:
            out.append((trimesh.util.concatenate(closed), "closed"))
        if sheets:
            out.append((trimesh.util.concatenate(sheets), "sheet"))
        return out

    @property
    def rod_volume_m3(self) -> float:
        if self.rods is None or len(self.rods) == 0:
            return 0.0
        L = np.linalg.norm(self.rods.b - self.rods.a, axis=1)
        return float((np.pi * self.rods.radius ** 2 * L).sum())

    @property
    def volume_m3(self) -> float:
        """Rods analytically; PySLM solids by enclosed volume; truss sheets by area x wall thickness."""
        mesh_v = sum(abs(m.volume) if m.is_watertight else m.area * self.wall_thickness for m in self.meshes)
        return float(mesh_v) + self.rod_volume_m3

    @property
    def mass_kg(self) -> float:
        return self.volume_m3 * self.material.density

    @property
    def n_regions(self) -> int:
        return len(self.meshes) + (0 if self.rods is None else len(self.rods))

    def summary(self) -> str:
        return (f"{self.generator} supports: {self.n_regions} regions, {self.volume_m3 * 1e6:.0f} cm^3, "
                f"{self.mass_kg:.3f} kg of {self.material.name} ({self.seconds:.1f}s)")

    def to_dict(self, max_faces=250000):
        """Vertices/faces for display; PySLM meshes decimated if there are more than ``max_faces``."""
        meshes = self.meshes
        total = sum(len(m.faces) for m in meshes)
        if total > max_faces:
            try:
                import trimesh
                m = trimesh.util.concatenate(meshes).simplify_quadric_decimation(face_count=max_faces)
                meshes = [m]
            except Exception:
                pass
        v, f = SupportResult(self.generator, meshes, self.material, rods=self.rods).mesh_arrays()
        return {"generator": self.generator, "vertices": v.round(5).tolist(), "faces": f.tolist(),
                "volume_m3": self.volume_m3, "mass_kg": self.mass_kg, "n_regions": self.n_regions,
                "material": self.material.to_dict(), "seconds": self.seconds}


def generate_supports(params, side, sup: Supports, connectors=None, connector_width=0.02,
                      connected=None) -> SupportResult:
    """Build supports down to the base (z = 0).

    Always: legs that hold the structure up (``sup.anchors`` for a connected structure, one per
    surface otherwise). Plus, under every overhang steeper than ``sup.overhang_angle``: PySLM
    truss-grid or block supports, or built-in columns.
    """
    t0 = time.time()
    params = np.asarray(params, float)
    if connected is None:
        connected = connectors is not None
    if sup.generator not in ("grid", "block", "columns"):
        raise ValueError("generator must be 'grid', 'block' or 'columns'")
    rods = _support_rods(params, side, sup, connected)
    meshes = []
    if sup.generator in ("grid", "block"):
        try:
            import trimesh  # noqa: F401
            import pyslm  # noqa: F401
        except ImportError as e:
            raise ImportError(f"{sup.generator!r} supports use PySLM: pip install 'solaroptimize[supports]' "
                              f"(or use generator='columns'). Missing: {e.name}") from e
        model = solid_model(params, side, connectors, connector_width, sup.panel_thickness)
        meshes = _pyslm_supports(model, sup)
    return SupportResult(sup.generator, meshes, sup.material, time.time() - t0, sup.truss_width, rods)


def mesh_log_transmission(origins, dirs, tmax, mesh, transmittance, mode="closed"):
    """log transmission of rays through a support mesh: tau ** (number of wall crossings).

    ``mode="closed"``: solids, entering + leaving counts as one crossing; ``"sheet"``: every
    hit is a wall. ``mesh`` may also be a list of (mesh, mode) pairs (``SupportResult.groups()``).
    """
    shape = origins.shape[:-1]
    if isinstance(mesh, list):
        return sum((mesh_log_transmission(origins, dirs, tmax, m, transmittance, md) for m, md in mesh),
                   np.zeros(shape))
    if mesh is None or len(mesh.faces) == 0:
        return np.zeros(shape)
    o = origins.reshape(-1, 3)
    d = dirs.reshape(-1, 3)
    tm = np.broadcast_to(tmax, shape).reshape(-1)
    locs, ray_idx, _ = mesh.ray.intersects_location(o + d * 1e-6, d, multiple_hits=True)
    if len(ray_idx) == 0:
        return np.zeros(shape)
    dist = ((locs - o[ray_idx]) * d[ray_idx]).sum(-1)
    valid = dist < tm[ray_idx]
    hits = np.bincount(ray_idx[valid], minlength=len(o))
    crossings = np.ceil(hits / 2.0) if mode == "closed" else hits.astype(float)
    if transmittance <= 0:
        return np.where(crossings > 0, np.log(1e-7), 0.0).reshape(shape)
    return (crossings * np.log(transmittance)).reshape(shape)
