"""High-level library API.

    import solaroptimize as so

    scene = so.Scene(width=2, depth=2, height=2,
                     lights=[so.SunPath(39.77, -86.16, period="year"),
                             so.PointLight(azimuth=90, elevation=10, distance=5, irradiance=300)],
                     panels=so.PanelSpec(count=30, total_area=3.0),
                     connection=so.Connection("connected", so.materials.PRESETS["clear polycarbonate"]))
    result = so.optimize(scene, iterations=800)
    print(result.summary())
    result.save("design.json"); result.save_obj("design.obj")
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np

from . import export
from . import geometry as geo
from .model import evaluate
from .baseline import baselines as _baselines
from .baseline import compare as _compare
from .optimizer import Snapshot, SwarmOptimizer
from .scene import Scene, Settings
from .supports import SupportBackendError, SupportResult, generate_supports, solid_model


@dataclass
class Result:
    """An optimised (or evaluated) design."""

    scene: Scene
    params: np.ndarray            # (N,5): x, y, z, azimuth, elevation (radians)
    power: float                  # time-averaged electrical power, W (exact shadows)
    panel_power: np.ndarray
    panel_reflected: np.ndarray
    iteration: int = 0
    history: Optional[list] = None
    supports: Optional[SupportResult] = None
    power_without_supports: Optional[float] = None

    # ---- derived quantities
    @property
    def side(self) -> float:
        return self.scene.panels.effective_side()

    @property
    def n_surfaces(self) -> int:
        return len(self.params)

    @property
    def area(self) -> float:
        """Total PV area (m^2)."""
        return self.n_surfaces * self.side ** 2

    @property
    def period_hours(self) -> Optional[float]:
        return self.scene.light_samples().meta.get("period_hours")

    @property
    def energy_kwh(self) -> Optional[float]:
        """Energy over the light period (sun or path sources), kWh."""
        h = self.period_hours
        return None if h is None else self.power * h / 1000

    @property
    def connectors(self) -> dict:
        e, a, b, L = geo.connector_tree(self.params, self.side) if self.scene.connection.connected else (
            np.zeros((0, 2), int), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))
        return {"edges": e, "a": a, "b": b, "length": L}

    @property
    def connected(self) -> bool:
        c = self.scene.connection
        return (not c.connected) or geo.is_connected(self.params, self.side, c.max_length)

    @property
    def intersections(self) -> int:
        return int(np.triu(geo.intersecting_pairs(self.params, self.side)).sum())

    def frames(self):
        """(normal, u, v) unit vectors of every panel."""
        return geo.frames(self.params)

    def corners(self):
        return geo.corners(self.params, self.side)

    # ---- supports
    def add_supports(self, generator: Optional[str] = None, **overrides) -> "Result":
        """Generate support structures down to the base and re-evaluate with their shading (in place).

        ``generator`` / ``overrides`` change the scene's ``Supports`` settings for this call, e.g.
        ``result.add_supports("block", overhang_angle=50)``.
        """
        sup = replace(self.scene.supports, **({"generator": generator} if generator else {}), **overrides)
        conn = self.connectors if self.scene.connection.connected else None
        self.supports = generate_supports(self.params, self.side, sup, conn, self.scene.connection.width,
                                          self.scene.connection.connected)
        bare = self.scene.copy()
        bare.supports.enabled = False
        self.power_without_supports = _evaluate_params(bare, self.params)["power"]
        ev = _evaluate_params(self.scene, self.params, self.supports)
        self.power, self.panel_power, self.panel_reflected = ev["power"], ev["panel_power"], ev["panel_reflected"]
        return self

    # ---- baselines
    def baselines(self) -> dict:
        """Flat panel on each face of the box (whole face, and same PV area as the design)."""
        return _baselines(self.scene, self.area)

    def comparison(self) -> dict:
        """Gain of this design over the best flat-face baselines."""
        return _compare(self.power, self.baselines(), self.area)

    def summary(self) -> str:
        lines = [f"{self.power:.1f} W average from {self.n_surfaces} surfaces "
                 f"({self.area:.3f} m^2, side {self.side:.3f} m)"]
        if self.energy_kwh is not None:
            lines.append(f"{self.energy_kwh:.2f} kWh over {self.period_hours:.1f} h of light")
        if self.scene.connection.connected:
            L = self.connectors["length"]
            lines.append(f"connected: {self.connected}, {len(L)} connectors, total {L.sum():.3f} m "
                         f"of {self.scene.connection.material.name}, reflected gain {self.panel_reflected.sum():.2f} W")
        if self.supports is not None:
            lines.append(self.supports.summary() +
                         f"; power without supports {self.power_without_supports:.1f} W")
        cmp = self.comparison()
        lines.append(f"vs flat panel on the best face ({cmp['best_face']}, whole face): "
                     f"{cmp['best_face_power']:.1f} W -> {100 * (cmp['gain_vs_best_face'] or 0):+.1f}%")
        if "best_equal_area_power" in cmp:
            lines.append(f"vs flat panel of equal area on the best face ({cmp['best_equal_area_face']}): "
                         f"{cmp['best_equal_area_power']:.1f} W -> {100 * (cmp['gain_vs_equal_area'] or 0):+.1f}%")
        lines.append(f"intersections: {self.intersections}")
        return "\n".join(lines)

    # ---- export
    def to_dict(self) -> dict:
        return export.design_dict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def save(self, path):
        """Save design + scene as JSON (re-load with ``solaroptimize.load``)."""
        with open(path, "w") as f:
            f.write(self.to_json())

    def save_obj(self, path):
        with open(path, "w") as f:
            f.write(export.to_obj(self))

    def save_csv(self, path):
        with open(path, "w") as f:
            f.write(export.to_csv(self.params))

    def solid(self):
        """trimesh of surfaces (as slabs), connectors and supports, ready for slicing / printing."""
        import trimesh
        conn = self.connectors if self.scene.connection.connected else None
        parts = [solid_model(self.params, self.side, conn, self.scene.connection.width,
                             self.scene.supports.panel_thickness)]
        if self.supports is not None:
            parts.append(self.supports.mesh)
        return trimesh.util.concatenate(parts)

    def save_stl(self, path):
        """STL of the whole physical model (needs trimesh)."""
        self.solid().export(path)


def _evaluate_params(scene, params, supports: Optional[SupportResult] = None):
    opt = SwarmOptimizer.__new__(SwarmOptimizer)  # light-weight: reuse the optics builder
    opt.scene, opt.params = scene, np.asarray(params, float).reshape(-1, 5)
    opt.light = scene.light_samples()
    o = opt.optics()
    if supports is not None:
        # exact supports replace the optimisation-time approximation
        sc2 = scene.copy()
        sc2.supports.aware = False
        opt.scene = sc2
        o = opt.optics()
        from .model import Struts
        o.struts = Struts.concat([o.struts, supports.rods])
        o.support_mesh = supports.groups() or None
        o.support_transmittance = supports.material.transmittance
    return evaluate(opt.params, o)


def _from_params(scene, params, iteration=0, history=None, supports=None) -> Result:
    params = np.asarray(params, float).reshape(-1, 5)
    ev = _evaluate_params(scene, params, supports)
    return Result(scene, params.copy(), ev["power"], ev["panel_power"], ev["panel_reflected"], iteration, history,
                  supports)


def evaluate_design(scene: Scene, params, supports: Optional[SupportResult] = None) -> Result:
    """Exact-shadow evaluation of a given design (array of shape (N,5)), optionally with generated supports."""
    r = _from_params(scene, params, supports=supports)
    if supports is not None:
        bare = scene.copy()
        bare.supports.enabled = False
        r.power_without_supports = _evaluate_params(bare, params)["power"]
    return r


def optimize(scene: Scene | None = None, settings: Settings | None = None, *,
             iterations: Optional[int] = None, seed: Optional[int] = None,
             callback: Optional[Callable[[Snapshot], None]] = None, initial=None, supports: bool = True,
             **settings_kw) -> Result:
    """Run SV-Flow and return the best feasible design found.

    ``settings_kw`` overrides individual ``Settings`` fields, e.g.
    ``optimize(scene, iterations=800, repulsion=1.0)``. If ``scene.supports.enabled``,
    supports are generated for the final design (``supports=False`` skips that).
    """
    scene = scene or Scene()
    st = settings or Settings()
    for k, v in settings_kw.items():
        if not hasattr(st, k):
            raise TypeError(f"unknown setting {k!r}")
        setattr(st, k, v)
    if iterations is not None:
        st.iterations = iterations
    if seed is not None:
        st.seed = seed
    opt = SwarmOptimizer(scene, st, initial)
    opt.run(st.iterations, callback)
    params, _, it = opt.best if opt.best is not None else (opt.params, None, opt.iteration)
    result = _from_params(scene, params, it, list(opt.history))
    if scene.supports.enabled and supports:
        try:
            result.add_supports()
        except (ImportError, SupportBackendError) as e:
            warnings.warn(f"{e}; falling back to built-in column supports")
            result.add_supports("columns")
    return result


def load(path) -> Result:
    """Load a design saved with ``Result.save``."""
    with open(path) as f:
        d = json.load(f)
    scene = Scene.from_dict(d["scene"])
    params = np.array([[*p["center"], p["azimuth_rad"], p["elevation_rad"]] for p in d["panels"]])
    return _from_params(scene, params)
