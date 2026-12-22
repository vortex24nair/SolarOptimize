"""Scene description: the box, the panels and their constraints, the lights and the connectors.

Everything here is plain dataclasses that round-trip through ``to_dict`` /
``from_dict``, so a scene can be saved as JSON, edited by hand, loaded by the
GUI (``solaroptimize gui --scene scene.json``) or built in Python.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .light import LightSamples, PointLight, combine, light_from_dict
from .materials import Material
from .supports import Supports


@dataclass
class PanelSpec:
    """The solar surfaces and the constraints on them.

    count
        Number of separate solar surfaces (square panels). Fixed unless
        ``auto_grow`` is on.
    side
        Side length of each square (m). Ignored if ``total_area`` is set.
    total_area
        Constrain the total PV area (m^2). The side becomes
        ``sqrt(total_area / count)``, so ``count`` and ``total_area`` together
        say how many surfaces the area is split into.
    target_power, auto_grow
        Add or remove panels until the average power meets ``target_power`` (W),
        within ``min_count`` .. ``max_count`` surfaces and ``max_total_area`` m^2.
    """

    count: int = 48
    side: float = 0.4
    total_area: Optional[float] = None
    efficiency: float = 0.20
    bifacial: bool = False
    samples_per_side: int = 3
    target_power: float = 0.0
    auto_grow: bool = False
    min_count: int = 1
    max_count: int = 120
    max_total_area: Optional[float] = None

    def effective_side(self) -> float:
        if self.total_area:
            return math.sqrt(self.total_area / max(1, self.count))
        return self.side

    def count_limits(self):
        s2 = self.effective_side() ** 2
        hi = self.max_count
        if self.max_total_area:
            hi = min(hi, int(math.floor(self.max_total_area / s2 + 1e-9)))
        return max(1, self.min_count), max(1, hi)


@dataclass
class Connection:
    """Optionally join all panels into **one connected structure**.

    mode
        ``"separate"``: free-floating panels. ``"connected"``: every panel is
        linked to the structure by connectors (a minimum spanning tree between
        the panels' nearest edge points), and no connector may be longer
        than ``max_length``. ``max_length=0`` means panels must touch.
    material
        Optical properties of the connectors (see ``solaroptimize.materials``).
    width
        Connector diameter (m). Connectors are modelled as round struts that
        shade panels (by ``1 - transmittance``) and scatter light onto them
        (by ``reflectance``).
    """

    mode: str = "separate"
    material: Material = field(default_factory=Material)
    width: float = 0.02
    max_length: float = 0.25
    reflections: bool = True

    @property
    def connected(self) -> bool:
        return self.mode == "connected"

    def to_dict(self):
        d = asdict(self)
        d["material"] = self.material.to_dict()
        return d


@dataclass
class Settings:
    """SV-Flow optimiser settings."""

    iterations: int = 600
    lr_position: float = 0.02      # fraction of box size per step (Adam)
    lr_angle: float = 0.05         # radians per step (Adam)
    repulsion: float = 0.6         # Stein kernel repulsion
    kernel_coupling: float = 0.0   # 0 = independent panels, 1 = full SVGD gradient smoothing
    sharpness_start: float = 6.0   # soft-shadow sharpness at the start ...
    sharpness_end: float = 120.0   # ... and at the end of annealing
    anneal_iters: int = 400
    grow_every: int = 30
    seed: int = 1
    step_delay_ms: float = 25.0    # GUI only

    def to_dict(self):
        return asdict(self)


@dataclass
class Scene:
    """A complete optimisation problem."""

    width: float = 2.0    # x (m)
    depth: float = 2.0    # y (m)
    height: float = 2.0   # z (m)
    lights: list = field(default_factory=lambda: [PointLight()])
    panels: PanelSpec = field(default_factory=PanelSpec)
    connection: Connection = field(default_factory=Connection)
    supports: Supports = field(default_factory=Supports)

    # ------------------------------------------------------------ helpers
    def box(self) -> np.ndarray:
        return np.array([self.width, self.depth, self.height], float)

    def center(self) -> np.ndarray:
        return self.box() / 2

    def light_samples(self) -> LightSamples:
        L = combine(self.lights, tuple(self.center()))
        if len(L) == 0:
            raise ValueError("The scene has no enabled light sources.")
        return L

    def copy(self) -> "Scene":
        return copy.deepcopy(self)

    # ------------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        return {
            "width": self.width, "depth": self.depth, "height": self.height,
            "lights": [l.to_dict() for l in self.lights],
            "panels": asdict(self.panels),
            "connection": self.connection.to_dict(),
            "supports": self.supports.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scene":
        d = dict(d)
        lights = [light_from_dict(x) for x in d.get("lights", [{"type": "point"}])]
        pd = d.get("panels", {})
        panels = PanelSpec(**{k: v for k, v in pd.items() if k in PanelSpec.__dataclass_fields__})
        cd = dict(d.get("connection", {}))
        mat = Material.from_dict(cd.pop("material", {}))
        conn = Connection(material=mat, **{k: v for k, v in cd.items() if k in Connection.__dataclass_fields__})
        sup = Supports.from_dict(d.get("supports", {}))
        return cls(float(d.get("width", 2)), float(d.get("depth", 2)), float(d.get("height", 2)), lights, panels, conn, sup)

    def to_json(self, path=None, indent=2) -> str:
        s = json.dumps(self.to_dict(), indent=indent)
        if path:
            with open(path, "w") as f:
                f.write(s)
        return s

    @classmethod
    def from_json(cls, text_or_path: str) -> "Scene":
        s = text_or_path
        if not s.lstrip().startswith("{"):
            with open(s) as f:
                s = f.read()
        return cls.from_dict(json.loads(s))


def settings_from_dict(d: dict) -> Settings:
    return Settings(**{k: v for k, v in (d or {}).items() if k in Settings.__dataclass_fields__})
