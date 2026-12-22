"""Optical properties of the connector material (struts, polymer links, frames).

Only broadband (solar-weighted) values are used:

* ``transmittance`` tau: fraction of light passing through a connector. A
  connector shades a panel by a factor ``1 - tau``.
* ``reflectance`` rho: fraction scattered diffusely. Connectors in the light
  send ``rho`` of the intercepted light to nearby panels (one bounce).
* ``absorptance`` = 1 - tau - rho: turns into heat in the connector.
* ``emissivity`` (thermal IR): not used by the optical model; exported with
  the design for thermal post-processing.

The presets are rough literature values for typical grades; check a datasheet
for your exact material, thickness and colour.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Material:
    name: str = "clear polycarbonate"
    transmittance: float = 0.85
    reflectance: float = 0.09
    emissivity: float = 0.90
    density: float = 1200.0       # kg/m^3, for the reported connector mass

    def __post_init__(self):
        for k in ("transmittance", "reflectance", "emissivity"):
            v = getattr(self, k)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{k} must be between 0 and 1 (got {v})")
        if self.transmittance + self.reflectance > 1.0 + 1e-9:
            raise ValueError("transmittance + reflectance cannot exceed 1")

    @property
    def absorptance(self) -> float:
        return max(0.0, 1.0 - self.transmittance - self.reflectance)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        if isinstance(d, str):
            return PRESETS[d]
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


PRESETS = {
    "clear polycarbonate": Material("clear polycarbonate", 0.85, 0.09, 0.90, 1200),
    "clear acrylic (PMMA)": Material("clear acrylic (PMMA)", 0.90, 0.07, 0.90, 1180),
    "PTFE film (translucent)": Material("PTFE film (translucent)", 0.60, 0.35, 0.85, 2200),
    "white PVC": Material("white PVC", 0.02, 0.80, 0.90, 1400),
    "black ABS": Material("black ABS", 0.0, 0.05, 0.92, 1050),
    "PETG (natural)": Material("PETG (natural)", 0.80, 0.10, 0.90, 1270),
    "anodised aluminium": Material("anodised aluminium", 0.0, 0.75, 0.80, 2700),
    "polished aluminium": Material("polished aluminium", 0.0, 0.88, 0.05, 2700),
    "carbon fibre": Material("carbon fibre", 0.0, 0.06, 0.88, 1600),
}
