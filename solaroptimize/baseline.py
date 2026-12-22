"""Baselines: one flat solar panel on a face of the bounding box.

For each of the six faces we evaluate, under exactly the same lights, efficiency and
time weighting as the optimised design:

* ``full``: a flat panel covering the whole face, and
* ``equal_area``: a centred flat panel with the same PV area as the design (capped at
  the face area), so the comparison is per square metre of cells.

A single flat panel cannot shade itself, so these are evaluated without shadows.
"""
from __future__ import annotations

import numpy as np

from .model import rays_from_points

FACES = ("top", "south", "north", "east", "west", "bottom")


def _faces(W, D, H):
    """name -> (centre, normal, u, v, extent_u, extent_v). South = -y, east = +x."""
    return {
        "top": ((W / 2, D / 2, H), (0, 0, 1), (1, 0, 0), (0, 1, 0), W, D),
        "bottom": ((W / 2, D / 2, 0), (0, 0, -1), (1, 0, 0), (0, -1, 0), W, D),
        "south": ((W / 2, 0, H / 2), (0, -1, 0), (1, 0, 0), (0, 0, 1), W, H),
        "north": ((W / 2, D, H / 2), (0, 1, 0), (-1, 0, 0), (0, 0, 1), W, H),
        "east": ((W, D / 2, H / 2), (1, 0, 0), (0, 1, 0), (0, 0, 1), D, H),
        "west": ((0, D / 2, H / 2), (-1, 0, 0), (0, -1, 0), (0, 0, 1), D, H),
    }


def flat_panel_power(center, normal, u, v, a, b, light, efficiency, bifacial=False, g=24):
    c, n, u, v = (np.asarray(x, float) for x in (center, normal, u, v))
    f = (np.arange(g) + 0.5) / g - 0.5
    A, B = np.meshgrid(f * a, f * b, indexing="ij")
    pts = c + A.reshape(-1, 1) * u + B.reshape(-1, 1) * v
    r = rays_from_points(pts, light)
    cos = (r.dirn * n).sum(-1)
    cos = np.abs(cos) if bifacial else np.maximum(cos, 0.0)
    dA = a * b / g ** 2
    return float((efficiency * dA * r.E * cos * light.weight).sum())


def baselines(scene, design_area=None):
    """List of dicts (one per face) plus the best face for both comparisons."""
    L = scene.light_samples()
    ps = scene.panels
    out = []
    for name, (c, n, u, v, a, b) in _faces(scene.width, scene.depth, scene.height).items():
        face_area = a * b
        full = flat_panel_power(c, n, u, v, a, b, L, ps.efficiency, ps.bifacial)
        row = {"face": name, "face_area": face_area, "full_power": full}
        if design_area:
            k = min(1.0, (design_area / face_area) ** 0.5)
            row["equal_area"] = min(design_area, face_area)
            row["equal_area_power"] = flat_panel_power(c, n, u, v, a * k, b * k, L, ps.efficiency, ps.bifacial)
        out.append(row)
    best_full = max(out, key=lambda r: r["full_power"])
    best_eq = max(out, key=lambda r: r.get("equal_area_power", -1)) if design_area else None
    return {"faces": out, "best_full": best_full, "best_equal_area": best_eq}


def compare(power, base, design_area=None) -> dict:
    """Ratios of a design's power to the best flat-face baselines (and per m^2 of PV if the area is given)."""
    bf = base["best_full"]
    res = {"best_face": bf["face"], "best_face_power": bf["full_power"],
           "gain_vs_best_face": power / bf["full_power"] - 1 if bf["full_power"] > 0 else None,
           "best_face_w_per_m2": bf["full_power"] / bf["face_area"]}
    if design_area:
        res["design_w_per_m2"] = power / design_area
    be = base.get("best_equal_area")
    if be:
        res.update({"best_equal_area_face": be["face"], "best_equal_area_power": be["equal_area_power"],
                    "gain_vs_equal_area": power / be["equal_area_power"] - 1 if be["equal_area_power"] > 0 else None})
    return res
