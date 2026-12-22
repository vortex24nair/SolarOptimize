"""Export designs to JSON, CSV and Wavefront OBJ (panels and connectors)."""
from __future__ import annotations

import numpy as np

from . import geometry as geo


def design_dict(result) -> dict:
    n, u, v = geo.frames(result.params)
    panels = [{
        "center": result.params[i, :3].round(6).tolist(),
        "normal": n[i].round(6).tolist(),
        "azimuth_rad": float(result.params[i, 3]),
        "elevation_rad": float(result.params[i, 4]),
        "power_w": float(result.panel_power[i]),
    } for i in range(len(result.params))]
    conn = result.connectors
    m = result.scene.connection.material
    r = result.scene.connection.width / 2
    length = float(conn["length"].sum())
    return {
        "format": "solaroptimize-design-1",
        "summary": {
            "power_w": result.power, "energy_kwh": result.energy_kwh, "period_hours": result.period_hours,
            "n_surfaces": result.n_surfaces, "panel_side_m": result.side, "pv_area_m2": result.area,
            "connected": result.connected, "intersections": result.intersections,
            "connector_length_m": length,
            "connector_mass_kg": length * np.pi * r ** 2 * m.density if result.scene.connection.connected else 0.0,
            "reflected_gain_w": float(result.panel_reflected.sum()),
            "power_without_supports_w": result.power_without_supports,
            "supports": None if result.supports is None else {
                "generator": result.supports.generator, "regions": result.supports.n_regions,
                "volume_m3": result.supports.volume_m3, "mass_kg": result.supports.mass_kg},
        },
        "baseline": result.comparison(),
        "baseline_faces": result.baselines()["faces"],
        "scene": result.scene.to_dict(),
        "panels": panels,
        "connectors": [{"panels": [int(e[0]), int(e[1])], "a": a.round(6).tolist(), "b": b.round(6).tolist(),
                        "length_m": float(L)} for e, a, b, L in zip(conn["edges"], conn["a"], conn["b"], conn["length"])],
    }


def to_obj(result) -> str:
    """Panels as quads (group ``panels``), connectors as square prisms (group ``connectors``)."""
    lines = ["# solaroptimize design", "o design", "g panels"]
    vi = 1
    for quad in geo.corners(result.params, result.side):
        for p in quad:
            lines.append(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        lines.append(f"f {vi} {vi + 1} {vi + 2} {vi + 3}")
        vi += 4
    conn = result.connectors
    if len(conn["a"]):
        lines.append("g connectors")
        r = result.scene.connection.width / 2
        for a, b in zip(conn["a"], conn["b"]):
            ax = b - a
            L = np.linalg.norm(ax)
            if L < 1e-9:
                continue
            ax /= L
            t = np.cross(ax, [0, 0, 1] if abs(ax[2]) < 0.9 else [1, 0, 0])
            t /= np.linalg.norm(t)
            w = np.cross(ax, t)
            ring = [r * (t * sx + w * sy) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            for base in (a, b):
                for q in ring:
                    p = base + q
                    lines.append(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
            for k in range(4):
                k2 = (k + 1) % 4
                lines.append(f"f {vi + k} {vi + k2} {vi + 4 + k2} {vi + 4 + k}")
            lines.append(f"f {vi + 3} {vi + 2} {vi + 1} {vi}")
            lines.append(f"f {vi + 4} {vi + 5} {vi + 6} {vi + 7}")
            vi += 8
    if result.supports is not None and result.supports.n_regions:
        lines.append("g supports")
        verts, faces = result.supports.mesh_arrays()
        for p in verts:
            lines.append(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        for f in faces:
            lines.append(f"f {f[0] + vi} {f[1] + vi} {f[2] + vi}")
    return "\n".join(lines) + "\n"


def to_csv(params) -> str:
    rows = ["x,y,z,azimuth_rad,elevation_rad"]
    rows += [",".join(f"{v:.6f}" for v in r) for r in np.asarray(params)]
    return "\n".join(rows) + "\n"
