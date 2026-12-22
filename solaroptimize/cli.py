"""Command-line interface.

    solaroptimize gui      [--scene scene.json] [quick flags]
    solaroptimize optimize [--scene scene.json] [quick flags] --out design.json [--obj design.obj]
    solaroptimize template > scene.json        # an example scene to edit
"""
from __future__ import annotations

import argparse
import math
import sys
import time

from .light import LightPath, PointLight, SunPath
from .materials import PRESETS, Material
from .scene import Connection, PanelSpec, Scene, Settings
from .supports import Supports


def _add_common(p: argparse.ArgumentParser):
    p.add_argument("--scene", help="scene JSON (from the GUI's 'Save scene' or `solaroptimize template`); "
                                   "quick flags you pass explicitly override it")
    g = p.add_argument_group("box (metres)")
    g.add_argument("--width", type=float)
    g.add_argument("--depth", type=float)
    g.add_argument("--height", type=float)
    g = p.add_argument_group("solar surfaces")
    g.add_argument("--panels", type=int, help="number of separate solar surfaces")
    g.add_argument("--side", type=float, help="side length of each square surface (m)")
    g.add_argument("--area", type=float, help="constrain total PV area (m^2); side = sqrt(area/panels)")
    g.add_argument("--efficiency", type=float)
    g.add_argument("--bifacial", action="store_true", default=None)
    g.add_argument("--target", type=float, help="target power load (W)")
    g.add_argument("--auto-grow", action="store_true", default=None, help="add/remove surfaces to meet --target")
    g.add_argument("--max-panels", type=int)
    g.add_argument("--max-area", type=float, help="max total PV area while auto-growing (m^2)")
    g = p.add_argument_group("light (replaces the scene's lights if given)")
    g.add_argument("--lamp", action="append", metavar="AZ,EL,DIST,IRR",
                   help="add a lamp: azimuth deg, elevation deg, distance m (or inf), W/m^2 at box centre; repeatable")
    g.add_argument("--sun", choices=["day", "range", "year"], help="add the sun over a day, a date range or a year")
    g.add_argument("--lat", type=float, default=39.77)
    g.add_argument("--lon", type=float, default=-86.16)
    g.add_argument("--date", default="2026-06-21")
    g.add_argument("--end-date", default="2026-09-21")
    g.add_argument("--weather", choices=["clearsky", "tmy"], default="clearsky",
                   help="tmy downloads a typical year from PVGIS (internet needed)")
    g.add_argument("--path", metavar="CSV", help="add a custom light path from a CSV file "
                                                 "(columns t,azimuth,elevation,distance,irradiance)")
    g = p.add_argument_group("connected structure")
    g.add_argument("--connected", action="store_true", default=None, help="join all surfaces into one structure")
    g.add_argument("--max-link", type=float, help="longest connector allowed (m); 0 = surfaces must touch")
    g.add_argument("--link-width", type=float, help="connector diameter (m)")
    g.add_argument("--material", help=f"connector material preset: {', '.join(PRESETS)}")
    g.add_argument("--transmittance", type=float, help="custom connector transmittance (0-1)")
    g.add_argument("--reflectance", type=float, help="custom connector reflectance (0-1)")
    g = p.add_argument_group("supports to the base")
    g.add_argument("--supports", choices=["grid", "block", "columns"],
                   help="add supports: PySLM truss grid / solid blocks, or built-in columns")
    g.add_argument("--anchors", type=int, help="number of legs for a connected structure")
    g.add_argument("--overhang", type=float, help="overhang angle needing support (deg from straight down)")
    g.add_argument("--support-material", help=f"support material preset: {', '.join(PRESETS)}")
    g = p.add_argument_group("optimiser")
    g.add_argument("--iterations", type=int)
    g.add_argument("--repulsion", type=float)
    g.add_argument("--seed", type=int)


def build(a) -> tuple[Scene, Settings]:
    scene = Scene.from_json(a.scene) if a.scene else Scene()
    st = Settings()
    for k, attr in (("width", "width"), ("depth", "depth"), ("height", "height")):
        if getattr(a, k) is not None:
            setattr(scene, attr, getattr(a, k))
    ps = scene.panels
    for flag, attr in (("panels", "count"), ("side", "side"), ("area", "total_area"), ("efficiency", "efficiency"),
                       ("bifacial", "bifacial"), ("target", "target_power"), ("auto_grow", "auto_grow"),
                       ("max_panels", "max_count"), ("max_area", "max_total_area")):
        if getattr(a, flag) is not None:
            setattr(ps, attr, getattr(a, flag))
    lights = []
    for spec in a.lamp or []:
        az, el, dist, irr = (spec.split(",") + ["1000"])[:4]
        d = math.inf if dist.strip().lower() in ("inf", "infinity") else float(dist)
        lights.append(PointLight(float(az), float(el), d, float(irr), name=f"lamp {len(lights) + 1}"))
    if a.sun:
        lights.append(SunPath(a.lat, a.lon, a.sun, a.date, a.end_date, weather=a.weather))
    if a.path:
        lights.append(LightPath.from_csv(a.path))
    if lights:
        scene.lights = lights
    c = scene.connection
    if a.connected:
        c.mode = "connected"
    if a.max_link is not None:
        c.max_length = a.max_link
    if a.link_width is not None:
        c.width = a.link_width
    if a.material:
        c.material = PRESETS[a.material]
    if a.transmittance is not None or a.reflectance is not None:
        c.material = Material("custom", a.transmittance if a.transmittance is not None else c.material.transmittance,
                              a.reflectance if a.reflectance is not None else c.material.reflectance)
    su = scene.supports
    if a.supports:
        su.enabled, su.generator = True, a.supports
    if a.anchors is not None:
        su.anchors = a.anchors
    if a.overhang is not None:
        su.overhang_angle = a.overhang
    if a.support_material:
        su.material = PRESETS[a.support_material]
    if a.iterations is not None:
        st.iterations = a.iterations
        st.anneal_iters = int(0.7 * a.iterations)
    if a.repulsion is not None:
        st.repulsion = a.repulsion
    if a.seed is not None:
        st.seed = a.seed
    return scene, st


TEMPLATE = Scene(
    width=2.0, depth=2.0, height=2.0,
    lights=[SunPath(39.77, -86.16, "year", n_samples=10),
            PointLight(90, 15, 6.0, 250, duty=0.5, name="porch lamp")],
    panels=PanelSpec(count=30, total_area=3.0, target_power=0.0),
    connection=Connection("connected", PRESETS["clear polycarbonate"], width=0.02, max_length=0.2),
    supports=Supports(enabled=True, generator="grid", anchors=3),
)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="solaroptimize", description="Stein variational solar geometry optimiser")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gui", help="open the real-time 3D GUI in your browser")
    _add_common(g)
    g.add_argument("--port", type=int, default=8765)
    g.add_argument("--host", default="127.0.0.1")
    g.add_argument("--no-browser", action="store_true")
    g.add_argument("--paused", action="store_true", help="don't start optimising until you press Start")
    o = sub.add_parser("optimize", help="run headless and save the design")
    _add_common(o)
    o.add_argument("--out", default="design.json")
    o.add_argument("--obj", default=None, help="also write an OBJ mesh (panels, connectors, supports)")
    o.add_argument("--stl", default=None, help="also write a solid STL (slabs, connectors, supports) for printing")
    sub.add_parser("template", help="print an example scene JSON to edit")
    a = ap.parse_args(argv)

    if a.cmd == "template":
        print(TEMPLATE.to_json())
        return 0
    scene, st = build(a)
    if a.cmd == "gui":
        from .server import serve
        serve(scene, st, a.host, a.port, open_browser=not a.no_browser, autostart=not a.paused)
        return 0

    from .api import optimize

    t0 = time.time()

    def cb(s):
        if s.iteration % 50 == 0:
            print(f"iter {s.iteration:5d}  power {s.power:10.2f} W  surfaces {len(s.params):3d}  "
                  f"kappa {s.sharpness:6.1f}  connected {s.connected}  intersections {s.intersections}", flush=True)

    r = optimize(scene, st, callback=cb)
    r.save(a.out)
    if a.obj:
        r.save_obj(a.obj)
    if a.stl:
        r.save_stl(a.stl)
    ps = scene.panels
    if ps.target_power > 0 and r.power < ps.target_power:
        print(f"warning: target {ps.target_power:.0f} W not reached; try more iterations, a bigger box, "
              f"more area or --auto-grow", file=sys.stderr)
    print(r.summary())
    print(f"({time.time() - t0:.1f}s) -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
