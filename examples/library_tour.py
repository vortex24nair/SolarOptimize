"""A tour of the solaroptimize library: every feature, no GUI.

    python examples/library_tour.py
"""
import math

import numpy as np

import solaroptimize as so

# 1. Light sources -------------------------------------------------------------
sun_year = so.SunPath(latitude=39.77, longitude=-86.16, period="year", n_samples=10)   # pvlib clear-sky
summer = so.SunPath(39.77, -86.16, period="range", date="2026-06-01", end_date="2026-08-31")
# weather="tmy" downloads a typical meteorological year from PVGIS (real clouds, internet needed)
lamp = so.PointLight(azimuth=90, elevation=15, distance=6.0, irradiance=250, duty=0.5, name="porch lamp")
far_lamp = so.PointLight(azimuth=200, elevation=30, distance=1e6, irradiance=800)  # effectively parallel
parallel = so.DirectionalLight(azimuth=180, elevation=45, irradiance=1000)
# a custom moving light, from keyframes or CSV (t in hours, distance blank/inf = parallel)
path = so.LightPath.from_csv(
    "t,azimuth,elevation,distance,irradiance\n"
    "0,70,5,25,500\n"
    "3,140,40,12,900\n"
    "6,210,55,8,1000\n"
    "9,290,10,25,500\n", n_samples=8, name="crane light")

for src in (sun_year, summer, lamp, path):
    L = src.samples(target=(1, 1, 1))
    print(f"{L.label:42s} {len(L):3d} samples  period: {L.meta.get('period_hours')}")

# 2. A scene: box, surfaces + constraints, lights, connected structure ---------
scene = so.Scene(
    width=2.0, depth=1.5, height=1.8,
    lights=[sun_year, lamp],                                   # act simultaneously
    panels=so.PanelSpec(count=24, total_area=2.4, efficiency=0.21),   # 24 surfaces sharing 2.4 m^2
    connection=so.Connection(
        mode="connected",                                      # one connected structure
        material=so.Material("frosted PETG", transmittance=0.55, reflectance=0.30, emissivity=0.9, density=1270),
        width=0.015, max_length=0.2),
)
scene.to_json("scene.json")          # edit by hand, or open with: solaroptimize gui --scene scene.json

# 3. Optimise -------------------------------------------------------------------
result = so.optimize(scene, iterations=400, anneal_iters=280,
                     callback=lambda s: s.iteration % 100 == 0 and print(f"  iter {s.iteration}: {s.power:.1f} W"))
print(result.summary())

# 4. Inspect / export -------------------------------------------------------------
n, u, v = result.frames()
print("first panel centre", result.params[0, :3].round(3), "normal", n[0].round(3))
print("connector lengths (m)", np.round(result.connectors["length"][:5], 3), "...")
result.save("design.json")
result.save_obj("design.obj")
result.save_csv("design.csv")

# 5. Compare with a flat panel on a face of the box --------------------------------
cmp = result.comparison()
print(f"best flat face: {cmp['best_face']} {cmp['best_face_power']:.1f} W -> design {100 * cmp['gain_vs_best_face']:+.1f}%")

# 6. Supports down to the base (columns need no extra libraries; 'grid' / 'block' use PySLM)
result.add_supports("columns", anchors=3)
print(result.supports.summary(), f"| power {result.power:.1f} W (without supports {result.power_without_supports:.1f} W)")
try:
    result.add_supports("grid")       # PySLM truss grid: pip install 'solaroptimize[supports]'
    print(result.supports.summary())
    result.save_stl("design.stl")
except Exception as e:                # no PySLM or no OpenGL window (use xvfb-run on headless Linux)
    print("PySLM supports skipped:", e)

# 7. Re-evaluate the same design under a different light ------------------------
winter = scene.copy()
winter.lights = [so.SunPath(39.77, -86.16, "day", "2026-12-21")]
print("same design on the winter solstice:", round(so.evaluate_design(winter, result.params).power, 1), "W")

# 8. Low-level: step the optimiser yourself ---------------------------------------
opt = so.SwarmOptimizer(so.Scene(lights=[path]), so.Settings(iterations=50, seed=3))
for _ in range(50):
    snap = opt.step()
print("manual loop:", round(snap.power, 1), "W after", snap.iteration, "steps")
