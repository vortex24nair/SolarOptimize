"""Minimal scripting example: a 3 x 2 x 1.5 m box lit by a lamp 50 m away.
Grow the array until it delivers 800 W, then save the design."""
import solaroptimize as so

scene = so.Scene(
    width=3.0, depth=2.0, height=1.5,
    lights=[so.PointLight(azimuth=160, elevation=35, distance=50.0, irradiance=900)],
    panels=so.PanelSpec(count=20, side=0.35, target_power=800, auto_grow=True),
)
result = so.optimize(scene, iterations=600, anneal_iters=400,
                     callback=lambda s: s.iteration % 100 == 0 and print(f"{s.iteration:4d} {s.power:7.1f} W {len(s.params)} surfaces"))
print(result.summary())
result.save("design.json")
result.save_obj("design.obj")
