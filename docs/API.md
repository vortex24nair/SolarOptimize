# SolarOptimize library API

```python
import solaroptimize as so
```

Everything is a plain dataclass, and `Scene.to_dict()` / `Scene.from_dict()` (or `to_json` / `from_json`)
round-trip exactly. The GUI uses the same format: *Save scene* in the GUI gives you a file that
`so.Scene.from_json` loads.

## Scene

```python
so.Scene(width=2.0, depth=2.0, height=2.0,    # box: x, y, z (m), z is up
         lights=[so.PointLight()],             # any mix of light sources, acting simultaneously
         panels=so.PanelSpec(),
         connection=so.Connection())
```

Methods: `box()`, `center()`, `light_samples()`, `copy()`, `to_dict()`, `from_dict(d)`,
`to_json(path=None)`, `from_json(text_or_path)`.

### PanelSpec: the solar surfaces and their constraints

| field | default | meaning |
|---|---|---|
| `count` | 48 | number of separate solar surfaces |
| `side` | 0.4 | side of each square (m); ignored when `total_area` is set |
| `total_area` | None | constrain the total PV area (m²): side = √(total_area / count) |
| `efficiency` | 0.20 | electrical efficiency |
| `bifacial` | False | both faces collect light |
| `samples_per_side` | 3 | g×g sample points per surface (accuracy vs speed) |
| `target_power` | 0 | target time-averaged power (W); 0 = just maximise |
| `auto_grow` | False | add/remove surfaces to meet `target_power` |
| `min_count`, `max_count` | 1, 120 | limits on the number of surfaces while auto-growing |
| `max_total_area` | None | cap on total PV area while auto-growing (m²) |

With a target set, the "best" design is the one with the **fewest surfaces that meet the target**.

### Connection: one connected structure

| field | default | meaning |
|---|---|---|
| `mode` | `"separate"` | `"separate"` or `"connected"` |
| `material` | clear polycarbonate | a `so.Material` |
| `width` | 0.02 | connector diameter (m) |
| `max_length` | 0.25 | longest allowed connector (m); 0 = surfaces must touch |
| `reflections` | True | include light reflected from connectors |

Connectors form a minimum spanning tree between the surfaces' nearest corners and edge midpoints.

### Material

```python
so.Material(name, transmittance, reflectance, emissivity=0.9, density=1200)
so.materials.PRESETS["white PVC"]        # also: clear polycarbonate, clear acrylic (PMMA), PTFE film,
                                         # black ABS, PETG (natural), anodised/polished aluminium, carbon fibre
m.absorptance                            # 1 - τ - ρ
```

Validation: each value is in [0, 1] and τ + ρ ≤ 1. The presets are approximate; use your datasheet.

### Supports: legs and supports down to the base

```python
so.Supports(enabled=False, generator="grid" | "block" | "columns", overhang_angle=45,
            material=PRESETS["PETG (natural)"], anchors=3, column_width=0.02,
            grid_spacing=0.06, truss_width=0.003, resolution=0.01, panel_thickness=0.005, aware=True)
```

| field | meaning |
|---|---|
| `generator` | `grid`: PySLM truss-grid supports; `block`: PySLM solid blocks; `columns`: built-in round columns (no OpenGL needed) |
| `overhang_angle` | a surface needs support if its downward face is within this angle of straight down |
| `anchors` | legs that hold a connected structure up (separate surfaces get one leg each) |
| `aware` | approximate support shading inside the optimisation loop |
| `grid_spacing`, `truss_width`, `resolution` | PySLM truss spacing, wall thickness, ray-projection resolution (m) |
| `panel_thickness` | slab thickness used to build the solid model for PySLM and STL export |

```python
res = so.generate_supports(params, side, so.Supports(generator="block"), connectors=None, connected=False)
res.meshes, res.mesh, res.volume_m3, res.mass_kg, res.n_regions, res.summary()
```

PySLM needs an OpenGL context: on headless Linux, run under `xvfb-run`. `optimize()` falls back to
columns (with a warning) if PySLM or OpenGL is unavailable.

## Light sources

All sources have `name`, `enabled`, `to_dict()` and `samples(target)` → `LightSamples`.

### PointLight: an adjustable lamp

```python
so.PointLight(azimuth=180, elevation=40, distance=10.0, irradiance=1000, duty=1.0, absolute=False, name="lamp")
so.DirectionalLight(azimuth, elevation, irradiance)    # distance = inf (parallel rays)
```

* azimuth is compass degrees (0 = +y/north, 90 = +x/east); elevation is in degrees.
* `distance` is in metres from the box centre; `math.inf` or `None` gives parallel rays.
* `irradiance` is the W/m² delivered at the box centre, so moving the lamp changes ray divergence and
  fall-off but not the centre brightness. With `absolute=True` it is the W/m² at 1 m, and the lamp
  really dims as it moves away.
* `duty` is the fraction of the period the lamp is on.

### SunPath: the sun at a location

```python
so.SunPath(latitude=39.77, longitude=-86.16,
           period="day" | "range" | "year",
           date="2026-06-21", end_date="2026-09-21", days_in_range=8,
           weather="clearsky" | "tmy",
           n_samples=10, scale=1.0)
```

* `clearsky` uses pvlib solar position and Ineichen clear-sky DNI, or a built-in NOAA solar
  position plus Meinel model if pvlib isn't installed.
* `tmy` downloads a typical meteorological year from PVGIS (`pvlib.iotools.get_pvgis_tmy`). It
  needs internet and includes real clouds.
* All time steps are compressed into `n_samples` directions by **energy-weighted spherical k-means**,
  which preserves both total time and total beam energy exactly.
* `samples().meta` has `period_hours` (daylight hours over the whole period), `days` and `beam_kwh_per_m2`.

### LightPath: your own moving light

```python
so.LightPath(keyframes=[{"t": 0, "azimuth": 90, "elevation": 5, "distance": 30, "irradiance": 600}, ...],
             n_samples=8)
so.LightPath.from_csv("path.csv")   # or CSV text; columns t,azimuth,elevation,distance,irradiance
so.parse_keyframes(text)            # CSV or JSON list -> keyframes
```

`t` is in hours. Interpolation is linear, with azimuth along the shortest arc and distance in log space.
A blank or `inf` distance means parallel rays. Samples are evenly spaced in time.

## Optimising

```python
result = so.optimize(scene, settings=None, iterations=None, seed=None, callback=None, initial=None, **overrides)
```

`overrides` are `Settings` fields, e.g. `repulsion=1.0, anneal_iters=300`. `callback(snapshot)` is
called after every iteration. `initial` is an optional (N,5) starting design.

### Settings

`iterations=600, lr_position=0.02, lr_angle=0.05, repulsion=0.6, kernel_coupling=0.0, sharpness_start=6,
sharpness_end=120, anneal_iters=400, grow_every=30, seed=1, step_delay_ms=25` (the last one only matters
in the GUI).

### Result

| attribute / method | |
|---|---|
| `power` | time-averaged electrical power (W), exact shadows |
| `energy_kwh`, `period_hours` | energy over the light period (sun or path sources) |
| `params` | (N,5) array: x, y, z, azimuth, elevation of each surface normal (radians) |
| `panel_power`, `panel_reflected` | per-surface power and the part due to connector reflections |
| `n_surfaces`, `side`, `area` | counts and sizes |
| `connected`, `connectors`, `intersections` | structure checks; connectors = {edges, a, b, length} |
| `frames()`, `corners()` | normals/axes and corner coordinates |
| `summary()` | human-readable report |
| `add_supports(generator=None, **overrides)` | generate supports and re-evaluate with exact support shading (in place) |
| `supports`, `power_without_supports` | the `SupportResult` and the power before supports were added |
| `baselines()`, `comparison()` | flat panel on each face of the box (whole face / equal area) and the gains over the best |
| `solid()`, `save_stl(path)` | trimesh solid of slabs + connectors + supports; STL for printing |
| `save(path)`, `save_obj(path)`, `save_csv(path)`, `to_dict()` | export |

```python
so.load("design.json")                     # -> Result
so.evaluate_design(scene, params)          # exact evaluation of any design under any scene
```

### Low level

```python
opt = so.SwarmOptimizer(scene, so.Settings())
snap = opt.step()            # Snapshot: iteration, params, power, soft_power, connected, connectors, history ...
opt.scene.lights.append(so.PointLight(...)); opt.refresh()   # live edits
so.evaluate(params, so.Optics(side, light_samples), sharpness=None)
so.gradient(params, so.Optics(side, light_samples), sharpness=8.0)
```
