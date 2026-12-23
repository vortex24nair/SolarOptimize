# SolarOptimize ☀️

**Fit solar surfaces into any length × width × height, under any lights, and watch a new optimiser arrange
them in real time. Use it from Python, from the command line, or through a live 3D GUI.**

![SolarOptimize GUI: a connected polycarbonate structure under a year of Indianapolis sun and a porch lamp, standing on PySLM truss-grid supports](docs/images/gui_supports.png)

SolarOptimize places square photovoltaic (PV) surfaces anywhere inside a bounding box, at any orientation, to
maximise the time-averaged electrical power they collect. You choose:

* **The box**: width, depth and height.
* **The lights**, any number of them at once:
  * adjustable lamps at any distance, from 10 cm to a million km or infinitely far (parallel rays);
  * the sun at any location over a day, a date range or a whole year, from pvlib clear-sky or real
    PVGIS weather;
  * your own moving light path, typed in or loaded from CSV.
* **The constraints**: the number of separate surfaces, their total PV area, a target power load
  (it adds or removes surfaces to meet it), and limits on count and area.
* **The structure**: free-floating surfaces, or one connected structure. Connectors are made of a
  material whose transmittance, reflectance, emissivity and density you set, and they cast partial
  shadows and reflect light.
* **Supports to the base** (z = 0), like supports in 3D printing: legs that hold the structure up, plus
  truss-grid or block supports under overhangs from the open-source
  [PySLM](https://github.com/drlukeparry/pyslm) support generator (or built-in columns). Their shading is
  included.
* **A comparison with the obvious baseline**: one flat panel on a face of the box.

The optimiser is **SV-Flow (shadow-aware Stein variational panel flow)**. Each panel is a particle in a Stein
variational gradient descent swarm, driven by exact gradients through differentiable soft shadows that sharpen
over time. As far as a literature search could find (December 2026), this combination hasn't been used
for solar geometry; earlier 3D-PV work used genetic algorithms or tree search. See [The maths](#the-maths).

---

## Contents

1. [Quick start](#quick-start): copy, paste, run
2. [Install](#install): step by step, install options, updating
3. [Run it](#run-it): [GUI](#1-the-gui) · [your own scene](#2-your-own-scene) · [command line](#3-the-command-line-no-gui) · [Python](#4-python) · [examples](#5-the-examples)
4. [Using the GUI](#using-the-gui)
5. [Results: 3D designs vs a flat panel on the box](#results-3d-designs-vs-a-flat-panel-on-the-box)
6. [The maths](#the-maths)
7. [Files, formats and outputs](#files-formats-and-outputs)
8. [Tests, benchmarks, troubleshooting](#tests-benchmarks-troubleshooting)
9. [Limitations and open problems](#limitations-and-open-problems) · [Contributing](#contributing) · [License](#license)

---

## Quick start

Copy and paste these lines into a terminal. They download SolarOptimize, install it in its own virtual
environment, and open the GUI in your browser.

**macOS / Linux** (Terminal):

```bash
git clone https://github.com/vortex24nair/SolarOptimize.git
cd SolarOptimize
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
solaroptimize gui
```

**Windows** (PowerShell):

```powershell
git clone https://github.com/vortex24nair/SolarOptimize.git
cd SolarOptimize
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
solaroptimize gui
```

The terminal should print `solaroptimize GUI running at http://127.0.0.1:8765/`, and your browser should
open with the panels already moving. Press **Ctrl+C** in the terminal to stop it.

The rest of this section explains each step, the install options, and what to do if something goes wrong.

---

## Install

### 1. Check what you need

| You need | How to check | Get it |
|---|---|---|
| **Python 3.9–3.13** | `python3 --version` (Windows: `py --version`) | [python.org/downloads](https://www.python.org/downloads/), or Anaconda / Miniconda |
| **git** | `git --version` | [git-scm.com](https://git-scm.com/downloads); on macOS, `xcode-select --install` |
| **A web browser** | Chrome, Firefox, Safari or Edge | The GUI downloads three.js from a CDN, so it needs internet the first time |

You don't need git if you'd rather click **Code → Download ZIP** on the GitHub page and unzip it. Then
open a terminal in the unzipped `SolarOptimize` folder and continue from step 3.

### 2. Download the code

```bash
git clone https://github.com/vortex24nair/SolarOptimize.git
cd SolarOptimize
```

Run every later command from inside this `SolarOptimize` folder.

### 3. Create a virtual environment (recommended)

A virtual environment keeps SolarOptimize's packages separate from the rest of your system.

| System | Create it (once) | Activate it (in every new terminal) |
|---|---|---|
| macOS / Linux | `python3 -m venv .venv` | `source .venv/bin/activate` |
| Windows PowerShell | `py -m venv .venv` | `.venv\Scripts\Activate.ps1` |
| Windows cmd | `py -m venv .venv` | `.venv\Scripts\activate.bat` |
| conda | `conda create -n solaroptimize python=3.12` | `conda activate solaroptimize` |

While it is active, your prompt starts with `(.venv)` or `(solaroptimize)`. Run `deactivate` (or
`conda deactivate`) to leave it.

> **Windows:** if PowerShell says running scripts is disabled, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

### 4. Install SolarOptimize

Most people want everything:

```bash
python -m pip install -e ".[all]"
```

Or choose **one** of these instead:

| Command | What you get |
|---|---|
| `python -m pip install -e .` | Core only (NumPy): optimiser, GUI, lamps, light paths, built-in sun model, column supports |
| `python -m pip install -e ".[sun]"` | Core + pvlib/pandas: accurate solar position, clear-sky and PVGIS real weather |
| `python -m pip install -e ".[supports]"` | Core + PySLM, trimesh, Embree: truss-grid and block supports, STL export |
| `python -m pip install -e ".[all]"` | Everything above |
| `python -m pip install -e ".[all,dev]"` | Everything, plus pytest and matplotlib for running the tests and examples |

`-e` installs in "editable" mode: if you edit the code or `git pull` a newer version, the changes take
effect straight away.

> **macOS / zsh:** paste commands on their own, without trailing `# comments`. zsh doesn't treat `#` as a
> comment in an interactive terminal unless you run `setopt interactivecomments`, so pip would try to
> install `#` as a package.

### 5. Check it works

```bash
solaroptimize --help
```

This should list the `gui`, `optimize` and `template` commands. To run the full test suite (needs the
`dev` extra):

```bash
python -m pip install -e ".[all,dev]"
pytest
```

All 43 tests should pass. The 2 PySLM tests skip themselves if your machine can't open an OpenGL
context (see [Troubleshooting](#tests-benchmarks-troubleshooting)).

### Updating and uninstalling

To update to the latest version:

```bash
git pull
python -m pip install -e ".[all]"
```

To uninstall, run `python -m pip uninstall solaroptimize` and delete the `SolarOptimize` folder (and
the `.venv` inside it).

---

## Run it

Before running anything in a new terminal, go to the folder and activate the environment:

```bash
cd SolarOptimize
source .venv/bin/activate
```

(On Windows: `.venv\Scripts\Activate.ps1`; with conda: `conda activate solaroptimize`.)

You can use SolarOptimize in three ways: the **GUI**, the **command line** or **Python**.

### 1. The GUI

```bash
solaroptimize gui
```

1. The terminal prints `solaroptimize GUI running at http://127.0.0.1:8765/`, and your browser opens
   that page. If it doesn't open, copy the address into your browser yourself.
2. The default scene starts optimising straight away: 48 surfaces in a 2 m cube, lit by a lamp 10 m away.
   Use the panel on the right to change the box, the lights, the constraints and the structure (see
   [Using the GUI](#using-the-gui)).
3. Press **Ctrl+C** in the terminal to stop the server. Closing the browser tab alone leaves it running.

Useful options:

| Command | What it does |
|---|---|
| `solaroptimize gui --paused` | Opens without starting to optimise; press **▶ Start** when ready |
| `solaroptimize gui --port 9000` | Uses another port, e.g. if 8765 is already in use |
| `solaroptimize gui --no-browser` | Starts the server without opening a browser |
| `solaroptimize gui --scene scene.json` | Opens your own saved scene |

`python -m solaroptimize gui` works the same way if the `solaroptimize` command isn't found.

### 2. Your own scene

A scene file describes the box, lights, surfaces, connectors and supports. Make one from the template,
edit it in any text editor, then open or optimise it:

```bash
solaroptimize template > scene.json
solaroptimize gui --scene scene.json
```

The template is a year of Indianapolis sun plus a porch lamp, 30 surfaces sharing 3 m² of PV, one
connected structure and truss-grid supports. You can also build a scene in the GUI and save it with
**Run → Save / export → Save scene (JSON)**. The format is described in
[Files, formats and outputs](#files-formats-and-outputs).

### 3. The command line (no GUI)

`solaroptimize optimize` runs the optimiser in the terminal and saves the result:

```bash
solaroptimize optimize --scene scene.json --out design.json --obj design.obj --stl design.stl
```

More examples, each a single command:

| Goal | Command |
|---|---|
| A whole year of sun in London, 30 surfaces sharing 3 m² | `solaroptimize optimize --sun year --lat 51.5 --lon -0.13 --panels 30 --area 3` |
| Two lamps (azimuth, elevation, distance, W/m²), one infinitely far, in one connected white-PVC structure | `solaroptimize optimize --lamp 90,20,5,300 --lamp 270,20,inf,800 --connected --material "white PVC"` |
| A custom light path; grow until 500 W, at most 4 m² of PV; truss-grid supports with 4 legs | `solaroptimize optimize --path my_path.csv --target 500 --auto-grow --max-area 4 --supports grid --anchors 4` |

Run `solaroptimize optimize --help` for every flag. Flags you pass override the values in `--scene`.
When it finishes, the command prints a summary like this:

```
289.9 W average from 30 surfaces (3.000 m^2, side 0.316 m)
1263.81 kWh over 4359.7 h of light
connected: True, 29 connectors, total 4.434 m of clear polycarbonate, reflected gain 0.05 W
grid supports: 32 regions, 14007 cm^3, 17.789 kg of PETG (natural) (6.3s); power without supports 291.4 W
vs flat panel on the best face (top, whole face): 310.3 W -> -6.6%
vs flat panel of equal area on the best face (top): 232.6 W -> +24.6%
intersections: 0
```

(This is `solaroptimize optimize --scene scene.json --iterations 300` on the template scene; it takes
about 2 minutes on a laptop CPU.)

### 4. Python

Save this as `my_design.py` in the `SolarOptimize` folder and run `python my_design.py` with the
environment active:

```python
import solaroptimize as so

scene = so.Scene(
    width=2.0, depth=1.5, height=1.8,                                   # bounding box (m), z is up
    lights=[
        so.SunPath(latitude=39.77, longitude=-86.16, period="year"),     # a year of sun (pvlib clear-sky)
        so.PointLight(azimuth=90, elevation=15, distance=6.0,            # a lamp 6 m east of the box,
                      irradiance=250, duty=0.5),                         # on half the time
    ],
    panels=so.PanelSpec(count=24, total_area=2.4),                      # 24 surfaces sharing 2.4 m²
    connection=so.Connection(
        mode="connected",                                               # one connected structure
        material=so.Material("frosted PETG", transmittance=0.55, reflectance=0.30),
        width=0.015, max_length=0.2),                                   # connector Ø, longest connector (m)
    supports=so.Supports(enabled=True, generator="grid", anchors=3),    # PySLM truss grid + 3 legs
)

result = so.optimize(scene, iterations=600)       # supports are generated at the end
print(result.summary())
print(result.comparison())                        # gains over the flat-face baselines

result.save("design.json")       # design + scene; reload with so.load("design.json")
result.save_obj("design.obj")    # panels, connectors and supports (groups) for Blender / CAD
result.save_stl("design.stl")    # one solid for slicing / printing
```

More examples:

* **A custom light path**: `so.LightPath.from_csv("t,azimuth,elevation,distance,irradiance\n0,70,5,25,500\n6,210,55,inf,1000")`
* **Supports after the fact**: `result.add_supports("block", overhang_angle=50)`
* **Re-evaluating a design under other lights**: `so.evaluate_design(other_scene, result.params)`
* **Stepping the optimiser yourself**: `opt = so.SwarmOptimizer(scene); snap = opt.step()`

[`docs/API.md`](docs/API.md) documents every class and field, and
[`examples/library_tour.py`](examples/library_tour.py) exercises every feature.

### 5. The examples

With the `dev` extra installed, these scripts run from the `SolarOptimize` folder:

| Command | What it does |
|---|---|
| `python examples/library_tour.py` | Every library feature, end to end (writes `design.json`, `.obj`, `.csv`, `.stl`) |
| `python examples/headless.py` | A minimal script: a lamp 50 m away, grow until 800 W, save the design |
| `python examples/compare_baselines.py` | Reproduces the results table and chart below (about 10 minutes) |
| `python examples/benchmark.py --seeds 5` | Compares SV-Flow against plain gradient ascent and other variants |

---

## Using the GUI

![Overview: 48 surfaces optimising under a lamp 10 m away](docs/images/gui_overview.png)

**The 3D view** (drag to orbit, scroll to zoom, right-drag to pan):

* the bounding box (blue) and its dimensions;
* each surface, coloured from dark (low output) to yellow (high), with a grey back face;
* connectors, support legs and generated supports;
* rays from the lights to the lit surfaces;
* a marker for every light, with the sun or path drawn as an arc of dots (animated through the samples);
* live shadows. A light millions of metres away is drawn closer and labelled with its true distance.

**The HUD** (bottom left):

| Readout | Meaning |
|---|---|
| Avg power (exact) | time-averaged electrical power with exact shadows; green/red against the target |
| Energy over period | average power × the light period (e.g. a year's daylight hours); n/a for lamps only |
| Surfaces · PV area | number of separate surfaces and their total area |
| Structure | separate, or connected with the total connector length |
| Iteration · κ | optimiser step and current soft-shadow sharpness |
| vs best flat face / vs equal-area flat | gain over a flat panel on the best face of the box (whole face / same PV area) |
| Supports | mass and exact power with the generated supports ("stale" after the design changes) |
| Chart | exact power (solid), soft-shadow power (dashed), target (green) |

**Controls** (right):

| Folder | What you can do |
|---|---|
| **Run** | Start/resume, pause, step once, re-seed the swarm, load the best design found, slow-motion (ms per step). *Save / export*: save or load the scene JSON, export design JSON, OBJ, CSV, or a solid STL with supports. |
| **Bounding box** | Width (x), depth (y), height (z) in metres. |
| **Light sources** | *＋ add lamp*, *＋ add sun path*, *＋ add custom light path*; each source has *enabled* and *remove*. |
| **Solar surfaces & constraints** | Number of surfaces; *constrain* either the side length or the total PV area; efficiency; bifacial; sample density. *Target load*: target W, auto add/remove, min/max surfaces, max PV area. |
| **Structure & connector material** | Separate surfaces or one connected structure; max connector length (0 = touching); connector diameter; connector reflections; material preset or custom τ, ρ, ε, density. |
| **Supports to the base** | Add supports; overhang supports: truss grid (PySLM), solid blocks (PySLM) or columns; number of legs; overhang angle; account for support shade while optimising; dimensions; support material; **⚙ Generate supports for this design**; clear. |
| **SV-Flow optimiser** | Iterations, step sizes, Stein repulsion, kernel coupling, κ start/end, annealing length, seed. |
| **View** | Rays, box, animate the sun/path, re-frame the camera. |

![Light sources: a year-long sun path, a porch lamp and a custom light path, all at once](docs/images/gui_light_sources.png)

**Lamps** have azimuth (compass °, 0 = +y = north, 90 = +x = east), elevation, a log₁₀ distance slider (10 cm to
10⁹ m) or *infinitely far*, W/m² at the box centre, duty cycle (the fraction of time it is on), and *dims with
distance* (W/m² at 1 m instead, so moving it away really dims it). **Sun paths** have latitude/longitude,
period (one day, a date range, or a whole year), dates, weather (pvlib clear-sky or PVGIS typical year), the
number of representative directions, and an irradiance scale. **Custom light paths** use a keyframe editor:

![Light path keyframe editor](docs/images/gui_path_editor.png)

**Supports workflow:**

1. Tick *add supports*. While optimising, the GUI shows approximate legs and support rods, and their
   shade is part of the objective if *account for support shade* is on.
2. When the design looks right, press **⚙ Generate supports for this design**. PySLM builds truss-grid
   or block supports from every overhang down to the base, and the design is re-evaluated with exact
   ray-traced support shading.
3. Export the STL (slabs, connectors and supports as one solid) or the OBJ.

---

## Results: 3D designs vs a flat panel on the box

The baseline is the simplest thing you could build: **one flat panel on a face of the box** (top, bottom,
north, south, east or west), evaluated under exactly the same lights, efficiency (20 %) and time weighting.
Two versions are compared: a panel **covering the whole face**, and a panel with the **same PV area** as the
design (capped at the face area). Reproduce with `xvfb-run -a python examples/compare_baselines.py`
(2 × 2 × 2 m box, 400 iterations, Indianapolis for the sun).

![Bar chart: optimised design vs flat panels on the best face](docs/images/baseline_comparison.png)

| Scenario | PV area | **3D design** | Best whole face (4 m²) | Gain | Equal-area flat | Gain | W per m² of PV: design / best face |
|---|---|---|---|---|---|---|---|
| Lamp 10 m away (40° up) | 7.68 m² | **1338 W** | south: 673 W | +99% | 673 W | +99% | 174 / 168 |
| Parallel light (40° up) | 7.68 m² | **1313 W** | south: 613 W | +114% | 613 W | +114% | 171 / 153 |
| Low parallel light (10° up) | 7.68 m² | **1097 W** | south: 788 W | +39% | 788 W | +39% | 143 / 197 |
| Sun, summer solstice | 7.68 m² | **526 W** | top: 345 W | +52% | 345 W | +52% | 68 / 86 |
| Sun, winter solstice | 7.68 m² | **785 W** | south: 448 W | +75% | 448 W | +75% | 102 / 112 |
| Sun, whole year | 7.68 m² | **605 W** | top: 301 W | +101% | 301 W | +101% | 79 / 75 |
| Year sun + lamp, connected, grid supports | 3.00 m² | **288 W** | top: 312 W | -8% | 234 W | +23% | 96 / 78 |

**Reading the table:**

* **Gain over the whole face.** With 48 surfaces (7.68 m² of PV against 4 m² on any face), the 3D
  designs produce **1.4–2.1× the power** of the best flat face, because they put more PV into the same
  volume and keep it facing the light. When the design's PV area exceeds the face area, the equal-area
  baseline is capped at the whole face, so the two columns are equal.
* **Equal PV area.** With the area fixed at 3 m² (last row), the connected structure, including its
  connectors and truss-grid supports, produces **23 % more than a 3 m² flat panel** on the best face. It
  produces 8 % less than a flat panel covering the whole 4 m² top face, which has a third more PV area.
* **Per m² of PV**, the 3D designs roughly match or beat a flat face under a lamp, a 40° light, the whole
  year and with the connected structure (171–174, 79 and 96 W/m² against 168, 153, 75 and 78). They do
  worse under a very low light, at the summer solstice and at the winter solstice (143, 68 and 102 against
  197, 86 and 112): some surfaces must sit in each other's shade, the price of packing PV into a volume.
* These numbers come from 400 iterations and one seed each. Longer runs and other seeds will move them by
  a few per cent.

---

## The maths

Notation: panel *i* has centre **c**ᵢ, unit normal **n**ᵢ and in-plane axes **u**ᵢ, **v**ᵢ; *s* is the side,
η the efficiency, and *l* indexes light samples.

### 1. The problem

$$
\max_{\theta}\; \bar P(\theta)\quad \text{s.t. every panel inside the box, no two panels intersecting,}
\;[\text{connected: every connector} \le L_{\max}],\; [\textstyle N s^2 = A\ \text{or}\ \le A_{\max}]
$$

where θ = {(xᵢ, yᵢ, zᵢ, αᵢ, βᵢ)} for i = 1…N: centre, normal azimuth α and normal elevation β.

### 2. Panel frames

$$
\mathbf n=(\cos\beta\cos\alpha,\ \cos\beta\sin\alpha,\ \sin\beta),\qquad
\mathbf u=(-\sin\alpha,\ \cos\alpha,\ 0),\qquad
\mathbf v=\mathbf n\times\mathbf u=(-\sin\beta\cos\alpha,\ -\sin\beta\sin\alpha,\ \cos\beta).
$$

**u** depends only on α, so the frame is smooth everywhere, including straight up (no gimbal lock).

### 3. Light sources

Every source becomes samples *l* with a time weight w_l (the fraction of the period the sample
represents). The samples of one source sum to its duty cycle, and all sources act simultaneously.

* **Directional** (distance = ∞): direction **ω**_l and constant normal irradiance E_l.
* **Point lamp** at distance *d* from the box centre **c**₀, position **q** = **c**₀ + *d*·**ω̂**:

$$
\boldsymbol\omega_l(\mathbf p)=\frac{\mathbf q-\mathbf p}{\lVert\mathbf q-\mathbf p\rVert},\qquad
E_l(\mathbf p)=\frac{I}{\lVert\mathbf q-\mathbf p\rVert^2},\qquad I=E_0\,d^2
$$

With *I* = E₀d², E₀ always arrives at the box centre, so moving the lamp changes the ray divergence and the
1/r² gradient across the box, not the overall brightness. As d → ∞ the result converges to the directional
case (this is unit-tested). With *dims with distance*, *I* = E₀ (W/m² at 1 m).

* **Sun.** Solar position and clear-sky direct normal irradiance (DNI) come from pvlib (SPA, Ineichen) or a
  built-in NOAA approximation. That approximation uses the fractional year γ, the equation of time, the
  declination δ and the hour angle *h*:

$$
\cos\theta_z=\sin\varphi\sin\delta+\cos\varphi\cos\delta\cos h,\qquad
\text{DNI}=1353\cdot0.7^{\,\mathrm{AM}^{0.678}},\quad \mathrm{AM}=1/\cos\theta_z
$$

  The *year* option takes 5-minute steps on the 21st of every month, and the *range* option takes
  evenly spaced days; PVGIS TMY gives 8760 hourly values with real clouds. All of these steps are
  compressed into K directions by **energy-weighted spherical k-means**: assign each step to its nearest
  centre by **ω**·**c**_k, then update **c**_k ∝ Σ E_t Δt **ω**_t (normalised). Each cluster keeps

$$
w_k=\frac{\sum_{t\in k}\Delta t}{\sum_t\Delta t},\qquad E_k=\frac{\sum_{t\in k}E_t\Delta t}{\sum_{t\in k}\Delta t}
$$

  so both the **total time and the total beam energy are preserved exactly**. Sampled days are scaled up
  to the whole period for energy figures.

* **Custom light path.** Keyframes (t, α, β, d, E) are interpolated linearly in t, with azimuth along the
  shortest arc (unwrapped) and distance in log d, then sampled at K evenly spaced times (w = 1/K each).

### 4. Power

Each panel is sampled on a g × g grid of points **p**ᵢₖ (area ΔA = s²/g² each):

$$
\bar P=\sum_i\sum_k\sum_l w_l\,\eta\,\Delta A\;E_l(\mathbf p_{ik})\;\max\!\big(0,\ \mathbf n_i\!\cdot\boldsymbol\omega_l(\mathbf p_{ik})\big)\;V_{ikl}\;+\;P^{\text{refl}}
$$

Bifacial panels use |**n**·**ω**|. Energy over the period = P̄ × (longest source period in hours).

### 5. Shadows: hard and soft

For the ray **p** + t**ω** against panel *j*:

$$
t=\frac{\mathbf n_j\cdot(\mathbf c_j-\mathbf p)}{\mathbf n_j\cdot\boldsymbol\omega},\qquad
a=\mathbf u_j\cdot(\mathbf p+t\boldsymbol\omega-\mathbf c_j),\qquad
b=\mathbf v_j\cdot(\mathbf p+t\boldsymbol\omega-\mathbf c_j)
$$

The ray is **occluded** if 0 < t < t_max and |a| < s/2 and |b| < s/2, where t_max is the distance to a
point light and ∞ for a directional one. Visibility multiplies over occluders: V = Πⱼ(1 − occⱼ).

Exact occlusion is a step function, so its gradient is zero almost everywhere. SV-Flow replaces every step
with a logistic sigmoid σ(κx/s):

$$
\mathrm{occ}^{\text{soft}}_j=\sigma\!\big(\tfrac{\kappa t}{s}\big)\,\sigma\!\big(\tfrac{\kappa(t_{\max}-t)}{s}\big)\,
\sigma\!\big(\tfrac{\kappa(s/2-|a|)}{s}\big)\,\sigma\!\big(\tfrac{\kappa(s/2-|b|)}{s}\big)
$$

This gives a penumbra whose gradient tells a panel that it is *about to be* shaded, or about to shade a
neighbour. **Shadow continuation** anneals the sharpness geometrically,
κ(t) = κ₀ (κ₁/κ₀)^{min(1, t/T)} (default 6 → 120), so early steps see blurry long-range shadows and the
last steps optimise the exact objective. The GUI and results always report the **exact** power.

### 6. The gradient: locality-decomposed simultaneous central differences

The objective is a sum over receivers of products over occluders:

$$
\bar P=\sum_i r_i(\theta_i)\prod_{j\neq i}T\big(\text{ray}_i(\theta_i),\theta_j\big)
$$

Panel *i* enters in exactly two ways: through **its own rays** (as a receiver) and through **one factor in
everyone else's products** (as an occluder). So shift parameter m of all panels at once by ±δ and, for
every *i*, add

$$
\Delta_i^{\text{recv}}=r_i(\theta_i^{\pm})\prod_{j\ne i}T(\text{ray}_i^{\pm},\theta_j)-(\ldots)\qquad
\Delta_i^{\text{occ}}=\sum_{j\ne i} r_j\prod_{k\ne j}T_{jk}\,\Big(\tfrac{T(\text{ray}_j,\theta_i^{\pm})}{T(\text{ray}_j,\theta_i)}-1\Big)
$$

These sum to **exactly** the change from moving panel *i* alone, so the full 5N-parameter gradient costs 20
batched evaluations instead of 10N. Unit tests check it against brute force to about 1e-12.

### 7. Stein variational panel flow (SV-Flow)

Each panel is a particle **x**ᵢ. The Stein variational gradient descent update (Liu & Wang 2016) is

$$
\boldsymbol\phi(\mathbf x_i)=\frac1N\sum_j\Big[k(\mathbf x_j,\mathbf x_i)\,\nabla_{\mathbf x_j}\log p(\mathbf x_j)+\nabla_{\mathbf x_j}k(\mathbf x_j,\mathbf x_i)\Big],
\qquad k=\exp\!\big(-\lVert\mathbf c_i-\mathbf c_j\rVert^2/h\big)
$$

with ∇ log p replaced by the RMS-normalised gradient of the total soft power (which includes the shade
panel *j* casts on others). The first term (*kernel coupling*) shares gradient information between
neighbours; the second (*Stein repulsion*) spreads the swarm instead of letting it pile onto the sunniest
spot. The bandwidth is h = max((1.5 s/L)², median(d²)/(4 log(N+1))). Both Stein terms fade as (1 − t/T)²,
so the run ends with pure exact-shadow refinement. Steps use Adam, with separate step sizes for positions
(a fraction of the box size) and angles.

### 8. Feasibility projections (every step)

* **Box.** A square panel's axis-aligned half-extent is **h** = (s/2)(|**u**| + |**v**|), applied
  component-wise. Clamping **c** into [**h**, **B** − **h**] keeps the whole square inside the box,
  exactly, for any orientation.
* **No intersections.** For two non-parallel panels, the planes meet in the line
  **p**₀ + λ(**n**ᵢ × **n**ⱼ). Each square clips that line to an interval through four slabs
  |**u**·(**p** − **c**)| ≤ s/2. The panels intersect iff the two intervals overlap by more than a
  tolerance; coplanar overlaps are tested separately. Intersecting pairs are pushed apart along their
  centre line.
* **Connected structure.** Connectors form a **minimum spanning tree** (Prim, O(N²)) between the panels'
  attachment points (corners and edge midpoints). Then a **position-based projection** fixes every
  tree edge a→b longer than L_max:

$$
\mathbf c_i\mathrel{+}=\tfrac{k}{2}\,\frac{L-L_{\max}}{L}(\mathbf b-\mathbf a),\qquad \mathbf c_j\mathrel{-}=\tfrac{k}{2}\,\frac{L-L_{\max}}{L}(\mathbf b-\mathbf a)
$$

  It alternates with the box and intersection projections until all three hold.

### 9. Connectors and supports as optical rods

Connectors and support legs are rods (segment **a**→**b**, radius r, material τ, ρ). For each ray, take
the closest approach between the ray and the segment: s* = clamp((**e**·**w**₀ − (**ω**·**e**)(**ω**·**w**₀)) /
(|**e**|² − (**ω**·**e**)²), 0, 1), with **e** = **b** − **a** and **w**₀ = **p** − **a**, then t* = s*(**ω**·**e**) − **ω**·**w**₀.

* **Shading:** occ = [dist < r and t* > 0] (or its sigmoid), and the transmission factor is
  1 − (1 − τ)·occ. A rod never shades the panel it is attached to.
* **One-bounce reflection:** a lit segment of length ℓ intercepts
  Φ = E·(2r)·ℓ·sin∠(**ω**, **e**)·V and re-radiates ρΦ isotropically, I = ρΦ/(4π), onto panel points:

$$
E^{\text{refl}}(\mathbf p)=\sum_{\text{segments}}\frac{I\,\max(0,\mathbf n\cdot\hat{\mathbf r})}{\max(r_{\min},\lVert\mathbf r\rVert)^2}
$$

  The visibility of the bounce is ignored. Absorptance 1 − τ − ρ becomes heat; emissivity and density are
  exported, and the mass is reported.

### 10. Supports to the base

* **Overhangs.** A surface needs support if its downward face is within α_o of straight down:
  |n_z| ≥ cos α_o. This is the 3D-printing criterion, so vertical surfaces don't need it.
* **Legs.** Every structure must be held up, overhangs or not. Separate surfaces get a leg under each
  lowest corner. A connected structure gets K legs (default 3, a tripod), chosen by farthest-point
  sampling of the panels' lowest corners with score = d_xy/span − (z − z_min)/span. Legs and columns run
  straight down to the first surface below or to the base (z = 0).
* **PySLM generation** (`grid` / `block`). The design is turned into a closed mesh (surfaces as
  slabs, connectors as cylinders) and scaled to millimetres. PySLM then extracts the overhang regions,
  projects them down onto the part or the build plate with OpenGL height maps, and builds **solid
  blocks** or **truss-grid** sheet walls (spacing, wall thickness, truss angle).
  SolarOptimize adds three small shims for PySLM 0.6: an event-loop draw for non-Qt OpenGL backends, a
  NumPy ≥ 2 integer fix, and a coarser wall triangulation (exact for planar surfaces, 10× fewer faces).
* **Exact support shading.** Rays are cast against the support mesh with Embree, and the transmission is
  τ^k, where k is the number of walls crossed (each hit for open truss sheets, hits/2 for closed solids).
* **While optimising**, supports are approximated by rods: thin legs and columns, or for blocks/grids a
  rod of radius 0.35s under each overhang with opacity 1 − τ^{2r/spacing}. These enter the soft-shadow
  gradient, so the swarm learns to leave light paths clear of support volumes.
* Support volume: solids by enclosed volume; truss sheets by area × wall thickness; mass = volume × density.

### 11. Area, count and load constraints

* *count* fixes N. *total_area* A fixes the PV area exactly: s = √(A/N).
* **Auto-grow** every G iterations:
  * Below target: add k = ⌈(P* − P̄)/(P̄/N)⌉ ≤ 8 panels, each the best of 24–48 random feasible
    candidates (next to existing panels in connected mode).
  * More than 5 % above target: remove the weakest panel if the target still holds.
  * Always within [N_min, N_max] and N s² ≤ A_max.
* With a target, the reported best design is **the fewest surfaces that meet it**; otherwise it is the
  most power. Only intersection-free (and connected) designs count.

### 12. Baselines

For each face F of the box (centre, outward normal, extents), a flat panel's power is the same integral
as in §4, sampled on a 24 × 24 grid, with no shadows (a single plane can't shade itself). The *whole-face*
panel covers F. The *equal-area* panel is centred on F and scaled by √(min(1, A_design/A_F)). The
comparison reports P̄_design / P̄_best − 1 for both.

---

## Files, formats and outputs

**Scene JSON** (`Scene.to_json()`, the GUI's *Save scene*, `solaroptimize template`). It is the same
format everywhere:

```json
{
  "width": 2.0, "depth": 2.0, "height": 2.0,
  "lights": [
    {"type": "sun", "latitude": 39.77, "longitude": -86.16, "period": "year", "weather": "clearsky", "n_samples": 10},
    {"type": "point", "name": "porch lamp", "azimuth": 90, "elevation": 15, "distance": 6.0, "irradiance": 250, "duty": 0.5},
    {"type": "path", "keyframes": [{"t": 0, "azimuth": 90, "elevation": 5, "distance": null, "irradiance": 600}], "n_samples": 8}
  ],
  "panels": {"count": 30, "total_area": 3.0, "efficiency": 0.2, "target_power": 0, "auto_grow": false},
  "connection": {"mode": "connected", "max_length": 0.2, "width": 0.02,
                 "material": {"name": "clear polycarbonate", "transmittance": 0.85, "reflectance": 0.09}},
  "supports": {"enabled": true, "generator": "grid", "anchors": 3, "overhang_angle": 45,
               "material": {"name": "PETG (natural)", "transmittance": 0.8, "reflectance": 0.1, "density": 1270}}
}
```

(`"distance": null` means infinitely far; omitted fields take their defaults.)

**Design JSON** (`Result.save`, GUI *Export design JSON*):

* `summary`: power, energy, area, connected, intersections, connector length/mass, reflected gain,
  supports (generator, regions, volume, mass), power without supports;
* `baseline` and `baseline_faces`: the comparison;
* `scene`: the full scene;
* `panels`: centre, normal, angles and power of each surface;
* `connectors`: the panels each connector links, its end points and length.

**OBJ**: groups `panels` (quads), `connectors` (prisms), `supports` (mesh). **STL**: one solid (slabs of
`panel_thickness`, connectors, supports) for slicing. **CSV**: x, y, z, azimuth, elevation per surface.

---

## Tests, benchmarks, troubleshooting

Run these from the `SolarOptimize` folder with the environment active and the `dev` extra installed:

| Command | What it does |
|---|---|
| `pytest` | 43 tests: physics, gradients, lights, connectors, supports, baselines, API, CLI |
| `xvfb-run -a pytest` | Same, and also runs the PySLM tests on headless Linux (they skip without OpenGL) |
| `python examples/benchmark.py --seeds 5` | Ablation: SV-Flow vs plain gradient vs no annealing |
| `python examples/compare_baselines.py` | The results table and chart above |
| `python examples/library_tour.py` | Every feature, end to end |

| Problem | Fix |
|---|---|
| `solaroptimize: command not found` | The environment isn't active: run `source .venv/bin/activate` (Windows: `.venv\Scripts\Activate.ps1`) in the `SolarOptimize` folder, or use `python -m solaroptimize ...`. |
| `ERROR: Invalid requirement: '#'` or `zsh: unknown file attribute` | You pasted a command with a trailing `# comment` into zsh. Paste the command alone, or run `setopt interactivecomments`. |
| `No module named pip`, or `python` not found | Use `python3` (macOS/Linux) or `py` (Windows) to create the environment; inside an active environment, `python` works. |
| `Address already in use` | Another program (or an earlier GUI) is using port 8765: stop it with Ctrl+C, or run `solaroptimize gui --port 9000`. |
| GUI page is blank | It loads three.js from cdn.jsdelivr.net; check your internet connection, proxy or ad blocker. |
| `PySLM needs an OpenGL window` | Install a backend (`python -m pip install pyglet` or `PyQt6`). On headless Linux (servers, CI, WSL without a display) run under `xvfb-run -a`, e.g. `xvfb-run -a solaroptimize gui --no-browser`. `generator="columns"` needs no OpenGL. |
| `Cannot draw program if code has not been set` (macOS) | PySLM's OpenGL renderer failed with this machine's backend, and SolarOptimize falls back to column supports. Install the Qt backend, which vispy prefers on macOS: `python -m pip install PyQt6`, then retry. `python -c "import vispy; print(vispy.sys_info())"` shows which backend vispy uses. |
| `weather="tmy"` fails | PVGIS needs internet; use `"clearsky"` offline. |
| Slow with a year of sun | Lower `n_samples` (6–8 is usually enough), `samples_per_side` (2), or the number of surfaces. |

## Limitations and open problems

* **Direct light only.** There is no diffuse sky or ground albedo yet. (This is a good first
  contribution: an isotropic sky with view factors from the existing visibility test.)
* **No electrical mismatch.** A string is limited by its weakest cell; `pvmismatch` or pvlib's
  single-diode model could add this.
* **Optical shortcuts.** Connector/support reflection is one bounce and ignores the bounce's
  visibility. Supports enter the optimisation only approximately; exact support shading is applied
  after generation.
* **Panel shape.** Panels are square, all the same size, and have no in-plane rotation.
* **Benchmarking.** Whether SV-Flow beats plain gradient ascent is not settled.
  `examples/benchmark.py` shows small, scenario-dependent differences; shadow annealing matters more
  than the Stein terms.
* **Other ideas:** comparisons against genetic algorithms, CMA-ES and MAP-Elites; GPU kernels (CuPy,
  JAX); structural checks on supports.

## Contributing

Pull requests are welcome. Run `pytest` (ideally under `xvfb-run`) before submitting, and if you change
the optimiser, include `python examples/benchmark.py --seeds 5` numbers. Related open-source projects:
[pvlib-python](https://github.com/pvlib/pvlib-python), [PySLM](https://github.com/drlukeparry/pyslm),
[bifacial_radiance](https://github.com/NREL/bifacial_radiance), [pvmismatch](https://github.com/SunPower/PVMismatch).

## References

* Liu, Q. & Wang, D. (2016). *Stein Variational Gradient Descent: A General Purpose Bayesian Inference Algorithm.* NeurIPS.
* Bernardi, M., Ferralis, N., Wan, J. H., Villalon, R. & Grossman, J. C. (2012). *Solar energy generation in three dimensions.* Energy Environ. Sci. 5, 6880.
* Myers, B., Bernardi, M. & Grossman, J. C. (2010). *Three-dimensional photovoltaics.* Appl. Phys. Lett. 96, 071902.
* Holmgren, W., Hansen, C. & Mikofski, M. (2018). *pvlib python.* JOSS 3(29), 884.
* Parry, L. *PySLM: Python library for additive manufacturing and 3D printing, including support generation.* github.com/drlukeparry/pyslm.
* Ineichen, P. & Perez, R. (2002). *A new airmass independent formulation for the Linke turbidity coefficient.* Solar Energy 73, 151–157.

## License

SolarOptimize is MIT licensed. The optional `supports` extra installs PySLM, which is licensed separately
under LGPL-2.1.
