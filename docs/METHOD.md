> The README's [The maths](../README.md#the-maths) section is the complete, up-to-date write-up
> (including supports and baselines). This file has extra background notes.

# SV-Flow: shadow-aware Stein variational panel flow

## Problem

Place N square photovoltaic panels (side `s`) anywhere inside a box
`[0,W] x [0,D] x [0,H]`, each with any orientation, so that the average
electrical power under a given light is as large as possible (or so that a
target power is met with as few panels as possible). Panels must lie entirely
inside the box and must not pass through each other. They shade each other,
which is what makes the problem hard: the objective is non-convex and, with
exact shadows, piecewise constant in places, so its gradient is zero almost
everywhere.

Earlier 3D-photovoltaics work (Bernardi et al., *Appl. Phys. Lett.* 2010;
*Energy Environ. Sci.* 2012) solved a related problem with a **genetic
algorithm** over triangle meshes. More recent work (arXiv 2605.16191, 2026)
uses a coding agent with tree search. As far as a literature search in
December 2026 could find, nobody has used Stein variational gradient descent
or differentiable soft shadows for this problem. **Check again before you
publish:** search Google Scholar for "Stein variational" together with
"photovoltaic", "solar" and "3DPV".

## Light model (see also the sections on sources below)

Every light is a list of samples, either *directional* (parallel rays,
irradiance `E`) or *point* (position `q`, intensity `I`, irradiance
`I/|q-p|^2`). A `PointLight` at distance `d` from the box centre has its
intensity set to `E0·d²`, so `E0` W/m² arrives at the box centre whatever
`d` is. Moving the light away therefore changes the *physics* (rays diverge
less, and the 1/r² gradient across the box flattens) without changing the
overall brightness. As `d → ∞` the result converges exactly to the
directional case (this is unit-tested). A `SunPath` is a set of directional
samples weighted by daylight duration, from pvlib's solar position and
Ineichen clear-sky DNI, or a built-in fallback if pvlib is missing.

Power is computed on a `g x g` grid of sample points on each panel:

    P = Σ_i Σ_k Σ_l  w_l · η · dA · E_l(p_ik) · max(0, n_i · ω_l(p_ik)) · V_ikl

## 1. Differentiable soft shadows

Visibility `V_ikl = Π_{j≠i} (1 − occ_j)`. With exact shadows `occ` is the
0/1 ray–square test: is the hit distance `t` in `(0, t_max)`, and do both
in-plane coordinates satisfy `|a|, |b| < s/2`? SV-Flow replaces each of those
four step functions with a logistic sigmoid of sharpness `κ/s`. That gives a
smooth "penumbra" whose gradient tells a panel that it is *about* to be
shaded, or that it is *about* to shade a neighbour, before it happens.

## 2. Shadow continuation

`κ` is annealed geometrically from `κ_start` (≈6, very blurry) to `κ_end`
(≈120, practically exact). Early on the landscape is smooth and long-range;
by the end the optimiser is working on the true objective. The GUI always
reports the **exact** power alongside the soft one.

## 3. Locality-decomposed simultaneous central differences

Analytic gradients through the shadow product are messy, and autodiff would
add a heavy dependency. Instead, notice that

    P = Σ_receivers r_i(θ_i) · Π_{j≠i} T(ray_i(θ_i), θ_j)

depends on panel `i` in exactly two ways: through its *own rays* (as a
receiver) and through the factor it contributes to *everyone else's* rays (as
an occluder). So shift parameter `m` of **all** panels at once by `±δ` and
evaluate

* the receiver term: perturbed rays against the unperturbed occluders; and
* the occluder term: unperturbed rays against the perturbed occluders,
  keeping only the column of occluder `i` for each `i` (the rest cancel in
  log space).

Their sum is *exactly* the change from moving panel `i` alone. The full
gradient for all `5N` parameters therefore costs 20 batched evaluations
instead of `10N`. The unit tests check it against brute-force finite
differences (agreement to about 1e-11).

## 4. Stein variational panel flow

Each panel is a particle. The SVGD update (Liu & Wang, 2016) is

    φ(x_i) = 1/N Σ_j [ k(x_j, x_i) ∇_{x_j} log p(x_j) + ∇_{x_j} k(x_j, x_i) ]

with `∇ log p` replaced by the (RMS-normalised) gradient of the total soft
power with respect to panel `j`, which already includes the shade `j` casts
on others, and an RBF kernel on panel positions whose bandwidth is tied to
the panel size. The second term is a repulsion that spreads the swarm through
the box instead of letting it collapse onto the single sunniest region. The
optional first-term smoothing (`kernel_coupling`) makes neighbouring panels
tilt and drift together. Both Stein terms fade out as `(1 − progress)²` over
the annealing window, so the run ends with pure exact-shadow gradient
refinement. Steps use Adam.

## 5. Exact feasibility

After every step each panel's centre is clamped so that the whole square stays
inside the box (exact for any orientation, using the panel's axis-aligned
half-extent `s/2·(|u|+|v|)`). Physically intersecting pairs are then detected
exactly (plane–plane intersection line clipped by both squares, plus a
coplanar test) and pushed apart.

## 6. Load matching

If `target_power` and `auto_grow` are set, every `grow_every` iterations the
optimiser either adds the best of 48 random non-intersecting candidate panels
(when below target) or removes the weakest panel (when more than 5 % above
target and removing it keeps the target met).

## 7. Multiple sources, sun periods and light paths

All enabled sources act simultaneously, and each sample carries a time weight (the fraction of the period
it represents), so the objective is **time-averaged power**. A full year of sun (5-minute clear-sky steps
on 12 representative days, or 8760 TMY hours) is compressed into `n_samples` directions by
**energy-weighted spherical k-means**. Each cluster keeps its exact total time and beam energy, so the
compression loses angular detail but no energy. Custom light paths interpolate keyframes, with azimuth
along the shortest arc and distance in log space, so that a light moving from 10 m to 10 km travels
smoothly.

## 8. One connected structure and connector materials

In connected mode the connectors are a **minimum spanning tree** (Prim's algorithm) between the
surfaces' nearest attachment points (corners and edge midpoints). After every SV-Flow step a
**position-based projection** pulls the two ends of every over-long tree edge together until all
connectors are at most `max_length`. It alternates with the box projection and the intersection
push-apart, so the design stays feasible all the time.

Connectors are round struts of diameter `w` made of a material with transmittance τ and reflectance ρ:

* **Shading**: a ray crossing a strut is attenuated by `1 − (1 − τ)·occ`, with `occ` the (soft or hard)
  ray–segment proximity test. A clear polymer strut barely shades; an opaque one casts a full shadow.
* **Reflection**: each lit strut segment intercepts `E·w·ℓ·sin θ` (θ is the angle between the ray
  and the strut) and re-radiates `ρ` of it isotropically. Panels receive `ρΦ·cos θ_p / (4π r²)`. This is
  one bounce, and the visibility of the bounce is ignored.
* **Absorptance** (1 − τ − ρ) becomes heat; **emissivity** and **density** are exported (connector
  mass is reported) for thermal and structural post-processing.

In the gradient, the connectors and their reflected light are held fixed for one evaluation (they are
rebuilt every step), so panels are pushed out of strut shadows, but the effect of a panel's motion on its
own struts is not differentiated. This is a deliberate approximation, and it is unit-tested against brute
force with connectors fixed.

## 9. Area and surface-count constraints

`count` sets the number of separate surfaces. `total_area` fixes the total PV area exactly by
setting the side to `sqrt(total_area/count)`. In auto-grow mode the swarm adds surfaces (several at once,
sized to the shortfall) or removes the weakest one, within `[min_count, max_count]` and below
`max_total_area`. With a target, the reported best design is the **fewest surfaces that meet it**.

## Honest results so far

`examples/benchmark.py` compares variants on several seeds. In first tests,
the Stein repulsion gave a small gain and less variation between seeds
compared with plain gradient ascent using the same soft-shadow continuation:
on a summer sun path, 454.9 ± 0.6 W against 452.2 ± 2.6 W (36 panels, 3
seeds). Shadow annealing mattered more than either Stein term, and strong
kernel coupling *hurt*, which is why it is off by default. The method is
new; whether it is *better* is an open question, and a good one to answer
with a proper study.

## Open problems (good first contributions)

* Diffuse sky light and ground-reflected light (albedo). Only the direct beam
  is modelled now.
* Electrical mismatch: a string is limited by its weakest cell. Integrate
  `pvmismatch` or pvlib's single-diode model.
* Panels of different sizes, rectangles, and in-plane rotation.
* Year-long TMY weather instead of a clear-sky day.
* A cost objective (cell area, structure) for Pareto fronts.
* Comparison against a genetic algorithm (Bernardi 2010 style), CMA-ES and
  MAP-Elites on the same scenarios.
* Running `log_transmission` on a GPU (CuPy or JAX) for thousands of panels.
