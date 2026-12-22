"""Tests for multiple lights, light paths, connected structures, materials, constraints and the library API."""
import json
import math

import numpy as np
import pytest

import solaroptimize as so
from solaroptimize import geometry as geo
from solaroptimize.model import Optics, Struts, evaluate, gradient


def flat(x, y, z):
    return np.array([[x, y, z, 0.0, math.pi / 2]])


# ------------------------------------------------------------------ lights
def test_two_lamps_add_up():
    p = flat(1, 1, 1)
    a = so.PointLight(0, 90, math.inf, 600).samples()
    b = so.PointLight(0, 90, math.inf, 400).samples()
    both = so.LightSamples.concat([a, b])
    pa, pb, pab = (evaluate(p, Optics(0.5, L))["power"] for L in (a, b, both))
    assert pab == pytest.approx(pa + pb)
    assert pab == pytest.approx(0.2 * 1000 * 0.25)


def test_duty_cycle_and_absolute_falloff():
    p = flat(0, 0, 0)
    on = so.PointLight(0, 90, math.inf, 1000, duty=1.0).samples()
    half = so.PointLight(0, 90, math.inf, 1000, duty=0.5).samples()
    assert evaluate(p, Optics(0.2, half))["power"] == pytest.approx(0.5 * evaluate(p, Optics(0.2, on))["power"])
    near = so.PointLight(0, 90, 1.0, 1000, absolute=True).samples()   # 1000 W/m2 at 1 m
    far = so.PointLight(0, 90, 10.0, 1000, absolute=True).samples()   # 10 W/m2 at 10 m
    assert evaluate(p, Optics(0.2, far))["power"] == pytest.approx(evaluate(p, Optics(0.2, near))["power"] / 100, rel=2e-2)


def test_light_path_interpolation_and_csv():
    csv = "t,azimuth,elevation,distance,irradiance\n0,90,0,,800\n10,270,0,,800\n"
    lp = so.LightPath(so.parse_keyframes(csv), n_samples=5)
    L = lp.samples()
    assert len(L) == 5 and (L.kind == 0).all()
    assert L.weight.sum() == pytest.approx(1.0)
    assert lp.samples().meta["period_hours"] == 10
    # azimuth interpolates along the shortest arc: 90 -> 270 passes through 180 (south, -y)
    assert L.vec[2] == pytest.approx([0, -1, 0], abs=1e-9)
    near = so.LightPath([{"t": 0, "azimuth": 0, "elevation": 90, "distance": 2, "irradiance": 1000},
                         {"t": 1, "azimuth": 0, "elevation": 90, "distance": 8, "irradiance": 1000}], n_samples=2)
    L2 = near.samples((0, 0, 0))
    assert (L2.kind == 1).all() and np.all(np.diff(L2.vec[:, 2]) > 0)  # log-distance interpolation moves outwards


@pytest.mark.parametrize("period,days", [("day", 1), ("range", 93), ("year", 365)])
def test_sun_periods(period, days):
    L = so.SunPath(39.77, -86.16, period, "2026-06-21", "2026-09-21", n_samples=8).samples()
    assert len(L) <= 8 and L.weight.sum() == pytest.approx(1.0)
    assert L.meta["days"] == days
    assert 9 * days < L.meta["period_hours"] < 16 * days


def test_direction_clustering_preserves_energy():
    from solaroptimize.light import _cluster_directions
    rng = np.random.default_rng(0)
    d = rng.normal(size=(500, 3)); d[:, 2] = np.abs(d[:, 2]); d /= np.linalg.norm(d, axis=1, keepdims=True)
    e = rng.uniform(100, 900, 500); t = rng.uniform(0.1, 1, 500)
    c, ce, ct = _cluster_directions(d, e, t, 12)
    assert len(c) <= 12 and ct.sum() == pytest.approx(t.sum()) and (ce * ct).sum() == pytest.approx((e * t).sum())


# ------------------------------------------------------- connected geometry
def test_connector_tree_spans_all_panels():
    rng = np.random.default_rng(1)
    p = np.zeros((15, 5)); p[:, :3] = rng.uniform(0, 3, (15, 3)); p[:, 4] = 1.0
    e, a, b, L = geo.connector_tree(p, 0.3)
    assert len(e) == 14 and len(set(e.ravel())) == 15
    assert np.allclose(np.linalg.norm(b - a, axis=1), L)


def test_enforce_connection_joins_structure():
    rng = np.random.default_rng(2)
    p = np.zeros((12, 5)); p[:, :3] = rng.uniform(0.3, 2.7, (12, 3)); p[:, 4] = 0.8
    q = geo.enforce_connection(p, 0.3, np.array([3.0, 3, 3]), 0.1, passes=300)
    assert geo.is_connected(q, 0.3, 0.1)


def test_strut_shadow_uses_transmittance():
    side = 0.5
    p = flat(1, 1, 0.5)
    L = so.PointLight(0, 90, math.inf, 1000).samples()
    bar = (np.array([[0.5, 1.0, 1.0]]), np.array([[1.5, 1.0, 1.0]]))   # rod over the panel's centre line
    base = evaluate(p, Optics(side, L, g=10))["power"]
    opaque = evaluate(p, Optics(side, L, 10, struts=Struts(*bar, 0.05, 1.0, 0.0)))["power"]
    clear = evaluate(p, Optics(side, L, 10, struts=Struts(*bar, 0.05, 0.2, 0.0)))["power"]
    assert opaque < base and clear < base
    assert (base - clear) == pytest.approx(0.2 * (base - opaque), rel=1e-6)
    assert 0.1 < (base - opaque) / base < 0.3   # 0.1 m wide shadow on a 0.5 m panel ~ 20 %


def test_reflective_strut_adds_light():
    side = 0.5
    p = flat(1, 1, 0.5)
    L = so.PointLight(0, 90, math.inf, 1000).samples()
    bar = (np.array([[0.4, 1.4, 0.7]]), np.array([[1.6, 1.4, 0.7]]))  # beside the panel, no shadow
    dark = evaluate(p, Optics(side, L, 3, struts=Struts(*bar, 0.03, 1.0, 0.0)))
    shiny = evaluate(p, Optics(side, L, 3, struts=Struts(*bar, 0.03, 1.0, 0.9)))
    assert dark["panel_reflected"][0] == 0 and shiny["panel_reflected"][0] > 0
    assert shiny["power"] > dark["power"]


def test_gradient_with_struts_matches_brute_force():
    rng = np.random.default_rng(0)
    p = np.zeros((6, 5)); p[:, :3] = rng.uniform(0.3, 1.7, (6, 3)); p[:, 3] = rng.normal(-1.5, .5, 6); p[:, 4] = rng.normal(.6, .3, 6)
    _, a, b, _ = geo.connector_tree(p, 0.5)
    o = Optics(0.5, so.PointLight(180, 40, 3.0, 1000).samples((1, 1, 1)), 3, struts=Struts(a, b, 0.03, 0.6, 0.0))
    g, _ = gradient(p, o, 6.0)
    brute = np.zeros_like(p)
    for i in range(6):
        for m in range(5):
            A, B = p.copy(), p.copy(); A[i, m] += 1e-3; B[i, m] -= 1e-3
            brute[i, m] = (evaluate(A, o, 6.0)["power"] - evaluate(B, o, 6.0)["power"]) / 2e-3
    assert np.allclose(g, brute, atol=1e-7 * np.abs(brute).max())


def test_materials_validate():
    with pytest.raises(ValueError):
        so.Material("bad", 0.7, 0.5)
    m = so.materials.PRESETS["white PVC"]
    assert m.absorptance == pytest.approx(1 - m.transmittance - m.reflectance)


def test_connected_optimisation_is_connected():
    scene = so.Scene(panels=so.PanelSpec(count=12, side=0.3),
                     connection=so.Connection("connected", so.materials.PRESETS["black ABS"], 0.02, 0.15))
    r = so.optimize(scene, iterations=80, anneal_iters=60)
    assert r.connected and r.intersections == 0
    assert len(r.connectors["length"]) == 11 and r.connectors["length"].max() <= 0.15 * 1.05


# ------------------------------------------------------------- constraints
def test_total_area_constraint():
    scene = so.Scene(panels=so.PanelSpec(count=25, total_area=2.0))
    r = so.optimize(scene, iterations=20)
    assert r.n_surfaces == 25 and r.area == pytest.approx(2.0)


def test_auto_grow_respects_area_cap():
    scene = so.Scene(panels=so.PanelSpec(count=3, side=0.4, target_power=5000, auto_grow=True, max_total_area=1.0))
    r = so.optimize(scene, iterations=120, grow_every=10)
    assert r.area <= 1.0 + 1e-9 and r.n_surfaces == 6   # floor(1.0 / 0.16)


# ----------------------------------------------------------------- library
def test_scene_roundtrip_and_result_io(tmp_path):
    scene = so.Scene(1.5, 1.0, 1.2,
                     lights=[so.SunPath(period="year", n_samples=6), so.PointLight(90, 10, math.inf, 200),
                             so.LightPath(n_samples=3)],
                     panels=so.PanelSpec(count=8, total_area=0.6),
                     connection=so.Connection("connected", so.Material("my polymer", 0.5, 0.3, 0.8), 0.01, 0.2))
    s2 = so.Scene.from_json(scene.to_json())
    assert s2.to_dict() == scene.to_dict()
    r = so.optimize(scene, iterations=15)
    assert r.energy_kwh == pytest.approx(r.power * r.period_hours / 1000)
    path = tmp_path / "d.json"
    r.save(path)
    d = json.loads(path.read_text())
    assert d["summary"]["n_surfaces"] == 8 and len(d["connectors"]) == 7
    assert so.load(path).power == pytest.approx(r.power)
    r.save_obj(tmp_path / "d.obj")
    assert "g connectors" in (tmp_path / "d.obj").read_text()


def test_cli_template_and_optimize(tmp_path, capsys):
    from solaroptimize.cli import main
    main(["template"])
    (tmp_path / "s.json").write_text(capsys.readouterr().out)
    main(["optimize", "--scene", str(tmp_path / "s.json"), "--iterations", "10", "--panels", "6",
          "--lamp", "90,20,5,300", "--out", str(tmp_path / "d.json")])
    d = json.loads((tmp_path / "d.json").read_text())
    assert d["summary"]["n_surfaces"] == 6 and d["scene"]["lights"][0]["name"] == "lamp 1"
