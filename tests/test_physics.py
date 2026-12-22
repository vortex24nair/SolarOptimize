import math

import numpy as np
import pytest

import solaroptimize as so
from solaroptimize import geometry as geo
from solaroptimize.light import PointLight, SunPath, _solar_position_simple
from solaroptimize.model import Optics
from solaroptimize.model import evaluate as _evaluate
from solaroptimize.model import gradient as _gradient
from solaroptimize.optimizer import SwarmOptimizer


def evaluate(params, side, light, g=3, sharpness=None, efficiency=0.2, bifacial=False):
    return _evaluate(params, Optics(side, light, g, efficiency, bifacial), sharpness)


def gradient(params, side, light, g=3, sharpness=8.0):
    return _gradient(params, Optics(side, light, g), sharpness)


def panel(x, y, z, az=0.0, el=math.pi / 2):
    return np.array([[x, y, z, az, el]], float)


def test_frames_orthonormal():
    rng = np.random.default_rng(0)
    p = np.zeros((50, 5))
    p[:, 3] = rng.uniform(-np.pi, np.pi, 50)
    p[:, 4] = rng.uniform(-np.pi / 2, np.pi / 2, 50)
    n, u, v = geo.frames(p)
    for a in (n, u, v):
        assert np.allclose(np.linalg.norm(a, axis=1), 1)
    assert np.allclose((n * u).sum(1), 0) and np.allclose((n * v).sum(1), 0) and np.allclose((u * v).sum(1), 0)
    assert np.allclose(np.cross(u, v), n)  # right-handed: front face is +n


def test_flat_panel_under_overhead_parallel_light():
    side = 0.5
    light = PointLight(0, 90, math.inf, 1000).samples()
    ev = evaluate(panel(1, 1, 0.5), side, light, g=3, efficiency=0.2)
    assert ev["power"] == pytest.approx(0.2 * 1000 * side ** 2)


def test_back_face_receives_nothing_unless_bifacial():
    light = PointLight(0, 90, math.inf, 1000).samples()
    p = panel(1, 1, 0.5, el=-math.pi / 2)
    assert evaluate(p, 0.5, light)["power"] == 0
    assert evaluate(p, 0.5, light, bifacial=True)["power"] > 0


def test_inverse_square_and_far_limit():
    side, t = 0.2, (0, 0, 0)
    p = panel(0, 0, 0)
    near = PointLight(0, 90, 2.0, 1000).samples(t)
    far = PointLight(0, 90, 1e7, 1000).samples(t)
    inf = PointLight(0, 90, math.inf, 1000).samples(t)
    # irradiance is pinned to 1000 W/m^2 at the target, whatever the distance
    assert evaluate(p, side, near)["power"] == pytest.approx(8.0, rel=1e-2)
    assert evaluate(p, side, far)["power"] == pytest.approx(evaluate(p, side, inf)["power"], rel=1e-6)
    # moving the panel 1 m towards a light 2 m away quadruples irradiance
    p2 = panel(0, 0, 1)
    assert evaluate(p2, side, near)["power"] == pytest.approx(4 * 8.0, rel=2e-2)


def test_hard_shadow_blocks_lower_panel():
    side = 0.5
    light = PointLight(0, 90, math.inf, 1000).samples()
    p = np.vstack([panel(1, 1, 0.5), panel(1, 1, 1.5)])
    ev = evaluate(p, side, light)
    assert ev["panel_power"][0] == pytest.approx(0, abs=1e-4)
    assert ev["panel_power"][1] == pytest.approx(0.2 * 1000 * side ** 2)
    # point light *between* the panels: the upper panel no longer shades the lower one
    between = PointLight(0, 90, 0.5, 1000).samples((1, 1, 0.5))  # light at z = 1.0
    p_down = np.vstack([panel(1, 1, 0.5), panel(1, 1, 1.5, el=-math.pi / 2)])
    ev = evaluate(p_down, side, between)
    assert ev["panel_power"][0] > 0 and ev["panel_power"][1] > 0


def test_soft_shadow_converges_to_hard():
    side = 0.5
    light = PointLight(200, 50, 8.0, 1000).samples((1, 1, 1))
    rng = np.random.default_rng(3)
    p = np.zeros((10, 5))
    p[:, :3] = rng.uniform(0.3, 1.7, (10, 3))
    p[:, 3] = rng.normal(-1.6, 0.4, 10)
    p[:, 4] = rng.normal(0.7, 0.3, 10)
    hard = evaluate(p, side, light)["power"]
    errs = [abs(evaluate(p, side, light, sharpness=k)["power"] - hard) for k in (5, 50, 2000)]
    assert errs[2] < errs[0] and errs[2] < 0.02 * hard


@pytest.mark.parametrize("dist", [3.0, math.inf])
def test_locality_decomposed_gradient_matches_brute_force(dist):
    side = 0.5
    rng = np.random.default_rng(0)
    p = np.zeros((7, 5))
    p[:, :3] = rng.uniform(0.3, 1.7, (7, 3))
    p[:, 3] = rng.normal(-1.5, 0.5, 7)
    p[:, 4] = rng.normal(0.6, 0.3, 7)
    light = PointLight(180, 40, dist, 1000).samples((1, 1, 1))
    g, total = gradient(p, side, light, 3, 6.0)
    h = 1e-3
    brute = np.zeros_like(p)
    for i in range(len(p)):
        for m in range(5):
            a, b = p.copy(), p.copy()
            a[i, m] += h
            b[i, m] -= h
            brute[i, m] = (evaluate(a, side, light, 3, 6.0)["power"] - evaluate(b, side, light, 3, 6.0)["power"]) / (2 * h)
    assert total == pytest.approx(evaluate(p, side, light, 3, 6.0)["power"])
    assert np.allclose(g, brute, atol=1e-7 * np.abs(brute).max())


def test_box_projection_keeps_whole_panel_inside():
    rng = np.random.default_rng(1)
    p = np.zeros((200, 5))
    p[:, :3] = rng.uniform(-2, 4, (200, 3))
    p[:, 3] = rng.uniform(-4, 4, 200)
    p[:, 4] = rng.uniform(-2, 2, 200)
    box = np.array([2.0, 1.0, 1.5])
    q = geo.project_into_box(p, 0.4, box)
    c = geo.corners(q, 0.4)
    assert (c >= -1e-9).all() and (c <= box + 1e-9).all()


def test_intersection_detection():
    side = 1.0
    crossing = np.vstack([panel(0, 0, 0), panel(0, 0, 0, az=0.0, el=0.0)])  # flat vs vertical through centre
    assert geo.intersecting_pairs(crossing, side)[0, 1]
    stacked = np.vstack([panel(0, 0, 0), panel(0, 0, 0.3)])  # parallel louvres
    assert not geo.intersecting_pairs(stacked, side).any()
    fixed = geo.resolve_intersections(crossing + 1.0, side, np.array([4.0, 4.0, 4.0]), passes=40)
    assert not geo.intersecting_pairs(fixed, side).any()


def test_sun_position_builtin_matches_pvlib():
    pvlib = pytest.importorskip("pvlib")
    pd = pytest.importorskip("pandas")
    times = pd.date_range("2026-06-21 12:00", periods=6, freq="1h", tz="UTC")
    sp = pvlib.solarposition.get_solarposition(times, 39.77, -86.16)
    hours = times.hour.to_numpy() + times.minute.to_numpy() / 60
    az, el = _solar_position_simple(39.77, -86.16, 172, hours)
    assert np.abs(el - sp["elevation"].to_numpy()).max() < 1.0
    assert np.abs(((az - sp["azimuth"].to_numpy()) + 180) % 360 - 180).max() < 1.5


def test_sun_path_samples():
    L = SunPath(39.77, -86.16, "day", "2026-06-21", n_samples=8).samples()
    assert len(L) == 8 and (L.vec[:, 2] > 0).all()
    assert L.weight.sum() == pytest.approx(1.0)
    assert 14 < L.meta["period_hours"] < 16  # ~15 h of daylight at midsummer in Indianapolis


def test_optimizer_improves_and_stays_feasible():
    scene = so.Scene(panels=so.PanelSpec(count=20))
    opt = SwarmOptimizer(scene, so.Settings(iterations=120, anneal_iters=80, seed=2))
    p0 = opt.snapshot().power
    s = opt.run()
    assert s.power > p0 * 1.05
    assert s.intersections == 0
    c = geo.corners(s.params, scene.panels.side)
    assert (c >= -1e-9).all() and (c <= scene.box() + 1e-9).all()


def test_auto_grow_reaches_target():
    scene = so.Scene(panels=so.PanelSpec(count=4, target_power=300, auto_grow=True))
    r = so.optimize(scene, iterations=200, anneal_iters=100, grow_every=10, seed=0)
    assert r.n_surfaces > 4
    assert r.power >= 0.9 * 300
