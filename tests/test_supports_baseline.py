"""Supports to the base and flat-face baselines."""
import math

import numpy as np
import pytest

import solaroptimize as so
from solaroptimize import supports as sp
from solaroptimize.baseline import baselines, compare


def flat(x, y, z, el=math.pi / 2, az=0.0):
    return np.array([[x, y, z, az, el]])


# ---------------------------------------------------------------- baselines
def test_flat_face_baselines_overhead_light():
    scene = so.Scene(2.0, 1.5, 1.0, lights=[so.PointLight(0, 90, math.inf, 1000)], panels=so.PanelSpec(efficiency=0.2))
    b = baselines(scene, design_area=1.2)
    faces = {f["face"]: f for f in b["faces"]}
    assert faces["top"]["full_power"] == pytest.approx(0.2 * 1000 * 2.0 * 1.5)
    assert faces["top"]["equal_area_power"] == pytest.approx(0.2 * 1000 * 1.2)
    for side in ("south", "north", "east", "west", "bottom"):
        assert faces[side]["full_power"] == pytest.approx(0, abs=1e-9)
    assert b["best_full"]["face"] == "top"


def test_side_face_wins_for_low_southern_light():
    scene = so.Scene(2, 2, 2, lights=[so.PointLight(180, 5, math.inf, 1000)])
    b = baselines(scene)
    assert b["best_full"]["face"] == "south"


def test_equal_area_flat_layout_matches_baseline():
    # 4 panels tiling the top under overhead light == equal-area flat panel on top
    p = np.array([[0.5, 0.5, 2, 0, math.pi / 2], [1.5, 0.5, 2, 0, math.pi / 2],
                  [0.5, 1.5, 2, 0, math.pi / 2], [1.5, 1.5, 2, 0, math.pi / 2]])
    scene = so.Scene(2, 2, 2, lights=[so.PointLight(0, 90, math.inf, 1000)], panels=so.PanelSpec(count=4, side=1.0))
    r = so.evaluate_design(scene, p)
    c = r.comparison()
    assert c["gain_vs_equal_area"] == pytest.approx(0, abs=1e-9)
    assert c["gain_vs_best_face"] == pytest.approx(0, abs=1e-9)


# ---------------------------------------------------------------- supports
def test_anchor_legs_connected_and_separate():
    rng = np.random.default_rng(0)
    p = np.zeros((10, 5)); p[:, :3] = rng.uniform(0.3, 1.7, (10, 3)); p[:, 4] = 0.3
    pts, own = sp.anchor_points(p, 0.3, 3, connected=True)
    assert len(pts) == 3 and len(set(own)) == 3
    pts, own = sp.anchor_points(p, 0.3, 3, connected=False)
    assert len(pts) == 10
    st = sp.approx_struts(p, 0.3, so.Supports(enabled=True, overhang_angle=0.0), connected=True)
    assert len(st) == 3 and (st.b[:, 2] < st.a[:, 2]).all()


def test_overhang_detection():
    up = flat(0, 0, 1)                      # horizontal: bottom face points straight down
    vertical = flat(0, 0, 1, el=0.0)
    tilted = flat(0, 0, 1, el=math.radians(30))   # normal 30 deg above horizon -> bottom 60 deg from down
    assert sp.overhang_mask(up, 45)[0] and not sp.overhang_mask(vertical, 45)[0]
    assert not sp.overhang_mask(tilted, 45)[0] and sp.overhang_mask(tilted, 65)[0]


def test_own_supports_do_not_shade_their_panel():
    scene = so.Scene(2, 2, 2, lights=[so.PointLight(30, 50, math.inf, 1000)],
                     panels=so.PanelSpec(count=1, side=0.5),
                     supports=so.Supports(enabled=True, generator="block", material=so.materials.PRESETS["black ABS"]))
    p = flat(1, 1, 1.5)
    with_sup = so.evaluate_design(scene, p).power
    scene.supports.enabled = False
    assert with_sup == pytest.approx(so.evaluate_design(scene, p).power)


def test_support_columns_shade_a_lower_panel():
    # upper panel overhangs; its support column stands between a low lamp and a lower panel
    scene = so.Scene(3, 3, 2, lights=[so.PointLight(270, 0.0, math.inf, 1000)],   # light from -x, horizontal
                     panels=so.PanelSpec(count=2, side=0.4),
                     supports=so.Supports(enabled=True, generator="columns", column_width=0.3, anchors=1,
                                          material=so.materials.PRESETS["black ABS"]))
    p = np.array([[1.0, 1.5, 1.5, 0.0, math.pi / 2],          # upper, horizontal (overhang)
                  [2.0, 1.5, 0.5, math.pi, 0.0]])             # lower, vertical, facing -x towards the light
    r = so.evaluate_design(scene, p)
    r.add_supports("columns")
    assert r.supports.n_regions >= 1
    assert r.power < r.power_without_supports
    clear = so.evaluate_design(scene, p)
    clear.scene.supports.material = so.Material("glass-like", 0.9, 0.05)
    clear.add_supports("columns")
    assert r.power < clear.power < clear.power_without_supports


def test_mesh_transmission_counts_crossings():
    trimesh = pytest.importorskip("trimesh")
    box = trimesh.creation.box((1, 1, 1)); box.apply_translation([0, 0, 2])
    o = np.zeros((1, 3)); d = np.array([[0, 0, 1.0]])
    assert sp.mesh_log_transmission(o, d, np.array([np.inf]), box, 0.5, "closed")[0] == pytest.approx(math.log(0.5))
    sheet = trimesh.Trimesh([[-1, -1, 3], [1, -1, 3], [0, 1, 3]], [[0, 1, 2]])
    groups = [(box, "closed"), (sheet, "sheet")]
    assert sp.mesh_log_transmission(o, d, np.array([np.inf]), groups, 0.5)[0] == pytest.approx(2 * math.log(0.5))
    assert sp.mesh_log_transmission(o, d, np.array([1.0]), groups, 0.5)[0] == 0   # light closer than the box


def test_supports_roundtrip_and_stl(tmp_path):
    pytest.importorskip("trimesh")
    scene = so.Scene(panels=so.PanelSpec(count=6, side=0.3),
                     connection=so.Connection("connected", max_length=0.2),
                     supports=so.Supports(enabled=True, generator="columns", anchors=2))
    assert so.Scene.from_json(scene.to_json()).to_dict() == scene.to_dict()
    r = so.optimize(scene, iterations=20)
    assert r.supports is not None and r.power_without_supports is not None
    r.save_stl(tmp_path / "m.stl")
    r.save_obj(tmp_path / "m.obj")
    assert (tmp_path / "m.stl").stat().st_size > 1000 and "g supports" in (tmp_path / "m.obj").read_text()


def _pyslm_ok():
    try:
        import pyslm  # noqa: F401
        p = np.array([[1.0, 1.0, 1.0, 0.0, math.pi / 2]])
        sp.generate_supports(p, 0.4, so.Supports(generator="block"), connected=False)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _pyslm_ok(), reason="PySLM or an OpenGL context is not available (try xvfb-run)")
@pytest.mark.parametrize("gen", ["block", "grid"])
def test_pyslm_supports_reach_the_base(gen):
    p = np.array([[1.0, 1.0, 1.2, 0.0, math.pi / 2], [1.6, 1.0, 0.7, 0.0, math.radians(70)]])
    res = sp.generate_supports(p, 0.4, so.Supports(generator=gen, anchors=1), connected=False)
    assert res.n_regions >= 2   # anchors + an overhang support under the horizontal panel
    zmin = min(m.bounds[0, 2] for m in res.meshes)
    assert zmin <= 0.002 and res.mass_kg > 0
