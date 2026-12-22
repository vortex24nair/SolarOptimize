"""Compare optimised 3D designs against a flat solar panel on a face of the box.

For every scenario the optimised design is compared with
  * the best *whole-face* flat panel (the most power a flat panel on the box can give), and
  * the best *equal-area* flat panel (same PV area as the design, capped at the face area),
under exactly the same lights. Writes docs/images/baseline_comparison.png and a markdown table.

    python examples/compare_baselines.py              # ~5-10 minutes
    xvfb-run -a python examples/compare_baselines.py  # headless Linux (PySLM supports need OpenGL)
"""
import argparse
import math
import os
import time

import solaroptimize as so

IND = dict(latitude=39.77, longitude=-86.16)


def scenarios():
    pv = lambda **k: so.PanelSpec(**{"count": 48, "side": 0.4, **k})
    return {
        "Lamp 10 m away (40° up)": so.Scene(lights=[so.PointLight(180, 40, 10.0, 1000)], panels=pv()),
        "Parallel light (40° up)": so.Scene(lights=[so.PointLight(180, 40, math.inf, 1000)], panels=pv()),
        "Low parallel light (10° up)": so.Scene(lights=[so.PointLight(180, 10, math.inf, 1000)], panels=pv()),
        "Sun, summer solstice": so.Scene(lights=[so.SunPath(**IND, period="day", date="2026-06-21", n_samples=8)], panels=pv()),
        "Sun, winter solstice": so.Scene(lights=[so.SunPath(**IND, period="day", date="2026-12-21", n_samples=8)], panels=pv()),
        "Sun, whole year": so.Scene(lights=[so.SunPath(**IND, period="year", n_samples=8)], panels=pv()),
        "Year sun + lamp, connected,\ngrid supports (3 m² PV)": so.Scene(
            lights=[so.SunPath(**IND, period="year", n_samples=8), so.PointLight(90, 15, 6.0, 250, duty=0.5)],
            panels=so.PanelSpec(count=30, total_area=3.0),
            connection=so.Connection("connected", so.materials.PRESETS["clear polycarbonate"], max_length=0.2),
            supports=so.Supports(enabled=True, generator="grid")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "docs", "images"))
    a = ap.parse_args()
    rows = []
    for name, scene in scenarios().items():
        t0 = time.time()
        r = so.optimize(scene, iterations=a.iterations, anneal_iters=int(0.7 * a.iterations))
        c = r.comparison()
        rows.append((name, r, c))
        print(f"{name.replace(chr(10), ' '):48s} design {r.power:7.1f} W | best face {c['best_face']:5s} "
              f"{c['best_face_power']:7.1f} W ({100 * c['gain_vs_best_face']:+6.1f}%) | equal-area "
              f"{c['best_equal_area_power']:7.1f} W ({100 * c['gain_vs_equal_area']:+6.1f}%) | {time.time() - t0:5.1f}s",
              flush=True)

    print("\n| Scenario | PV area | Design | Best whole face | vs face | Equal-area flat | vs equal-area |")
    print("|---|---|---|---|---|---|---|")
    for name, r, c in rows:
        print(f"| {name.replace(chr(10), ' ')} | {r.area:.2f} m² | **{r.power:.0f} W** | {c['best_face']} "
              f"{c['best_face_power']:.0f} W | {100 * c['gain_vs_best_face']:+.0f}% | "
              f"{c['best_equal_area_power']:.0f} W | {100 * c['gain_vs_equal_area']:+.0f}% |")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return
    os.makedirs(a.out, exist_ok=True)
    names = [n for n, _, _ in rows]
    design = [r.power for _, r, _ in rows]
    face = [c["best_face_power"] for _, _, c in rows]
    eq = [c["best_equal_area_power"] for _, _, c in rows]
    x = np.arange(len(rows))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150)
    ax.bar(x - w, eq, w, label="flat panel, same PV area, best face", color="#9aa4b2")
    ax.bar(x, face, w, label="flat panel covering the best whole face", color="#58a6ff")
    ax.bar(x + w, design, w, label="SolarOptimize 3D design", color="#f5b942")
    for i, (d, f) in enumerate(zip(design, face)):
        ax.text(i + w, d, f"{100 * (d / f - 1):+.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("time-averaged power (W)")
    ax.set_title("Optimised 3D geometry vs a flat panel on a face of the 2 × 2 × 2 m box")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "baseline_comparison.png"))
    print("chart ->", os.path.join(a.out, "baseline_comparison.png"))


if __name__ == "__main__":
    main()
