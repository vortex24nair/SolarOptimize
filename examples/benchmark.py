"""Ablation benchmark: does each part of SV-Flow help?

Runs every variant on several seeds and prints the mean / std of the best
exact-shadow power. Add a variant, re-run, and report the numbers in your PR.

    python examples/benchmark.py            # quick
    python examples/benchmark.py --seeds 8  # more reliable
"""
import argparse
import math
import time

import numpy as np

import solaroptimize as so

SCENARIOS = {
    "lamp 10 m away": lambda: so.Scene(lights=[so.PointLight(distance=10.0)], panels=so.PanelSpec(count=48)),
    "parallel light": lambda: so.Scene(lights=[so.PointLight(distance=math.inf)], panels=so.PanelSpec(count=48)),
    "sun, whole year": lambda: so.Scene(lights=[so.SunPath(period="year", n_samples=6)], panels=so.PanelSpec(count=36)),
    "connected, sun + lamp": lambda: so.Scene(
        lights=[so.SunPath(n_samples=5), so.PointLight(90, 10, 5, 300)], panels=so.PanelSpec(count=30, total_area=3.0),
        connection=so.Connection("connected", so.materials.PRESETS["clear polycarbonate"], max_length=0.2)),
}
VARIANTS = {
    "SV-Flow (default)": {},
    "plain gradient (no Stein terms)": dict(repulsion=0.0, kernel_coupling=0.0),
    "SV-Flow + kernel coupling": dict(kernel_coupling=0.5),
    "no shadow annealing": dict(sharpness_start=120.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=300)
    a = ap.parse_args()
    for sname, make in SCENARIOS.items():
        print(f"\n== {sname}")
        for vname, var in VARIANTS.items():
            res, t0 = [], time.time()
            for seed in range(a.seeds):
                r = so.optimize(make(), iterations=a.iterations, anneal_iters=int(0.7 * a.iterations), seed=seed, **var)
                res.append(r.power)
            print(f"  {vname:34s} {np.mean(res):9.1f} W  ± {np.std(res):6.1f}   ({time.time() - t0:5.1f}s)")


if __name__ == "__main__":
    main()
