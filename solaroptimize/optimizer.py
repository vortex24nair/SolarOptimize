"""Shadow-Aware Stein Variational Panel Flow (SV-Flow).

Each panel is a *particle* x_i = (position, orientation). Classic Stein
variational gradient descent (Liu & Wang, 2016) moves particles with::

    phi(x_i) = 1/N sum_j [ k(x_j, x_i) grad log p(x_j) + grad_{x_j} k(x_j, x_i) ]

Here ``grad log p(x_j)`` is replaced by the gradient of the *total* soft-shadow
power with respect to panel j (including the shade j casts on everyone else).
The kernel-gradient term is a repulsion that keeps the swarm spread out
instead of piling onto the sunniest spot. On top of that:

* **shadow continuation**: soft-shadow sharpness is annealed from blurry to exact;
* **Stein annealing**: repulsion and coupling fade out, ending in pure refinement;
* **exact feasibility**: every step is projected so that panels stay inside the
  box, don't intersect and, in connected mode, stay joined by connectors no
  longer than ``max_length`` (position-based projection on a spanning tree);
* **load matching**: panels are added or removed to meet a target power,
  within count and area limits.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import numpy as np

from . import geometry as geo
from .model import Optics, Struts, evaluate, gradient
from .supports import approx_struts
from .scene import Scene, Settings


class _Adam:
    def __init__(self, shape, b1=0.9, b2=0.99, eps=1e-8):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0
        self.b1, self.b2, self.eps = b1, b2, eps

    def resize(self, keep_idx, add):
        self.m = np.concatenate([self.m[keep_idx], np.zeros((add, self.m.shape[1]))])
        self.v = np.concatenate([self.v[keep_idx], np.zeros((add, self.v.shape[1]))])

    def step(self, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return mh / (np.sqrt(vh) + self.eps)


@dataclass
class Snapshot:
    """State of the optimiser after an iteration (exact-shadow numbers)."""

    iteration: int
    params: np.ndarray
    power: float                  # exact time-averaged power (W)
    soft_power: float
    panel_power: np.ndarray
    panel_unshaded: np.ndarray
    panel_reflected: np.ndarray
    sharpness: float
    intersections: int
    connected: bool
    connectors: dict              # {"edges","a","b","length"}
    history: list = field(default_factory=list)


class SwarmOptimizer:
    """Stateful SV-Flow optimiser. Call ``step()`` repeatedly or ``run()``.

    ``snapshot()`` is thread-safe, so a GUI can read while another thread steps.
    """

    def __init__(self, scene: Scene | None = None, settings: Settings | None = None, params=None):
        self.scene = scene or Scene()
        self.settings = settings or Settings()
        self.lock = threading.Lock()
        self.reset(params)

    # ------------------------------------------------------------------ setup
    @property
    def side(self) -> float:
        return self.scene.panels.effective_side()

    def reset(self, params=None):
        sc, st = self.scene, self.settings
        self.rng = np.random.default_rng(st.seed)
        self.light = sc.light_samples()
        self.side_fixed = self.side
        if params is not None:
            p = np.asarray(params, float).reshape(-1, 5)
        else:
            p = self._random_panels(sc.panels.count)
        self.params = self._feasible(p, passes=40)
        self.adam = _Adam(self.params.shape)
        self.iteration = 0
        self.history = []
        self.best = None
        self._snap = None
        self._record(soft=0.0)

    def refresh(self):
        """Re-read the scene after non-structural edits (lights, materials, efficiency ...)."""
        with self.lock:
            self.light = self.scene.light_samples()
            if abs(self.side - self.side_fixed) > 1e-12:
                self.side_fixed = self.side
            self.params = self._feasible(self.params)
            self.best = None
            self._record(self._snap.soft_power if self._snap else 0.0)

    def _mean_light_dir(self):
        L = self.light
        c = self.scene.center()
        dirs = np.where(L.kind[:, None] == 1, L.vec - c, L.vec)
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        m = (dirs * (L.weight * L.strength / L.strength.max())[:, None]).sum(0)
        return m / max(np.linalg.norm(m), 1e-9)

    def _random_panels(self, k):
        sc = self.scene
        p = np.zeros((k, 5))
        d = self._mean_light_dir()
        if sc.connection.connected:   # start clustered so connectors are short
            span = np.minimum(sc.box(), max(1.0, k ** (1 / 3)) * 1.4 * self.side + sc.connection.max_length * 3)
            p[:, :3] = sc.center() + (self.rng.uniform(0, 1, (k, 3)) - 0.5) * span
        else:
            p[:, :3] = self.rng.uniform(0, 1, (k, 3)) * sc.box()
        p[:, 3] = math.atan2(d[1], d[0]) + self.rng.normal(0, 0.35, k)
        p[:, 4] = math.asin(np.clip(d[2], -1, 1)) + self.rng.normal(0, 0.35, k)
        return p

    def _feasible(self, p, passes=6):
        sc = self.scene
        box, s = sc.box(), self.side
        p = geo.project_into_box(p, s, box)
        for _ in range(3 if sc.connection.connected else 1):
            p = geo.resolve_intersections(p, s, box, passes=passes)
            if sc.connection.connected:
                p = geo.enforce_connection(p, s, box, sc.connection.max_length, passes=passes)
        return p

    def optics(self, params=None) -> Optics:
        sc = self.scene
        p = self.params if params is None else params
        struts = None
        if sc.connection.connected and len(p) > 1:
            e, a, b, L = geo.connector_tree(p, self.side)
            keep = L > 1e-6
            m = sc.connection.material
            struts = Struts(a[keep], b[keep], sc.connection.width / 2, 1 - m.transmittance, m.reflectance, e[keep])
        if sc.supports.enabled and sc.supports.aware:
            struts = Struts.concat([struts, approx_struts(p, self.side, sc.supports, sc.connection.connected)])
        return Optics(self.side, self.light, sc.panels.samples_per_side, sc.panels.efficiency,
                      sc.panels.bifacial, struts, sc.connection.reflections)

    # ------------------------------------------------------------- one step
    def sharpness(self):
        st = self.settings
        f = min(1.0, self.iteration / max(1, st.anneal_iters))
        return st.sharpness_start * (st.sharpness_end / st.sharpness_start) ** f

    def step(self) -> Snapshot:
        sc, st = self.scene, self.settings
        with self.lock:
            params = self.params.copy()
        N = len(params)
        if N == 0:
            return self.snapshot()
        kappa = self.sharpness()
        g, soft = gradient(params, self.optics(params), kappa)

        scale = sc.box().max()
        pos = params[:, :3] / scale
        diff = pos[:, None, :] - pos[None, :, :]
        d2 = (diff ** 2).sum(-1)
        h = max((1.5 * self.side / scale) ** 2, np.median(d2) / max(math.log(N + 1), 1.0) * 0.25)
        K = np.exp(-d2 / h)

        gn = g.copy()
        gn[:, :3] /= np.sqrt((gn[:, :3] ** 2).mean()) + 1e-12
        gn[:, 3:] /= np.sqrt((gn[:, 3:] ** 2).mean()) + 1e-12
        f_anneal = min(1.0, self.iteration / max(1, st.anneal_iters))
        fade = (1.0 - f_anneal) ** 2
        coup = st.kernel_coupling * fade
        Kc = (1 - coup) * np.eye(N) + coup * K
        phi = (Kc @ gn) / Kc.sum(1, keepdims=True)
        rep = (2.0 / h) * (K[..., None] * diff).sum(1) / N
        rep /= np.sqrt((rep ** 2).sum(-1).mean()) + 1e-12
        lam = st.repulsion * fade * (0.3 if sc.connection.connected else 1.0)
        phi[:, :3] += lam * rep

        upd = self.adam.step(phi)
        new = params.copy()
        new[:, :3] += st.lr_position * scale * upd[:, :3]
        new[:, 3:] += st.lr_angle * upd[:, 3:]
        new = self._feasible(new)

        with self.lock:
            if len(self.params) == N:   # a config change may have reset meanwhile
                self.params = new
                self.iteration += 1
                ps = sc.panels
                if ps.auto_grow and ps.target_power > 0 and self.iteration % st.grow_every == 0:
                    self._match_load()
                self._record(soft)
        return self.snapshot()

    # ------------------------------------------------------- load matching
    def _match_load(self):
        ps = self.scene.panels
        lo, hi = ps.count_limits()
        ev = evaluate(self.params, self.optics())
        N = len(self.params)
        if ev["power"] < ps.target_power and N < hi:
            per_panel = max(ev["power"] / max(N, 1), 1e-9)
            k = int(np.clip(math.ceil((ps.target_power - ev["power"]) / per_panel), 1, 8))
            for _ in range(min(k, hi - N)):
                self._add_best_panel(candidates=48 if k == 1 else 24)
        elif N > lo and ev["power"] > ps.target_power * 1.05:
            worst = int(np.argmin(ev["panel_power"]))
            trial = np.delete(self.params, worst, 0)
            trial = self._feasible(trial)
            if evaluate(trial, self.optics(trial))["power"] >= ps.target_power:
                self.params = trial
                self.adam.resize(np.array([i for i in range(N) if i != worst]), 0)

    def _add_best_panel(self, candidates=48):
        sc = self.scene
        cand = self._random_panels(candidates)
        if sc.connection.connected and len(self.params):
            # place candidates next to existing panels so they can be attached
            anchor = self.params[self.rng.integers(0, len(self.params), candidates), :3]
            cand[:, :3] = anchor + self.rng.normal(0, 1, (candidates, 3)) * (self.side + sc.connection.max_length) * 0.7
        cand = geo.project_into_box(cand, self.side, sc.box())
        best, best_p = None, -1.0
        for i in range(candidates):
            trial = np.vstack([self.params, cand[i:i + 1]])
            if geo.intersecting_pairs(trial, self.side)[-1].any():
                continue
            if sc.connection.connected and not geo.is_connected(trial, self.side, sc.connection.max_length, tol=1.5):
                continue
            o = self.optics(trial)
            o.g = 2
            pw = evaluate(trial, o)["power"]
            if pw > best_p:
                best, best_p = cand[i], pw
        if best is not None:
            self.params = self._feasible(np.vstack([self.params, best]))
            self.adam.resize(np.arange(len(self.params) - 1), 1)

    # ----------------------------------------------------------- reporting
    def _score(self, power, n):
        """Best design: max power; with a target load, the fewest panels that meet it."""
        t = self.scene.panels.target_power
        if t > 0:
            meets = power >= t
            return (meets, -n if meets else 0, power)
        return (True, 0, power)

    def _record(self, soft):
        sc = self.scene
        p = self.params
        ev = evaluate(p, self.optics())
        inter = int(np.triu(geo.intersecting_pairs(p, self.side)).sum())
        e, a, b, L = geo.connector_tree(p, self.side) if sc.connection.connected else (
            np.zeros((0, 2), int), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))
        connected = (not sc.connection.connected) or geo.is_connected(p, self.side, sc.connection.max_length)
        self.history.append((self.iteration, ev["power"], soft, len(p)))
        if len(self.history) > 4000:
            self.history = self.history[::2]
        feasible = inter == 0 and connected
        if feasible:
            score = self._score(ev["power"], len(p))
            if self.best is None or score > self._score(self.best[1], len(self.best[0])):
                self.best = (p.copy(), ev["power"], self.iteration)
        self._snap = Snapshot(self.iteration, p.copy(), ev["power"], soft, ev["panel_power"], ev["panel_unshaded"],
                              ev["panel_reflected"], self.sharpness(), inter, connected,
                              {"edges": e, "a": a, "b": b, "length": L}, list(self.history))

    def snapshot(self) -> Snapshot:
        with self.lock:
            return self._snap

    def run(self, iterations=None, callback=None) -> Snapshot:
        for _ in range(iterations or self.settings.iterations):
            s = self.step()
            if callback:
                callback(s)
        return self.snapshot()
