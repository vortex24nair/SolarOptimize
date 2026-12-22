"""Irradiance model with differentiable soft shadows, connector shading and one-bounce reflection.

For every receiver sample point p on panel i and every light sample l::

    P_ikl = w_l * eta * dA * E_l(p) * max(0, n_i . w_l(p)) * V_ikl

where w_l(p) is the unit vector from p to the light, E_l(p) the normal
irradiance (constant for a directional light, I / r^2 for a point light) and
w_l the sample's time weight. Visibility is a product over every *other*
panel j and every connector c::

    V_ikl = prod_j (1 - occ_j) * prod_c (1 - (1 - tau) occ_c)

With ``sharpness=None`` occlusion is the exact 0/1 ray test. With a finite
sharpness kappa each step function becomes a logistic sigmoid ("soft
shadows"), so gradients flow to receivers and occluders. Raising kappa during
optimisation (continuation) recovers the exact model.

Connectors with reflectance rho add a one-bounce diffuse term: each lit
connector segment re-radiates rho times the power it intercepts, isotropically,
onto the panels (bounce visibility is ignored).

Gradients use *locality-decomposed simultaneous central differences* (see
``gradient``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .geometry import frames, grid_offsets
from .light import LightSamples

LOG_EPS = 1e-7


@dataclass
class Struts:
    """Round rods from a[c] to b[c]: connectors and support columns (fixed occluders/reflectors).

    ``radius``, ``opacity`` (= 1 - transmittance) and ``reflectance`` may be scalars or
    per-rod arrays.
    """

    a: np.ndarray
    b: np.ndarray
    radius: float
    opacity: float
    reflectance: float
    owners: Optional[np.ndarray] = None   # (C,2) panel indices a rod is attached to (-1 = none)

    def __post_init__(self):
        C = len(self.a)
        self.owners = (np.full((C, 2), -1, int) if self.owners is None
                       else np.asarray(self.owners, int).reshape(C, 2))
        self.radius = np.broadcast_to(np.asarray(self.radius, float), (C,)).copy()
        self.opacity = np.broadcast_to(np.asarray(self.opacity, float), (C,)).copy()
        self.reflectance = np.broadcast_to(np.asarray(self.reflectance, float), (C,)).copy()

    def __len__(self):
        return len(self.a)

    @staticmethod
    def concat(parts):
        parts = [p for p in parts if p is not None and len(p)]
        if not parts:
            return None
        cat = lambda k: np.concatenate([getattr(p, k) for p in parts])
        return Struts(cat("a"), cat("b"), cat("radius"), cat("opacity"), cat("reflectance"), cat("owners"))


@dataclass
class Optics:
    """Everything the model needs apart from the panel parameters."""

    side: float
    light: LightSamples
    g: int = 3
    efficiency: float = 0.2
    bifacial: bool = False
    struts: Optional[Struts] = None
    reflections: bool = True
    support_mesh: object = None        # trimesh of generated supports (exact evaluation only)
    support_transmittance: float = 0.0


@dataclass
class Rays:
    origin: np.ndarray     # (N,S,L,3)
    dirn: np.ndarray       # (N,S,L,3) unit, towards light
    tmax: np.ndarray       # (N,S,L)   inf for directional
    E: np.ndarray          # (N,S,L)   normal irradiance at the origin


def _sig(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def rays_from_points(pts: np.ndarray, light: LightSamples) -> Rays:
    """Rays from points of shape (..., 3) to every light sample: arrays (..., L)."""
    p = pts[..., None, :]
    kind = light.kind
    vec = light.vec
    to_pt = vec - p
    dist = np.linalg.norm(to_pt, axis=-1)
    is_pt = kind == 1
    dirn = np.where(is_pt[..., None], to_pt / np.maximum(dist, 1e-12)[..., None], np.broadcast_to(vec, to_pt.shape))
    E = np.where(is_pt, light.strength / np.maximum(dist, 1e-9) ** 2, light.strength)
    tmax = np.where(is_pt, dist, np.inf)
    return Rays(np.broadcast_to(p, dirn.shape), dirn, tmax, E)


def sample_frame(params, o: Optics):
    n, u, v = frames(params)
    off = grid_offsets(o.side, o.g)
    pts = params[:, None, :3] + off[None, :, 0:1] * u[:, None] + off[None, :, 1:2] * v[:, None]  # (N,S,3)
    return pts, n


def receiver_power(rays: Rays, n, o: Optics):
    """Unshaded, time-weighted power of each ray sample (N,S,L)."""
    cos = (rays.dirn * n[:, None, None, :]).sum(-1)
    cos = np.abs(cos) if o.bifacial else np.maximum(cos, 0.0)
    dA = (o.side / o.g) ** 2
    return o.efficiency * dA * rays.E * cos * o.light.weight


def log_transmission(rays: Rays, occ_params, side, sharpness=None, self_mask=True):
    """log(1 - occ) for every ray against every panel occluder: shape (..., M)."""
    n, u, v = frames(occ_params)  # (M,3)
    c = occ_params[:, :3]
    o = rays.origin[..., None, :]
    d = rays.dirn[..., None, :]
    denom = (d * n).sum(-1)
    num = ((c - o) * n).sum(-1)
    small = np.abs(denom) < 1e-9
    t = num / np.where(small, 1e-9, denom)
    hit = o + t[..., None] * d - c
    a = (hit * u).sum(-1)
    b = (hit * v).sum(-1)
    h = side / 2
    tmax = rays.tmax[..., None]
    if sharpness is None:
        occ = (t > 1e-7 * side) & (t < tmax) & (np.abs(a) < h) & (np.abs(b) < h) & ~small
        occ = occ.astype(float)
    else:
        k = sharpness / side
        occ = _sig(k * t)
        finite = np.isfinite(tmax)
        occ = occ * np.where(finite, _sig(k * (np.where(finite, tmax, 0) - t)), 1.0)
        occ = occ * _sig(k * (h - np.abs(a))) * _sig(k * (h - np.abs(b)))
        occ = np.where(small, 0.0, occ)
    logT = np.log(np.clip(1.0 - occ, LOG_EPS, 1.0))
    if self_mask:
        N = logT.shape[0]
        logT[np.arange(N), ..., np.arange(N)] = 0.0
    return logT


def strut_log_transmission(rays: Rays, st: Struts, side, sharpness=None, receivers=None):
    """sum over rods of log(1 - opacity * occ): shape (...).

    ``receivers`` (one panel index per entry of the first ray axis) stops a rod from
    shading the panel it is attached to.
    """
    if st is None or len(st) == 0 or not (st.opacity > 0).any():
        return np.zeros(rays.origin.shape[:-1])
    o = rays.origin[..., None, :]
    d = rays.dirn[..., None, :]
    A = st.a
    e = st.b - st.a                         # (C,3)
    w0 = o - A
    b_ = (d * e).sum(-1)
    c_ = (e * e).sum(-1)
    d_ = (d * w0).sum(-1)
    e_ = (e * w0).sum(-1)
    den = c_ - b_ ** 2                      # |d| = 1
    ok = den > 1e-12 * np.maximum(c_, 1e-12)
    s = np.where(ok, (e_ - b_ * d_) / np.where(ok, den, 1.0), 0.0)
    s = np.clip(np.where(c_ > 1e-14, s, 0.0), 0.0, 1.0)
    t = s * b_ - d_
    tmax = rays.tmax[..., None]
    t = np.minimum(t, np.where(np.isfinite(tmax), tmax, np.inf))
    tc = np.maximum(t, 0.0)
    gap = o + tc[..., None] * d - (A + s[..., None] * e)
    dist = np.linalg.norm(gap, axis=-1)
    r = st.radius
    if sharpness is None:
        occ = ((dist < r) & (t > 1e-6 * side)).astype(float)
    else:
        k = sharpness / np.maximum(2 * r, 1e-6)
        occ = _sig(k * (r - dist)) * _sig(k * t)
    if receivers is not None:
        own = (st.owners[None, :, 0] == receivers[:, None]) | (st.owners[None, :, 1] == receivers[:, None])
        occ = np.where(own.reshape(own.shape[:1] + (1,) * (occ.ndim - 2) + own.shape[1:]), 0.0, occ)
    return np.log(np.clip(1.0 - st.opacity * occ, LOG_EPS, 1.0)).sum(-1)


def _strut_points(st: Struts, m=3):
    f = (np.arange(m) + 0.5) / m
    e = st.b - st.a
    L = np.linalg.norm(e, axis=1)
    pts = st.a[:, None, :] + f[None, :, None] * e[:, None, :]
    axis = e / np.maximum(L, 1e-12)[:, None]
    seg = L / m
    return pts.reshape(-1, 3), np.repeat(axis, m, 0), np.repeat(seg, m), np.repeat(st.radius, m), np.repeat(st.reflectance, m)


def strut_emitters(params, o: Optics, m=3):
    """Points on lit connectors with the radiant intensity (W/sr) they re-radiate."""
    st = o.struts
    if st is None or len(st) == 0 or not (st.reflectance > 0).any() or not o.reflections:
        return None
    P, axis, seg, rad, rho = _strut_points(st, m)
    keep = (seg > 1e-6) & (rho > 0)
    P, axis, seg, rad, rho = P[keep], axis[keep], seg[keep], rad[keep], rho[keep]
    if len(P) == 0:
        return None
    r = rays_from_points(P, o.light)                       # (M,L)
    sin = np.linalg.norm(np.cross(axis[:, None, :], r.dirn), axis=-1)
    vis = np.exp(log_transmission(r, params, o.side, None, self_mask=False).sum(-1))
    phi = r.E * (2 * rad * seg)[:, None] * sin * vis * o.light.weight
    intensity = rho * phi.sum(-1) / (4 * np.pi)    # W/sr, time-averaged
    return P, intensity


def reflected_power(pts, n, emitters, o: Optics):
    """(N,) power each panel receives from connector reflections."""
    if emitters is None:
        return np.zeros(len(pts))
    P, I = emitters
    vec = P[None, None, :, :] - pts[:, :, None, :]           # (N,S,M,3)
    dist = np.linalg.norm(vec, axis=-1)
    dmin = max(o.side / o.g, 2 * float(o.struts.radius.max()))
    cos = (vec * n[:, None, None, :]).sum(-1) / np.maximum(dist, 1e-12)
    cos = np.abs(cos) if o.bifacial else np.maximum(cos, 0.0)
    irr = (I * cos / np.maximum(dist, dmin) ** 2).sum(-1)    # (N,S)
    return o.efficiency * (o.side / o.g) ** 2 * irr.sum(-1)


def _receiver_terms(params, o: Optics, sharpness, occluders, emitters):
    pts, n = sample_frame(params, o)
    rays = rays_from_points(pts, o.light)
    pw = receiver_power(rays, n, o)
    lt = log_transmission(rays, occluders, o.side, sharpness)
    slt = strut_log_transmission(rays, o.struts, o.side, sharpness, np.arange(len(params)))
    return rays, pw, lt, slt, reflected_power(pts, n, emitters, o)


def evaluate(params, o: Optics, sharpness=None):
    """Time-averaged electrical power (W) plus per-panel diagnostics."""
    N = len(params)
    if N == 0:
        z = np.zeros(0)
        return {"power": 0.0, "panel_power": z, "panel_unshaded": z, "panel_reflected": z}
    emitters = strut_emitters(params, o)
    rays, pw, lt, slt, refl = _receiver_terms(params, o, sharpness, params, emitters)
    if o.support_mesh is not None:
        from .supports import mesh_log_transmission
        slt = slt + mesh_log_transmission(rays.origin, rays.dirn, rays.tmax, o.support_mesh, o.support_transmittance)
    direct = (pw * np.exp(lt.sum(-1) + slt)).sum((1, 2))
    panel_power = direct + refl
    return {"power": float(panel_power.sum()), "panel_power": panel_power,
            "panel_unshaded": pw.sum((1, 2)), "panel_reflected": refl}


def gradient(params, o: Optics, sharpness=8.0, deltas=(1e-3,) * 5):
    """d(total soft power)/d(params), shape (N,5), plus the soft power itself.

    Locality-decomposed simultaneous central differences. For parameter m we
    shift that parameter of every panel by +/-delta at once and compute, for
    each panel i,

    * receiver change: panel i's own rays move, all other occluders fixed;
    * occluder change: everyone else's rays fixed, only occluder i moves.

    Because total power = sum_receivers power * prod_occluders T, these add up
    to exactly the change caused by moving panel i alone. Connectors and their
    reflected light are held fixed within one gradient evaluation.
    """
    N = len(params)
    if N == 0:
        return np.zeros((0, 5)), 0.0
    emitters = strut_emitters(params, o)
    base_rays, base_pw, base_lt, base_slt, base_refl = _receiver_terms(params, o, sharpness, params, emitters)
    base_contrib = base_pw * np.exp(base_lt.sum(-1) + base_slt)   # (N,S,L)
    total = float(base_contrib.sum() + base_refl.sum())

    grad = np.zeros((N, 5))
    for m in range(5):
        dm = deltas[m]
        vals = []
        for sgn in (+1, -1):
            p2 = params.copy()
            p2[:, m] += sgn * dm
            _, pw, lt, slt, refl = _receiver_terms(p2, o, sharpness, params, emitters)
            recv = (pw * np.exp(lt.sum(-1) + slt)).sum((1, 2)) + refl
            lt_occ = log_transmission(base_rays, p2, o.side, sharpness)
            ratio = np.exp(lt_occ - base_lt) - 1.0
            occ = np.einsum("jsl,jsli->i", base_contrib, ratio)
            vals.append(recv + occ)
        grad[:, m] = (vals[0] - vals[1]) / (2 * dm)
    return grad, total
