"""Panel geometry: parameterisation, sample points, box containment, intersections.

A design is an array ``params`` of shape (N, 5), one row per square panel::

    [x, y, z, azimuth, elevation]

``(x, y, z)`` is the panel centre in metres inside the bounding box
``[0, W] x [0, D] x [0, H]`` (z is up). ``azimuth`` / ``elevation`` (radians)
give the direction of the panel's *front* normal. Every panel is a square of
side ``s``.
"""
from __future__ import annotations

import numpy as np

X, Y, Z, AZ, EL = range(5)


def frames(params: np.ndarray):
    """Return orthonormal frames (n, u, v), each of shape (N, 3).

    n is the front normal; u, v span the panel plane. The parameterisation is
    smooth everywhere (no gimbal singularity at the zenith) because u is built
    from the azimuth alone.
    """
    az = params[:, AZ]
    el = params[:, EL]
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    n = np.stack([ce * ca, ce * sa, se], axis=-1)
    u = np.stack([-sa, ca, np.zeros_like(az)], axis=-1)
    v = np.stack([-se * ca, -se * sa, ce], axis=-1)
    return n, u, v


def grid_offsets(side: float, g: int) -> np.ndarray:
    """(g*g, 2) in-plane offsets of the cell centres of a g x g grid."""
    c = (np.arange(g) + 0.5) / g - 0.5
    a, b = np.meshgrid(c * side, c * side, indexing="ij")
    return np.stack([a.ravel(), b.ravel()], axis=-1)


def sample_points(params: np.ndarray, side: float, g: int) -> np.ndarray:
    """(N, g*g, 3) sample points on every panel."""
    _, u, v = frames(params)
    off = grid_offsets(side, g)
    c = params[:, None, :3]
    return c + off[None, :, 0:1] * u[:, None, :] + off[None, :, 1:2] * v[:, None, :]


def corners(params: np.ndarray, side: float) -> np.ndarray:
    """(N, 4, 3) panel corners in counter-clockwise order."""
    _, u, v = frames(params)
    h = side / 2
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float) * h
    c = params[:, None, :3]
    return c + signs[None, :, 0:1] * u[:, None, :] + signs[None, :, 1:2] * v[:, None, :]


def half_extent(params: np.ndarray, side: float) -> np.ndarray:
    """(N, 3) axis-aligned half-extent of each square panel."""
    _, u, v = frames(params)
    return side / 2 * (np.abs(u) + np.abs(v))


def project_into_box(params: np.ndarray, side: float, box) -> np.ndarray:
    """Clamp centres so every panel lies *entirely* inside the box (exact for squares)."""
    p = params.copy()
    p[:, EL] = np.clip(p[:, EL], -np.pi / 2, np.pi / 2)
    p[:, AZ] = (p[:, AZ] + np.pi) % (2 * np.pi) - np.pi
    ext = half_extent(p, side)
    box = np.asarray(box, dtype=float)
    lo = np.minimum(ext, box / 2)
    hi = np.maximum(box - ext, box / 2)
    p[:, :3] = np.clip(p[:, :3], lo, hi)
    return p


def segment_hits_panels(a: np.ndarray, b: np.ndarray, params: np.ndarray, side: float) -> np.ndarray:
    """Boolean (M, N): does segment a[m]->b[m] cross panel n (interior, strict)?"""
    n, u, v = frames(params)
    c = params[:, :3]
    d = b - a  # (M,3)
    denom = d @ n.T  # (M,N)
    num = (c[None, :, :] - a[:, None, :]) * n[None, :, :]
    num = num.sum(-1)
    par = np.abs(denom) <= 1e-12
    t = num / np.where(par, 1.0, denom)
    ok = ~par & (t > 1e-9) & (t < 1 - 1e-9)
    hit = a[:, None, :] + t[..., None] * d[:, None, :] - c[None, :, :]
    pa = (hit * u[None]).sum(-1)
    pb = (hit * v[None]).sum(-1)
    h = side / 2 * (1 - 1e-9)
    return ok & (np.abs(pa) < h) & (np.abs(pb) < h)


def _slab(p0, dirn, c, axis, h):
    """Interval of s where |axis . (p0 + s dirn - c)| <= h. Returns (lo, hi)."""
    a0 = ((p0 - c) * axis).sum(-1)
    k = (dirn * axis).sum(-1)
    small = np.abs(k) < 1e-12
    ks = np.where(small, 1.0, k)
    s1, s2 = (-h - a0) / ks, (h - a0) / ks
    lo = np.where(small, np.where(np.abs(a0) <= h, -np.inf, np.inf), np.minimum(s1, s2))
    hi = np.where(small, np.where(np.abs(a0) <= h, np.inf, -np.inf), np.maximum(s1, s2))
    return lo, hi


def intersecting_pairs(params: np.ndarray, side: float) -> np.ndarray:
    """Symmetric boolean (N, N) matrix: True where two panels physically intersect.

    For non-parallel panels the two planes meet in a line; each square clips
    that line to an interval, and the panels intersect iff the two intervals
    overlap by more than a tiny tolerance (touching edges do not count).
    Coplanar overlaps are handled by an in-plane test.
    """
    N = len(params)
    if N < 2:
        return np.zeros((N, N), dtype=bool)
    n, u, v = frames(params)
    c = params[:, :3]
    h = side / 2
    n1, n2 = n[:, None, :], n[None, :, :]
    dirn = np.cross(n1, n2)                              # (N,N,3)
    dd = (dirn ** 2).sum(-1)
    par = dd < 1e-10
    d1 = (n * c).sum(-1)[:, None]
    d2 = (n * c).sum(-1)[None, :]
    k = (n1 * n2).sum(-1)
    den = np.where(par, 1.0, 1 - k ** 2)
    p0 = (((d1 - d2 * k) / den)[..., None] * n1 + ((d2 - d1 * k) / den)[..., None] * n2)
    lo = np.full((N, N), -np.inf)
    hi = np.full((N, N), np.inf)
    for cc, axes in ((c[:, None, :], (u[:, None, :], v[:, None, :])), (c[None, :, :], (u[None, :, :], v[None, :, :]))):
        for ax in axes:
            l, r = _slab(p0, dirn, cc, ax, h)
            lo, hi = np.maximum(lo, l), np.minimum(hi, r)
    span = np.where(par | ~np.isfinite(hi - lo), 0.0, hi - lo)
    length = span * np.sqrt(dd)
    hits = ~par & (length > 1e-6 * side)
    # coplanar / near-coplanar overlap
    dc = c[None, :, :] - c[:, None, :]
    in_plane = np.abs((dc * n[:, None, :]).sum(-1)) < 1e-3 * side
    close = (np.abs((dc * u[:, None, :]).sum(-1)) < side) & (np.abs((dc * v[:, None, :]).sum(-1)) < side)
    cop = (np.abs(k) > 0.999) & in_plane & close
    out = hits | cop
    np.fill_diagonal(out, False)
    return out | out.T


def resolve_intersections(params, side, box, passes: int = 6, push: float = 0.08):
    """Push intersecting pairs apart along their centre line, re-projecting into the box."""
    p = params.copy()
    rng = np.random.default_rng(0)
    for _ in range(passes):
        bad = intersecting_pairs(p, side)
        if not bad.any():
            break
        i, j = np.nonzero(np.triu(bad))
        d = p[i, :3] - p[j, :3]
        norm = np.linalg.norm(d, axis=1, keepdims=True)
        rand = rng.normal(size=d.shape)
        d = np.where(norm > 1e-9, d / np.maximum(norm, 1e-12), rand / np.linalg.norm(rand, axis=1, keepdims=True))
        step = push * side * d
        np.add.at(p, (i, slice(0, 3)), step)
        np.add.at(p, (j, slice(0, 3)), -step)
        p = project_into_box(p, side, box)
    return p


# ---------------------------------------------------------------- connectors

def boundary_points(params: np.ndarray, side: float) -> np.ndarray:
    """(N, 8, 3): corners and edge midpoints, where connectors attach."""
    cor = corners(params, side)
    mid = 0.5 * (cor + np.roll(cor, -1, axis=1))
    return np.concatenate([cor, mid], axis=1)


def connector_tree(params: np.ndarray, side: float):
    """Minimum spanning tree linking every panel to the structure.

    Edge cost is the shortest distance between attachment points (corners and
    edge midpoints) of two panels. Returns ``(edges (C,2), a (C,3), b (C,3),
    length (C,))`` where a lies on panel edges[:,0] and b on edges[:,1].
    """
    N = len(params)
    if N < 2:
        z = np.zeros((0, 3))
        return np.zeros((0, 2), int), z, z, np.zeros(0)
    bp = boundary_points(params, side)                         # (N,8,3)
    d = np.linalg.norm(bp[:, None, :, None, :] - bp[None, :, None, :, :], axis=-1)  # (N,N,8,8)
    flat = d.reshape(N, N, 64)
    arg = flat.argmin(-1)
    dist = flat.min(-1)
    np.fill_diagonal(dist, np.inf)
    # Prim's algorithm, O(N^2)
    in_tree = np.zeros(N, bool)
    in_tree[0] = True
    best = dist[0].copy()
    parent = np.zeros(N, int)
    edges = []
    for _ in range(N - 1):
        cand = np.where(in_tree, np.inf, best)
        j = int(np.argmin(cand))
        edges.append((parent[j], j))
        in_tree[j] = True
        upd = (dist[j] < best) & ~in_tree
        best[upd] = dist[j][upd]
        parent[upd] = j
    e = np.array(edges, int)
    k = arg[e[:, 0], e[:, 1]]
    a = bp[e[:, 0], k // 8]
    b = bp[e[:, 1], k % 8]
    return e, a, b, np.linalg.norm(b - a, axis=1)


def enforce_connection(params, side, box, max_length, passes: int = 8, stiffness: float = 0.6):
    """Position-based projection: pull panels together until every tree edge is <= max_length."""
    p = params.copy()
    lmax = max(max_length, 0.02 * side)
    for _ in range(passes):
        e, a, b, L = connector_tree(p, side)
        over = L > lmax * (1 + 1e-3)
        if not over.any():
            break
        e, a, b, L = e[over], a[over], b[over], L[over]
        corr = (stiffness * 0.5 * (L - lmax) / np.maximum(L, 1e-12))[:, None] * (b - a)
        np.add.at(p, (e[:, 0], slice(0, 3)), corr)
        np.add.at(p, (e[:, 1], slice(0, 3)), -corr)
        p = project_into_box(p, side, box)
    return p


def is_connected(params, side, max_length, tol=1.05) -> bool:
    if len(params) < 2:
        return True
    _, _, _, L = connector_tree(params, side)
    return bool((L <= max(max_length, 0.02 * side) * tol).all())
