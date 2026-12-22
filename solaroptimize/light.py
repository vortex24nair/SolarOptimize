"""Light sources.

Every source is reduced to *light samples*. A sample is either

* **directional**: parallel rays with constant irradiance (a source at infinity), or
* **point**: rays diverge from a position and irradiance falls off as 1/r^2.

Each sample has a ``weight``, the fraction of the evaluation period it represents,
and the weights of one source sum to its duty cycle (1 = on for the whole
period). Sources in one scene act *simultaneously*: their powers add. The
optimised quantity is therefore the time-averaged power over the period, and
the energy over the period is that average times ``period_hours``.

Sources
-------
``PointLight``  an adjustable lamp at any distance (``math.inf`` gives parallel rays)
``SunPath``     the sun at a location over a day, a date range or a whole year,
                using pvlib clear-sky or PVGIS TMY weather, with a built-in fallback
``LightPath``   a user-defined moving light: keyframes of time, azimuth, elevation,
                distance and irradiance, interpolated into samples
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

# ----------------------------------------------------------------- samples


@dataclass
class LightSamples:
    """Vectorised light samples; every array has length L."""

    kind: np.ndarray          # 0 = directional, 1 = point
    vec: np.ndarray           # (L,3): unit direction *towards* the light, or the point position
    strength: np.ndarray      # W/m^2 normal irradiance (directional) or intensity in W/sr (point)
    weight: np.ndarray        # fraction of the evaluation period each sample represents
    source: np.ndarray = None  # (L,) index of the source each sample came from
    label: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.source is None:
            self.source = np.zeros(len(self.kind), dtype=int)

    def __len__(self):
        return len(self.kind)

    @staticmethod
    def empty():
        return LightSamples(np.zeros(0, int), np.zeros((0, 3)), np.zeros(0), np.zeros(0))

    @staticmethod
    def concat(parts: list["LightSamples"]) -> "LightSamples":
        parts = [p for p in parts if len(p)]
        if not parts:
            return LightSamples.empty()
        src = np.concatenate([np.full(len(p), i) for i, p in enumerate(parts)])
        return LightSamples(
            np.concatenate([p.kind for p in parts]),
            np.concatenate([p.vec for p in parts]),
            np.concatenate([p.strength for p in parts]),
            np.concatenate([p.weight for p in parts]),
            src,
            " + ".join(p.label for p in parts),
            {"sources": [p.meta | {"label": p.label} for p in parts]},
        )


def direction(azimuth_deg, elevation_deg) -> np.ndarray:
    """Unit vector(s) for compass azimuth (0 = +y/north, 90 = +x/east) and elevation."""
    az = np.radians(azimuth_deg)
    el = np.radians(elevation_deg)
    return np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], axis=-1)


def _cluster_directions(dirs, dni, dt_hours, k, seed=0):
    """Energy-weighted k-means on the unit sphere.

    Collapses many time steps (up to a full year) into ``k`` representative
    directions. For each cluster the time fraction is kept as the weight and the
    irradiance is set so that time x irradiance (energy) is preserved exactly.
    """
    n = len(dirs)
    if n <= k:
        return dirs, dni, dt_hours
    energy = dni * dt_hours
    # deterministic init: k evenly spaced samples ordered by energy-weighted azimuth/elevation
    order = np.lexsort((dirs[:, 2], np.arctan2(dirs[:, 0], dirs[:, 1])))
    centers = dirs[order[np.linspace(0, n - 1, k).astype(int)]].copy()
    for _ in range(40):
        lab = np.argmax(dirs @ centers.T, axis=1)
        new = np.zeros_like(centers)
        np.add.at(new, lab, dirs * (energy[:, None] + 1e-12))
        norm = np.linalg.norm(new, axis=1)
        empty = norm < 1e-12
        new[~empty] /= norm[~empty, None]
        new[empty] = centers[empty]
        if np.allclose(new, centers, atol=1e-7):
            break
        centers = new
    lab = np.argmax(dirs @ centers.T, axis=1)
    t = np.bincount(lab, weights=dt_hours, minlength=k)
    e = np.bincount(lab, weights=energy, minlength=k)
    keep = t > 0
    return centers[keep], e[keep] / t[keep], t[keep]


# ------------------------------------------------------------------ sources


@dataclass
class PointLight:
    """An adjustable lamp ``distance`` metres from the box centre.

    ``irradiance`` is the normal irradiance (W/m^2) delivered at the box centre.
    The intensity is ``irradiance * distance**2``, so moving the lamp changes the
    ray geometry (divergence, 1/r^2 fall-off across the box) but not the
    brightness at the centre. Use ``distance=math.inf`` (or ``None``) for
    parallel rays. ``duty`` is the fraction of the period the lamp is on.
    Set ``absolute=True`` to treat ``irradiance`` as the value at 1 m instead
    (intensity in W/sr), so that moving the lamp away really dims it.
    """

    azimuth: float = 180.0
    elevation: float = 40.0
    distance: Optional[float] = 10.0
    irradiance: float = 1000.0
    duty: float = 1.0
    absolute: bool = False
    name: str = "lamp"
    enabled: bool = True
    type: str = field(default="point", init=False)

    def samples(self, target=(0.0, 0.0, 0.0)) -> LightSamples:
        d = direction(self.azimuth, self.elevation)
        dist = self.distance
        if dist is None or not math.isfinite(dist) or dist >= 1e12:
            return LightSamples(np.array([0]), d[None], np.array([float(self.irradiance)]),
                                np.array([float(self.duty)]), label=f"{self.name} (parallel)",
                                meta={"type": "point", "distance": None, "period_hours": None})
        pos = np.asarray(target, float) + d * dist
        intensity = self.irradiance if self.absolute else self.irradiance * dist ** 2
        return LightSamples(np.array([1]), pos[None], np.array([float(intensity)]), np.array([float(self.duty)]),
                            label=f"{self.name} ({dist:g} m)",
                            meta={"type": "point", "distance": dist, "position": pos.tolist(), "period_hours": None})

    def to_dict(self):
        d = asdict(self)
        if d["distance"] is None or not math.isfinite(d["distance"]):
            d["distance"] = None
        return d


def DirectionalLight(azimuth=180.0, elevation=40.0, irradiance=1000.0, duty=1.0, name="directional"):
    """A light infinitely far away (parallel rays)."""
    return PointLight(azimuth, elevation, math.inf, irradiance, duty, name=name)


def _solar_position_simple(lat, lon, day_of_year, hours_utc):
    """NOAA-style approximation: returns (azimuth_deg, elevation_deg) arrays."""
    g = 2 * np.pi / 365 * (day_of_year - 1 + (hours_utc - 12) / 24)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = hours_utc * 60 + eot + 4 * lon
    ha = np.radians(tst / 4 - 180)
    phi = np.radians(lat)
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    zen = np.arccos(np.clip(cosz, -1, 1))
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(phi) - np.tan(decl) * np.cos(phi))) + 180
    return az % 360, 90 - np.degrees(zen)


@dataclass
class SunPath:
    """The sun at a location over a period.

    period
        ``"day"`` uses ``date``; ``"range"`` covers ``date`` to ``end_date``,
        sampling ``days_in_range`` days evenly; ``"year"`` uses the 21st of every
        month of ``date``'s year (and ``"tmy"`` weather uses all 8760 hours).
    weather
        ``"clearsky"``: pvlib Ineichen clear-sky DNI (built-in Meinel model if
        pvlib is missing). ``"tmy"``: a typical meteorological year from PVGIS
        via ``pvlib.iotools.get_pvgis_tmy`` (needs internet; real clouds).
    n_samples
        Number of representative sun directions after energy-weighted
        clustering. More samples are more accurate and slower.
    """

    latitude: float = 39.77
    longitude: float = -86.16
    period: str = "day"
    date: str = "2026-06-21"
    end_date: str = "2026-09-21"
    days_in_range: int = 8
    weather: str = "clearsky"
    n_samples: int = 10
    scale: float = 1.0
    name: str = "sun"
    enabled: bool = True
    type: str = field(default="sun", init=False)

    def to_dict(self):
        return asdict(self)

    def _dates(self):
        import datetime as dt

        d0 = dt.date.fromisoformat(self.date)
        if self.period == "day":
            return [d0]
        if self.period == "year":
            return [dt.date(d0.year, m, 21) for m in range(1, 13)]
        if self.period == "range":
            d1 = dt.date.fromisoformat(self.end_date)
            if d1 < d0:
                d0, d1 = d1, d0
            n = max(1, min(self.days_in_range, (d1 - d0).days + 1))
            span = (d1 - d0).days
            return sorted({d0 + dt.timedelta(days=round(i * span / max(n - 1, 1))) for i in range(n)})
        raise ValueError(f"unknown sun period {self.period!r} (use 'day', 'range' or 'year')")

    def _days_total(self):
        import datetime as dt

        d0 = dt.date.fromisoformat(self.date)
        if self.period == "day":
            return 1
        if self.period == "year":
            return (dt.date(d0.year + 1, 1, 1) - dt.date(d0.year, 1, 1)).days
        return abs((dt.date.fromisoformat(self.end_date) - d0).days) + 1

    def _clearsky_steps(self):
        """(dirs, dni, dt_hours, days, source) for 5-minute steps on each chosen date."""
        dates = self._dates()
        source = "built-in"
        all_az, all_el, all_dni = [], [], []
        try:
            import pandas as pd
            import pvlib

            loc = pvlib.location.Location(self.latitude, self.longitude)
            for d in dates:
                times = pd.date_range(f"{d.isoformat()} 00:00", periods=288, freq="5min", tz="UTC")
                sp = loc.get_solarposition(times)
                all_az.append(sp["azimuth"].to_numpy())
                all_el.append(sp["apparent_elevation"].to_numpy())
                all_dni.append(loc.get_clearsky(times, model="ineichen")["dni"].to_numpy())
            source = "pvlib clear-sky"
        except ImportError:
            hours = np.arange(288) * 5 / 60
            for d in dates:
                az, el = _solar_position_simple(self.latitude, self.longitude, d.timetuple().tm_yday, hours)
                am = 1 / np.maximum(np.sin(np.radians(np.maximum(el, 0.5))), 1e-3)
                all_az.append(az)
                all_el.append(el)
                all_dni.append(np.where(el > 0, 1353 * 0.7 ** (am ** 0.678), 0.0))
        az, el, dni = map(np.concatenate, (all_az, all_el, all_dni))
        dt_h = np.full(len(az), 5 / 60)
        return az, el, dni, dt_h, len(dates), source

    def _tmy_steps(self):
        try:
            import pvlib
        except ImportError as e:  # pragma: no cover
            raise ImportError("weather='tmy' needs pvlib: pip install 'solaroptimize[sun]'") from e
        try:
            out = pvlib.iotools.get_pvgis_tmy(self.latitude, self.longitude, map_variables=True)
        except Exception as e:
            raise RuntimeError(f"Could not download PVGIS TMY data (internet needed): {e}") from e
        data = out[0]
        times = data.index
        loc = pvlib.location.Location(self.latitude, self.longitude)
        sp = loc.get_solarposition(times - np.timedelta64(30, "m"))  # hourly values centred mid-hour
        az = sp["azimuth"].to_numpy()
        el = sp["apparent_elevation"].to_numpy()
        dni = data["dni"].to_numpy(dtype=float)
        if self.period in ("day", "range"):
            import datetime as dt

            want = {d.timetuple().tm_yday for d in self._dates()}
            mask = np.isin(times.dayofyear, list(want))
            az, el, dni = az[mask], el[mask], dni[mask]
            n_days = len(want)
        else:
            n_days = 365
        return az, el, dni, np.ones(len(az)), n_days, "PVGIS TMY"

    def samples(self, target=None) -> LightSamples:
        if self.weather == "tmy":
            az, el, dni, dt_h, n_days, source = self._tmy_steps()
        elif self.weather == "clearsky":
            az, el, dni, dt_h, n_days, source = self._clearsky_steps()
        else:
            raise ValueError("weather must be 'clearsky' or 'tmy'")
        up = el > 1.0
        if not up.any():
            raise ValueError("The sun does not rise in that period at that location.")
        dirs = direction(az[up], el[up])
        c_dirs, c_dni, c_t = _cluster_directions(dirs, dni[up] * self.scale, dt_h[up], self.n_samples)
        hours = float(c_t.sum())
        scale_days = self._days_total() / max(n_days, 1)   # sampled days stand in for the whole period
        # order samples by azimuth so the GUI can animate them as an arc
        order = np.argsort(np.degrees(np.arctan2(c_dirs[:, 0], c_dirs[:, 1])) % 360)
        c_dirs, c_dni, c_t = c_dirs[order], c_dni[order], c_t[order]
        energy_kwh_m2 = float((c_dni * c_t).sum() / 1000) * scale_days
        return LightSamples(np.zeros(len(c_t), int), c_dirs, c_dni, c_t / hours,
                            label=f"{self.name} ({self.period}, {source})",
                            meta={"type": "sun", "period_hours": hours * scale_days, "days": self._days_total(),
                                  "sampled_days": n_days, "source": source,
                                  "beam_kwh_per_m2": energy_kwh_m2})


@dataclass
class LightPath:
    """A user-defined moving light.

    ``keyframes`` is a list of dicts (or rows of a CSV with these columns)::

        t          time in hours (any origin; only differences matter)
        azimuth    compass degrees (0 = +y, 90 = +x)
        elevation  degrees
        distance   metres from the box centre; omit, leave blank or use 'inf' for parallel rays
        irradiance W/m^2 at the box centre

    The path is interpolated linearly (azimuth along the shortest arc,
    distance in log space) and sampled at ``n_samples`` evenly spaced times.
    Each sample represents an equal share of the path's duration.
    """

    keyframes: list = field(default_factory=lambda: [
        {"t": 0, "azimuth": 90, "elevation": 5, "distance": 30, "irradiance": 600},
        {"t": 3, "azimuth": 135, "elevation": 35, "distance": 15, "irradiance": 900},
        {"t": 6, "azimuth": 180, "elevation": 60, "distance": 10, "irradiance": 1000},
        {"t": 9, "azimuth": 225, "elevation": 35, "distance": 15, "irradiance": 900},
        {"t": 12, "azimuth": 270, "elevation": 5, "distance": 30, "irradiance": 600},
    ])
    n_samples: int = 8
    name: str = "light path"
    enabled: bool = True
    type: str = field(default="path", init=False)

    @classmethod
    def from_csv(cls, text_or_path: str, **kw) -> "LightPath":
        """Build from CSV text or a file path with columns t,azimuth,elevation,distance,irradiance."""
        if "\n" not in text_or_path and not text_or_path.lstrip().startswith("t"):
            with open(text_or_path) as f:
                text_or_path = f.read()
        return cls(keyframes=parse_keyframes(text_or_path), **kw)

    def to_dict(self):
        d = asdict(self)
        d["keyframes"] = [{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in kf.items()}
                          for kf in d["keyframes"]]
        return d

    def samples(self, target=(0.0, 0.0, 0.0)) -> LightSamples:
        kf = sorted(self.keyframes, key=lambda k: float(k["t"]))
        if len(kf) == 0:
            return LightSamples.empty()
        t = np.array([float(k["t"]) for k in kf])
        az = np.unwrap(np.radians([float(k["azimuth"]) for k in kf]))
        el = np.array([float(k["elevation"]) for k in kf])
        dist = np.array([_dist(k.get("distance")) for k in kf])
        irr = np.array([float(k.get("irradiance", 1000)) for k in kf])
        if len(kf) == 1 or t[-1] - t[0] <= 0:
            ts = np.array([t[0]])
            duration = 0.0
        else:
            duration = t[-1] - t[0]
            n = max(1, int(self.n_samples))
            ts = t[0] + (np.arange(n) + 0.5) / n * duration
        a = np.degrees(np.interp(ts, t, az))
        e = np.interp(ts, t, el)
        finite = np.isfinite(dist)
        logd = np.log(np.where(finite, dist, 1.0))
        d = np.exp(np.interp(ts, t, logd))
        # a sample is parallel if either neighbouring keyframe is at infinity
        idx = np.clip(np.searchsorted(t, ts), 1, max(len(t) - 1, 1))
        inf_s = ~(finite[np.minimum(idx, len(t) - 1)] & finite[idx - 1]) if len(t) > 1 else ~finite
        E = np.interp(ts, t, irr)
        dirs = direction(a, e)
        tgt = np.asarray(target, float)
        kind = np.where(inf_s, 0, 1)
        vec = np.where(inf_s[:, None], dirs, tgt + dirs * d[:, None])
        strength = np.where(inf_s, E, E * d ** 2)
        w = np.full(len(ts), 1.0 / len(ts))
        return LightSamples(kind.astype(int), vec, strength, w, label=self.name,
                            meta={"type": "path", "period_hours": duration or None,
                                  "times": ts.tolist(), "n_keyframes": len(kf)})


def _dist(v):
    if v is None or v == "" or (isinstance(v, str) and v.strip().lower() in ("inf", "infinity", "none")):
        return math.inf
    v = float(v)
    return v if math.isfinite(v) and v < 1e12 else math.inf


def parse_keyframes(text: str) -> list:
    """Parse keyframes from CSV text (header row required) or a JSON list."""
    s = text.strip()
    if s.startswith("["):
        import json

        return json.loads(s)
    rows = list(csv.DictReader(io.StringIO(s)))
    out = []
    for r in rows:
        r = {k.strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in r.items() if k}
        out.append({"t": float(r["t"]), "azimuth": float(r["azimuth"]), "elevation": float(r["elevation"]),
                    "distance": None if not math.isfinite(_dist(r.get("distance"))) else float(r["distance"]),
                    "irradiance": float(r.get("irradiance") or 1000)})
    return out


LIGHT_TYPES = {"point": PointLight, "sun": SunPath, "path": LightPath}


def light_from_dict(d: dict):
    d = dict(d)
    kind = d.pop("type", "point")
    cls = LIGHT_TYPES[kind]
    names = {f for f in cls.__dataclass_fields__ if f != "type"}
    return cls(**{k: v for k, v in d.items() if k in names})


def combine(sources, target=(0.0, 0.0, 0.0)) -> LightSamples:
    """Samples of all enabled sources, acting simultaneously."""
    parts = [s.samples(target) for s in sources if getattr(s, "enabled", True)]
    L = LightSamples.concat(parts)
    hours = [p.meta.get("period_hours") for p in parts if p.meta.get("period_hours")]
    L.meta["period_hours"] = max(hours) if hours else None
    return L
