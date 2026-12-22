"""Tiny dependency-free web server that runs the optimiser and streams it to the browser.

Endpoints
---------
GET  /                     the 3D GUI
GET  /api/state            current snapshot (JSON)
GET  /api/stream           Server-Sent Events: a snapshot every ~50 ms while it changes
GET  /api/scene            {"scene": ..., "settings": ...}
POST /api/scene            partial {"scene": {...}, "settings": {...}}; nested dicts merge, lists replace
POST /api/scene/load       a full scene JSON (as saved by "Save scene")
POST /api/control          {"action": "start" | "pause" | "step" | "reset" | "best"}
GET  /api/meta             material presets and defaults
GET  /api/export.json | .obj | .csv | /api/scene.json
"""
from __future__ import annotations

import copy
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

import numpy as np

from . import export
from . import geometry as geo
from .api import _evaluate_params, _from_params
from .baseline import baselines as _baselines
from .baseline import compare as _compare
from .supports import approx_struts, generate_supports
from .light import LightPath, PointLight, SunPath
from .materials import PRESETS
from .optimizer import SwarmOptimizer
from .scene import Scene, Settings, settings_from_dict

WEB = resources.files("solaroptimize") / "web"
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}


def _merge(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _structural(old: dict, new: dict) -> bool:
    keys = [("width",), ("depth",), ("height",), ("panels", "count"), ("panels", "side"),
            ("panels", "total_area"), ("connection", "mode")]

    def get(d, path):
        for p in path:
            d = d.get(p) if isinstance(d, dict) else None
        return d
    return any(get(old, k) != get(new, k) for k in keys)


def _clean(x):
    """Make numpy / inf values JSON-safe."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


class App:
    def __init__(self, scene: Scene, settings: Settings):
        self.opt = SwarmOptimizer(scene, settings)
        self.running = False
        self.version = 0
        self.error = None
        self.supports = None            # SupportResult
        self.sup_info = {"status": "none", "version": 0}
        self.sup_mesh = None
        self._base_cache = (None, None)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while not self.stop.is_set():
            if self.running:
                t0 = time.time()
                try:
                    s = self.opt.step()
                except Exception as e:  # keep the GUI alive and show the error
                    self.error = f"{type(e).__name__}: {e}"
                    self.running = False
                    continue
                self.version += 1
                if s.iteration >= self.opt.settings.iterations and not self.opt.scene.panels.auto_grow:
                    self.running = False
                wait = self.opt.settings.step_delay_ms / 1000 - (time.time() - t0)
                if wait > 0:
                    time.sleep(wait)
            else:
                time.sleep(0.03)

    def apply(self, scene_upd=None, settings_upd=None, replace_scene=None):
        old = self.opt.scene.to_dict()
        new = replace_scene if replace_scene is not None else _merge(old, scene_upd or {})
        scene = Scene.from_dict(new)          # validates (raises ValueError on bad input)
        scene.light_samples()
        settings = settings_from_dict(_merge(self.opt.settings.to_dict(), settings_upd or {}))
        reset = replace_scene is not None or _structural(old, scene.to_dict()) or \
            settings.seed != self.opt.settings.seed
        with self.opt.lock:
            self.opt.scene = scene
            self.opt.settings = settings
            if reset:
                self.opt.reset()
        if not reset:
            self.opt.refresh()
        if self.sup_info.get("status") == "done":   # the generated supports belong to the old scene
            self.sup_info = {**self.sup_info, "iteration": -1, "version": self.sup_info["version"]}
        self.error = None
        self.version += 1
        return reset

    # ---- supports (run in a worker thread; PySLM can take a few seconds)
    def generate_supports(self, generator=None):
        if self.sup_info.get("status") == "running":
            return
        self.running = False
        with self.opt.lock:
            params = self.opt.params.copy()
            scene = self.opt.scene.copy()
            it = self.opt.iteration
        sup = scene.supports
        if generator:
            sup.generator = generator
        self.sup_info = {**self.sup_info, "status": "running", "generator": sup.generator}
        self.version += 1

        def work():
            try:
                r = _from_params(scene, params)
                conn = r.connectors if scene.connection.connected else None
                res = generate_supports(params, r.side, sup, conn, scene.connection.width, scene.connection.connected)
                bare = scene.copy()
                bare.supports.enabled = False
                without = _evaluate_params(bare, params)["power"]
                with_ = _evaluate_params(scene, params, res)["power"]
                self.supports = res
                self.sup_mesh = res.to_dict()
                v = self.sup_info.get("version", 0) + 1
                self.sup_info = {"status": "done", "version": v, "generator": res.generator, "iteration": it,
                                 "regions": res.n_regions, "volume_m3": res.volume_m3, "mass_kg": res.mass_kg,
                                 "seconds": res.seconds, "faces": len(self.sup_mesh["faces"]),
                                 "power_with": with_, "power_without": without, "material": res.material.name}
            except Exception as e:
                self.sup_info = {**self.sup_info, "status": "error", "message": f"{type(e).__name__}: {e}"}
            self.version += 1

        threading.Thread(target=work, daemon=True).start()

    def clear_supports(self):
        self.supports, self.sup_mesh = None, None
        self.sup_info = {"status": "none", "version": self.sup_info.get("version", 0) + 1}
        self.version += 1

    def baseline(self, scene, area, power):
        key = json.dumps({k: scene.to_dict()[k] for k in ("width", "depth", "height", "lights")}) + \
            f"|{scene.panels.efficiency}|{scene.panels.bifacial}|{area:.6f}"
        if self._base_cache[0] != key:
            self._base_cache = (key, _baselines(scene, area))
        base = self._base_cache[1]
        return {"faces": base["faces"], **_compare(power, base)}

    def state(self) -> dict:
        s = self.opt.snapshot()
        sc = self.opt.scene
        n, u, v = geo.frames(s.params)
        L = self.opt.light
        unshaded = np.maximum(s.panel_unshaded, 1e-12)
        best = self.opt.best
        hours = L.meta.get("period_hours")
        side = self.opt.side
        conn = s.connectors
        rods = None
        if sc.supports.enabled:
            st = approx_struts(s.params, side, sc.supports, sc.connection.connected)
            if st is not None:
                rods = {"a": st.a.round(5), "b": st.b.round(5), "radius": st.radius.round(5)}
        try:
            base = self.baseline(sc, len(s.params) * side ** 2, s.power)
        except Exception:
            base = None
        return _clean({
            "version": self.version,
            "running": self.running,
            "error": self.error,
            "iteration": s.iteration,
            "power": s.power,
            "energy_kwh": None if not hours else s.power * hours / 1000,
            "period_hours": hours,
            "soft_power": s.soft_power,
            "reflected": float(s.panel_reflected.sum()),
            "sharpness": s.sharpness,
            "intersections": s.intersections,
            "connected": s.connected,
            "n_panels": int(len(s.params)),
            "side": side,
            "area": len(s.params) * side ** 2,
            "best": None if best is None else {"power": best[1], "iteration": best[2], "n": len(best[0])},
            "scene": sc.to_dict(),
            "settings": self.opt.settings.to_dict(),
            "light": {"label": L.label, "meta": L.meta,
                      "samples": [{"kind": int(k), "vec": vec, "weight": float(w), "source": int(src)}
                                  for k, vec, w, src in zip(L.kind, L.vec, L.weight, L.source)]},
            "panels": {
                "center": s.params[:, :3].round(5), "n": n.round(5), "u": u.round(5), "v": v.round(5),
                "power": s.panel_power.round(4), "lit_fraction": (s.panel_power / unshaded).round(4),
            },
            "connectors": {"a": conn["a"].round(5), "b": conn["b"].round(5), "length": conn["length"].round(5)},
            "support_rods": rods,
            "supports": self.sup_info,
            "baseline": base,
            "history": [list(h) for h in s.history[-1500:]],
        })


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype="application/json", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(_clean(obj), allow_nan=False).encode())

        def _download(self, text, name, ctype):
            self._send(200, text.encode(), ctype, {"Content-Disposition": f"attachment; filename={name}"})

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                path = "/index.html"
            if path == "/api/state":
                return self._json(app.state())
            if path == "/api/stream":
                return self._stream()
            if path == "/api/scene":
                return self._json({"scene": app.opt.scene.to_dict(), "settings": app.opt.settings.to_dict()})
            if path == "/api/meta":
                return self._json({"materials": {k: m.to_dict() for k, m in PRESETS.items()},
                                   "defaults": {"point": PointLight().to_dict(), "sun": SunPath().to_dict(),
                                                "path": LightPath().to_dict()}})
            if path == "/api/supports/mesh":
                return self._json(app.sup_mesh or {"vertices": [], "faces": []})
            if path == "/api/scene.json":
                return self._download(app.opt.scene.to_json(), "scene.json", "application/json")
            if path.startswith("/api/export"):
                with app.opt.lock:
                    params = app.opt.params.copy()
                    scene = app.opt.scene.copy()
                r = _from_params(scene, params, app.opt.iteration)
                if path.endswith(".obj"):
                    return self._download(export.to_obj(r), "design.obj", "text/plain")
                if app.supports is not None and app.sup_info.get("iteration") == app.opt.iteration:
                    r.supports = app.supports
                if path.endswith(".stl"):
                    import io
                    buf = io.BytesIO()
                    r.solid().export(buf, file_type="stl")
                    return self._send(200, buf.getvalue(), "model/stl",
                                      {"Content-Disposition": "attachment; filename=design.stl"})
                if path.endswith(".csv"):
                    return self._download(export.to_csv(r.params), "design.csv", "text/csv")
                return self._download(r.to_json(), "design.json", "application/json")
            name = path.lstrip("/")
            if "/" in name or name.startswith("."):
                return self._send(404, b"not found", "text/plain")
            f = WEB / name
            if not f.is_file():
                return self._send(404, b"not found", "text/plain")
            ext = "." + name.rsplit(".", 1)[-1]
            return self._send(200, f.read_bytes(), TYPES.get(ext, "application/octet-stream"))

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            last, last_sent = -1, 0.0
            try:
                while True:
                    now = time.time()
                    if app.version != last or now - last_sent > 2.0:
                        last, last_sent = app.version, now
                        msg = "data: " + json.dumps(app.state(), allow_nan=False) + "\n\n"
                        self.wfile.write(msg.encode())
                        self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad json"}, 400)
            path = self.path.split("?")[0]
            try:
                if path == "/api/scene":
                    return self._json({"ok": True, "reset": app.apply(body.get("scene"), body.get("settings"))})
                if path == "/api/scene/load":
                    sc = body.get("scene", body)
                    return self._json({"ok": True, "reset": app.apply(replace_scene=sc, settings_upd=body.get("settings"))})
                if path == "/api/supports":
                    if body.get("action") == "clear":
                        app.clear_supports()
                    else:
                        app.generate_supports(body.get("generator"))
                    return self._json({"ok": True})
                if path == "/api/control":
                    act = body.get("action")
                    opt = app.opt
                    if act == "start":
                        if opt.snapshot().iteration >= opt.settings.iterations:
                            opt.settings.iterations += 400
                        app.running = True
                    elif act == "pause":
                        app.running = False
                    elif act == "step":
                        app.running = False
                        opt.step()
                    elif act == "reset":
                        app.running = False
                        with opt.lock:
                            opt.reset()
                    elif act == "best" and opt.best is not None:
                        app.running = False
                        with opt.lock:
                            opt.params = opt.best[0].copy()
                            opt.adam.__init__(opt.params.shape)
                            opt._record(opt._snap.soft_power)
                    app.version += 1
                    return self._json({"ok": True})
            except (ValueError, TypeError, KeyError, RuntimeError, ImportError) as e:
                app.error = str(e)
                app.version += 1
                return self._json({"error": str(e)}, 400)
            return self._json({"error": "unknown endpoint"}, 404)

    return Handler


def serve(scene: Scene | None = None, settings: Settings | None = None, host="127.0.0.1", port=8765,
          open_browser=True, autostart=True):
    """Start the GUI server (blocking)."""
    app = App(scene or Scene(), settings or Settings())
    app.running = autostart
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    url = f"http://{host}:{port}/"
    print(f"solaroptimize GUI running at {url}  (Ctrl+C to quit)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop.set()
        httpd.server_close()
