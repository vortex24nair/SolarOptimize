// SolarOptimize front-end: edits the scene and renders the optimiser state streamed from Python.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import GUI from "lil-gui";

THREE.Object3D.DEFAULT_UP.set(0, 0, 1); // physics uses z-up

// ================================================================ scene setup
const host = document.getElementById("viewport");
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
host.appendChild(renderer.domElement);

const labels = new CSS2DRenderer();
labels.setSize(window.innerWidth, window.innerHeight);
Object.assign(labels.domElement.style, { position: "fixed", inset: "0", pointerEvents: "none" });
host.appendChild(labels.domElement);

const scene3 = new THREE.Scene();
scene3.background = new THREE.Color(0x0d1117);
scene3.fog = new THREE.Fog(0x0d1117, 40, 160);
const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.01, 5000);
camera.position.set(5, -6, 4);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene3.add(new THREE.HemisphereLight(0x9fb7ff, 0x1a1a22, 0.35));

const ground = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshStandardMaterial({ color: 0x1a2029, roughness: 1 }));
ground.receiveShadow = true;
scene3.add(ground);
const grid = new THREE.GridHelper(400, 400, 0x2a3442, 0x1f2731);
grid.rotation.x = Math.PI / 2;
grid.position.z = 0.001;
scene3.add(grid);

const boxGroup = new THREE.Group(), panelGroup = new THREE.Group(), strutGroup = new THREE.Group();
const rayGroup = new THREE.Group(), markerGroup = new THREE.Group();
scene3.add(boxGroup, panelGroup, strutGroup, rayGroup, markerGroup);

// a small pool of renderer lights: the physics is done in Python, these are for looks + shadows
const MAX_LIGHTS = 4;
const lightPool = [];
for (let i = 0; i < MAX_LIGHTS; i++) {
  const dl = new THREE.DirectionalLight(0xfff3dc, 0);
  dl.shadow.mapSize.set(2048, 2048);
  dl.shadow.bias = -0.0005;
  const pl = new THREE.PointLight(0xfff3dc, 0, 0, 0);
  pl.shadow.mapSize.set(1024, 1024);
  pl.shadow.bias = -0.0008;
  scene3.add(dl, dl.target, pl);
  lightPool.push({ dl, pl });
}
const SOURCE_COLORS = [0xffd27a, 0x7ad7ff, 0xff8fb1, 0xa6ff8f, 0xd3a6ff, 0xffb37a];

// ================================================================ state
let state = null;
let draft = null;          // editable copy of {scene, settings}
let gui = null;
let lightFolder = null;
let lightSignature = "";
const view = { showRays: true, showBox: true, animate: true };
const ctrls = [];          // all scene/settings controllers (for updateDisplay)
let animIndex = 0, lastAnim = 0, editingPath = -1;

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (j.error) setStatus(j.error, true);
  return j;
}
const sendScene = (scene) => post("/api/scene", { scene });
const sendSettings = (settings) => post("/api/scene", { settings });
const sendLights = () => sendScene({ lights: draft.scene.lights });
const control = (action) => post("/api/control", { action });

// ================================================================ GUI
const fmtDistance = (d) => {
  if (d === null || !isFinite(d) || d >= 1e12) return "∞";
  if (d >= 1000) return (d / 1000).toLocaleString(undefined, { maximumSignificantDigits: 4 }) + " km";
  if (d >= 1) return d.toLocaleString(undefined, { maximumSignificantDigits: 4 }) + " m";
  return (d * 100).toFixed(1) + " cm";
};

function bind(folder, obj, key, onSend, ...args) {
  const c = folder.add(obj, key, ...args);
  c.onFinishChange(() => onSend());
  ctrls.push(c);
  return c;
}

function buildGui(meta) {
  gui = new GUI({ title: "SolarOptimize controls" });
  const sc = draft.scene, st = draft.settings;

  // ---- run
  const run = gui.addFolder("Run");
  const act = {
    start: () => control("start"), pause: () => control("pause"), step: () => control("step"),
    reset: () => control("reset"), best: () => control("best"),
    saveScene: () => (window.location = "/api/scene.json"),
    loadScene: () => document.getElementById("scene-file").click(),
    json: () => (window.location = "/api/export.json"),
    obj: () => (window.location = "/api/export.obj"),
    csv: () => (window.location = "/api/export.csv"),
    stl: () => (window.location = "/api/export.stl"),
  };
  run.add(act, "start").name("▶ Start / resume");
  run.add(act, "pause").name("⏸ Pause");
  run.add(act, "step").name("Step once");
  run.add(act, "reset").name("↺ Re-seed swarm");
  run.add(act, "best").name("Load best design");
  bind(run, st, "step_delay_ms", () => sendSettings({ step_delay_ms: st.step_delay_ms }), 0, 500, 1).name("slow-motion (ms/step)");
  const files = run.addFolder("Save / export").close();
  files.add(act, "saveScene").name("Save scene (JSON)");
  files.add(act, "loadScene").name("Load scene…");
  files.add(act, "json").name("Export design JSON");
  files.add(act, "obj").name("Export mesh OBJ");
  files.add(act, "csv").name("Export panels CSV");
  files.add(act, "stl").name("Export solid STL (with supports)");

  // ---- box
  const box = gui.addFolder("Bounding box (m)").close();
  for (const [k, n] of [["width", "width (x)"], ["depth", "depth (y)"], ["height", "height (z)"]])
    bind(box, sc, k, () => sendScene({ [k]: sc[k] }), 0.1, 30, 0.05).name(n);

  // ---- lights
  lightFolder = gui.addFolder("Light sources");
  buildLightFolder(meta);

  // ---- surfaces & constraints
  const ps = sc.panels;
  const sendP = (k) => () => sendScene({ panels: { [k]: ps[k] } });
  const pf = gui.addFolder("Solar surfaces & constraints");
  bind(pf, ps, "count", sendP("count"), 1, 300, 1).name("number of surfaces");
  const areaMode = { mode: ps.total_area ? "area" : "side" };
  const sideC = bind(pf, ps, "side", sendP("side"), 0.02, 5, 0.01).name("side of each (m)");
  const area = { total: ps.total_area || +(ps.count * ps.side * ps.side).toFixed(3) };
  const areaC = pf.add(area, "total", 0.01, 200, 0.01).name("total PV area (m²)");
  areaC.onFinishChange(() => sendScene({ panels: { total_area: area.total } }));
  pf.add(areaMode, "mode", { "fix side length": "side", "fix total area": "area" }).name("constrain")
    .onChange((m) => {
      sideC.enable(m === "side"); areaC.enable(m === "area");
      sendScene({ panels: { total_area: m === "area" ? area.total : null } });
    });
  sideC.enable(areaMode.mode === "side"); areaC.enable(areaMode.mode === "area");
  pf.userData = { areaMode, area, sideC, areaC };
  bind(pf, ps, "efficiency", sendP("efficiency"), 0.01, 0.5, 0.005);
  bind(pf, ps, "bifacial", sendP("bifacial"));
  bind(pf, ps, "samples_per_side", sendP("samples_per_side"), 1, 6, 1).name("samples / side");
  const tf = pf.addFolder("Target load").close();
  bind(tf, ps, "target_power", sendP("target_power"), 0, 100000, 1).name("target (W, avg)");
  bind(tf, ps, "auto_grow", sendP("auto_grow")).name("add/remove surfaces to match");
  bind(tf, ps, "min_count", sendP("min_count"), 1, 400, 1).name("min surfaces");
  bind(tf, ps, "max_count", sendP("max_count"), 1, 400, 1).name("max surfaces");
  const maxArea = { v: ps.max_total_area || 0 };
  tf.add(maxArea, "v", 0, 200, 0.01).name("max PV area (m², 0 = none)")
    .onFinishChange((v) => sendScene({ panels: { max_total_area: v > 0 ? v : null } }));
  bind(tf, st, "grow_every", () => sendSettings({ grow_every: st.grow_every }), 5, 500, 1).name("adjust every N iters");
  window.__syncArea = () => {
    areaMode.mode = ps.total_area ? "area" : "side";
    if (ps.total_area) area.total = ps.total_area;
    maxArea.v = ps.max_total_area || 0;
    sideC.enable(areaMode.mode === "side"); areaC.enable(areaMode.mode === "area");
    pf.controllersRecursive().forEach((c) => c.updateDisplay());
  };

  // ---- connection
  const cn = sc.connection;
  const sendC = (k) => () => sendScene({ connection: { [k]: cn[k] } });
  const cf = gui.addFolder("Structure & connector material");
  bind(cf, cn, "mode", sendC("mode"), { "separate surfaces": "separate", "one connected structure": "connected" }).name("geometry");
  bind(cf, cn, "max_length", sendC("max_length"), 0, 2, 0.005).name("max connector length (m)");
  bind(cf, cn, "width", sendC("width"), 0.002, 0.2, 0.001).name("connector diameter (m)");
  bind(cf, cn, "reflections", sendC("reflections")).name("connector reflections");
  const mat = cn.material;
  const presets = { ...Object.fromEntries(Object.keys(meta.materials).map((k) => [k, k])), custom: "custom" };
  const pick = { preset: meta.materials[mat.name] ? mat.name : "custom" };
  const sendMat = () => sendScene({ connection: { material: { ...mat } } });
  cf.add(pick, "preset", presets).name("material preset").onChange((k) => {
    if (k !== "custom") Object.assign(mat, meta.materials[k]); else mat.name = "custom";
    cf.controllersRecursive().forEach((c) => c.updateDisplay());
    sendMat();
  });
  const custom = (k) => () => { mat.name = "custom"; pick.preset = "custom"; cf.controllersRecursive().forEach((c) => c.updateDisplay()); sendMat(); };
  bind(cf, mat, "transmittance", custom("transmittance"), 0, 1, 0.01).name("transmittance τ");
  bind(cf, mat, "reflectance", custom("reflectance"), 0, 1, 0.01).name("reflectance ρ");
  bind(cf, mat, "emissivity", custom("emissivity"), 0, 1, 0.01).name("emissivity ε (exported)");
  bind(cf, mat, "density", custom("density"), 10, 10000, 10).name("density (kg/m³)");
  window.__syncMat = () => {
    pick.preset = meta.materials[mat.name] ? mat.name : "custom";
    spick.preset = meta.materials[smat.name] ? smat.name : "custom";
  };

  // ---- supports
  const su = sc.supports, smat = su.material;
  const sendSu = (k) => () => sendScene({ supports: { [k]: su[k] } });
  const sf = gui.addFolder("Supports to the base (z = 0)");
  bind(sf, su, "enabled", sendSu("enabled")).name("add supports");
  bind(sf, su, "generator", sendSu("generator"), {
    "truss grid (PySLM)": "grid", "solid blocks (PySLM)": "block", "columns (built-in)": "columns" }).name("overhang supports");
  bind(sf, su, "anchors", sendSu("anchors"), 1, 12, 1).name("legs (connected structure)");
  bind(sf, su, "overhang_angle", sendSu("overhang_angle"), 0, 89, 1).name("overhang angle ° (from down)");
  bind(sf, su, "aware", sendSu("aware")).name("account for support shade while optimising");
  const sadv = sf.addFolder("Dimensions").close();
  bind(sadv, su, "column_width", sendSu("column_width"), 0.002, 0.2, 0.001).name("leg / column Ø (m)");
  bind(sadv, su, "grid_spacing", sendSu("grid_spacing"), 0.01, 0.5, 0.005).name("truss grid spacing (m)");
  bind(sadv, su, "truss_width", sendSu("truss_width"), 0.0005, 0.02, 0.0005).name("truss wall (m)");
  bind(sadv, su, "resolution", sendSu("resolution"), 0.002, 0.05, 0.001).name("PySLM resolution (m)");
  bind(sadv, su, "panel_thickness", sendSu("panel_thickness"), 0.001, 0.05, 0.001).name("surface thickness (m)");
  const spick = { preset: meta.materials[smat.name] ? smat.name : "custom" };
  const sendSMat = () => sendScene({ supports: { material: { ...smat } } });
  sf.add(spick, "preset", presets).name("support material").onChange((k) => {
    if (k !== "custom") Object.assign(smat, meta.materials[k]); else smat.name = "custom";
    sf.controllersRecursive().forEach((c) => c.updateDisplay());
    sendSMat();
  });
  const scustom = () => { smat.name = "custom"; spick.preset = "custom"; sf.controllersRecursive().forEach((c) => c.updateDisplay()); sendSMat(); };
  bind(sf, smat, "transmittance", scustom, 0, 1, 0.01).name("support τ");
  bind(sf, smat, "reflectance", scustom, 0, 1, 0.01).name("support ρ");
  bind(sf, smat, "density", scustom, 10, 10000, 10).name("support density (kg/m³)");
  sf.add({ go: () => post("/api/supports", { action: "generate" }) }, "go").name("⚙ Generate supports for this design");
  sf.add({ clr: () => post("/api/supports", { action: "clear" }) }, "clr").name("✕ Clear generated supports");

  // ---- optimiser
  const of = gui.addFolder("SV-Flow optimiser").close();
  const sendS = (k) => () => sendSettings({ [k]: st[k] });
  bind(of, st, "iterations", sendS("iterations"), 10, 20000, 10);
  bind(of, st, "lr_position", sendS("lr_position"), 0.001, 0.1, 0.001).name("step: position");
  bind(of, st, "lr_angle", sendS("lr_angle"), 0.001, 0.3, 0.001).name("step: angle");
  bind(of, st, "repulsion", sendS("repulsion"), 0, 3, 0.01).name("Stein repulsion");
  bind(of, st, "kernel_coupling", sendS("kernel_coupling"), 0, 1, 0.01).name("kernel coupling");
  bind(of, st, "sharpness_start", sendS("sharpness_start"), 1, 100, 0.5).name("κ start (soft)");
  bind(of, st, "sharpness_end", sendS("sharpness_end"), 5, 1000, 1).name("κ end (sharp)");
  bind(of, st, "anneal_iters", sendS("anneal_iters"), 10, 10000, 10).name("anneal iterations");
  bind(of, st, "seed", sendS("seed"), 0, 9999, 1);

  const vf = gui.addFolder("View").close();
  vf.add(view, "showRays").name("show rays").onChange(() => (lightKey = ""));
  vf.add(view, "showBox").name("show box");
  vf.add(view, "animate").name("animate sun/path over time");
  vf.add({ frame: () => frameCamera(true) }, "frame").name("frame box");
}

// ---- light list --------------------------------------------------------
function sigOf(lights) { return lights.map((l) => l.type).join(","); }

function buildLightFolder(meta) {
  lightFolder.children.slice().forEach((c) => c.destroy());
  const lights = draft.scene.lights;
  lightSignature = sigOf(lights);
  const add = {
    lamp: () => { lights.push({ ...meta.defaults.point, name: `lamp ${lights.length + 1}` }); rebuildAndSend(meta); },
    sun: () => { lights.push({ ...meta.defaults.sun }); rebuildAndSend(meta); },
    path: () => { lights.push(JSON.parse(JSON.stringify(meta.defaults.path))); rebuildAndSend(meta); },
  };
  lightFolder.add(add, "lamp").name("＋ add lamp (any distance)");
  lightFolder.add(add, "sun").name("＋ add sun path (location)");
  lightFolder.add(add, "path").name("＋ add custom light path");
  lights.forEach((L, i) => {
    const color = "#" + SOURCE_COLORS[i % SOURCE_COLORS.length].toString(16).padStart(6, "0");
    const f = lightFolder.addFolder(`${i + 1}. ${L.name || L.type}`);
    f.domElement.querySelector(".title").style.borderLeft = `4px solid ${color}`;
    bind(f, L, "enabled", sendLights);
    bind(f, L, "name", sendLights);
    if (L.type === "point") {
      bind(f, L, "azimuth", sendLights, 0, 360, 1).name("azimuth °");
      bind(f, L, "elevation", sendLights, -89, 90, 0.5).name("elevation °");
      const d = { log: +Math.log10(Math.max(L.distance ?? 10, 0.01)).toFixed(2), inf: L.distance === null };
      const dc = f.add(d, "log", -1, 9, 0.01).name(`distance ${fmtDistance(L.distance)} (log₁₀)`);
      dc.onChange((v) => dc.name(`distance ${fmtDistance(10 ** v)} (log₁₀)`));
      dc.onFinishChange((v) => { L.distance = 10 ** v; sendLights(); });
      dc.enable(!d.inf);
      f.add(d, "inf").name("infinitely far (parallel)").onChange((v) => {
        L.distance = v ? null : 10 ** d.log; dc.enable(!v); sendLights();
      });
      f.userData = { d, dc };
      bind(f, L, "irradiance", sendLights, 1, 5000, 1).name(L.absolute ? "W/m² at 1 m" : "W/m² at box centre");
      bind(f, L, "duty", sendLights, 0, 1, 0.01).name("duty (fraction of time on)");
      bind(f, L, "absolute", sendLights).name("dims with distance (W/m² at 1 m)");
    } else if (L.type === "sun") {
      bind(f, L, "latitude", sendLights, -90, 90, 0.01);
      bind(f, L, "longitude", sendLights, -180, 180, 0.01);
      bind(f, L, "period", sendLights, { "one day": "day", "date range": "range", "whole year": "year" });
      bind(f, L, "date", sendLights).name("date (YYYY-MM-DD)");
      bind(f, L, "end_date", sendLights).name("range end date");
      bind(f, L, "days_in_range", sendLights, 1, 60, 1).name("days sampled in range");
      bind(f, L, "weather", sendLights, { "clear sky (pvlib)": "clearsky", "typical year (PVGIS TMY, internet)": "tmy" });
      bind(f, L, "n_samples", sendLights, 2, 48, 1).name("sun directions");
      bind(f, L, "scale", sendLights, 0, 2, 0.01).name("irradiance scale");
    } else if (L.type === "path") {
      bind(f, L, "n_samples", sendLights, 1, 48, 1).name("time samples");
      f.add({ edit: () => openPathEditor(i) }, "edit").name(`✎ edit ${L.keyframes.length} keyframes…`);
    }
    f.add({ rm: () => { lights.splice(i, 1); rebuildAndSend(meta); } }, "rm").name("✕ remove this source");
    f.close();
  });
}
function rebuildAndSend(meta) { buildLightFolder(meta); sendLights(); }

// ---- path editor --------------------------------------------------------
function keyframesToCsv(kf) {
  return "t,azimuth,elevation,distance,irradiance\n" +
    kf.map((k) => [k.t, k.azimuth, k.elevation, k.distance ?? "inf", k.irradiance ?? 1000].join(",")).join("\n");
}
function csvToKeyframes(text) {
  const lines = text.trim().split(/\r?\n/).filter((l) => l.trim());
  const head = lines.shift().split(",").map((h) => h.trim().toLowerCase());
  for (const need of ["t", "azimuth", "elevation"]) if (!head.includes(need)) throw new Error(`missing column '${need}'`);
  return lines.map((l, n) => {
    const cells = l.split(",").map((c) => c.trim());
    const row = Object.fromEntries(head.map((h, i) => [h, cells[i] ?? ""]));
    const num = (v, name) => { const x = Number(v); if (!isFinite(x)) throw new Error(`row ${n + 2}: bad ${name} '${v}'`); return x; };
    const dist = row.distance === undefined || row.distance === "" || /^inf/i.test(row.distance) ? null : num(row.distance, "distance");
    return { t: num(row.t, "t"), azimuth: num(row.azimuth, "azimuth"), elevation: num(row.elevation, "elevation"),
      distance: dist, irradiance: row.irradiance ? num(row.irradiance, "irradiance") : 1000 };
  });
}
function openPathEditor(i) {
  editingPath = i;
  document.getElementById("path-text").value = keyframesToCsv(draft.scene.lights[i].keyframes);
  document.getElementById("path-error").textContent = "";
  document.getElementById("path-editor").hidden = false;
}
document.getElementById("path-cancel").onclick = () => (document.getElementById("path-editor").hidden = true);
document.getElementById("path-apply").onclick = () => {
  try {
    const kf = csvToKeyframes(document.getElementById("path-text").value);
    if (kf.length < 1) throw new Error("need at least one keyframe");
    draft.scene.lights[editingPath].keyframes = kf;
    document.getElementById("path-editor").hidden = true;
    sendLights();
    lightSignature = ""; // force folder rebuild (keyframe count label)
  } catch (e) { document.getElementById("path-error").textContent = e.message; }
};
document.getElementById("path-file").onchange = async (e) => {
  const f = e.target.files[0];
  if (f) document.getElementById("path-text").value = await f.text();
  e.target.value = "";
};
document.getElementById("scene-file").onchange = async (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (!f) return;
  try { await post("/api/scene/load", JSON.parse(await f.text())); lightSignature = ""; }
  catch (err) { setStatus("could not read scene: " + err.message, true); }
};

// ---- keep the GUI in step with the server -------------------------------
function syncDraft(s, meta) {
  const busy = document.activeElement && document.activeElement.closest && document.activeElement.closest(".lil-gui");
  const modalOpen = !document.getElementById("path-editor").hidden;
  if (busy || modalOpen) return;
  const sc = draft.scene;
  sc.width = s.scene.width; sc.depth = s.scene.depth; sc.height = s.scene.height;
  Object.assign(sc.panels, s.scene.panels);
  const { material, ...conn } = s.scene.connection;
  Object.assign(sc.connection, conn);
  Object.assign(sc.connection.material, material);
  const { material: smaterial, ...sup } = s.scene.supports;
  Object.assign(sc.supports, sup);
  Object.assign(sc.supports.material, smaterial);
  Object.assign(draft.settings, s.settings);
  if (sigOf(s.scene.lights) !== lightSignature || s.scene.lights.length !== sc.lights.length) {
    sc.lights.splice(0, sc.lights.length, ...JSON.parse(JSON.stringify(s.scene.lights)));
    buildLightFolder(meta);
  } else {
    s.scene.lights.forEach((L, i) => Object.assign(sc.lights[i], JSON.parse(JSON.stringify(L))));
  }
  window.__syncArea?.();
  window.__syncMat?.();
  ctrls.forEach((c) => { try { c.updateDisplay(); } catch (_) {} });
}

// ================================================================ rendering
const panelGeo = new THREE.PlaneGeometry(1, 1);
const edgeGeo = new THREE.EdgesGeometry(panelGeo);
const backMat = new THREE.MeshStandardMaterial({ color: 0x3b4350, roughness: 0.9, side: THREE.BackSide });
const panelPool = [];
const ramp = [[0.106, 0.165, 0.29], [0.294, 0.247, 0.561], [0.769, 0.286, 0.478], [0.961, 0.545, 0.235], [0.976, 0.878, 0.353]];
function rampColor(t) {
  t = Math.min(1, Math.max(0, t)) * (ramp.length - 1);
  const i = Math.min(ramp.length - 2, Math.floor(t)), f = t - i, a = ramp[i], b = ramp[i + 1];
  return new THREE.Color(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f);
}
function getPanel(i) {
  while (panelPool.length <= i) {
    const g = new THREE.Group();
    const front = new THREE.Mesh(panelGeo, new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0.15, side: THREE.FrontSide }));
    const back = new THREE.Mesh(panelGeo, backMat);
    front.castShadow = back.castShadow = front.receiveShadow = back.receiveShadow = true;
    g.add(front, back, new THREE.LineSegments(edgeGeo, new THREE.LineBasicMaterial({ color: 0x0b0f14, transparent: true, opacity: 0.6 })));
    g.userData.front = front;
    panelGroup.add(g);
    panelPool.push(g);
  }
  return panelPool[i];
}
const m4 = new THREE.Matrix4(), vU = new THREE.Vector3(), vV = new THREE.Vector3(), vN = new THREE.Vector3();
function updatePanels(s) {
  const P = s.panels, side = s.side;
  const maxP = Math.max(1e-9, ...P.power);
  for (let i = 0; i < P.center.length; i++) {
    const g = getPanel(i);
    g.visible = true;
    vU.fromArray(P.u[i]); vV.fromArray(P.v[i]); vN.fromArray(P.n[i]);
    m4.makeBasis(vU, vV, vN);
    g.quaternion.setFromRotationMatrix(m4);
    g.position.fromArray(P.center[i]);
    g.scale.set(side, side, 1);
    g.userData.front.material.color.copy(rampColor(P.power[i] / maxP));
  }
  for (let i = P.center.length; i < panelPool.length; i++) panelPool[i].visible = false;
}

const strutGeo = new THREE.CylinderGeometry(1, 1, 1, 10, 1);
strutGeo.rotateX(Math.PI / 2); // align with +z, then orient with lookAt
const strutMat = new THREE.MeshStandardMaterial({ color: 0xdfe6ee, roughness: 0.4, transparent: true });
const strutPool = [];
function updateStruts(s) {
  const C = s.connectors, conn = s.scene.connection, m = conn.material;
  const shade = 0.25 + 0.75 * m.reflectance;
  strutMat.color.setRGB(shade, shade * 1.02, shade * 1.06);
  strutMat.opacity = 0.45 + 0.55 * (1 - m.transmittance);
  strutMat.emissive.setRGB(0.08, 0.12, 0.16);
  const r = conn.width / 2;
  const a = new THREE.Vector3(), b = new THREE.Vector3();
  let k = 0;
  for (let i = 0; i < C.a.length; i++) {
    a.fromArray(C.a[i]); b.fromArray(C.b[i]);
    const L = a.distanceTo(b);
    if (L < 1e-6) continue;
    while (strutPool.length <= k) {
      const mesh = new THREE.Mesh(strutGeo, strutMat);
      strutGroup.add(mesh); strutPool.push(mesh);
    }
    const mesh = strutPool[k++];
    mesh.visible = true;
    mesh.castShadow = m.transmittance < 0.5;
    mesh.position.copy(a).add(b).multiplyScalar(0.5);
    mesh.lookAt(b);
    mesh.scale.set(r, r, L);
  }
  for (; k < strutPool.length; k++) strutPool[k].visible = false;
}

// ---- supports: approximate legs while optimising, the generated mesh afterwards
const rodMat = new THREE.MeshStandardMaterial({ color: 0x9aa4b2, roughness: 0.6, transparent: true, opacity: 0.28, depthWrite: false });
const rodPool = [];
function updateRods(s) {
  const R = s.support_rods;
  let k = 0;
  const show = R && !(supMesh && supMesh.visible);
  if (show) {
    const a = new THREE.Vector3(), b = new THREE.Vector3();
    for (let i = 0; i < R.a.length; i++) {
      a.fromArray(R.a[i]); b.fromArray(R.b[i]);
      const L = a.distanceTo(b);
      if (L < 1e-6) continue;
      while (rodPool.length <= k) { const m = new THREE.Mesh(strutGeo, rodMat); strutGroup.add(m); rodPool.push(m); }
      const m = rodPool[k++];
      m.visible = true;
      m.position.copy(a).add(b).multiplyScalar(0.5);
      m.lookAt(b);
      m.scale.set(R.radius[i], R.radius[i], L);
    }
  }
  for (; k < rodPool.length; k++) rodPool[k].visible = false;
}
let supMesh = null, supVersion = 0;
async function updateSupportMesh(s) {
  const info = s.supports || {};
  if (info.version === supVersion) {
    if (supMesh) supMesh.material.opacity = info.iteration === s.iteration ? 0.75 : 0.3;
    return;
  }
  supVersion = info.version;
  if (supMesh) { scene3.remove(supMesh); supMesh.geometry.dispose(); supMesh = null; }
  if (info.status !== "done") return;
  const m = await (await fetch("/api/supports/mesh")).json();
  if (!m.vertices.length) return;
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(m.vertices.flat(), 3));
  g.setIndex(m.faces.flat());
  g.computeVertexNormals();
  const mat = m.material || {};
  const shade = 0.35 + 0.6 * (mat.reflectance ?? 0.5);
  supMesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({
    color: new THREE.Color(shade * 0.85, shade * 0.9, shade), roughness: 0.7, transparent: true, opacity: 0.75,
    side: THREE.DoubleSide, depthWrite: false }));
  supMesh.castShadow = (mat.transmittance ?? 0) < 0.5;
  scene3.add(supMesh);
}

let boxKey = "";
function updateBox(sc) {
  boxGroup.visible = view.showBox;
  const key = `${sc.width},${sc.depth},${sc.height}`;
  if (key === boxKey) return;
  boxKey = key;
  boxGroup.clear();
  const geo = new THREE.BoxGeometry(sc.width, sc.depth, sc.height);
  boxGroup.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: 0x58a6ff })),
    new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0x58a6ff, transparent: true, opacity: 0.04, depthWrite: false })));
  boxGroup.position.set(sc.width / 2, sc.depth / 2, sc.height / 2);
  const mk = (txt, x, y, z) => {
    const d = document.createElement("div"); d.className = "label3d"; d.textContent = txt;
    const o = new CSS2DObject(d); o.position.set(x, y, z); boxGroup.add(o);
  };
  mk(`W ${sc.width} m`, 0, -sc.depth / 2, -sc.height / 2);
  mk(`D ${sc.depth} m`, sc.width / 2, 0, -sc.height / 2);
  mk(`H ${sc.height} m`, sc.width / 2, -sc.depth / 2, 0);
  frameCamera(false);
}
const boxCenter = (sc) => new THREE.Vector3(sc.width / 2, sc.depth / 2, sc.height / 2);
const boxScale = (sc) => Math.max(sc.width, sc.depth, sc.height);

function frameCamera(force) {
  if (!state) return;
  const sc = state.scene, c = boxCenter(sc), r = boxScale(sc);
  controls.target.copy(c);
  if (force || !frameCamera.done) {
    const S = state.light.samples, s0 = S[Math.floor(S.length / 2)];
    const ld = s0.kind === 1 ? new THREE.Vector3().fromArray(s0.vec).sub(c) : new THREE.Vector3().fromArray(s0.vec);
    const az = Math.atan2(ld.y, ld.x) + 1.25;
    camera.position.copy(c).add(new THREE.Vector3(Math.cos(az) * 3.6 * r, Math.sin(az) * 3.6 * r, 1.6 * r));
    frameCamera.done = true;
  }
  ground.scale.setScalar(Math.max(1, r / 4));
  grid.scale.setScalar(Math.max(1, r / 4));
}

// where to *draw* a light sample that may be millions of metres away
function displayPos(sc, sample) {
  const c = boxCenter(sc), far = 3.0 * boxScale(sc);
  if (sample.kind === 1) {
    const pos = new THREE.Vector3().fromArray(sample.vec), d = pos.distanceTo(c);
    const shown = d > far ? c.clone().add(pos.clone().sub(c).normalize().multiplyScalar(far)) : pos;
    return { kind: 1, pos: shown, real: pos, dist: d, clipped: d > far, dir: pos.clone().sub(c).normalize() };
  }
  const dir = new THREE.Vector3().fromArray(sample.vec);
  return { kind: 0, pos: c.clone().add(dir.clone().multiplyScalar(far)), dist: Infinity, clipped: true, dir };
}

// light markers are constant-size sprites so a light near the camera never fills the view
const discTex = (() => {
  const c = document.createElement("canvas"); c.width = c.height = 64;
  const g = c.getContext("2d"), grd = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grd.addColorStop(0, "rgba(255,255,255,1)"); grd.addColorStop(0.45, "rgba(255,255,255,1)");
  grd.addColorStop(0.55, "rgba(255,255,255,0.35)"); grd.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grd; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
})();
const sprite = (color, size, opacity = 1) => {
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: discTex, color, transparent: true, opacity,
    sizeAttenuation: false, depthWrite: false }));
  sp.scale.setScalar(size);
  return sp;
};
let lightKey = "";
function disposeGroup(g) { g.traverse((o) => { if (o.isCSS2DObject) o.element.remove(); }); g.clear(); }

function updateLights(s, now) {
  const sc = s.scene, c = boxCenter(sc), r = boxScale(sc), S = s.light.samples;
  if (view.animate && now - lastAnim > 650) { animIndex++; lastAnim = now; }
  const key = `${s.version}|${s.iteration}|${view.animate ? animIndex : -1}|${view.showRays}`;
  if (key === lightKey) return;
  lightKey = key;
  disposeGroup(markerGroup);
  rayGroup.children.forEach((o) => o.geometry?.dispose());
  rayGroup.clear();
  rayGroup.visible = view.showRays;

  // group samples by source
  const bySource = new Map();
  S.forEach((sm) => { if (!bySource.has(sm.source)) bySource.set(sm.source, []); bySource.get(sm.source).push(sm); });
  const enabled = sc.lights.filter((l) => l.enabled !== false);
  let li = 0, dirShadow = false, ptShadows = 0;
  lightPool.forEach(({ dl, pl }) => { dl.intensity = 0; pl.intensity = 0; dl.castShadow = pl.castShadow = false; });
  const raysPts = [];
  [...bySource.entries()].forEach(([src, samples], idx) => {
    const L = enabled[src] || {};
    const color = SOURCE_COLORS[sc.lights.indexOf(L) >= 0 ? sc.lights.indexOf(L) % SOURCE_COLORS.length : idx % SOURCE_COLORS.length];
    // path / sun arc
    if (samples.length > 1) samples.forEach((sm) => {
      const dot = sprite(color, 0.014, 0.55);
      dot.position.copy(displayPos(sc, sm).pos);
      markerGroup.add(dot);
    });
    const cur = samples.length > 1 ? (view.animate ? animIndex % samples.length : Math.floor(samples.length / 2)) : 0;
    const D = displayPos(sc, samples[cur]);
    const marker = new THREE.Group();
    marker.position.copy(D.pos);
    marker.add(sprite(color, 0.045), sprite(color, 0.09, 0.25));
    const lab = document.createElement("div");
    lab.className = "label3d";
    const nm = L.name || L.type || "light";
    lab.textContent = samples.length > 1 ? `${nm} · ${cur + 1}/${samples.length}`
      : D.kind === 0 ? `${nm} · ∞ (parallel)` : `${nm} · ${fmtDistance(D.dist)}${D.clipped ? " (drawn closer)" : ""}`;
    const lo = new CSS2DObject(lab); lo.position.set(0, 0, 0.12 * r); marker.add(lo);
    markerGroup.add(marker);

    if (li < MAX_LIGHTS) {
      const { dl, pl } = lightPool[li++];
      const intensityScale = Math.min(2, Math.max(0.15, (L.irradiance ?? 1000) * (L.scale ?? 1) / 1000));
      if (D.kind === 1 && !D.clipped) {
        pl.position.copy(D.pos);
        pl.intensity = 60 * r * r * intensityScale;
        pl.color.setHex(color === SOURCE_COLORS[0] ? 0xfff3dc : color);
        pl.castShadow = ptShadows++ < 2;
        pl.shadow.camera.far = D.dist + 4 * r;
      } else {
        dl.position.copy(c).add(D.dir.clone().multiplyScalar(8 * r));
        dl.target.position.copy(c);
        dl.intensity = 2.4 * intensityScale;
        dl.color.setHex(color === SOURCE_COLORS[0] ? 0xfff3dc : color);
        dl.castShadow = !dirShadow; dirShadow = true;
        const cam = dl.shadow.camera;
        cam.left = cam.bottom = -2 * r; cam.right = cam.top = 2 * r; cam.near = 0.1; cam.far = 20 * r;
        cam.updateProjectionMatrix();
      }
    }
    if (view.showRays) s.panels.center.forEach((ctr, i) => {
      if (s.panels.lit_fraction[i] <= 0.02) return;
      const p = new THREE.Vector3().fromArray(ctr);
      const from = D.kind === 1 && !D.clipped ? D.pos : p.clone().add(D.dir.clone().multiplyScalar(2.2 * r));
      raysPts.push(from, p);
    });
  });
  if (raysPts.length) {
    const g = new THREE.BufferGeometry().setFromPoints(raysPts);
    rayGroup.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xffd27a, transparent: true, opacity: 0.14 })));
  }
  // explanatory note
  const metas = s.light.meta.sources || [];
  const parts = metas.map((m) => {
    if (m.type === "sun") return `${m.label}: ${Math.round(m.period_hours)} h of daylight over ${m.days} day(s)`;
    if (m.type === "path") return `${m.label}: ${m.period_hours ? m.period_hours + " h path" : "static"}`;
    return m.distance ? `${m.label}: rays diverge, 1/r² fall-off` : `${m.label}: parallel rays`;
  });
  document.getElementById("light-note").textContent = parts.join(" · ");
}

// ================================================================ HUD
const fmtW = (w) => (w >= 1000 ? (w / 1000).toFixed(2) + " kW" : w.toFixed(1) + " W");
const fmtE = (e) => (e >= 1000 ? (e / 1000).toFixed(2) + " MWh" : e >= 1 ? e.toFixed(2) + " kWh" : (e * 1000).toFixed(0) + " Wh");
function updateHud(s) {
  const ps = s.scene.panels, cn = s.scene.connection;
  const pw = document.getElementById("s-power");
  pw.textContent = fmtW(s.power);
  const tgt = document.getElementById("s-target");
  if (ps.target_power > 0) {
    tgt.textContent = fmtW(ps.target_power);
    pw.classList.toggle("ok", s.power >= ps.target_power);
    pw.classList.toggle("bad", s.power < ps.target_power);
  } else { tgt.textContent = "off"; pw.classList.remove("ok", "bad"); }
  const en = document.getElementById("s-energy");
  en.textContent = s.energy_kwh == null ? "n/a (lamps only)" : `${fmtE(s.energy_kwh)} · ${Math.round(s.period_hours)} h`;
  en.className = "value small";
  document.getElementById("s-panels").textContent = `${s.n_panels} · ${s.area.toFixed(2)} m²`;
  const conn = document.getElementById("s-conn");
  if (cn.mode === "connected") {
    const tot = s.connectors.length.reduce((a, b) => a + b, 0);
    conn.textContent = s.connected ? `connected · ${tot.toFixed(2)} m links` : "pulling together…";
    conn.className = "value small " + (s.connected && s.intersections === 0 ? "ok" : "bad");
  } else {
    conn.textContent = s.intersections ? `${s.intersections} intersecting` : "separate surfaces";
    conn.className = "value small " + (s.intersections ? "bad" : "");
  }
  document.getElementById("s-iter").textContent = `${s.iteration}/${s.settings.iterations} · ${s.sharpness.toFixed(0)}`;
  const pct = (g) => (g == null ? "–" : `${g >= 0 ? "+" : ""}${(100 * g).toFixed(1)}%`);
  const B = s.baseline, b1 = document.getElementById("s-base"), b2 = document.getElementById("s-base2");
  if (B) {
    b1.textContent = `${pct(B.gain_vs_best_face)} · ${B.best_face} face`; b1.title = fmtW(B.best_face_power);
    b1.className = "value small " + (B.gain_vs_best_face >= 0 ? "ok" : "bad");
    b2.textContent = `${pct(B.gain_vs_equal_area)} · ${B.best_equal_area_face} face`; b2.title = fmtW(B.best_equal_area_power);
    b2.className = "value small " + (B.gain_vs_equal_area >= 0 ? "ok" : "bad");
  }
  const S = s.supports || {}, se = document.getElementById("s-sup");
  if (!s.scene.supports.enabled && S.status !== "done") se.textContent = "off";
  else if (S.status === "running") se.textContent = `generating ${S.generator}…`;
  else if (S.status === "error") { se.textContent = "error (see status)"; setStatus(S.message, true); }
  else if (S.status === "done") {
    se.textContent = `${S.mass_kg.toFixed(1)} kg · ${fmtW(S.power_with)} exact${S.iteration === s.iteration ? "" : " (stale)"}`;
    se.title = `without supports ${fmtW(S.power_without)}`;
  }
  else se.textContent = "legs shown · press Generate";
  drawChart(s);
}

const chart = document.getElementById("chart");
const ctx = chart.getContext("2d");
function drawChart(s) {
  const dpr = window.devicePixelRatio || 1, W = 460, H = 140;
  if (chart.width !== W * dpr) { chart.width = W * dpr; chart.height = H * dpr; ctx.scale(dpr, dpr); }
  ctx.clearRect(0, 0, W, H);
  const h = s.history;
  if (h.length < 2) return;
  const tgt = s.scene.panels.target_power;
  const maxY = Math.max(tgt, ...h.map((r) => Math.max(r[1], r[2]))) * 1.08 || 1;
  const x0 = h[0][0], x1 = Math.max(h[h.length - 1][0], x0 + 1);
  const X = (x) => 36 + ((x - x0) / (x1 - x0)) * (W - 46);
  const Y = (y) => H - 18 - (y / maxY) * (H - 28);
  ctx.strokeStyle = "rgba(255,255,255,0.08)"; ctx.fillStyle = "#8b949e"; ctx.font = "10px system-ui";
  for (let k = 0; k <= 4; k++) {
    const y = (maxY * k) / 4;
    ctx.beginPath(); ctx.moveTo(36, Y(y)); ctx.lineTo(W - 10, Y(y)); ctx.stroke();
    ctx.fillText(y >= 1000 ? (y / 1000).toFixed(1) + "k" : y.toFixed(0), 2, Y(y) + 3);
  }
  ctx.fillText(`iter ${x1}`, W - 52, H - 4);
  if (tgt > 0) { ctx.strokeStyle = "#5ad19a"; ctx.beginPath(); ctx.moveTo(36, Y(tgt)); ctx.lineTo(W - 10, Y(tgt)); ctx.stroke(); }
  const line = (idx, dash) => {
    ctx.strokeStyle = "#f5b942"; ctx.lineWidth = 1.6; ctx.setLineDash(dash); ctx.beginPath();
    let started = false;
    h.forEach((r) => { if (idx === 2 && r[0] === 0) return; ctx[started ? "lineTo" : "moveTo"](X(r[0]), Y(r[idx])); started = true; });
    ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1;
  };
  line(2, [4, 3]);
  line(1, []);
}
function setStatus(text, bad) {
  const el = document.getElementById("status");
  el.textContent = text;
  el.style.color = bad ? "#ff7b72" : "";
}

// ================================================================ streaming
let meta = null;
function onState(s) {
  state = s;
  if (!draft) {
    draft = { scene: JSON.parse(JSON.stringify(s.scene)), settings: { ...s.settings } };
    buildGui(meta);
  } else syncDraft(s, meta);
  updateBox(s.scene);
  updatePanels(s);
  updateStruts(s);
  updateRods(s);
  updateSupportMesh(s);
  updateHud(s);
  if (s.error) setStatus(s.error, true);
  else setStatus(s.running ? "optimising…" : "paused");
}
async function connect() {
  meta = await (await fetch("/api/meta")).json();
  const es = new EventSource("/api/stream");
  es.onmessage = (e) => onState(JSON.parse(e.data));
  es.onerror = () => setStatus("disconnected: is the Python server running?", true);
}
connect();

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  labels.setSize(window.innerWidth, window.innerHeight);
});
function tick(now) {
  requestAnimationFrame(tick);
  if (state) { boxGroup.visible = view.showBox; updateLights(state, now); }
  controls.update();
  renderer.render(scene3, camera);
  labels.render(scene3, camera);
}
requestAnimationFrame(tick);
window.__solaroptimize = { get state() { return state; }, get draft() { return draft; } };
