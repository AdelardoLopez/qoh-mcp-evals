import { App } from "@modelcontextprotocol/ext-apps";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const CAP = 5; // la altura se corta en 5 veces el punto de reposición
const UNIT = 0.8; // altura en escena de 1x el punto de reposición
const T = {
  en: {
    wait: "Loading stock…", title: (n, t) => [`${n} of ${t}`, " positions below reorder point"],
    ok: "Every position is above its reorder point", only: "Only low stock", full: "Full screen", exit: "Exit full screen",
    key: `Height = physical stock ÷ reorder point (cut at ${CAP}×). The line marks the reorder point. Wireframe: virtual stock is higher.`,
    pick: "Select a product", wh: "Warehouse", phys: "physical", virt: "virtual", rop: "reorder at",
    short: (n) => `${n} short of the reorder point`, ask: "Ask about this product", back: "Back",
    q: (i) => `How many units of ${i.sku} should we reorder for warehouse ${i.warehouse}, and does the other warehouse have spare stock?`,
    no3d: "3D is not available here, so this is the list.",
  },
  es: {
    wait: "Cargando stock…", title: (n, t) => [`${n} de ${t}`, " posiciones bajo mínimos"],
    ok: "Todo está por encima del punto de reposición", only: "Solo bajo mínimos", full: "Pantalla completa", exit: "Salir de pantalla completa",
    key: `Altura = stock físico ÷ punto de reposición (cortada en ${CAP}×). La línea marca el punto de reposición. Malla: el stock virtual es mayor.`,
    pick: "Elige un producto", wh: "Almacén", phys: "físicas", virt: "virtuales", rop: "reponer en",
    short: (n) => `Faltan ${n} para llegar al punto de reposición`, ask: "Preguntar por este producto", back: "Volver",
    q: (i) => `¿Cuántas unidades de ${i.sku} habría que reponer en el almacén ${i.warehouse}, y le sobra stock al otro almacén?`,
    no3d: "Aquí no hay 3D disponible, así que va en lista.",
  },
};
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const app = new App({ name: "QoH Warehouse 3D", version: "1.0.0" }, { availableDisplayModes: ["inline", "fullscreen"] });

let L = T.en, data = null, onlyLow = false, sel = null, mode = "inline", dark = false;

// ---------- escena ----------
const stage = $("stage"), canvas = $("c");
let gl = null, scene, cam, ctl, group, bars = [], tags = [], raf = 0, settle = 0;
try { gl = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); } catch { /* sin WebGL */ }
if (gl) {
  gl.setPixelRatio(Math.min(devicePixelRatio, 2));
  scene = new THREE.Scene();
  cam = new THREE.PerspectiveCamera(32, 1, 0.1, 100);
  cam.position.set(2.6, 7.6, 13.5);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a9490, 2.1));
  const sun = new THREE.DirectionalLight(0xffffff, 2); sun.position.set(5, 9, 6); scene.add(sun);
  group = new THREE.Group(); scene.add(group);
  ctl = new OrbitControls(cam, canvas);
  Object.assign(ctl, { enableZoom: false, enablePan: false, minPolarAngle: 0.35, maxPolarAngle: 1.4 });
  ctl.target.set(0, 1.2, 0); ctl.update();
  ctl.addEventListener("change", draw);
  canvas.style.touchAction = "pan-y"; // OrbitControls lo pone a none y bloquearía el scroll del chat
  new ResizeObserver(draw).observe(stage);
  let down = null;
  canvas.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
  canvas.addEventListener("pointerup", (e) => {
    if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 5) select(hit(e));
  });
  canvas.addEventListener("pointermove", (e) => { canvas.style.cursor = !e.buttons && hit(e) ? "pointer" : "grab"; });
} else stage.hidden = true;

function hit(e) {
  const r = canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), cam);
  return ray.intersectObjects(bars.map((b) => b.hitbox))[0]?.object.userData.item ?? null;
}
const key = (i) => i.sku + i.warehouse;
const lift = (q, i) => Math.max(0.04, Math.min(i.reorder_point ? q / i.reorder_point : CAP, CAP) * UNIT);

function build() {
  if (!gl) return;
  group.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
  group.clear(); bars = []; tags.forEach((t) => t.e.remove()); tags = [];
  const whs = [...new Set(data.items.map((i) => i.warehouse))].sort();
  // mismo orden en los dos almacenes, con lo más urgente en la fila delantera para que nada lo tape
  const worst = {};
  data.items.forEach((i) => { worst[i.sku] = Math.min(worst[i.sku] ?? Infinity, i.ratio); });
  const skus = Object.keys(worst).sort((a, b) => worst[a] - worst[b]);
  const cols = Math.ceil(skus.length / 2), gap = 1.15, w = cols * gap;
  whs.forEach((wh, k) => {
    const cx = (k - (whs.length - 1) / 2) * (w + 0.9);
    const floor = new THREE.Mesh(new THREE.BoxGeometry(w, 0.08, 2.9), new THREE.MeshLambertMaterial({ color: dark ? 0x2b3330 : 0xdfe4e1 }));
    floor.position.set(cx, -0.04, 0); group.add(floor);
    tag(`${L.wh} ${wh}`, new THREE.Vector3(cx, 0, 1.95), "tag wh");
    data.items.filter((i) => i.warehouse === wh).forEach((item) => {
      const n = skus.indexOf(item.sku);
      const x = cx + ((n % cols) - (cols - 1) / 2) * gap, z = n < cols ? 0.68 : -0.68, h = lift(item.qty_physical, item);
      const mat = new THREE.MeshLambertMaterial({ transparent: true });
      const geo = new THREE.BoxGeometry(0.66, 1, 0.66); geo.translate(0, 0.5, 0);
      const mesh = new THREE.Mesh(geo, mat); mesh.position.set(x, 0, z); mesh.scale.y = calm ? h : 0.04; group.add(mesh);
      const hitbox = new THREE.Mesh(new THREE.BoxGeometry(0.9, Math.max(h, 0.9), 0.9), new THREE.MeshBasicMaterial({ visible: false }));
      hitbox.position.set(x, Math.max(h, 0.9) / 2, z); hitbox.userData.item = item; group.add(hitbox);
      const ring = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(0.84, 0.84)), new THREE.LineBasicMaterial({ transparent: true }));
      ring.rotation.x = -Math.PI / 2; ring.position.set(x, UNIT, z); group.add(ring);
      let ghost = null; const hv = lift(item.qty_virtual, item);
      if (hv - h > 0.02) {
        ghost = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(0.66, hv, 0.66)), new THREE.LineBasicMaterial({ transparent: true }));
        ghost.position.set(x, hv / 2, z); group.add(ghost);
      }
      const t = tag(item.sku, new THREE.Vector3(x, Math.max(h, UNIT, ghost ? hv : 0) + 0.32, z), "tag" + (item.below_reorder ? " low" : ""));
      bars.push({ item, mesh, hitbox, ring, ghost, h, t });
    });
  });
  const half = (whs.length * (w + 0.9)) / 2; group.userData.half = half;
  settle = performance.now() + 900; paint();
}
function tag(text, pos, cls) { const e = el("div", { className: cls, textContent: text }); stage.append(e); const t = { e, pos }; tags.push(t); return t; }

function paint() {
  if (!gl || !data) return;
  for (const b of bars) {
    const picked = sel && key(sel) === key(b.item), faded = (onlyLow && !b.item.below_reorder) || (sel && !picked);
    b.mesh.material.color.set(b.item.below_reorder ? (dark ? 0xff6a50 : 0xd63a24) : dark ? 0x6fa596 : 0x3f7d6d);
    b.mesh.material.opacity = faded ? 0.18 : 1; b.mesh.material.depthWrite = !faded;
    b.ring.material.color.set(dark ? 0xffffff : 0x1d2321); b.ring.material.opacity = faded ? 0.12 : 0.75;
    if (b.ghost) { b.ghost.material.color.set(dark ? 0xffffff : 0x1d2321); b.ghost.material.opacity = faded ? 0.1 : 0.45; }
    b.t.e.hidden = sel ? !picked : !b.item.below_reorder;
  }
  draw();
}
function draw() { if (gl && !raf) raf = requestAnimationFrame(frame); }
function frame() {
  raf = 0;
  const w = stage.clientWidth, h = stage.clientHeight; if (!w || !h) return;
  const size = gl.getSize(new THREE.Vector2());
  if (size.x !== w || size.y !== h) gl.setSize(w, h, false);
  // encuadre: aleja la cámara en pantallas estrechas para que quepan los dos almacenes
  cam.aspect = w / h;
  const need = ((group.userData.half ?? 5) + 0.9) / (Math.tan((cam.fov * Math.PI) / 360) * cam.aspect);
  const dist = Math.max(need, 13.5), dir = cam.position.clone().sub(ctl.target).setLength(dist);
  cam.position.copy(ctl.target).add(dir); cam.updateProjectionMatrix(); cam.updateMatrixWorld();
  const left = settle - performance.now(), moving = !calm && left > 0;
  for (const b of bars) b.mesh.scale.y = moving ? Math.max(0.04, b.h * (1 - Math.pow(left / 900, 3))) : b.h;
  gl.render(scene, cam);
  const placed = [];
  for (const t of tags) {
    if (t.e.hidden) continue;
    const p = t.pos.clone().project(cam), x = ((p.x + 1) / 2) * w, tw = t.e.offsetWidth + 4, th = t.e.offsetHeight + 3;
    let y = ((1 - p.y) / 2) * h;
    // si pisa otra etiqueta, sube hasta quedar libre
    for (let o; (o = placed.find((q) => Math.abs(q.x - x) < (q.tw + tw) / 2 && Math.abs(q.y - y) < th));) y = o.y - th;
    placed.push({ x, y, tw });
    t.e.style.transform = `translate(${x}px,${y}px) translate(-50%,-50%)`;
  }
  if (moving) draw();
}

// ---------- interfaz ----------
function ui() {
  $("key").textContent = gl ? L.key : L.no3d;
  $("lowBtn").textContent = L.only; $("lowBtn").setAttribute("aria-pressed", onlyLow);
  $("fullBtn").textContent = mode === "fullscreen" ? L.exit : L.full;
  document.body.classList.toggle("full", mode === "fullscreen");
  if (!data) { $("title").textContent = L.wait; return; }
  const low = data.items.filter((i) => i.below_reorder).sort((a, b) => a.ratio - b.ratio);
  const [n, rest] = L.title(low.length, data.items.length);
  $("title").replaceChildren(...(low.length ? [el("b", { textContent: n }), rest] : [L.ok]));
  $("lowBtn").hidden = !low.length;
  const p = $("panel");
  if (!sel) {
    const list = gl ? low : data.items;
    p.replaceChildren(el("div", {}, L.pick), el("div", { className: "chips" }, ...list.map((i) =>
      el("button", { textContent: `${i.sku} · ${i.warehouse} · ${i.qty_physical}/${i.reorder_point}`, onclick: () => select(i) }))));
    return;
  }
  const i = sel, info = el("div", {}, el("strong", { textContent: `${i.sku} · ${i.description}` }),
    el("p", { textContent: `${L.wh} ${i.warehouse}: ${i.qty_physical} ${L.phys}, ${i.qty_virtual} ${L.virt}, ${L.rop} ${i.reorder_point}` }));
  if (i.below_reorder) info.append(el("p", { className: "s", textContent: L.short(i.units_short) }));
  const acts = el("div", { className: "acts" });
  if (app.getHostCapabilities()?.message) acts.append(el("button", { textContent: L.ask, onclick: (e) => {
    e.target.disabled = true;
    app.sendMessage({ role: "user", content: [{ type: "text", text: L.q(i) }] }).catch(() => {}).finally(() => { e.target.disabled = false; });
  } }));
  acts.append(el("button", { textContent: L.back, onclick: () => select(null) }));
  p.replaceChildren(info, acts);
}
function select(item) {
  sel = item; ui(); paint();
  // el modelo sabe qué está mirando el usuario ("¿y de este cuánto pido?")
  if (app.getHostCapabilities()?.updateModelContext) app.updateModelContext({
    content: item ? [{ type: "text", text: `The user has selected ${item.sku} in warehouse ${item.warehouse} in the 3D view.` }] : [],
  }).catch(() => {});
}
$("lowBtn").onclick = () => { onlyLow = !onlyLow; sel = null; ui(); paint(); };
$("fullBtn").onclick = async () => {
  try { mode = (await app.requestDisplayMode({ mode: mode === "fullscreen" ? "inline" : "fullscreen" })).mode; } catch { /* el host lo rechazó */ }
  ui(); draw();
};

function context(c = {}) {
  if (c.locale) { L = c.locale.toLowerCase().startsWith("es") ? T.es : T.en; document.documentElement.lang = L === T.es ? "es" : "en"; }
  if (c.theme) { dark = c.theme === "dark"; document.documentElement.dataset.theme = c.theme; }
  if (c.displayMode) mode = c.displayMode;
  if (c.availableDisplayModes) $("fullBtn").hidden = !c.availableDisplayModes.includes("fullscreen");
  ui(); if (data) build();
}
app.ontoolresult = ({ structuredContent: s, content }) => {
  try { s ??= JSON.parse(content?.[0]?.text); } catch { /* resultado de error */ }
  if (!s?.items) { $("title").textContent = content?.[0]?.text ?? "Error"; return; }
  data = s; onlyLow = s.focus === "low_stock"; sel = null; ui(); build();
};
app.onhostcontextchanged = context;
dark = matchMedia("(prefers-color-scheme: dark)").matches;
document.documentElement.dataset.theme = dark ? "dark" : "light";
if (navigator.language.startsWith("es")) L = T.es;
ui();
await app.connect();
context(app.getHostContext());
