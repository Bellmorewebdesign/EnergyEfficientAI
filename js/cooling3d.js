// Data Center Cooling: interactive 3D scene of the proposed closed loop.
// Drag to rotate, pinch or scroll to zoom, tap a part to select it. Coolant beads trace
// the loop (orange = warm, blue = cooled) and heat rises from the radiator into the air.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const cfg = window.COOLING_CONFIG;
const ui = window.CoolingUI;
const host = document.getElementById("scene");
const spotLayer = document.getElementById("scene-spots");
const hint = document.getElementById("scene-hint");
const toggle = document.getElementById("flow-toggle");
const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");

const C = {
  paper: 0xf7f7f2, floor: 0xefefe7, ink: 0x171c19, rack: 0x2b312d, slot: 0x3d4540,
  wall: 0xe2e2d9, metal: 0xb8b3a8, fin: 0xa9afaa, warm: 0xd2602a, cool: 0x2d6fa6
};

function webgl() {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch (e) { return false; }
}

if (cfg && ui && host && webgl()) init();

function init() {
  let flowing = !reduce.matches;
  let visible = true;
  let needsRender = true;
  let phase = 0;
  let last = performance.now();
  const v = new THREE.Vector3();
  function requestRender() { needsRender = true; }

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(C.paper, 1);
  host.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 100);
  const target = new THREE.Vector3(0.35, 1.15, -0.1);
  const baseOffset = new THREE.Vector3(1.6, 3.4, 7.6);
  camera.position.copy(target).add(baseOffset);

  scene.add(new THREE.HemisphereLight(0xffffff, 0xd9dad1, 1.7));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(4, 8, 6);
  scene.add(sun);

  const pickables = [];
  const partMats = {};       // part id -> materials to highlight
  const mat = (color, opts = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.85, metalness: 0, ...opts });
  const edgeMat = new THREE.LineBasicMaterial({ color: C.ink, transparent: true, opacity: 0.55 });

  const proc = new THREE.Group();   // built-in geometry, replaced by cfg.model if set
  scene.add(proc);
  function box(w, h, d, color, pos, { edges = true, part = null, parent = proc } = {}) {
    const m = mat(color);
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m);
    mesh.position.set(...pos);
    parent.add(mesh);
    if (edges) {
      const e = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry), edgeMat);
      e.position.copy(mesh.position);
      parent.add(e);
    }
    if (part) tag(mesh, part);
    return mesh;
  }
  function tag(mesh, part) {
    mesh.userData.part = part;
    pickables.push(mesh);
    (partMats[part] = partMats[part] || []).push(mesh.material);
  }

  // ---------- room ----------
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(14, 8), mat(C.floor));
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(0.3, 0, -0.4);
  scene.add(floor);
  const grid = new THREE.GridHelper(14, 28, 0xd9dad1, 0xe4e4dc);
  grid.position.set(0.3, 0.002, -0.4);
  scene.add(grid);
  box(0.2, 3.0, 3.4, C.wall, [0, 1.5, -0.6]);

  // ---------- server racks ----------
  for (const x of [-3.0, -2.1]) {
    box(0.72, 2.1, 1.1, C.rack, [x, 1.05, 0], { edges: true });
    for (let i = 0; i < 12; i++) {
      const y = 0.22 + i * 0.155;
      if (x === -2.1 && Math.abs(y - 1.24) < 0.08) continue; // the pulled-out server
      box(0.62, 0.11, 0.02, C.slot, [x, y, 0.56], { edges: false });
      box(0.025, 0.025, 0.01, C.paper, [x + 0.25, y, 0.575], { edges: false });
    }
  }
  // pulled-out server sled with its cold plate
  box(0.62, 0.06, 0.75, C.slot, [-2.1, 1.21, 0.72]);
  const plate = box(0.26, 0.06, 0.26, C.metal, [-2.1, 1.27, 0.95], { part: "cold-plate" });
  plate.material.emissive = new THREE.Color(0x000000);

  // ---------- outdoor radiator ----------
  const rad = new THREE.Group();
  proc.add(rad);
  const frameMat = mat(C.ink);
  const frameParts = [
    [1.74, 0.05, 0.3, [2.8, 1.88, -0.7]], [1.74, 0.05, 0.3, [2.8, 0.52, -0.7]],
    [0.05, 1.41, 0.3, [1.93, 1.2, -0.7]], [0.05, 1.41, 0.3, [3.67, 1.2, -0.7]]
  ];
  for (const [w, h, d, p] of frameParts) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), frameMat);
    m.position.set(...p); rad.add(m); tag(m, "radiator");
  }
  const finMat = mat(C.fin);
  for (let i = 0; i < 30; i++) {
    const f = new THREE.Mesh(new THREE.BoxGeometry(0.008, 1.3, 0.28), finMat);
    f.position.set(2.0 + i * 0.057, 1.2, -0.7);
    rad.add(f); tag(f, "radiator");
  }
  partMats.radiator = [frameMat, finMat];
  box(0.08, 0.5, 0.08, C.ink, [2.05, 0.25, -0.7], { edges: false });
  box(0.08, 0.5, 0.08, C.ink, [3.55, 0.25, -0.7], { edges: false });

  // ---------- pipes ----------
  const pts = (cfg.loop || []).map((p) => new THREE.Vector3(...p));
  const S = cfg.sections;
  const warmC = new THREE.Color(C.warm), coolC = new THREE.Color(C.cool);
  function sectionOf(i) { // segment i goes from pts[i] to pts[i+1]
    if (i < S.warmEnd) return "warm-outlet";
    if (i < S.radiatorEnd) return "radiator";
    if (i < S.returnEnd) return "cooled-return";
    return "cold-plate";
  }
  const pipeMats = {};
  function pipe(a, b, color, part) {
    const len = a.distanceTo(b);
    const g = new THREE.CylinderGeometry(0.045, 0.045, len, 14);
    const m = mat(color, { roughness: 0.6 });
    const mesh = new THREE.Mesh(g, m);
    mesh.position.copy(a).add(b).multiplyScalar(0.5);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
    scene.add(mesh);
    const elbow = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 0.1), m);
    elbow.position.copy(b);
    scene.add(elbow);
    if (part !== "radiator" && part !== "cold-plate") {
      mesh.userData.part = part; elbow.userData.part = part;
      pickables.push(mesh, elbow);
      (pipeMats[part] = pipeMats[part] || []).push(m);
    }
  }
  const segs = pts.length;
  for (let i = 0; i < segs; i++) {
    const a = pts[i], b = pts[(i + 1) % segs];
    const part = sectionOf(i);
    let color;
    if (part === "warm-outlet") color = warmC;
    else if (part === "cooled-return") color = coolC;
    else if (part === "radiator") color = warmC.clone().lerp(coolC, (i - S.warmEnd + 0.5) / (S.radiatorEnd - S.warmEnd));
    else color = coolC.clone().lerp(warmC, 0.5);
    pipe(a, b, color, part);
  }
  Object.assign(partMats, { "warm-outlet": pipeMats["warm-outlet"], "cooled-return": pipeMats["cooled-return"] });

  // pump on the return line
  const pump = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.3, 24), mat(C.ink));
  pump.rotation.z = Math.PI / 2;
  pump.position.set(-1.0, 0.3, -0.7);
  proc.add(pump);
  tag(pump, "cooled-return");

  // ---------- coolant beads ----------
  const lens = [];
  let total = 0;
  for (let i = 0; i < segs; i++) { const l = pts[i].distanceTo(pts[(i + 1) % segs]); lens.push(l); total += l; }
  const cum = [0];
  for (let i = 0; i < segs; i++) cum.push(cum[i] + lens[i]);
  const sW = cum[S.warmEnd], sR = cum[S.radiatorEnd], sC = cum[S.returnEnd];
  function at(s, out) {
    s = ((s % total) + total) % total;
    let i = 0;
    while (i < segs - 1 && cum[i + 1] < s) i++;
    const k = (s - cum[i]) / lens[i];
    return out.copy(pts[i]).lerp(pts[(i + 1) % segs], k);
  }
  function colorAt(s, out) {
    s = ((s % total) + total) % total;
    if (s < sW) return out.copy(warmC);
    if (s < sR) return out.copy(warmC).lerp(coolC, (s - sW) / (sR - sW));
    if (s < sC) return out.copy(coolC);
    return out.copy(coolC).lerp(warmC, (s - sC) / (total - sC));
  }
  const N = 64;
  const beads = new THREE.InstancedMesh(new THREE.SphereGeometry(0.065, 12, 10), new THREE.MeshBasicMaterial(), N);
  scene.add(beads);
  const dummy = new THREE.Object3D(), tmpC = new THREE.Color();

  // ---------- heat into the outside air ----------
  const H = 36;
  const heat = new THREE.InstancedMesh(new THREE.SphereGeometry(0.05, 8, 6),
    new THREE.MeshBasicMaterial({ color: C.warm, transparent: true, opacity: 0.35, depthWrite: false }), H);
  scene.add(heat);
  const heatSeeds = Array.from({ length: H }, (_, i) => ({ x: 2.0 + Math.random() * 1.6, z: -0.7 + (Math.random() - 0.5) * 0.3, o: i / H }));

  // ---------- controls ----------
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(target);
  controls.enableDamping = !reduce.matches;
  controls.enablePan = false;
  controls.minDistance = 4;
  controls.maxDistance = 16;
  controls.minPolarAngle = 0.25;
  controls.maxPolarAngle = 1.45;

  // ---------- hotspots ----------
  const spots = cfg.parts.map((p, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "hotspot" + (p.id === "radiator" ? " is-radiator" : "");
    b.dataset.part = p.id;
    b.setAttribute("aria-pressed", "false");
    b.setAttribute("aria-label", p.name);
    b.innerHTML = '<span class="dot">' + (i + 1) + '</span><span class="name"></span>';
    b.querySelector(".name").textContent = p.name;
    b.addEventListener("click", () => ui.select(p.id));
    spotLayer.appendChild(b);
    return { el: b, pos: new THREE.Vector3(...p.anchor) };
  });
  const tags = [
    { text: "Heat into outside air", pos: new THREE.Vector3(2.85, 2.55, -0.7), cls: "scene-tag warm" },
    { text: "Indoor", pos: new THREE.Vector3(-1.4, 0.02, 1.4), cls: "scene-tag" },
    { text: "Outdoor", pos: new THREE.Vector3(1.4, 0.02, 1.4), cls: "scene-tag" }
  ].map((t) => {
    const s = document.createElement("span");
    s.className = t.cls; s.textContent = t.text;
    spotLayer.appendChild(s);
    return { el: s, pos: t.pos };
  });
  ui.select(ui.current() || cfg.defaultPart);

  // ---------- selection highlight ----------
  const black = new THREE.Color(0x000000);
  function highlight(id) {
    for (const [pid, mats] of Object.entries(partMats)) {
      for (const m of mats || []) {
        if (!m.emissive) continue;
        m.emissive.copy(pid === id ? new THREE.Color(pid === "radiator" ? 0x2a2f2b : m.color).multiplyScalar(pid === "radiator" ? 1 : 0.45) : black);
      }
    }
    requestRender();
  }
  ui.onSelect(highlight);

  // tap/click to select in the scene (ignore drags)
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  let down = null;
  renderer.domElement.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener("pointerup", (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 6) return;
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObjects(pickables, false)[0];
    if (hit && hit.object.userData.part) ui.select(hit.object.userData.part);
  });

  // ---------- sizing ----------
  function resize() {
    const w = host.clientWidth, h = host.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // keep the whole loop in view on narrow screens
    const fit = Math.max(1, 1.75 / camera.aspect);
    const off = camera.position.clone().sub(controls.target).normalize().multiplyScalar(baseOffset.length() * fit);
    if (!resize.done) { camera.position.copy(controls.target).add(off); resize.done = true; }
    controls.maxDistance = Math.max(16, baseOffset.length() * fit * 1.3);
    camera.updateProjectionMatrix();
    requestRender();
  }
  new ResizeObserver(resize).observe(host);

  // ---------- animation ----------
  controls.addEventListener("change", requestRender);

  function placeBeads() {
    for (let i = 0; i < N; i++) {
      const s = (i / N) * total + phase * total;
      at(s, dummy.position);
      dummy.updateMatrix();
      beads.setMatrixAt(i, dummy.matrix);
      beads.setColorAt(i, colorAt(s, tmpC));
    }
    beads.instanceMatrix.needsUpdate = true;
    beads.instanceColor.needsUpdate = true;
    for (let i = 0; i < H; i++) {
      const sd = heatSeeds[i];
      const k = (sd.o + phase * 3) % 1;
      dummy.position.set(sd.x + Math.sin((k + sd.o) * 6.28) * 0.08, 1.95 + k * 1.1, sd.z);
      dummy.scale.setScalar(1 - k * 0.6);
      dummy.updateMatrix();
      heat.setMatrixAt(i, dummy.matrix);
    }
    dummy.scale.setScalar(1);
    heat.instanceMatrix.needsUpdate = true;
  }

  function placeSpots() {
    const w = host.clientWidth, h = host.clientHeight;
    for (const s of spots.concat(tags)) {
      v.copy(s.pos).project(camera);
      const hidden = v.z > 1 || Math.abs(v.x) > 1.1 || Math.abs(v.y) > 1.1;
      s.el.style.visibility = hidden ? "hidden" : "visible";
      s.el.style.transform = `translate(${((v.x + 1) / 2) * w}px, ${((1 - v.y) / 2) * h}px) translate(-50%, -50%)`;
    }
  }

  function frame(now) {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    if (visible) {
      if (controls.update()) needsRender = true;
      if (flowing) { phase = (phase + dt * 0.045) % 1; needsRender = true; }
      if (needsRender) {
        placeBeads();
        renderer.render(scene, camera);
        placeSpots();
        needsRender = false;
      }
    }
    requestAnimationFrame(frame);
  }
  new IntersectionObserver((es) => { visible = es[0].isIntersecting; if (visible) needsRender = true; }).observe(host);

  function setFlow(on) {
    flowing = on;
    toggle.textContent = on ? "Pause flow" : "Play flow";
    toggle.setAttribute("aria-pressed", on ? "false" : "true");
    requestRender();
  }
  toggle.hidden = false;
  toggle.addEventListener("click", () => setFlow(!flowing));
  setFlow(flowing);
  reduce.addEventListener && reduce.addEventListener("change", (e) => { controls.enableDamping = !e.matches; if (e.matches) setFlow(false); });

  // The team's own model, when provided, replaces the built-in racks, wall and radiator.
  if (cfg.model) {
    import("three/addons/loaders/GLTFLoader.js").then(({ GLTFLoader }) => {
      new GLTFLoader().load(cfg.model, (gltf) => {
        proc.visible = false;
        for (const p of pickables.slice()) if (!p.parent || p.parent === proc || p.parent.parent === proc) pickables.splice(pickables.indexOf(p), 1);
        scene.add(gltf.scene);
        for (const part of cfg.parts) {
          for (const name of part.meshes || []) {
            const m = gltf.scene.getObjectByName(name);
            if (m) m.traverse((o) => { if (o.isMesh) tag(o, part.id); });
          }
        }
        highlight(ui.current());
      });
    });
  }

  hint.textContent = host.clientWidth < 560 ? "Drag to rotate · tap a part" : "Drag to rotate · pinch to zoom · tap a part";
  host.classList.add("is-3d");
  ui.ready = true;
  resize();
  requestAnimationFrame(frame);
}
