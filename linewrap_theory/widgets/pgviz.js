// pgviz.js — the small rendering kit behind the "final" line-wrap widgets (Kyle 2026-10-01).
// three.js (r128, global THREE) point clouds drawn as shaded spheres, with one idea throughout:
// every point has two positions and a slider or toggle animates between them (theory -> model,
// raw frame -> centroid frame, register plane -> forecast embedding). Also: turntable rotation,
// hover picking, HTML labels that track 3-D anchors, the progress x width color key, and a
// viridis bar. Needs ericColor() from eric_color.js in scope.
const PG = (() => {
  "use strict";

  // ---------------------------------------------------------------- data
  function bytes(s) { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; }
  function u8(s) { return bytes(s); }
  function u16(s) { const b = bytes(s); return new Uint16Array(b.buffer, b.byteOffset, b.byteLength / 2); }
  function q16(p, n) {                       // {lo, scale, b} -> Float32Array(n*3), xyz interleaved
    const q = u16(p.b), out = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) out[i * 3 + d] = p.lo[d] + q[i * 3 + d] * p.scale[d];
    return out;
  }
  function payload(id) { return JSON.parse(document.getElementById(id).textContent); }

  // ---------------------------------------------------------------- color
  const W0 = 20, W1 = 150;
  function rgbOf(str) { const m = str.match(/\d+/g); return [m[0] / 255, m[1] / 255, m[2] / 255]; }
  function eric(c, w) { return rgbOf(ericColor(Math.min(c / Math.max(w, 1e-9), 1), w, W0, W1)); }
  function ericArray(cs, ws) {
    const n = cs.length, out = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { const r = eric(cs[i], ws[i]); out[i * 3] = r[0]; out[i * 3 + 1] = r[1]; out[i * 3 + 2] = r[2]; }
    return out;
  }
  const VIR = [[68,1,84],[72,35,116],[64,67,135],[52,94,141],[41,120,142],[32,144,140],[34,167,132],[68,190,112],[121,209,81],[189,222,38],[253,231,37]];
  function viridis(t) {
    t = Math.min(Math.max(t, 0), 1) * (VIR.length - 1); const i = Math.min(Math.floor(t), VIR.length - 2), f = t - i;
    return [0, 1, 2].map(k => (VIR[i][k] + f * (VIR[i + 1][k] - VIR[i][k])) / 255);
  }
  const logRem = r => Math.log10(1 + Math.max(r, 0)) / Math.log10(1 + 130);   // chars remaining, log scale
  const PGlogRem = logRem;

  // ---------------------------------------------------------------- tween
  const ease = t => t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  // ?freeze=p (debug): every transition jumps straight to fraction p, for deterministic headless checks
  const FREEZE = (() => { const v = new URLSearchParams(location.search).get("freeze"); return v === null ? null : Math.min(Math.max(+v, 0), 1); })();
  function tween(ms, fn, done) {
    if (FREEZE !== null) { fn(ease(FREEZE)); if (FREEZE >= 1 && done) done(); return () => {}; }
    // time from performance.now() only, never the requestAnimationFrame timestamp: inside the blog's iframes Chrome
    // hands rAF a clock ~25 s behind performance.now(), which drove the left panels' morph to t ≈ -5600 (points gone)
    const t0 = performance.now(); let stop = false;
    (function step() {
      if (stop) return; const p = Math.min(Math.max((performance.now() - t0) / ms, 0), 1); fn(ease(p));
      if (p < 1) requestAnimationFrame(step); else if (done) done();
    })();
    return () => { stop = true; };
  }

  // ---------------------------------------------------------------- shaders
  const VS = `
    attribute vec3 pB; attribute vec3 col; attribute float aA;
    uniform float uT, uSize, uPx, uDim;
    varying vec3 vC; varying float vA;
    void main() {
      vec3 p = mix(position, pB, uT);
      vec4 mv = modelViewMatrix * vec4(p, 1.0);
      gl_Position = projectionMatrix * mv;
      gl_PointSize = clamp(uSize * uPx / -mv.z, 1.5, 48.0);
      vC = col; vA = aA * uDim;
    }`;
  const FS = `
    varying vec3 vC; varying float vA;
    void main() {
      vec2 q = gl_PointCoord * 2.0 - 1.0; float r2 = dot(q, q);
      if (r2 > 1.0) discard;
      vec3 n = vec3(q.x, -q.y, sqrt(1.0 - r2));
      float d = max(dot(n, normalize(vec3(-0.45, 0.55, 0.70))), 0.0);
      vec3 c = vC * (0.60 + 0.48 * d) + vec3(0.20) * pow(d, 26.0);
      gl_FragColor = vec4(c, vA * smoothstep(1.0, 0.78, r2));
    }`;
  // flat discs, the marker the other figures in the post use (Kyle 2026-10-21: compare with the shaded spheres above);
  // the exact key colour, with a thin soft rim instead of a hard alpha cut so edges stay antialiased
  const FS_FLAT = `
    varying vec3 vC; varying float vA;
    void main() {
      vec2 q = gl_PointCoord * 2.0 - 1.0; float r2 = dot(q, q);
      if (r2 > 1.0) discard;
      gl_FragColor = vec4(vC, vA * (1.0 - smoothstep(0.86, 1.0, sqrt(r2))));
    }`;
  // flat discs with a thin rim in a darker shade of the same colour (like a scatter-plot edge): keeps the key colour
  // in the middle and separates light points from the white page and from each other in dense sheets. ?marker=rim
  const FS_RIM = `
    varying vec3 vC; varying float vA;
    void main() {
      vec2 q = gl_PointCoord * 2.0 - 1.0; float r2 = dot(q, q);
      if (r2 > 1.0) discard;
      float r = sqrt(r2);
      gl_FragColor = vec4(mix(vC, vC * 0.62, smoothstep(0.62, 0.80, r)), vA * (1.0 - smoothstep(0.86, 1.0, r)));
    }`;
  // default: flat discs, matching the other figures in the post (Kyle 2026-10-21); ?marker=sphere | rim to compare
  const MARKER = ({ sphere: "sphere", rim: "rim" })[new URLSearchParams(location.search).get("marker")] || "flat";
  const FSM = { sphere: FS, flat: FS_FLAT, rim: FS_RIM }[MARKER];

  // ---------------------------------------------------------------- viewer
  class Viewer {
    constructor(stage, o = {}) {
      this.stage = stage;
      this.o = Object.assign({ fov: 24, az: -0.75, el: 0.38, dist: 4, fitR: 0, target: [0, 0, 0], minZoom: 0.3, maxZoom: 3.5 }, o);
      this._makeRenderer();
      this.overlay = document.createElement("div"); this.overlay.className = "pg-overlay"; stage.appendChild(this.overlay);
      this.tip = document.createElement("div"); this.tip.className = "pg-tip"; this.tip.hidden = true; stage.appendChild(this.tip);
      this.scene = new THREE.Scene();
      this.camera = new THREE.PerspectiveCamera(this.o.fov, 1, 0.01, 200); this.camera.up.set(0, 0, 1);
      this.az = this.o.az; this.el = this.o.el; this.zoom = 1; this.target = new THREE.Vector3(...this.o.target);
      this.home = { az: this.az, el: this.el, zoom: 1, target: this.target.clone() };
      this.layers = []; this.labels = []; this.peers = []; this.floors = []; this.onHover = null; this.onCamera = null;
      this.dirty = true; this.focused = false;
      (window.__viewers = window.__viewers || []).push(this);
      this._resize(); new ResizeObserver(() => this._resize()).observe(stage);
      document.addEventListener("pointerdown", e => { if (e.target !== this.canvas) { this.focused = false; this.stage.classList.remove("focused"); } });
      // A page holds only ~16 live WebGL contexts; past that the browser drops the oldest, whose canvas keeps
      // its last frame until the next draw and then goes blank (the "points vanish when I interact" bug on the
      // blog and Notion pages, which carry many 3-D figures). So: release this viewer's context while it is
      // well off-screen, and rebuild the renderer whenever its context is lost while it is wanted.
      if ("IntersectionObserver" in window) {
        new IntersectionObserver(es => { if (es[es.length - 1].isIntersecting) this._resume(); else this._suspend(); },
          { rootMargin: "100% 0px" }).observe(stage);
      }
      requestAnimationFrame(this._frame.bind(this));
    }
    // renderer lifecycle ---------------------------------------------
    _makeRenderer() {                                // (re)create the WebGL renderer on a fresh canvas
      const R = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      R.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2)); R.setClearColor(0xffffff, 0);
      const cv = R.domElement; cv.className = "pg-canvas"; cv.tabIndex = 0;
      cv.addEventListener("webglcontextlost", e => { e.preventDefault(); if (cv === this.canvas) { this.lost = true; this._rebuildSoon(); } });
      if (this.canvas && this.canvas.parentNode) this.canvas.parentNode.replaceChild(cv, this.canvas); else this.stage.appendChild(cv);
      this.renderer = R; this.canvas = cv; this.lost = false; this._bind(cv);
      if (this.W) R.setSize(this.W, this.H, false);
      this.dirty = true;
    }
    _rebuildSoon() {
      if (this._rebuildPending || this.suspended) return;
      const now = performance.now(); this._rebuilds = (this._rebuilds || []).filter(t => now - t < 10000);
      if (this._rebuilds.length >= 6) return;          // something keeps evicting us: wait for the next scroll-in
      this._rebuildPending = true;
      setTimeout(() => {
        this._rebuildPending = false; if (this.suspended || !this.lost) return;
        this._rebuilds.push(performance.now());
        try { this.renderer.dispose(); } catch (e) { /* lost context */ }
        this._makeRenderer();
      }, 80);
    }
    _suspend() {                                     // off-screen: give the context back to the page
      if (this.suspended) return; this.suspended = true;
      try { this.renderer.forceContextLoss(); this.renderer.dispose(); } catch (e) { /* already lost */ }
    }
    _resume() {
      if (!this.suspended) return; this.suspended = false; this._rebuilds = [];
      try { this.renderer.dispose(); } catch (e) { /* lost context */ }
      this._makeRenderer();
    }
    // camera ---------------------------------------------------------
    _base() {                                        // distance at zoom 1
      if (!this.o.fitR) return this.o.dist;
      const v = this.camera.fov * Math.PI / 180, h = 2 * Math.atan(Math.tan(v / 2) * this.camera.aspect);
      return this.o.fitR / Math.sin(Math.min(v, h) / 2);
    }
    get dist() { return this._base() * this.zoom; }
    // camera target and zoom that make the points fill the panel when seen from (az, el): centers the
    // projected extent, then backs off until every point (or a quantile q of them) is inside the frustum
    fit(arrs, o = {}) {
      const az = o.az ?? this.az, el = o.el ?? this.el, q = o.q ?? 1, margin = o.margin ?? 1.05;
      const pf = this.H ? Math.min(Math.max(this.o.padBottom || 0, 0), 0.4 * this.H) / this.H : 0;   // share of the height kept clear
      const ce = Math.cos(el), b = [ce * Math.cos(az), ce * Math.sin(az), Math.sin(el)];   // target -> camera
      const f = [-b[0], -b[1], -b[2]], rl = Math.hypot(f[0], f[1]) || 1e-6, R = [f[1] / rl, -f[0] / rl, 0];
      const U = [R[1] * f[2] - R[2] * f[1], R[2] * f[0] - R[0] * f[2], R[0] * f[1] - R[1] * f[0]];
      const c0 = bbox(arrs).center, xs = [], ys = [];
      for (const P of arrs) for (let i = 0; i < P.length; i += 3) {
        const dx = P[i] - c0[0], dy = P[i + 1] - c0[1], dz = P[i + 2] - c0[2];
        xs.push(dx * R[0] + dy * R[1] + dz * R[2]); ys.push(dx * U[0] + dy * U[1] + dz * U[2]);
      }
      const qs = (a, t) => { const z = Float64Array.from(a).sort(); return z[Math.min(z.length - 1, Math.max(0, Math.round(t * (z.length - 1))))]; };
      const xc = (qs(xs, 1 - q) + qs(xs, q)) / 2, yc = (qs(ys, 1 - q) + qs(ys, q)) / 2;
      const T = [0, 1, 2].map(k => c0[k] + R[k] * xc + U[k] * yc);
      const tv0 = Math.tan(this.camera.fov * Math.PI / 360), tv = tv0 * (1 - pf), th = tv0 * this.camera.aspect, need = [];
      for (const P of arrs) for (let i = 0; i < P.length; i += 3) {
        const dx = P[i] - T[0], dy = P[i + 1] - T[1], dz = P[i + 2] - T[2];
        const x = dx * R[0] + dy * R[1] + dz * R[2], y = dx * U[0] + dy * U[1] + dz * U[2], z = dx * b[0] + dy * b[1] + dz * b[2];
        need.push(z + margin * Math.max(Math.abs(x) / th, Math.abs(y) / tv));
      }
      const d = qs(need, q), sh = pf * d * tv0;     // lower the target so the content sits above the clear strip
      return { az, el, target: T.map((x, k) => x - U[k] * sh), zoom: d / this._base() };
    }
    // fit, remember it as home (refit whenever the panel is resized), and optionally jump there
    fitHome(arrs, o = {}, apply = true) {
      o = Object.assign({ az: this.az, el: this.el }, o); this._fitArgs = [arrs, o];
      const v = this.fit(arrs, o); this.setHome(v); if (apply) { this.moved = false; this.setView(v, true); } return v;
    }
    setView(v, quiet) {
      if (v.az !== undefined) this.az = v.az; if (v.el !== undefined) this.el = v.el;
      if (v.zoom !== undefined) this.zoom = v.zoom; if (v.target) this.target.set(...v.target);
      this.dirty = true;
      if (!quiet) for (const p of this.peers) p.v.setView(p.rot ? { az: this.az, el: this.el } : { az: this.az, el: this.el, zoom: this.zoom, target: this.target.toArray() }, true);
      if (!quiet && this.onCamera) this.onCamera();
    }
    // v: a view, or a function returning one (read every frame, so a flight toward "home" follows a refit)
    flyTo(v, ms = 700) {
      const a = { az: this.az, el: this.el, zoom: this.zoom, t: this.target.toArray() }, end = typeof v === "function" ? v : () => v;
      let lastP = 0, live = true;
      const apply = p => {
        const e = end(), t = e.target ? (Array.isArray(e.target) ? e.target : e.target.toArray()) : a.t;
        const b = { az: e.az ?? a.az, el: e.el ?? a.el, zoom: e.zoom ?? a.zoom };
        let daz = b.az - a.az; daz = Math.atan2(Math.sin(daz), Math.cos(daz));
        this.setView({ az: a.az + daz * p, el: a.el + (b.el - a.el) * p, zoom: a.zoom * Math.pow(b.zoom / a.zoom, p),
          target: a.t.map((x, i) => x + (t[i] - x) * p) });
      };
      this.flying = (this.flying || 0) + 1; this._replayFly = () => apply(lastP);
      const finish = () => { if (live) { live = false; this.flying = Math.max(0, this.flying - 1); } };
      const stop = tween(ms, p => { lastP = p; apply(p); }, finish);
      return () => { stop(); finish(); };
    }
    setHome(v) {                                    // where double-click returns to
      const h = this.home;
      this.home = { az: v.az ?? h.az, el: v.el ?? h.el, zoom: v.zoom ?? h.zoom, target: v.target ? new THREE.Vector3(...v.target) : h.target };
    }
    link(other, rotOnly = false) {                  // rotOnly: share the turntable angle but keep each panel's own framing
      this.peers.push({ v: other, rot: rotOnly }); other.peers.push({ v: this, rot: rotOnly });
      other.setView(rotOnly ? { az: this.az, el: this.el } : { az: this.az, el: this.el, zoom: this.zoom, target: this.target.toArray() }, true);
    }
    _place() {
      const ce = Math.cos(this.el), c = this.camera;
      c.position.set(this.target.x + this.dist * ce * Math.cos(this.az), this.target.y + this.dist * ce * Math.sin(this.az),
                     this.target.z + this.dist * Math.sin(this.el));
      c.lookAt(this.target); c.updateMatrixWorld();
    }
    _resize() {
      const w = this.stage.clientWidth, h = this.stage.clientHeight; if (!w || !h) return;
      this.W = w; this.H = h; this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h; this.camera.updateProjectionMatrix(); this.dirty = true;
      if (this._fitArgs) {
        const v = this.fit(...this._fitArgs); this.setHome(v);
        if (this.flying) { if (this._replayFly) this._replayFly(); } else if (!this.moved) this.setView(v, true);
      }
    }
    // interaction ----------------------------------------------------
    _bind(cv) {
      const ptrs = new Map(); let drag = null, pinch = null, moved = false;
      cv.addEventListener("pointerdown", e => {
        cv.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]); moved = false;
        if (ptrs.size === 1) { drag = { x: e.clientX, y: e.clientY, az: this.az, el: this.el }; cv.classList.add("dragging"); }
        if (ptrs.size === 2) { const [p, q] = [...ptrs.values()]; pinch = { d: Math.hypot(p[0] - q[0], p[1] - q[1]), zoom: this.zoom }; drag = null; }
        this._hideTip(); this.stage.classList.add("touched");
      });
      cv.addEventListener("pointermove", e => {
        if (ptrs.has(e.pointerId)) ptrs.set(e.pointerId, [e.clientX, e.clientY]);
        if (pinch && ptrs.size === 2) {
          const [p, q] = [...ptrs.values()], d = Math.hypot(p[0] - q[0], p[1] - q[1]);
          this.moved = true; this.setView({ zoom: this._clampZ(pinch.zoom * pinch.d / Math.max(d, 1)) }); return;
        }
        if (drag) {
          const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 2) { moved = true; this.moved = true; }
          this.setView({ az: drag.az - dx * 0.0085, el: Math.min(Math.max(drag.el + dy * 0.0085, -1.52), 1.52) }); return;
        }
        this._hover(e);
      });
      const end = e => { ptrs.delete(e.pointerId); if (ptrs.size < 2) pinch = null; if (!ptrs.size) { drag = null; cv.classList.remove("dragging"); } };
      cv.addEventListener("pointerup", end); cv.addEventListener("pointercancel", end);
      cv.addEventListener("pointerleave", () => { if (!drag) { this._hideTip(); if (this.onHover) this.onHover(null); } });
      cv.addEventListener("click", () => { this.focused = true; this.stage.classList.add("focused"); });
      cv.addEventListener("dblclick", () => { this.moved = false; this.flyTo({ az: this.home.az, el: this.home.el, zoom: this.home.zoom, target: this.home.target.toArray() }); });
      cv.addEventListener("wheel", e => {                   // zoom only once the reader has clicked in (no scroll hijack)
        if (!this.focused && !e.ctrlKey) return; e.preventDefault();
        this.moved = true; this.setView({ zoom: this._clampZ(this.zoom * Math.exp(e.deltaY * 0.0012)) });
      }, { passive: false });
    }
    _clampZ(z) { const h = this.home.zoom || 1; return Math.min(Math.max(z, h * this.o.minZoom), h * this.o.maxZoom); }
    _hover(e) {
      const r = this.canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      const hit = this.pick(x, y, 11);
      if (this.onHover) this.onHover(hit, x, y);
    }
    showTip(html, x, y) {
      const t = this.tip; t.innerHTML = html; t.hidden = false; t.style.left = x + "px"; t.style.top = y + "px";
      const w = t.offsetWidth, h = t.offsetHeight, pad = 6;
      let dx = x + 14 + w > this.W - pad ? -w - 14 : 14, dy = y - h - 10 < pad ? 14 : -h - 10;   // flip away from edges,
      dx = Math.min(Math.max(dx, pad - x), this.W - pad - w - x); dy = Math.min(Math.max(dy, pad - y), this.H - pad - h - y);  // then clamp inside
      t.style.transform = `translate(${dx}px, ${dy}px)`;
    }
    _hideTip() { this.tip.hidden = true; }
    // projection -----------------------------------------------------
    _vp() { this._place(); return new THREE.Matrix4().multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse).elements; }
    project(x, y, z, e = this._vp()) {
      const X = e[0] * x + e[4] * y + e[8] * z + e[12], Y = e[1] * x + e[5] * y + e[9] * z + e[13], Wc = e[3] * x + e[7] * y + e[11] * z + e[15];
      if (Wc <= 0) return null; return [(X / Wc * 0.5 + 0.5) * this.W, (0.5 - Y / Wc * 0.5) * this.H, Wc];
    }
    pick(x, y, rad) {
      const e = this._vp(); let best = null, bd = rad * rad;
      for (const L of this.layers) {
        if (!L.visible || !L.hover) continue;
        const A = L.A, B = L.B, t = L.t, n = L.n;
        for (let i = 0; i < n; i++) {
          if (L.mask && !L.mask[i]) continue;
          const j = i * 3, px = A[j] + (B[j] - A[j]) * t, py = A[j + 1] + (B[j + 1] - A[j + 1]) * t, pz = A[j + 2] + (B[j + 2] - A[j + 2]) * t;
          const s = this.project(px, py, pz, e); if (!s) continue;
          const d = (s[0] - x) ** 2 + (s[1] - y) ** 2; if (d < bd - 1e-9 || (best && Math.abs(d - bd) < 1e-9 && s[2] < best.depth)) { bd = d; best = { layer: L, i, depth: s[2] }; }
        }
      }
      return best;
    }
    // layers ---------------------------------------------------------
    points(o) {
      const n = o.n, A = new Float32Array(o.A), B = new Float32Array(o.B || o.A);
      const g = new THREE.BufferGeometry();
      const aA = new Float32Array(n).fill(o.alpha ?? 1);
      g.setAttribute("position", new THREE.BufferAttribute(A, 3));
      g.setAttribute("pB", new THREE.BufferAttribute(B, 3));
      g.setAttribute("col", new THREE.BufferAttribute(new Float32Array(o.color), 3));
      g.setAttribute("aA", new THREE.BufferAttribute(aA, 1));
      const mat = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FSM, transparent: true, depthWrite: true,
        uniforms: { uT: { value: o.t ?? 0 }, uSize: { value: o.size ?? 0.02 }, uPx: { value: 1 }, uDim: { value: 1 } } });
      const P = new THREE.Points(g, mat); P.frustumCulled = false; P.renderOrder = o.order ?? 0; this.scene.add(P);
      const V = this;
      const L = {
        n, A, B, g, mat, obj: P, t: o.t ?? 0, visible: true, hover: o.hover ?? true, mask: null, meta: o.meta || {}, hl: null,
        setT(t) { this.t = t; mat.uniforms.uT.value = t; if (this.hl) this.hl.mat.uniforms.uT.value = t; V.dirty = true; },
        setVisible(v) { this.visible = v; P.visible = v; if (this.hl) this.hl.obj.visible = v && !!this.hlOn; V.dirty = true; },
        setAlpha(a) { this.alpha = a; aA.fill(a); g.attributes.aA.needsUpdate = true; V.dirty = true; },
        setSize(s) { mat.uniforms.uSize.value = s; if (this.hl) this.hl.mat.uniforms.uSize.value = s * 1.25; V.dirty = true; },
        setColor(c) { g.attributes.col.array.set(c); g.attributes.col.needsUpdate = true; V.dirty = true; },
        // move from wherever the points are now to new positions; returns a stop function
        retarget(Bnew, ms = 750, done) {
          const t = this.t, pa = g.attributes.position, pb = g.attributes.pB;
          for (let k = 0; k < A.length; k++) A[k] = A[k] + (B[k] - A[k]) * t;
          B.set(Bnew); pa.needsUpdate = true; pb.needsUpdate = true; this.setT(0);
          return tween(ms, p => this.setT(p), done);
        },
        // move the far end of the morph to new positions, keeping the near end and t; returns a stop function
        setB(Bnew, ms = 600, done) {
          const B0 = B.slice(), pb = g.attributes.pB;
          return tween(ms, p => { for (let k = 0; k < B.length; k++) B[k] = B0[k] + (Bnew[k] - B0[k]) * p; pb.needsUpdate = true; V.dirty = true; }, done);
        },
        // emphasize a subset: the rest dims, the subset is redrawn on top
        highlight(idx) {
          if (!idx || !idx.length) {
            mat.uniforms.uDim.value = 1; mat.depthWrite = true; this.hlOn = false; if (this.hl) this.hl.obj.visible = false; V.dirty = true; return;
          }
          const m = idx.length, a = new Float32Array(m * 3), b = new Float32Array(m * 3), c = new Float32Array(m * 3), cc = g.attributes.col.array;
          idx.forEach((i, k) => { for (let d = 0; d < 3; d++) { a[k * 3 + d] = A[i * 3 + d]; b[k * 3 + d] = B[i * 3 + d]; c[k * 3 + d] = cc[i * 3 + d]; } });
          if (this.hl) { V.scene.remove(this.hl.obj); this.hl.obj.geometry.dispose(); }
          const hg = new THREE.BufferGeometry();
          hg.setAttribute("position", new THREE.BufferAttribute(a, 3)); hg.setAttribute("pB", new THREE.BufferAttribute(b, 3));
          hg.setAttribute("col", new THREE.BufferAttribute(c, 3)); hg.setAttribute("aA", new THREE.BufferAttribute(new Float32Array(m).fill(1), 1));
          const hm = new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FSM, transparent: true, depthWrite: true, depthTest: true,
            uniforms: { uT: { value: this.t }, uSize: { value: mat.uniforms.uSize.value * 1.25 }, uPx: mat.uniforms.uPx, uDim: { value: 1 } } });
          const HP = new THREE.Points(hg, hm); HP.frustumCulled = false; HP.renderOrder = 10; V.scene.add(HP);
          this.hl = { obj: HP, mat: hm }; this.hlOn = true; HP.visible = this.visible;
          mat.uniforms.uDim.value = 0.13; mat.depthWrite = false; V.dirty = true;
        },
        pos(i) { const j = i * 3, t = this.t; return [A[j] + (B[j] - A[j]) * t, A[j + 1] + (B[j + 1] - A[j + 1]) * t, A[j + 2] + (B[j + 2] - A[j + 2]) * t]; }
      };
      this.layers.push(L); return L;
    }
    lines(segs, color = 0xd9d9de, opacity = 1) {   // segs: flat [x0,y0,z0,x1,y1,z1, ...]
      const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(segs), 3));
      const m = new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
      const L = new THREE.LineSegments(g, m); this.scene.add(L); this.dirty = true;
      return { obj: L, setOpacity: a => { m.opacity = a; m.transparent = a < 1; L.visible = a > 0.01; this.dirty = true; } };
    }
    floor(lo, hi, z, n = 10) {                      // a faint grid under the cloud
      const s = []; for (let i = 0; i <= n; i++) {
        const x = lo[0] + (hi[0] - lo[0]) * i / n, y = lo[1] + (hi[1] - lo[1]) * i / n;
        s.push(x, lo[1], z, x, hi[1], z, lo[0], y, z, hi[0], y, z);
      }
      const L = this.lines(s, 0xe4e4ea); this.floors.push(L); return L;
    }
    label(pos, html, cls = "pg-label") {           // pos: [x,y,z] or () => [x,y,z]
      const d = document.createElement("div"); d.className = cls; d.innerHTML = html; this.overlay.appendChild(d);
      const lab = { el: d, pos, opacity: 1, set(h) { d.innerHTML = h; }, setOpacity(a) { this.opacity = a; d.style.opacity = a; } };
      this.labels.push(lab); this.dirty = true; return lab;
    }
    // render ---------------------------------------------------------
    _frame() {
      if (this.dirty && this.W && !this.suspended && !this.lost) {
        this._place();
        const px = this.H * this.renderer.getPixelRatio() * 0.5 * this.camera.projectionMatrix.elements[5];
        for (const L of this.layers) L.mat.uniforms.uPx.value = px;
        const fo = Math.min(1, Math.max(0, (1.30 - Math.abs(this.el)) / 0.40));
        for (const f of this.floors) { const m = f.obj.material; m.transparent = true; m.opacity = fo; f.obj.visible = fo > 0.01; }
        this.renderer.render(this.scene, this.camera);
        const e = this._vp();
        for (const lab of this.labels) {
          const p = typeof lab.pos === "function" ? lab.pos() : lab.pos, s = p && this.project(p[0], p[1], p[2], e);
          if (!s || lab.opacity < 0.01) { lab.el.style.display = "none"; continue; }
          lab.el.style.display = ""; lab.el.style.left = s[0] + "px"; lab.el.style.top = s[1] + "px";
        }
        this.dirty = false;
      }
      requestAnimationFrame(this._frame.bind(this));
    }
  }

  // ---------------------------------------------------------------- UI bits
  function seg(parent, opts, value, onChange, aria) {
    const box = document.createElement("div"); box.className = "pg-seg"; box.setAttribute("role", "group"); if (aria) box.setAttribute("aria-label", aria);
    const btns = opts.map(o => {
      const b = document.createElement("button"); b.type = "button"; b.innerHTML = o.label; b.dataset.v = o.value;
      b.setAttribute("aria-pressed", String(o.value === value));
      b.addEventListener("click", () => { if (b.getAttribute("aria-pressed") === "true") return; set(o.value); onChange(o.value); });
      box.appendChild(b); return b;
    });
    function set(v) { btns.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.v === String(v)))); }
    parent.appendChild(box);
    return { el: box, set, enable(on) { box.classList.toggle("off", !on); btns.forEach(b => b.disabled = !on); },
             enableValue(v, on) { const b = btns.find(b => b.dataset.v === String(v)); if (b) { b.disabled = !on; b.classList.toggle("off", !on); } } };
  }
  function slider(parent, o, onInput) {
    const wrap = document.createElement("label"); wrap.className = "pg-slider";
    if (o.left) { const s = document.createElement("span"); s.className = "pg-end"; s.innerHTML = o.left; wrap.appendChild(s); }
    const r = document.createElement("input"); r.type = "range"; r.min = o.min; r.max = o.max; r.step = o.step ?? "any"; r.value = o.value;
    if (o.aria) r.setAttribute("aria-label", o.aria);
    wrap.appendChild(r);
    if (o.right) { const s = document.createElement("span"); s.className = "pg-end"; s.innerHTML = o.right; wrap.appendChild(s); }
    const fill = () => { const f = (r.value - r.min) / (r.max - r.min) * 100; r.style.setProperty("--fill", f + "%"); };
    r.addEventListener("input", () => { fill(); onInput(+r.value); }); fill();
    parent.appendChild(wrap); return { el: wrap, input: r, set(v) { r.value = v; fill(); }, enable(on) { r.disabled = !on; wrap.classList.toggle("off", !on); } };
  }
  function playButton(parent, onClick) {
    const b = document.createElement("button"); b.type = "button"; b.className = "pg-play"; b.setAttribute("aria-label", "Play the transition");
    b.innerHTML = '<svg viewBox="0 0 16 16" width="12" height="12"><path d="M4 2.5v11l9-5.5z" fill="currentColor"/></svg>';
    b.addEventListener("click", onClick); parent.appendChild(b); return b;
  }
  // the progress x width key: a small register triangle colored like the points; mark(c, w) pins a cell on it
  function ericKey(parent, title = "Color", o = {}) {
    const box = document.createElement("div"); box.className = "pg-key";
    const Wd = o.w || 132, Ht = o.h || 74, dpr = Math.min(window.devicePixelRatio || 1, 2);
    box.innerHTML = `<div class="pg-key-t">${title}</div>`;
    const cv = document.createElement("canvas"); cv.width = Wd * dpr; cv.height = Ht * dpr; cv.style.width = Wd + "px"; cv.style.height = Ht + "px";
    const g = cv.getContext("2d"), img = g.createImageData(cv.width, cv.height);
    for (let y = 0; y < cv.height; y++) for (let x = 0; x < cv.width; x++) {
      const w = W1 - (W1 - W0) * y / (cv.height - 1), c = 150 * x / (cv.width - 1), k = (y * cv.width + x) * 4;
      if (c > w) { img.data[k + 3] = 0; continue; }
      const r = eric(c, w); img.data[k] = r[0] * 255; img.data[k + 1] = r[1] * 255; img.data[k + 2] = r[2] * 255; img.data[k + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    const holder = document.createElement("div"); holder.className = "pg-key-plot"; holder.appendChild(cv);
    const dot = document.createElement("div"); dot.className = "pg-key-dot"; dot.hidden = true; holder.appendChild(dot);
    box.appendChild(holder);
    box.insertAdjacentHTML("beforeend", `<div class="pg-key-ax"><span>position in line <i>c</i> →</span><span class="pg-key-w">width <i>w</i> ↑</span></div>`);
    parent.appendChild(box);
    return { el: box, mark(c, w) { if (c == null) { dot.hidden = true; return; }
      dot.style.left = (Math.min(c, 150) / 150 * Wd) + "px"; dot.style.top = ((W1 - w) / (W1 - W0) * Ht) + "px"; dot.hidden = false; } };
  }
  function viridisKey(parent, title = "Characters remaining", o = {}) {
    const box = document.createElement("div"); box.className = "pg-key";
    const ticks = o.ticks || [0, 2, 5, 15, 30, 60, 120], bw = o.w || 170, logRem = o.map || PGlogRem;
    const stops = Array.from({ length: 11 }, (_, i) => { const c = viridis(i / 10).map(v => Math.round(v * 255)); return `rgb(${c}) ${i * 10}%`; }).join(",");
    box.innerHTML = `<div class="pg-key-t">${title}</div><div class="pg-bar-wrap"><div class="pg-bar" style="width:${bw}px;background:linear-gradient(90deg,${stops})"></div>
      <div class="pg-bar-ticks" style="width:${bw}px">${ticks.map((t, i) => `<span style="left:${logRem(t) * 100}%">${(o.labels || ticks)[i]}</span>`).join("")}</div></div>`;
    const mk = document.createElement("div"); mk.className = "pg-bar-mark"; mk.hidden = true; box.querySelector(".pg-bar").appendChild(mk);
    parent.appendChild(box);
    return { el: box, mark(r) { if (r == null) { mk.hidden = true; return; } mk.style.left = (logRem(r) * 100) + "%"; mk.hidden = false; } };
  }
  // a few colored swatches with labels; mark(i) rings swatch i
  function catKey(parent, title, items) {
    const box = document.createElement("div"); box.className = "pg-key";
    box.innerHTML = `<div class="pg-key-t">${title}</div><div class="pg-cat">${items.map((it, i) =>
      `<span class="pg-cat-i" data-i="${i}"><span class="pg-cat-sw" style="background:rgb(${it.color.map(v => Math.round(v * 255))})"></span>${it.label}</span>`).join("")}</div>`;
    parent.appendChild(box);
    const els = [...box.querySelectorAll(".pg-cat-i")];
    return { el: box, mark(i) { els.forEach((e, k) => e.classList.toggle("on", k === i)); } };
  }
  function bbox(arrs) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const a of arrs) for (let i = 0; i < a.length; i += 3) for (let d = 0; d < 3; d++) { const v = a[i + d]; if (v < lo[d]) lo[d] = v; if (v > hi[d]) hi[d] = v; }
    return { lo, hi, center: lo.map((v, d) => (v + hi[d]) / 2), radius: Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2 };
  }
  // re-measure every viewer (and refit cameras that sit at home) once the page has built its controls
  function settle() { for (const V of window.__viewers || []) V._resize(); }
  const query = new URLSearchParams(location.search);
  return { u8, u16, q16, payload, eric, ericArray, viridis, logRem, tween, ease, FREEZE, Viewer, seg, slider, playButton, ericKey, viridisKey, catKey, bbox, settle, query };
})();
