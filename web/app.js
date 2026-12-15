// NeuroSync dashboard: a real cortex (FreeSurfer fsaverage), real EEG, live model output.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const $ = (id) => document.getElementById(id);
const API = (window.NEUROSYNC_API || '').replace(/\/$/, '');
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const lerp = (a, b, t) => a + (b - a) * t;

// Plain-English names for the 19 electrode sites
const FRIENDLY = {
  Fp1: 'left forehead', Fp2: 'right forehead', F7: 'left front-side', F3: 'left frontal lobe',
  Fz: 'top-front (midline)', F4: 'right frontal lobe', F8: 'right front-side',
  T7: 'left temporal lobe', C3: 'left motor area', Cz: 'top of the head', C4: 'right motor area',
  T8: 'right temporal lobe', P7: 'left back-side', P3: 'left parietal lobe', Pz: 'top-back (midline)',
  P4: 'right parietal lobe', P8: 'right back-side', O1: 'left visual area', O2: 'right visual area',
};
const nice = (ch) => FRIENDLY[ch] || ch;
const cap = (s) => s[0].toUpperCase() + s.slice(1);
function level(z) {
  if (z < 2) return ['normal', '#5d6578'];
  if (z < 5) return ['a little unusual', '#c9b06b'];
  if (z < 10) return ['unusual', '#ffb547'];
  return ['very unusual', '#ff5a6e'];
}

// ---------------------------------------------------------------- state
const st = { D: null, S: null, list: [], t: 0, playing: false, speed: 1, color: 'anomaly', lines: 'obs',
             sel: null, wi: null, live: false };
let N, E, edges;

// ---------------------------------------------------------------- three.js
const host = $('three');
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
host.appendChild(renderer.domElement);
const labelR = new CSS2DRenderer();
Object.assign(labelR.domElement.style, { position: 'absolute', inset: '0', pointerEvents: 'none' });
host.appendChild(labelR.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(34, 1, 0.01, 50);
camera.position.set(-2.55, 1.55, -2.65);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.minDistance = 1.3; controls.maxDistance = 6;
scene.add(new THREE.HemisphereLight(0xe8eeff, 0x1a1f2a, 1.1));
const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(-1, 2, -1.5); camera.add(key); scene.add(camera);

let hemis = [], vtx = null, nodeMeshes = [], labels = [], elec = [], edgeLines, centerV;
const S_MM = 0.01;

function buildBrain(brain) {
  const [cx, cy, cz] = brain.center;
  const T = (x, y, z) => new THREE.Vector3((x - cx) * S_MM, (z - cz) * S_MM, -(y - cy) * S_MM);
  centerV = new THREE.Vector3(0, 0.05, 0);
  const ec = brain.electrodes.cortex, es = brain.electrodes.scalp;
  const cortexPts = [];
  for (let i = 0; i < 19; i++) {
    cortexPts.push(T(ec[3 * i], ec[3 * i + 1], ec[3 * i + 2]));
    elec.push(cortexPts[i].clone().lerp(T(es[3 * i], es[3 * i + 1], es[3 * i + 2]), 0.45));
  }
  // cortex meshes + per-vertex weights to the 3 nearest electrodes
  const sig2 = 2 * 0.24 * 0.24;
  vtx = [];
  for (const h of ['left', 'right']) {
    const H = brain.hemis[h], nv = H.v.length / 3;
    const pos = new Float32Array(nv * 3), col = new Float32Array(nv * 3), base = new Float32Array(nv * 3);
    const idx = new Uint8Array(nv * 3), w = new Float32Array(nv * 3);
    const gyr = new THREE.Color('#c3cad6'), sul = new THREE.Color('#4d5566'), c = new THREE.Color();
    for (let i = 0; i < nv; i++) {
      const p = T(H.v[3 * i], H.v[3 * i + 1], H.v[3 * i + 2]);
      pos.set([p.x, p.y, p.z], 3 * i);
      c.copy(gyr).lerp(sul, clamp((H.sulc[i] + 0.6) / 1.8, 0, 1));
      base.set([c.r, c.g, c.b], 3 * i); col.set([c.r, c.g, c.b], 3 * i);
      const d = cortexPts.map((q, k) => [p.distanceToSquared(q), k]).sort((a, b) => a[0] - b[0]).slice(0, 3);
      d.forEach(([dd, k], j) => { idx[3 * i + j] = k; w[3 * i + j] = Math.exp(-dd / sig2); });
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    g.setIndex(H.f);
    g.computeVertexNormals();
    const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0.02 }));
    scene.add(mesh); hemis.push(mesh);
    vtx.push({ g, base, idx, w, nv });
  }
  // electrodes
  const sg = new THREE.SphereGeometry(0.026, 20, 14);
  brain.electrodes.names.forEach((ch, i) => {
    const m = new THREE.Mesh(sg, new THREE.MeshStandardMaterial({ color: 0x5cc8ff, emissive: 0x0, roughness: 0.4 }));
    m.position.copy(elec[i]); m.userData.i = i; scene.add(m); nodeMeshes.push(m);
    const div = document.createElement('div'); div.className = 'ch-label'; div.textContent = ch;
    const lab = new CSS2DObject(div); lab.position.copy(elec[i]); lab.visible = false; scene.add(lab); labels.push(lab);
  });
  // connection arcs
  const SEG = 18, lp = new Float32Array(E * SEG * 6), lc = new Float32Array(E * SEG * 6);
  edges.forEach(([a, b], e) => {
    const p0 = elec[a], p1 = elec[b], mid = p0.clone().add(p1).multiplyScalar(0.5);
    const ctrl = centerV.clone().add(mid.clone().sub(centerV).multiplyScalar(1 + 0.35 * p0.distanceTo(p1)));
    const pts = new THREE.QuadraticBezierCurve3(p0, ctrl, p1).getPoints(SEG);
    for (let s = 0; s < SEG; s++) lp.set([pts[s].x, pts[s].y, pts[s].z, pts[s + 1].x, pts[s + 1].y, pts[s + 1].z], (e * SEG + s) * 6);
  });
  const lg = new THREE.BufferGeometry();
  lg.setAttribute('position', new THREE.BufferAttribute(lp, 3));
  lg.setAttribute('color', new THREE.BufferAttribute(lc, 3));
  edgeLines = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
  edgeLines.userData.SEG = SEG;
  scene.add(edgeLines);
}

// ---------------------------------------------------------------- frame data
const cur = { A: new Float32Array(171), node: new Float32Array(19) };
function idxAt(t) { const W = st.S.times.length; const i = Math.floor(t); return [i, Math.min(i + 1, W - 1), t - i]; }
function edgeFrame(t, mode, out) {
  const S = st.S, [i, j, f] = idxAt(t);
  for (let e = 0; e < E; e++) {
    if (mode === 'div') out[e] = lerp(Math.abs(S.A_obs[i][e] - S.A_twin[i][e]), Math.abs(S.A_obs[j][e] - S.A_twin[j][e]), f);
    else { const src = mode === 'twin' ? S.A_twin : S.A_obs; out[e] = lerp(src[i][e], src[j][e], f); }
  }
  return out;
}
function nodeFrame(t, out) {
  const S = st.S, [i, j, f] = idxAt(t);
  for (let n = 0; n < N; n++) out[n] = st.color === 'anomaly' ? lerp(S.node_z[i][n], S.node_z[j][n], f)
    : lerp(S.bands[i][n][+st.color], S.bands[j][n][+st.color], f);
  return out;
}

const WARM = [new THREE.Color('#ffb547'), new THREE.Color('#ff5a6e')], COOL = new THREE.Color('#3d8bff');
const tc = new THREE.Color(), tc2 = new THREE.Color();
// value in [-1, 1]: positive = warm, negative = cool
function heat(v, out) {
  if (v >= 0) return out.copy(WARM[0]).lerp(WARM[1], clamp(v * 1.4 - 0.4, 0, 1));
  return out.copy(COOL);
}
function nodeValue(n, z) {
  if (st.wi) return clamp(st.wi.delta_strength[n] / st.wi.dsMax, -1, 1);
  if (st.color === 'anomaly') return clamp((z - 1.5) / 9, 0, 1);
  return clamp(z / 3, -1, 1);
}

function updateScene() {
  const z = nodeFrame(st.t, cur.node), val = new Float32Array(N);
  for (let n = 0; n < N; n++) val[n] = nodeValue(n, z[n]);
  // cortex colours
  for (const H of vtx) {
    const col = H.g.attributes.color.array;
    for (let i = 0; i < H.nv; i++) {
      let s = 0, ws = 0;
      for (let j = 0; j < 3; j++) { const w = H.w[3 * i + j]; s += w * val[H.idx[3 * i + j]]; ws += w; }
      const v = s / (ws + 0.25);
      const k = clamp(Math.abs(v) * 1.3, 0, 0.92) * (st.wi ? 0.55 : 1);
      heat(v, tc);
      col[3 * i] = lerp(H.base[3 * i], tc.r, k); col[3 * i + 1] = lerp(H.base[3 * i + 1], tc.g, k); col[3 * i + 2] = lerp(H.base[3 * i + 2], tc.b, k);
    }
    H.g.attributes.color.needsUpdate = true;
  }
  // electrodes
  for (let n = 0; n < N; n++) {
    const m = nodeMeshes[n], v = val[n];
    if (st.wi && n === st.wi.node) m.material.color.set(st.wi.kind === 'lesion' ? '#444b5a' : '#ffffff');
    else if (Math.abs(v) < 0.08) m.material.color.set('#5cc8ff');
    else m.material.color.copy(heat(v, tc));
    m.scale.setScalar(1 + Math.abs(v) * 0.8 + (n === st.sel ? 0.5 : 0));
  }
  // lines
  const col = edgeLines.geometry.attributes.color, SEG = edgeLines.userData.SEG;
  let w, show = st.lines !== 'none';
  let wiCut = 0;
  if (st.wi) {
    w = cur.A; for (let e = 0; e < E; e++) w[e] = st.wi.A_cf[e] - st.wi.A_f[e]; show = true;
    const mags = []; for (let e = 0; e < E; e++) if (edges[e][0] !== st.wi.node && edges[e][1] !== st.wi.node) mags.push(Math.abs(w[e]));
    mags.sort((a, b) => b - a); wiCut = mags[Math.min(19, mags.length - 1)];
  }
  else w = edgeFrame(st.t, st.lines === 'none' ? 'obs' : st.lines, cur.A);
  const sorted = Float32Array.from(w).sort(), q = sorted[Math.floor(0.82 * E)], mx = sorted[E - 1];
  const base = st.lines === 'twin' ? new THREE.Color('#a78bfa') : st.lines === 'div' ? new THREE.Color('#ffb547') : new THREE.Color('#5cc8ff');
  for (let e = 0; e < E; e++) {
    let inten = 0;
    if (show && st.wi) {
      const touches = edges[e][0] === st.wi.node || edges[e][1] === st.wi.node;
      inten = touches ? 0.12 : Math.abs(w[e]) >= wiCut ? 0.35 + 0.65 * clamp(Math.abs(w[e]) / st.wi.deMax, 0, 1) : 0;
      tc2.set(w[e] >= 0 ? '#3fdc9c' : '#ff6f91');
    } else if (show && w[e] >= q) { inten = 0.3 + 0.7 * clamp((w[e] - q) / (mx - q + 1e-6), 0, 1); tc2.copy(base); }
    if (st.sel !== null && !st.wi && edges[e][0] !== st.sel && edges[e][1] !== st.sel) inten *= 0.2;
    for (let s = 0; s < SEG; s++) {
      const k = inten * (0.4 + 0.6 * Math.sin(Math.PI * (s + 0.5) / SEG)), o = (e * SEG + s) * 6;
      col.array[o] = col.array[o + 3] = tc2.r * k; col.array[o + 1] = col.array[o + 4] = tc2.g * k; col.array[o + 2] = col.array[o + 5] = tc2.b * k;
    }
  }
  col.needsUpdate = true;
}

// ---------------------------------------------------------------- side panels & status
function updateStatus() {
  const S = st.S, D = st.D, i = Math.min(Math.round(st.t), S.times.length - 1), t = S.times[i];
  $('clock').textContent = t.toFixed(1);
  const box = $('status');
  const z = S.node_z[i], top = [...z.keys()].sort((a, b) => z[b] - z[a]);
  const test = S.label[i] > 0.5 ? ' A test seizure was inserted at this moment.' : '';
  if (st.wi) { renderRegions(z, top); return; }
  if (t < D.meta.calib_sec) {
    box.className = 'status calib';
    $('headline').textContent = "Learning this person's normal brain activity…";
    $('subline').textContent = `The first ${D.meta.calib_sec} s are used as this person's own baseline.`;
  } else if (S.score[i] > S.threshold) {
    box.className = 'status alert';
    const ch = D.meta.channels[top[0]];
    const n = top.filter((k) => z[k] > 5).length;
    $('headline').textContent = `Unusual activity: strongest in the ${nice(ch)} (${ch})`;
    $('subline').textContent = `${n} region${n === 1 ? '' : 's'} clearly outside this person's normal pattern.${test}`;
  } else {
    box.className = 'status';
    $('headline').textContent = 'Normal: the brain is behaving as the AI twin expected';
    $('subline').textContent = test ? test.trim() + ' (Not flagged yet.)' : 'The twin\'s prediction matches the real recording.';
  }
  renderRegions(z, top);
}

function renderRegions(z, top) {
  const D = st.D;
  const order = top.slice(0, 5);
  if (st.sel !== null && !order.includes(st.sel)) order[4] = st.sel;
  $('regions').innerHTML = order.map((n) => {
    const [lv, c] = level(z[n]), ch = D.meta.channels[n];
    return `<div class="reg ${n === st.sel ? 'sel' : ''}" data-n="${n}"><span class="name">${cap(nice(ch))}<small>${ch}</small></span>
      <span class="lvl" style="color:${c}">${lv}</span><div class="meter"><i style="width:${clamp(z[n] / 12, 0.03, 1) * 100}%;background:${c}"></i></div></div>`;
  }).join('');
}

function showFacts() {
  const S = st.S, R = S.report, f = [];
  if (R.source === 'physionet-eegbci') f.push(['ok', `Real EEG · PhysioNet person ${R.subject}`]);
  else if (R.source === 'upload') f.push(['ok', `Your file: ${R.filename || 'upload'}`]);
  else f.push(['warn', 'Synthetic EEG (offline mode)']);
  f.push(['', `${Math.round(R.seconds)} s · 19 electrodes`]);
  f.push(R.seen_in_training ? ['warn', 'This person was used to train the AI'] : ['ok', 'Never seen by the AI during training']);
  f.push(['', `Eye-blink cleanup: ${R.ica_excluded.length} component${R.ica_excluded.length === 1 ? '' : 's'} removed`]);
  if (R.interpolated && R.interpolated.length) f.push(['warn', `Rebuilt missing channels: ${R.interpolated.join(', ')}`]);
  f.push(R.seizures.length ? ['warn', `${R.seizures.length} test seizures inserted`] : ['', 'No test seizures inserted']);
  if (R.processing_sec) f.push(['', `Signal processing ${R.processing_sec} s · AI ${R.model_sec} s`]);
  $('facts').innerHTML = f.map(([c, t]) => `<span class="fact ${c}">${t}</span>`).join('');
}

function showEvents() {
  const S = st.S, D = st.D, sz = S.report.seizures;
  const overlaps = (e, s) => e.start <= s.onset + s.duration && e.end >= s.onset;
  const found = sz.filter((s) => S.events.some((e) => overlaps(e, s)));
  let html = '';
  if (sz.length) {
    const extra = S.events.filter((e) => !sz.some((s) => overlaps(e, s))).length;
    html += `<p class="note">Caught <b style="color:var(--text)">${found.length} of ${sz.length}</b> inserted test seizures${extra ? `, plus ${extra} other alert${extra > 1 ? 's' : ''}` : ''}.</p>`;
  } else html += `<p class="note">${S.events.length ? `${S.events.length} stretch${S.events.length > 1 ? 'es' : ''} of unusual activity.` : 'No unusual activity found after the baseline minute.'}</p>`;
  html += S.events.map((e, k) => {
    const s = sz.find((s) => overlaps(e, s));
    const verdict = !sz.length ? '' : s
      ? `<span class="v ok">✓ matches a test seizure inserted in ${s.focus.join(' + ')}${s.focus.includes(e.top_names[0]) || e.top_names.slice(0, 3).some((c) => s.focus.includes(c)) ? ', and the AI found the right region' : ''}</span>`
      : '<span class="v fa">no test seizure here: a false alarm or natural activity</span>';
    return `<div class="ev" data-t="${e.start}"><b>${Math.round(e.start)}–${Math.round(e.end)} s</b><span>Strongest in the ${nice(e.top_names[0])} (${e.top_names[0]})</span>${verdict}</div>`;
  }).join('');
  const missed = sz.filter((s) => !found.includes(s));
  html += missed.map((s) => `<div class="ev" data-t="${s.onset}"><b>${s.onset} s</b><span class="v fa">Missed: test seizure in ${s.focus.join(' + ')}</span></div>`).join('');
  $('events').innerHTML = html;
  // what-if time choices
  const opts = st.live ? [['now', 'the current moment']] : [];
  if (!st.live && S.counterfactuals) S.counterfactuals.forEach((a, k) => opts.push([`a${k}`, `${Math.round(a.time)} s (${k ? 'during a seizure' : 'calm'})`]));
  if (st.live) S.events.slice(0, 4).forEach((e) => opts.push([`t${e.start + 2}`, `${Math.round(e.start + 2)} s (unusual event)`]));
  $('wiWhen').innerHTML = opts.map(([v, l]) => `<option value="${v}">${l}</option>`).join('') || '<option value="">(start the server for live predictions)</option>';
  $('wiRun').disabled = !opts.length;
}

function legend() {
  const isA = st.color === 'anomaly';
  $('legend').innerHTML = st.wi
    ? '<span>Predicted change in how strongly regions work together:</span><i class="bar" style="background:linear-gradient(90deg,#ff6f91,#2a3140,#3fdc9c)"></i><span>weaker · stronger</span>'
    : isA ? '<span>Normal</span><i class="bar" style="background:linear-gradient(90deg,#c3cad6,#ffb547,#ff5a6e)"></i><span>Very unusual (compared with this person\'s own normal)</span>'
      : '<span>Lower than usual</span><i class="bar" style="background:linear-gradient(90deg,#3d8bff,#c3cad6,#ffb547)"></i><span>Higher than usual</span>';
}

// ---------------------------------------------------------------- canvases
function fitCanvas(c) {
  const r = c.getBoundingClientRect(), dpr = Math.min(devicePixelRatio, 2);
  if (c.width !== Math.round(r.width * dpr) || c.height !== Math.round(r.height * dpr)) { c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr); }
  const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); return [g, r.width, r.height];
}
function drawTimeline() {
  const [g, w, h] = fitCanvas($('timeline')), S = st.S, W = S.times.length, M = st.D.meta;
  g.clearRect(0, 0, w, h);
  const x = (i) => (i / (W - 1)) * w, top = 4, bot = h - 14;
  const mx = Math.max(S.threshold * 2.5, ...S.score.slice(M.calib_sec / M.step_sec)) * 1.05;
  const y = (v) => bot - (clamp(v, 0, mx) / mx) * (bot - top);
  g.fillStyle = '#ff5a6e2a'; for (let i = 0; i < W; i++) if (S.label[i] > 0.5) g.fillRect(x(i), top, w / W + 0.7, bot - top);
  const cw = x(M.calib_sec / M.step_sec); g.fillStyle = '#ffffff08'; g.fillRect(0, top, cw, bot - top);
  g.font = '10px Inter'; g.fillStyle = '#5d6578'; g.fillText('learning baseline', 4, 14);
  g.strokeStyle = '#ffffff55'; g.setLineDash([3, 4]); g.beginPath(); g.moveTo(cw, y(S.threshold)); g.lineTo(w, y(S.threshold)); g.stroke(); g.setLineDash([]);
  g.strokeStyle = '#ffb547'; g.lineWidth = 1.5; g.beginPath();
  S.score.forEach((v, i) => (i ? g.lineTo(x(i), y(v)) : g.moveTo(x(i), y(v)))); g.stroke();
  g.fillStyle = '#5d6578'; for (let s = 0; s <= S.times[W - 1]; s += 30) g.fillText(s + ' s', x((s - M.win_sec / 2) / M.step_sec) + 2, h - 2);
  g.strokeStyle = '#fff'; g.lineWidth = 1; g.beginPath(); g.moveTo(x(st.t), 0); g.lineTo(x(st.t), bot); g.stroke();
}
function drawEEG() {
  const [g, w, h] = fitCanvas($('eeg')), S = st.S, M = st.D.meta;
  g.clearRect(0, 0, w, h);
  const fs = S.eeg.fs, data = S.eeg.data, span = 8;
  const tNow = S.times[0] + st.t * M.step_sec + M.win_sec / 2;
  const s1 = Math.floor(tNow * fs), s0 = Math.max(0, s1 - span * fs), left = 34, lh = h / N;
  const i = Math.min(Math.round(st.t), S.times.length - 1), z = S.node_z[i];
  g.font = '9.5px JetBrains Mono';
  for (let n = 0; n < N; n++) {
    const yc = lh * (n + 0.5), hot = z[n] > 5 && !st.wi;
    g.fillStyle = hot ? '#ffb547' : '#5d6578'; g.fillText(M.channels[n], 2, yc + 3);
    g.strokeStyle = hot ? '#ffb547' : '#5cc8ff80'; g.lineWidth = hot ? 1.1 : 0.7; g.beginPath();
    const row = data[n];
    for (let s = s0; s < s1 && s < row.length; s++) {
      const xx = left + ((s - s0) / (span * fs)) * (w - left), yy = yc - clamp(row[s] / 60, -1.5, 1.5) * lh * 0.5;
      s === s0 ? g.moveTo(xx, yy) : g.lineTo(xx, yy);
    }
    g.stroke();
  }
}

// ---------------------------------------------------------------- what-if
async function runWhatIf() {
  const node = +$('wiNode').value, kind = $('wiKind').value, when = $('wiWhen').value, S = st.S, M = st.D.meta;
  let r;
  $('wiRun').disabled = true; $('wiResult').innerHTML = '<p class="note">The twin is simulating the next 8 seconds…</p>';
  try {
    if (when.startsWith('a')) {
      const a = S.counterfactuals[+when.slice(1)]; r = { ...a[kind][node], time: a.time };
    } else {
      const time = when === 'now' ? S.times[Math.round(st.t)] : +when.slice(1);
      const res = await fetch(API + '/api/counterfactual', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: S.id, time, node, kind }) });
      if (!res.ok) throw new Error((await res.json()).detail);
      r = await res.json();
    }
  } catch (e) { $('wiResult').innerHTML = `<p class="note" style="color:var(--red)">${e.message}</p>`; $('wiRun').disabled = false; return; }
  $('wiRun').disabled = false;
  st.t = clamp((r.time - M.win_sec / 2) / M.step_sec, 0, S.times.length - 1);
  const others = r.delta_strength.map((v, n) => [v, n]).filter(([, n]) => n !== node);
  const de = r.A_cf.map((v, e) => (edges[e][0] === node || edges[e][1] === node) ? 0 : Math.abs(v - r.A_f[e]));
  st.wi = { ...r, node, kind, dsMax: Math.max(...others.map(([v]) => Math.abs(v)), 1e-9), deMax: Math.max(...de, 1e-9) };
  st.playing = false; $('play').textContent = '▶';
  const ch = M.channels[node], act = kind === 'lesion' ? 'Switching off' : 'Stimulating';
  const dEff = (r.eff_cf.at(-1) - r.eff_f.at(-1)) / r.eff_f.at(-1) * 100;
  const dClu = (r.clu_cf.at(-1) - r.clu_f.at(-1)) / (r.clu_f.at(-1) + 1e-9) * 100;
  const pct = (v) => `<span class="${v >= 0 ? 'pos' : 'neg'}">${v >= 0 ? '+' : ''}${v.toFixed(1)}%</span>`;
  const top = others.sort((a, b) => Math.abs(b[0]) - Math.abs(a[0])).slice(0, 3);
  const small = st.wi.dsMax < 0.002;
  $('wiResult').innerHTML = `<div class="big">${act} the ${nice(ch)} (${ch}) at ${r.time.toFixed(0)} s</div>
    <p>Whole-brain communication would become <b>${dEff < 0 ? 'less' : 'more'} efficient</b> (${pct(dEff)}), and local teamwork between neighbouring regions would change by ${pct(dClu)}.</p>
    <p class="note" style="margin-top:6px">Knock-on effects on other regions:</p>
    <ul>${top.map(([v, n]) => `<li>${cap(nice(M.channels[n]))}: ${v >= 0 ? 'slightly more' : 'slightly less'} connected</li>`).join('')}</ul>
    ${small ? '<p class="note" style="margin-top:6px">These knock-on changes are small: the twin predicts this brain network is fairly robust to a change in one region.</p>' : ''}`;
  $('whatifBanner').classList.remove('hidden'); $('legend').classList.add('hidden');
  $('whatifText').innerHTML = `Showing the twin's <b>prediction</b>: ${act.toLowerCase()} the ${nice(ch)}. The 20 most-affected connections: green = stronger, pink = weaker.`;
  $('headline').textContent = `What-if simulation: ${act.toLowerCase()} the ${nice(ch)}`;
  $('subline').textContent = 'This is a prediction from the digital twin, not a measurement.';
  $('status').className = 'status';
  legend();
}
function exitWhatIf() { st.wi = null; $('whatifBanner').classList.add('hidden'); $('legend').classList.remove('hidden'); legend(); }

// ---------------------------------------------------------------- loading other recordings (live)
async function analyse(kind) {
  const P = $('progress'); P.className = 'progress'; const t0 = performance.now();
  const msg = kind === 'pn' ? `Downloading PhysioNet person ${$('pnId').value}, cleaning the signal, building brain graphs, running the AI`
    : `Uploading ${$('file').files[0].name}, cleaning the signal, building brain graphs, running the AI`;
  const tick = setInterval(() => { P.textContent = `${msg}… ${((performance.now() - t0) / 1000).toFixed(0)} s`; }, 250);
  $('pnGo').disabled = true;
  try {
    let res;
    if (kind === 'pn') res = await fetch(API + '/api/analyze', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ subject: +$('pnId').value, seizures: $('addSz').checked }) });
    else { const fd = new FormData(); fd.append('file', $('file').files[0]); fd.append('seizures', $('addSz').checked); res = await fetch(API + '/api/upload', { method: 'POST', body: fd }); }
    const body = await res.json();
    if (!res.ok) throw new Error(body.detail || res.statusText);
    st.list = st.list.filter((s) => s.id !== body.id); st.list.push(body);
    fillSubjects(); $('subject').value = body.id; selectSubject(body.id);
    P.textContent = `Done in ${((performance.now() - t0) / 1000).toFixed(1)} s.`;
  } catch (e) { P.className = 'progress err'; P.textContent = e.message; }
  clearInterval(tick); $('pnGo').disabled = false; $('file').value = '';
}

// ---------------------------------------------------------------- modals
function openModal(html) { $('modalBody').innerHTML = html; $('modal').classList.remove('hidden'); }
function howItWorks() {
  openModal(`<h2>How NeuroSync works</h2><p>A "digital twin" is a computer model of one specific thing that behaves like the real one. NeuroSync builds one of a person's brain network from an ordinary EEG recording.</p>
  <div class="steps">
   <div class="step"><span class="n">STEP 1</span><b>Record brain waves</b><p>19 electrodes on the scalp measure tiny voltages from the brain, 160 times a second.</p><div class="tech">MNE-Python: notch + band-pass filter, re-referencing, ICA removes eye blinks.</div></div>
   <div class="step"><span class="n">STEP 2</span><b>Turn them into a network</b><p>Every half-second we measure how strongly each pair of regions is "in sync". That gives a map of the brain as a network.</p><div class="tech">Phase-locking value in 4 frequency bands + 8 features per region.</div></div>
   <div class="step"><span class="n">STEP 3</span><b>The AI learns what comes next</b><p>Trained on 8 real people, the AI learns how brain networks usually evolve, then predicts the next moment for a new person.</p><div class="tech">Graph neural network + Transformer + Neural ODE (continuous time), contrastive pre-training.</div></div>
   <div class="step"><span class="n">STEP 4</span><b>Spot and explain the unusual</b><p>When the real brain differs from the twin's prediction and from the person's own first minute, the regions responsible light up.</p><div class="tech">Per-region z-scores vs personal baseline; what-if simulations run through the learned dynamics.</div></div>
  </div>
  <h4>Is the data real?</h4><p>Yes. The recordings are real EEG from the public <a style="color:var(--blue)" href="https://physionet.org/content/eegmmidb/1.0.0/" target="_blank">PhysioNet EEG Motor Movement/Imagery dataset</a> (109 volunteers), downloaded and processed live. The brain surface is the standard FreeSurfer "fsaverage" brain. Real seizure recordings with exact labels are hard to get, so to <i>test</i> the AI we can insert artificial seizure-like patterns at known times and places, then check whether the AI finds them. You can turn this off, or upload your own EEG file.</p>
  <p class="note">Research prototype: not a medical device.</p>`);
}
function accuracy() {
  const M = st.D.metrics, fp = M.forecast_pretrained, fs = M.forecast_scratch;
  const au = Object.entries(M.anomaly).map(([k, v]) => v.neurosync_fused.auroc);
  const imp = (1 - fp.feat_mse / fp.persist_feat_mse) * 100;
  const names = { neurosync_fused: 'NeuroSync', neurosync_twin_only: 'Twin surprise only', bandpower_baseline: 'Simple brain-wave-power check', connectivity_baseline: 'Simple connection check' };
  const meth = Object.keys(Object.values(M.anomaly)[0]);
  const row = (vals) => { const b = Math.max(...vals); return vals.map((v) => `<td class="n ${v === b ? 'best' : ''}">${v.toFixed(3)}</td>`).join(''); };
  openModal(`<h2>How accurate is it?</h2><p>Tested on 2 people the AI had <b>never seen</b> during training, with test seizures inserted at known times and places.</p>
  <div class="kpis">
    <div class="kpi"><div class="v">${Math.round(M.localisation_top3_acc * M.localisation.length)} / ${M.localisation.length}</div><p>test seizures where the AI pointed to the right brain region (in its top 3)</p></div>
    <div class="kpi"><div class="v">${au.map((a) => a.toFixed(2)).join(' · ')}</div><p>detection score per person (AUROC: 1.0 = perfect, 0.5 = guessing)</p></div>
    <div class="kpi"><div class="v">${imp.toFixed(0)}%</div><p>more accurate predictions of the next brain state than assuming "nothing changes"</p></div>
  </div>
  <h4>Honest limitations</h4>
  <p>• The test seizures are artificial, inserted into real recordings. The next step is real seizure datasets (CHB-MIT, TUH).</p>
  <p>• A simple "connection strength" check is about as good at <i>detecting</i> seizures. NeuroSync's added value is <i>locating</i> them and the what-if simulations.</p>
  <p>• Pre-training on more people did not help at this small scale (8 training people): ${fs ? `forecast error ${fs.feat_mse.toFixed(3)} without vs ${fp.feat_mse.toFixed(3)} with` : ''}.</p>
  <p>• The AI raises some extra alerts where no test seizure was inserted. Some may be natural activity such as movement or eye artifacts.</p>
  <details class="tech"><summary>Technical details</summary>
   <h4>Detection AUROC per held-out person</h4>
   <table><tr><th></th>${meth.map((m) => `<th>${names[m]}</th>`).join('')}</tr>${Object.entries(M.anomaly).map(([k, v]) => `<tr><td>${k}</td>${row(meth.map((m) => v[m].auroc))}</tr>`).join('')}</table>
   <h4>Detection vs seizure strength (mean AUROC)</h4>
   <table><tr><th>Strength</th>${meth.map((m) => `<th>${names[m]}</th>`).join('')}</tr>${Object.entries(M.amplitude_sweep).map(([a, v]) => `<tr><td>×${a}</td>${row(meth.map((m) => v[m]))}</tr>`).join('')}</table>
   <h4>Forecast error on unseen people (lower is better)</h4>
   <table><tr><th></th><th>Region features</th><th>Connections</th></tr>
    <tr><td>"Nothing changes" baseline</td><td class="n">${fp.persist_feat_mse.toFixed(3)}</td><td class="n">${fp.persist_edge_mse.toFixed(4)}</td></tr>
    <tr><td>NeuroSync (deployed, pre-trained)</td><td class="n">${fp.feat_mse.toFixed(3)}</td><td class="n">${fp.edge_mse.toFixed(4)}</td></tr>
    ${fs ? `<tr><td>NeuroSync without pre-training</td><td class="n best">${fs.feat_mse.toFixed(3)}</td><td class="n best">${fs.edge_mse.toFixed(4)}</td></tr>` : ''}</table>
   <p class="note">${M.n_params.toLocaleString()} parameters · CPU-only · trained on PhysioNet people ${M.train_subjects.join(', ')} · tested on ${M.test_subjects.join(', ')}</p>
  </details>`);
}

// ---------------------------------------------------------------- wiring
function fillSubjects() {
  $('subject').innerHTML = st.list.map((s) => {
    const R = s.report, who = R.source === 'upload' ? `Uploaded: ${R.filename || s.id}` : `PhysioNet person ${R.subject}`;
    return `<option value="${s.id}">${who}${R.seizures.length ? ' · with test seizures' : ''}</option>`;
  }).join('');
}
function selectSubject(id) {
  st.S = st.list.find((s) => s.id === id); exitWhatIf(); st.sel = null;
  const first = st.S.events[0] || (st.S.report.seizures[0] && { start: st.S.report.seizures[0].onset });
  st.t = first ? clamp((first.start - 6) / st.D.meta.step_sec, 0, st.S.times.length - 1) : 0;
  showFacts(); showEvents(); $('wiResult').innerHTML = '';
}
function setSel(n) { st.sel = st.sel === n ? null : n; if (st.sel !== null) $('wiNode').value = st.sel; }

function wire() {
  const M = st.D.meta;
  fillSubjects();
  $('subject').onchange = (e) => selectSubject(e.target.value);
  $('wiNode').innerHTML = M.channels.map((c, i) => `<option value="${i}">${nice(c)} (${c})</option>`).join('');
  $('wiNode').value = 7;
  $('colorBy').onchange = (e) => { st.color = e.target.value; exitWhatIf(); legend(); };
  $('lines').onchange = (e) => { st.lines = e.target.value; exitWhatIf(); };
  $('labels').onchange = (e) => labels.forEach((l) => (l.visible = e.target.checked));
  $('speed').onclick = (e) => { const b = e.target.closest('button'); if (!b) return; [...$('speed').children].forEach((x) => x.classList.toggle('on', x === b)); st.speed = +b.dataset.s; };
  const toggle = () => { st.playing = !st.playing; $('play').textContent = st.playing ? '❚❚' : '▶'; if (st.playing) exitWhatIf(); };
  $('play').onclick = toggle;
  addEventListener('keydown', (e) => { if (e.code === 'Space' && !['SELECT', 'INPUT'].includes(e.target.tagName)) { e.preventDefault(); toggle(); } });
  $('timeline').onclick = (e) => { const r = e.target.getBoundingClientRect(); st.t = ((e.clientX - r.left) / r.width) * (st.S.times.length - 1); exitWhatIf(); };
  $('events').onclick = (e) => { const d = e.target.closest('.ev'); if (!d) return; st.t = clamp((+d.dataset.t - M.win_sec / 2) / M.step_sec, 0, st.S.times.length - 1); exitWhatIf(); };
  $('regions').onclick = (e) => { const r = e.target.closest('.reg'); if (r) setSel(+r.dataset.n); };
  $('wiRun').onclick = runWhatIf; $('whatifExit').onclick = exitWhatIf;
  $('pnGo').onclick = () => analyse('pn');
  $('file').onchange = () => $('file').files.length && analyse('file');
  $('openHow').onclick = howItWorks; $('openAcc').onclick = accuracy;
  $('closeModal').onclick = () => $('modal').classList.add('hidden');
  $('modal').onclick = (e) => { if (e.target.id === 'modal') $('modal').classList.add('hidden'); };
  const ray = new THREE.Raycaster(), mouse = new THREE.Vector2(); let down;
  renderer.domElement.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
    const r = renderer.domElement.getBoundingClientRect();
    mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const hit = ray.intersectObjects(nodeMeshes, false)[0]; if (hit) setSel(hit.object.userData.i);
  });
}
function resize() {
  const r = host.getBoundingClientRect();
  renderer.setSize(r.width, r.height); labelR.setSize(r.width, r.height);
  camera.aspect = r.width / r.height; camera.updateProjectionMatrix();
}

let last = performance.now(), tick = 0;
function loop(now) {
  const dt = Math.min(0.05, (now - last) / 1000); last = now;
  if (st.playing) { st.t += dt * st.speed / st.D.meta.step_sec; if (st.t >= st.S.times.length - 1) st.t = 0; }
  if ((tick += dt) > 0.06) { tick = 0; updateScene(); updateStatus(); drawTimeline(); drawEEG(); }
  controls.update(); renderer.render(scene, camera); labelR.render(scene, camera);
  requestAnimationFrame(loop);
}

async function main() {
  const [D, brain] = await Promise.all([fetch('data/session.json').then((r) => r.json()), fetch('data/brain.json').then((r) => r.json())]);
  st.D = D; st.list = D.subjects; N = D.meta.channels.length; edges = D.meta.edges; E = edges.length;
  try { const h = await fetch(API + '/api/health'); st.live = h.ok && (await h.json()).ok === true; } catch { st.live = false; }
  document.body.classList.toggle('live', st.live);
  buildBrain(brain); wire(); selectSubject(st.list[0].id); legend(); resize();
  addEventListener('resize', resize);
  $('loading').remove();
  requestAnimationFrame(loop);
}
main().catch((e) => { $('loading').innerHTML = `<p style="color:#ff5a6e">Could not load data: run <code>python -m neurosync.pipeline</code> first.<br>${e}</p>`; });
