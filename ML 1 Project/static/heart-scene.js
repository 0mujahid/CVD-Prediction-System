// Three.js scene: an anatomical human heart (CC0 model from NIH 3D, entry
// 3DPX-022787) that is part wet tissue, part holographic scan. Scroll progress
// (0–1) drives a continuous five-shot camera path.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { Reflector } from 'three/addons/objects/Reflector.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';

const clamp01 = (v) => Math.min(1, Math.max(0, v));
const smooth = (t) => t * t * t * (t * (t * 6 - 15) + 10);
const FLOOR_Y = -1.45;
const HEART_HEIGHT = 3.15;
const HEART_Y = 0.62;
const MODEL_YAW = -Math.PI / 2;

// ---------------------------------------------------------------- shots ----
// One key per chapter. Camera and target follow smooth splines through the
// keys; the other values ease between neighbouring chapters.
const SHOTS = {
  cam: [[0.3, 1.0, 11.2], [4.4, 1.9, 8.2], [-5.8, 2.5, 7.9], [3.4, 0.55, 9.4], [-0.8, 1.2, 10.4]],
  look: [[0, 0.6, 0], [0, 0.72, 0], [0, 0.62, 0], [0, 0.78, 0], [0, 0.6, 0]],
  split: [2.4, 0.0, -2.4, 2.4, 0.12],
  chambers: [0, 0.15, 0.85, 0.05, 0.1],
  flow: [0.2, 0.2, 0.35, 1, 0.5],
  spin: [-0.2, 0.25, 0.6, -0.3, -0.15],
  bloom: [0.45, 0.55, 0.5, 0.5, 0.5],
};

function ease(keys, u) {
  const i = Math.min(keys.length - 2, Math.max(0, Math.floor(u)));
  const t = smooth(clamp01((u - i - 0.06) / 0.88));
  return keys[i] + (keys[i + 1] - keys[i]) * t;
}

function spline(keys) {
  return new THREE.CatmullRomCurve3(keys.map((k) => new THREE.Vector3(...k)), false, 'centripetal', 0.5);
}

// ----------------------------------------------------------- materials ----
const HOLO_VERT = /* glsl */`
  #include <clipping_planes_pars_vertex>
  varying vec3 vN; varying vec3 vV; varying vec3 vObj;
  void main() {
    vObj = position;
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    vN = normalize(normalMatrix * normal);
    vV = normalize(-mvPosition.xyz);
    gl_Position = projectionMatrix * mvPosition;
    #include <clipping_planes_vertex>
  }`;

// Fresnel shell with contour lines, meridians and a rising scan band.
function hologramMaterial(color, planes, { rings = 70, meridians = 40, lines = 1 } = {}) {
  return new THREE.ShaderMaterial({
    uniforms: {
      color: { value: new THREE.Color(color) }, opacity: { value: 1 }, time: { value: 0 },
      rings: { value: rings }, meridians: { value: meridians }, lineAmount: { value: lines },
    },
    vertexShader: HOLO_VERT,
    fragmentShader: /* glsl */`
      #include <clipping_planes_pars_fragment>
      uniform vec3 color; uniform float opacity; uniform float time;
      uniform float rings; uniform float meridians; uniform float lineAmount;
      varying vec3 vN; varying vec3 vV; varying vec3 vObj;
      float line(float x) {
        float w = fwidth(x) * 1.1;
        return 1.0 - smoothstep(0.0, w, abs(fract(x - 0.5) - 0.5));
      }
      void main() {
        #include <clipping_planes_fragment>
        float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.4);
        float a = atan(vObj.z, vObj.x) / 6.2831853;
        float l = max(line(vObj.y * rings), line(a * meridians) * 0.55) * lineAmount;
        float band = exp(-pow((fract(vObj.y * 0.9 - time * 0.12) - 0.5) * 9.0, 2.0));
        vec3 c = color * (0.1 + f * 0.9 + l * 0.85 + band * 0.35);
        gl_FragColor = vec4(c, (0.02 + f * 0.4 + l * 0.42 + band * 0.12) * opacity);
      }`,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    clipping: true,
    clippingPlanes: planes,
  });
}

function dotTexture() {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d');
  const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  g.addColorStop(0, 'rgba(255,255,255,1)');
  g.addColorStop(0.25, 'rgba(255,255,255,.85)');
  g.addColorStop(0.6, 'rgba(255,255,255,.18)');
  g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// The model ships without normals; weld across UV seams so shading is smooth.
function smoothNormals(geo) {
  const pos = geo.attributes.position;
  const welded = new THREE.BufferGeometry();
  welded.setAttribute('position', pos.clone());
  if (geo.index) welded.setIndex(geo.index.clone());
  const merged = mergeVertices(welded, 1e-5);
  merged.computeVertexNormals();
  const key = (x, y, z) => `${Math.round(x * 1e5)},${Math.round(y * 1e5)},${Math.round(z * 1e5)}`;
  const lookup = new Map();
  const mp = merged.attributes.position;
  const mn = merged.attributes.normal;
  for (let i = 0; i < mp.count; i += 1) lookup.set(key(mp.getX(i), mp.getY(i), mp.getZ(i)), i);
  const normals = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i += 1) {
    const j = lookup.get(key(pos.getX(i), pos.getY(i), pos.getZ(i)));
    if (j === undefined) continue;
    normals[i * 3] = mn.getX(j);
    normals[i * 3 + 1] = mn.getY(j);
    normals[i * 3 + 2] = mn.getZ(j);
  }
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
}

// --------------------------------------------------------------- scene ----
export async function createHeartScene({ canvas, hotspots, reduceMotion, onProgress }) {
  const small = Math.min(window.innerWidth, window.innerHeight) < 700;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, small ? 1.5 : 1.75));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.localClippingEnabled = true;

  const scene = new THREE.Scene();
  const fogColor = new THREE.Color('#071321');
  scene.background = fogColor;
  scene.fog = new THREE.FogExp2(fogColor, 0.034);

  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 120);

  // Lights: warm key, cool rim, soft fill and a red under-glow.
  scene.add(new THREE.HemisphereLight('#8fb6ff', '#200a10', 0.5));
  const key = new THREE.DirectionalLight('#ffd2b8', 3.0);
  key.position.set(-3, 4.5, 5);
  const fill = new THREE.DirectionalLight('#ffd0c4', 0.7);
  fill.position.set(4, 0.5, 4);
  const rim = new THREE.DirectionalLight('#5fd4ff', 4.2);
  rim.position.set(3.5, 3, -4.5);
  const rim2 = new THREE.DirectionalLight('#7fb8ff', 1.6);
  rim2.position.set(-4, 1.5, -3);
  const glow = new THREE.PointLight('#ff4d5e', 4, 6, 1.8);
  glow.position.set(0, -0.8, 1.6);
  scene.add(key, fill, rim, rim2, glow);

  // Sky dome with a teal horizon glow.
  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(60, 32, 16),
    new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, fog: false,
      vertexShader: 'varying vec3 vP; void main(){ vP = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }',
      fragmentShader: `varying vec3 vP;
        void main(){
          float h = vP.y;
          vec3 top = vec3(0.012,0.028,0.055);
          vec3 hor = vec3(0.06,0.16,0.22);
          vec3 low = vec3(0.01,0.02,0.035);
          vec3 c = h > 0.0 ? mix(hor, top, pow(clamp(h*2.2,0.0,1.0),0.6)) : mix(hor, low, clamp(-h*6.0,0.0,1.0));
          gl_FragColor = vec4(c,1.0);
        }`,
    }),
  );
  scene.add(sky);

  // Two rings of mountain silhouettes on the horizon.
  [[26, '#0b1b2b', 1.3, 0], [36, '#0a1726', 2.1, 2]].forEach(([radius, color, height, seed]) => {
    const geo = new THREE.CylinderGeometry(radius, radius, 1, 220, 1, true);
    const p = geo.attributes.position;
    for (let i = 0; i < p.count; i += 1) {
      const a = Math.atan2(p.getZ(i), p.getX(i)) + seed;
      const ridge = Math.abs(Math.sin(a * 3)) * 1.3 + Math.abs(Math.sin(a * 7.3 + 1)) * 0.8 + Math.abs(Math.sin(a * 17.1)) * 0.35;
      p.setY(i, p.getY(i) > 0 ? FLOOR_Y + height * ridge + 0.6 : FLOOR_Y - 0.5);
    }
    const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color, side: THREE.BackSide, fog: true }));
    scene.add(m);
  });

  // Mirror floor with a translucent wet overlay and faint grid.
  const reflectScale = small ? 0.35 : 0.5;
  const mirror = new Reflector(new THREE.PlaneGeometry(90, 90), {
    textureWidth: window.innerWidth * reflectScale,
    textureHeight: window.innerHeight * reflectScale,
    color: 0x8a9aae,
    clipBias: 0.003,
  });
  mirror.rotation.x = -Math.PI / 2;
  mirror.position.y = FLOOR_Y;
  scene.add(mirror);

  const wet = new THREE.Mesh(
    new THREE.PlaneGeometry(90, 90),
    new THREE.ShaderMaterial({
      transparent: true, depthWrite: false,
      uniforms: { tint: { value: new THREE.Color('#06101b') } },
      vertexShader: 'varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position,1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }',
      fragmentShader: `uniform vec3 tint; varying vec3 vW;
        void main(){
          float d = length(vW.xz);
          float a = mix(0.5, 0.96, smoothstep(2.0, 22.0, d));
          vec2 coord = vW.xz * 0.5;
          vec2 g = abs(fract(coord - 0.5) - 0.5) / fwidth(coord);
          float line = 1.0 - min(min(g.x, g.y), 1.0);
          float fade = (1.0 - smoothstep(2.5, 13.0, d)) * 0.16;
          gl_FragColor = vec4(tint + vec3(0.3,0.8,1.0) * line * fade, a);
        }`,
    }),
  );
  wet.rotation.x = -Math.PI / 2;
  wet.position.y = FLOOR_Y + 0.004;
  scene.add(wet);

  // Plinth with glowing rim and slowly turning scan arcs.
  const plinth = new THREE.Mesh(
    new THREE.CylinderGeometry(1.65, 1.8, 0.14, 120),
    new THREE.MeshStandardMaterial({ color: '#0c1724', roughness: 0.35, metalness: 0.7 }),
  );
  plinth.position.y = FLOOR_Y + 0.07;
  scene.add(plinth);
  const rimRing = new THREE.Mesh(new THREE.RingGeometry(1.6, 1.64, 160), new THREE.MeshBasicMaterial({ color: new THREE.Color('#79f2ff').multiplyScalar(1.3), side: THREE.DoubleSide }));
  rimRing.rotation.x = -Math.PI / 2;
  rimRing.position.y = FLOOR_Y + 0.142;
  scene.add(rimRing);
  const arcs = new THREE.Group();
  [[2.15, 2.18, 0, 1.4], [2.15, 2.18, 3.4, 0.9], [2.5, 2.515, 1.2, 2.2], [2.9, 2.91, 4.0, 1.6]].forEach(([a, b, start, len]) => {
    const m = new THREE.Mesh(new THREE.RingGeometry(a, b, 120, 1, start, len), new THREE.MeshBasicMaterial({ color: new THREE.Color('#5fe0ff').multiplyScalar(1.4), side: THREE.DoubleSide, transparent: true, opacity: 0.75, depthWrite: false }));
    arcs.add(m);
  });
  arcs.rotation.x = -Math.PI / 2;
  arcs.position.y = FLOOR_Y + 0.01;
  scene.add(arcs);

  // ------------------------------------------------------------ heart ----
  const solidPlane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 0);
  const holoPlane = new THREE.Plane(new THREE.Vector3(1, 0, 0), 0);

  const manager = new THREE.LoadingManager();
  manager.onProgress = (_url, loaded, total) => onProgress?.(loaded / Math.max(1, total));
  const texLoader = new THREE.TextureLoader(manager);
  const loadTex = (name, srgb) => new Promise((resolve, reject) => {
    texLoader.load(new URL(`./models/${name}`, import.meta.url).href, (t) => {
      t.flipY = false;
      t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      t.anisotropy = renderer.capabilities.getMaxAnisotropy();
      resolve(t);
    }, undefined, reject);
  });
  const glbProgress = (e) => { if (e.total) onProgress?.(Math.min(0.95, e.loaded / e.total)); };
  const [gltf, colorMap, roughMap] = await Promise.all([
    new GLTFLoader(manager).loadAsync(new URL('./models/heart.glb', import.meta.url).href, glbProgress),
    loadTex('heart-color.jpg', true),
    loadTex('heart-rough.jpg', false),
  ]);

  let source = null;
  gltf.scene.traverse((o) => { if (o.isMesh && !source) source = o; });
  const geometry = source.geometry;
  smoothNormals(geometry);
  geometry.computeBoundingBox();
  const box = geometry.boundingBox;
  const center = box.getCenter(new THREE.Vector3());
  const fitScale = HEART_HEIGHT / (box.max.y - box.min.y);

  const heart = new THREE.Group();
  heart.position.y = HEART_Y;
  scene.add(heart);
  const beat = new THREE.Group();
  heart.add(beat);
  const fit = new THREE.Group();
  fit.rotation.y = MODEL_YAW;
  fit.scale.setScalar(fitScale);
  fit.position.copy(center).multiplyScalar(-fitScale).applyAxisAngle(new THREE.Vector3(0, 1, 0), MODEL_YAW);
  beat.add(fit);

  const tissue = new THREE.MeshPhysicalMaterial({
    map: colorMap,
    normalMap: source.material.normalMap || null,
    normalScale: new THREE.Vector2(0.9, 0.9),
    roughnessMap: roughMap,
    roughness: 1,
    metalness: 0,
    clearcoat: 0.45,
    clearcoatRoughness: 0.3,
    sheen: 0.2,
    sheenColor: new THREE.Color('#ff7a6a'),
    sheenRoughness: 0.55,
    specularIntensity: 0.7,
    emissive: new THREE.Color('#5a0610'),
    emissiveIntensity: 0.1,
    envMapIntensity: 0.25,
    clippingPlanes: [solidPlane],
  });
  if (tissue.normalMap) tissue.normalMap.flipY = false;
  const body = new THREE.Mesh(geometry, tissue);
  fit.add(body);

  const holoCyan = new THREE.Color('#6fefff');
  const shell = new THREE.Mesh(geometry, hologramMaterial(holoCyan, [holoPlane]));
  fit.add(shell);

  // Sparse scan points across the surface.
  const step = small ? 7 : 4;
  const pts = [];
  const gp = geometry.attributes.position;
  for (let i = 0; i < gp.count; i += step) pts.push(gp.getX(i), gp.getY(i), gp.getZ(i));
  const dotGeo = new THREE.BufferGeometry();
  dotGeo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  const dots = new THREE.Points(dotGeo, new THREE.PointsMaterial({
    color: '#bff8ff', size: 0.012, transparent: true, opacity: 0.5, depthWrite: false,
    blending: THREE.AdditiveBlending, clippingPlanes: [holoPlane],
  }));
  fit.add(dots);

  // Chambers seen through the hologram (raw model units).
  const chamberDefs = [{"id": "ra", "at": [0.0, 0.05, 0.2], "size": [0.11, 0.13, 0.08], "color": "#57b4ff"}, {"id": "rv", "at": [0.1, -0.15, 0.05], "size": [0.1, 0.17, 0.13], "color": "#7d8dff"}, {"id": "la", "at": [-0.09, 0.12, -0.05], "size": [0.08, 0.08, 0.12], "color": "#ff9a7a"}, {"id": "lv", "at": [-0.02, -0.18, -0.15], "size": [0.13, 0.19, 0.12], "color": "#ff5a6e"}];
  const chamberGroup = new THREE.Group();
  const chamberMats = [];
  const anchors = {};
  chamberDefs.forEach((def) => {
    const holder = new THREE.Mesh(new THREE.SphereGeometry(1, 40, 28), hologramMaterial(def.color, [holoPlane], { rings: 14, meridians: 18 }));
    holder.position.fromArray(def.at);
    holder.scale.fromArray(def.size);
    chamberGroup.add(holder);
    chamberMats.push(holder.material);
    anchors[def.id] = { parent: fit, point: new THREE.Vector3().fromArray(def.at) };
  });
  fit.add(chamberGroup);
  Object.entries({"aorta": [0.05, 0.36, 0.0], "svc": [0.092, 0.25, 0.174], "pulmonary": [0.124, 0.121, -0.056], "surface": [0.251, -0.178, -0.002]}).forEach(([id, p]) => { anchors[id] = { parent: fit, point: new THREE.Vector3(...p) }; });

  // Circulation: blood cells leave through the aorta, loop out and return
  // through the venae cavae, shifting from red to blue on the way.
  const sprite = dotTexture();
  const loops = [[[-0.01, 0.48, 0.02], [-0.02, 0.65, -0.05], [-0.05, 0.68, -0.3], [-0.1, 0.4, -0.52], [-0.08, -0.1, -0.58], [0.0, -0.5, -0.4], [0.05, -0.68, 0.0], [0.05, -0.62, 0.18], [0.04, -0.48, 0.18]], [[-0.01, 0.48, 0.02], [-0.03, 0.66, 0.0], [-0.25, 0.72, 0.1], [-0.3, 0.6, 0.3], [-0.05, 0.68, 0.3], [0.04, 0.62, 0.17], [0.04, 0.5, 0.15]], [[-0.01, 0.48, 0.02], [0.0, 0.66, 0.1], [-0.05, 0.6, 0.45], [-0.1, 0.1, 0.6], [-0.05, -0.4, 0.5], [0.05, -0.66, 0.3], [0.04, -0.6, 0.18], [0.04, -0.48, 0.18]]].map((pts3) => spline(pts3).getSpacedPoints(260));
  const flowCount = small ? 380 : 700;
  const flowGeo = new THREE.BufferGeometry();
  const flowPos = new Float32Array(flowCount * 3);
  const flowCol = new Float32Array(flowCount * 3);
  const flowMeta = [];
  for (let i = 0; i < flowCount; i += 1) {
    flowMeta.push({
      path: loops[i % loops.length], phase: Math.random(), speed: 0.045 + Math.random() * 0.03,
      jitter: new THREE.Vector3().randomDirection().multiplyScalar(0.012 + Math.random() * 0.03),
    });
  }
  flowGeo.setAttribute('position', new THREE.BufferAttribute(flowPos, 3));
  flowGeo.setAttribute('color', new THREE.BufferAttribute(flowCol, 3));
  const flowMat = new THREE.PointsMaterial({ size: 0.08, map: sprite, vertexColors: true, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
  const flowPoints = new THREE.Points(flowGeo, flowMat);
  flowPoints.frustumCulled = false;
  fit.add(flowPoints);
  flowMat.size = 0.08 / fitScale;
  const arterial = new THREE.Color('#ff3b55').multiplyScalar(1.5);
  const venous = new THREE.Color('#4f86ff').multiplyScalar(1.5);
  const mixCol = new THREE.Color();

  // Blood cells orbiting the heart.
  const orbitCount = small ? 120 : 220;
  const orbitGeo = new THREE.BufferGeometry();
  const orbitPos = new Float32Array(orbitCount * 3);
  const orbitMeta = [];
  for (let i = 0; i < orbitCount; i += 1) {
    orbitMeta.push({
      r: 2.0 + Math.random() * 1.3, a: Math.random() * Math.PI * 2, s: 0.06 + Math.random() * 0.12,
      tilt: (Math.random() - 0.5) * 0.9, y: (Math.random() - 0.5) * 0.8, wob: Math.random() * 6,
    });
  }
  orbitGeo.setAttribute('position', new THREE.BufferAttribute(orbitPos, 3));
  const orbitMat = new THREE.PointsMaterial({ size: 0.1, map: sprite, color: new THREE.Color('#ff5468').multiplyScalar(1.2), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, opacity: 0.7 });
  const orbit = new THREE.Points(orbitGeo, orbitMat);
  orbit.position.y = HEART_Y;
  orbit.frustumCulled = false;
  scene.add(orbit);

  const rings = new THREE.Group();
  [[2.3, '#6fefff', 1.2, -0.35], [2.8, '#ff7b84', 1.32, 0.42]].forEach(([r, color, tiltX, tiltZ]) => {
    const m = new THREE.Mesh(new THREE.TorusGeometry(r, 0.004, 6, 260), new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(1.4), transparent: true, opacity: 0.45, depthWrite: false, blending: THREE.AdditiveBlending }));
    m.rotation.set(tiltX, 0, tiltZ);
    rings.add(m);
  });
  rings.position.y = HEART_Y + 0.1;
  scene.add(rings);

  // Scan beam at the tissue/hologram split.
  const beamMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { opacity: { value: 1 } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }',
    fragmentShader: `uniform float opacity; varying vec2 vUv;
      void main(){
        float x = abs(vUv.x - 0.5) * 2.0;
        float core = exp(-x * 60.0) * 2.0 + exp(-x * 7.0) * 0.3;
        float y = smoothstep(0.0, 0.18, vUv.y) * smoothstep(1.0, 0.82, vUv.y);
        gl_FragColor = vec4(vec3(0.45, 0.95, 1.0) * core, core * y * opacity);
      }`,
  });
  const beam = new THREE.Mesh(new THREE.PlaneGeometry(0.7, 4.4), beamMat);
  scene.add(beam);

  // Ambient drifting particles.
  const dustCount = small ? 700 : 1400;
  const dustGeo = new THREE.BufferGeometry();
  const dustPos = new Float32Array(dustCount * 3);
  const dustSeed = new Float32Array(dustCount);
  for (let i = 0; i < dustCount; i += 1) {
    dustPos[i * 3] = (Math.random() - 0.5) * 26;
    dustPos[i * 3 + 1] = FLOOR_Y + Math.random() * 9;
    dustPos[i * 3 + 2] = -14 + Math.random() * 22;
    dustSeed[i] = Math.random() * 100;
  }
  dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
  const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({ size: 0.05, map: sprite, color: '#bfe4ff', transparent: true, opacity: 0.5, depthWrite: false, blending: THREE.AdditiveBlending }));
  dust.frustumCulled = false;
  scene.add(dust);

  // --------------------------------------------------------- post FX ----
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.5, 0.55, 0.9);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  let width = 0;
  let height = 0;
  function resize() {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    renderer.setSize(width, height, false);
    composer.setSize(width, height);
    camera.aspect = width / height;
    mirror.getRenderTarget().setSize(width * reflectScale * renderer.getPixelRatio(), height * reflectScale * renderer.getPixelRatio());
  }
  new ResizeObserver(resize).observe(canvas);
  resize();

  // --------------------------------------------------------- per frame ----
  const camPath = spline(SHOTS.cam);
  const lookPath = spline(SHOTS.look);
  const camPos = new THREE.Vector3();
  const look = new THREE.Vector3();
  const right = new THREE.Vector3();
  const splitPoint = new THREE.Vector3();
  const heartCenter = new THREE.Vector3();
  const tmp = new THREE.Vector3();
  const hotspotEls = hotspots.map((el) => ({ el, anchor: anchors[el.dataset.anchor], chapter: Number(el.dataset.chapter) }));
  let lastTime = 0;

  function heartbeat(t) {
    const phase = (t * 1.2) % 1; // 72 bpm
    const lub = Math.exp(-((phase - 0.08) ** 2) / 0.0012);
    const dub = Math.exp(-((phase - 0.3) ** 2) / 0.0018) * 0.6;
    return lub + dub;
  }

  function render(time, progress, pointer) {
    const t = reduceMotion ? 0 : time;
    const dt = Math.min(0.05, Math.max(0, time - lastTime));
    lastTime = time;
    const u = Math.min(4, Math.max(0, progress * 5 - 0.5));
    const along = u / 4;

    // Camera on a spline, with portrait framing, parallax and lens shift.
    const aspect = width / Math.max(1, height);
    const portrait = aspect < 0.95;
    const distance = portrait ? 1 + (0.95 - aspect) * 1.75 : 1;
    camPath.getPoint(along, camPos);
    lookPath.getPoint(along, look);
    camera.position.copy(camPos).sub(look).multiplyScalar(distance).add(look);
    camera.position.x += pointer.sx * 0.4;
    camera.position.y -= pointer.sy * 0.25;
    camera.lookAt(look);
    camera.updateProjectionMatrix();
    if (portrait) camera.projectionMatrix.elements[9] = -0.3;
    else camera.projectionMatrix.elements[8] = -Math.min(0.3, (aspect - 0.95) * 0.45);
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    camera.updateMatrixWorld();

    // Heart pose and beat.
    heart.rotation.y = ease(SHOTS.spin, u) + Math.sin(t * 0.25) * 0.1;
    heart.position.y = HEART_Y + Math.sin(t * 0.7) * 0.045;
    const b = heartbeat(t);
    beat.scale.setScalar(1 + b * 0.028);
    tissue.emissiveIntensity = 0.15 + b * 0.35;
    glow.intensity = 3 + b * 4;
    heart.updateMatrixWorld();

    // Scanner split along the camera's right axis.
    right.setFromMatrixColumn(camera.matrixWorld, 0).normalize();
    heartCenter.set(0, heart.position.y, 0);
    const split = ease(SHOTS.split, u);
    splitPoint.copy(heartCenter).addScaledVector(right, split);
    const c = right.dot(splitPoint);
    solidPlane.normal.copy(right).negate();
    solidPlane.constant = c;
    holoPlane.normal.copy(right);
    holoPlane.constant = -c;
    beam.position.copy(splitPoint);
    beam.quaternion.copy(camera.quaternion);
    beamMat.uniforms.opacity.value = clamp01(1 - (Math.abs(split) - 1.25) / 0.6);
    shell.material.uniforms.time.value = t;

    const chambers = ease(SHOTS.chambers, u);
    chamberMats.forEach((m) => { m.uniforms.opacity.value = chambers; m.uniforms.time.value = t; });
    chamberGroup.visible = chambers > 0.01;

    // Circulation loops.
    const flow = ease(SHOTS.flow, u);
    flowMat.opacity = flow;
    flowPoints.visible = flow > 0.01;
    if (flowPoints.visible) {
      for (let i = 0; i < flowCount; i += 1) {
        const m = flowMeta[i];
        const s = (m.phase + t * m.speed) % 1;
        const f = s * (m.path.length - 1);
        const k = Math.floor(f);
        tmp.lerpVectors(m.path[k], m.path[Math.min(k + 1, m.path.length - 1)], f - k).add(m.jitter);
        tmp.toArray(flowPos, i * 3);
        mixCol.copy(arterial).lerp(venous, smooth(clamp01((s - 0.3) / 0.4))).toArray(flowCol, i * 3);
      }
      flowGeo.attributes.position.needsUpdate = true;
      flowGeo.attributes.color.needsUpdate = true;
    }

    for (let i = 0; i < orbitCount; i += 1) {
      const m = orbitMeta[i];
      const a = m.a + t * m.s;
      const x = Math.cos(a) * m.r;
      const z = Math.sin(a) * m.r;
      orbitPos[i * 3] = x;
      orbitPos[i * 3 + 1] = m.y + z * m.tilt * 0.4 + Math.sin(t + m.wob) * 0.06;
      orbitPos[i * 3 + 2] = z;
    }
    orbitGeo.attributes.position.needsUpdate = true;
    orbitMat.opacity = 0.3 + flow * 0.4;

    for (let i = 0; i < dustCount; i += 1) {
      let y = dustPos[i * 3 + 1] - dt * (0.12 + (dustSeed[i] % 1) * 0.15);
      if (y < FLOOR_Y) y += 9;
      dustPos[i * 3 + 1] = y;
      dustPos[i * 3] += Math.sin(t * 0.6 + dustSeed[i]) * dt * 0.08;
    }
    dustGeo.attributes.position.needsUpdate = true;

    rings.rotation.y = t * 0.1;
    arcs.rotation.z = t * 0.15;
    bloom.strength = ease(SHOTS.bloom, u) + b * 0.08;

    composer.render();

    // Project hotspot anchors to screen.
    hotspotEls.forEach(({ el, anchor, chapter }) => {
      if (!anchor) return;
      const vis = clamp01(1 - Math.abs(u - chapter) * 1.9);
      if (vis <= 0.001) {
        if (el.style.opacity !== '0') el.style.opacity = '0';
        return;
      }
      tmp.copy(anchor.point).applyMatrix4(anchor.parent.matrixWorld).project(camera);
      const x = (tmp.x * 0.5 + 0.5) * width;
      const y = (-tmp.y * 0.5 + 0.5) * height;
      el.style.opacity = tmp.z < 1 ? String(vis) : '0';
      el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
    });
  }

  render(0, 0, { sx: 0, sy: 0 });
  return { render };
}
