// Cinematic scroll-driven 3D heart for the CardioCheck landing page.
// The HUD (chapters, view index, progress) works without WebGL; the Three.js
// scene is loaded dynamically and the page falls back to the static heart image
// if it cannot start. Lenis provides inertial smooth scrolling when available.

const CHAPTERS = 5;
const root = document.documentElement;
const cinema = document.querySelector('#cinema');
const chapters = [...document.querySelectorAll('.chapter')];
const viewButtons = [...document.querySelectorAll('.views button')];
const viewCount = document.querySelector('#view-count');
const progressFill = document.querySelector('#cinema-progress');
const scanReadout = document.querySelector('#scan-readout');
const loaderText = document.querySelector('#loader-text');
const loaderBar = document.querySelector('.loader-mark span');
const header = document.querySelector('.site-header');
const hotspots = [...document.querySelectorAll('.hotspot')];
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const state = { target: 0, progress: 0, chapter: -1, visible: true };
let lenis = null;

function readScroll() {
  const rect = cinema.getBoundingClientRect();
  const travel = rect.height - window.innerHeight;
  state.target = travel > 0 ? Math.min(1, Math.max(0, -rect.top / travel)) : 0;
  state.visible = rect.bottom > 0;
  header.classList.toggle('is-solid', rect.bottom < 90);
}

function setChapter(index) {
  if (index === state.chapter) return;
  state.chapter = index;
  chapters.forEach((el, i) => {
    el.classList.toggle('is-active', i === index);
    el.setAttribute('aria-hidden', i === index ? 'false' : 'true');
    el.inert = i !== index;
  });
  viewButtons.forEach((btn, i) => btn.classList.toggle('is-active', i === index));
  viewCount.textContent = String(index + 1).padStart(2, '0');
  cinema.dataset.chapter = String(index);
}

function scrollToY(top) {
  if (lenis) lenis.scrollTo(top, { duration: 1.6 });
  else window.scrollTo({ top, behavior: reduceMotion ? 'auto' : 'smooth' });
}
function scrollToChapter(index) {
  const travel = cinema.offsetHeight - window.innerHeight;
  scrollToY(cinema.offsetTop + travel * ((index + 0.5) / CHAPTERS));
}
viewButtons.forEach((btn, i) => btn.addEventListener('click', () => scrollToChapter(i)));
document.addEventListener('click', (e) => {
  const link = e.target.closest('a[href^="#"]');
  if (!link) return;
  e.preventDefault();
  if (link.dataset.gotoChapter) { scrollToChapter(Number(link.dataset.gotoChapter)); return; }
  const target = document.querySelector(link.getAttribute('href'));
  if (target) scrollToY(target.getBoundingClientRect().top + window.scrollY - (target.id === 'screening' ? 0 : 80));
});

function updateHud() {
  const p = state.progress;
  setChapter(Math.min(CHAPTERS - 1, Math.floor(p * CHAPTERS)));
  progressFill.style.transform = `scaleX(${p})`;
  scanReadout.textContent = `${String(Math.round(p * 100)).padStart(3, '0')}%`;
}

window.addEventListener('scroll', readScroll, { passive: true });
window.addEventListener('resize', readScroll);
readScroll();
state.progress = state.target;
updateHud();

// Pointer parallax shared with the scene.
const pointer = { x: 0, y: 0, sx: 0, sy: 0 };
window.addEventListener('pointermove', (e) => {
  pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointer.y = (e.clientY / window.innerHeight) * 2 - 1;
}, { passive: true });

let scene = null;
let last = performance.now();
// Never keep the loader up for long, even on a slow connection.
setTimeout(() => root.classList.remove('is-loading'), 9000);

function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  lenis?.raf(now);
  // Frame-rate independent easing toward the scroll position.
  const k = reduceMotion ? 1 : 1 - Math.exp(-dt * (lenis ? 7 : 4.5));
  state.progress += (state.target - state.progress) * k;
  if (Math.abs(state.target - state.progress) < 0.00005) state.progress = state.target;
  const pk = 1 - Math.exp(-dt * 2.5);
  pointer.sx += (pointer.x - pointer.sx) * pk;
  pointer.sy += (pointer.y - pointer.sy) * pk;
  updateHud();
  if (scene && state.visible) scene.render(now / 1000, state.progress, pointer);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

function setLoad(fraction) {
  const pct = Math.round(Math.min(1, fraction) * 100);
  if (loaderText) loaderText.textContent = `LOADING ANATOMY ${String(pct).padStart(3, '0')}%`;
  if (loaderBar) { loaderBar.style.animation = 'none'; loaderBar.style.width = `${pct}%`; loaderBar.style.transform = 'none'; }
}

function fail(error) {
  if (error) console.warn('3D scene unavailable, using the static heart.', error);
  root.classList.add('no-webgl');
  root.classList.remove('is-loading');
  hotspots.forEach((h) => { h.style.opacity = 0; });
}

if (!reduceMotion) {
  import('lenis').then(({ default: Lenis }) => {
    lenis = new Lenis({ lerp: 0.085, wheelMultiplier: 0.9, touchMultiplier: 1.4, autoRaf: false });
    lenis.on('scroll', readScroll);
  }).catch(() => { /* native scrolling still works */ });
}

try {
  const probe = document.createElement('canvas');
  if (!probe.getContext('webgl2')) throw new Error('WebGL2 is not available');
  const { createHeartScene } = await import('./heart-scene.js');
  scene = await createHeartScene({
    canvas: document.querySelector('#heart-canvas'),
    hotspots,
    reduceMotion,
    onProgress: setLoad,
  });
  setLoad(1);
  root.classList.remove('is-loading');
  root.classList.add('scene-ready');
} catch (error) {
  fail(error);
}
