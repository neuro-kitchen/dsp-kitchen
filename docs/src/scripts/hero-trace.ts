// The hero's simulated recording: eight channels scrolling by. Raw shows slow waves over the
// spikes; filtered takes them off and marks each spike in the rows below. Nothing here is measured data.
const N = 8;
const SPIKE = [-0.15, -0.55, -1.7, -1.1, 0.35, 0.7, 0.45, 0.2, 0.05];
const RATE = 0.0016;

const hash = (a: number, b: number) => {
  let h = Math.imul(a, 374761393) + Math.imul(b, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
const fires = (s: number, ch: number) => hash(s, ch * 31 + 7) < RATE;

function sample(s: number, ch: number, filtered: boolean) {
  let v = (hash(s, ch + 11) - 0.5) * 0.36 + (hash(s, ch + 97) - 0.5) * 0.18;
  SPIKE.forEach((w, k) => {
    if (fires(s - k, ch)) v += w * (0.8 + 0.6 * hash(s - k, ch));
  });
  if (!filtered) v += 0.55 * Math.sin((s + ch * 40) / 140) + 0.25 * Math.sin((s - ch * 13) / 37) + 0.3 * Math.sin(s / 260);
  return v;
}

const stage = document.querySelector<HTMLElement>('.landing .stage');
const canvas = stage?.querySelector('canvas');
const ctx = canvas?.getContext('2d');
if (stage && canvas && ctx) {
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const chain = stage.querySelector<HTMLElement>('[data-chain]')!;
  const count = stage.querySelector<HTMLElement>('[data-count]')!;
  const buttons = [...stage.querySelectorAll<HTMLButtonElement>('[data-filter]')];
  let filtered = true;
  let visible = true;
  let time = 40;
  let colors = { trace: '', accent: '', line: '', muted: '', font: '' };

  const readColors = () => {
    const s = getComputedStyle(stage);
    const v = (name: string) => s.getPropertyValue(name).trim();
    colors = {
      trace: v('--sl-color-gray-2'), accent: v('--sl-color-accent'), line: v('--sl-color-gray-5'),
      muted: v('--sl-color-gray-2'), font: `11px ${v('--sl-font-mono')}`,
    };
  };

  function draw() {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = canvas!.clientWidth;
    const h = canvas!.clientHeight;
    if (!w || !h) return;
    if (canvas!.width !== Math.round(w * dpr) || canvas!.height !== Math.round(h * dpr)) {
      canvas!.width = Math.round(w * dpr);
      canvas!.height = Math.round(h * dpr);
    }
    ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx!.clearRect(0, 0, w, h);
    const left = 44, right = w - 8, top = 10, raster = 46;
    const lane = (h - raster - top - 8) / N;
    const s0 = Math.floor(time * 70);
    let spikes = 0;
    ctx!.font = colors.font;
    ctx!.textBaseline = 'middle';
    for (let ch = 0; ch < N; ch++) {
      const y0 = top + lane * (ch + 0.5);
      ctx!.fillStyle = colors.muted;
      ctx!.fillText(`ch ${ch + 1}`, 6, y0);
      ctx!.strokeStyle = colors.trace;
      ctx!.lineWidth = 1;
      ctx!.beginPath();
      for (let x = left; x < right; x++) ctx!.lineTo(x, y0 - sample(s0 + x, ch, filtered) * lane * 0.32);
      ctx!.stroke();
      if (!filtered) continue;
      ctx!.fillStyle = colors.accent;
      for (let x = left; x < right - 2; x++) {
        if (!fires(s0 + x, ch)) continue;
        spikes++;
        ctx!.fillRect(x + 2, h - raster + 6 + (ch * (raster - 14)) / N, 2, (raster - 14) / N - 1);
      }
    }
    ctx!.strokeStyle = colors.line;
    ctx!.beginPath();
    ctx!.moveTo(left, h - raster);
    ctx!.lineTo(right, h - raster);
    ctx!.stroke();
    const text = filtered ? `${spikes} spikes in view` : 'slow waves hide the spikes';
    if (count.textContent !== text) count.textContent = text;
  }

  let last = 0;
  let frame = 0;
  function tick(now: number) {
    if (still.matches || !visible || document.hidden) {
      last = 0;
      return;
    }
    // 30 frames a second are enough for a scrolling trace
    if (now - last >= 33) {
      if (last) time += Math.min(now - last, 100) / 1000;
      last = now;
      draw();
    }
    frame = requestAnimationFrame(tick);
  }
  const start = () => {
    last = 0;
    draw();
    // One loop at a time
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(tick);
  };

  for (const b of buttons) {
    b.addEventListener('click', () => {
      filtered = b.dataset.filter === 'on';
      for (const o of buttons) o.setAttribute('aria-pressed', String(o === b));
      chain.textContent = filtered ? 'bandpass 300–6000 Hz → CAR → detect' : 'no filter';
      draw();
    });
  }
  let running = false;
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    if (visible && !running) start();
    running = visible;
  }).observe(canvas);
  document.addEventListener('visibilitychange', () => { if (!document.hidden && visible) start(); });
  still.addEventListener('change', start);
  new ResizeObserver(draw).observe(canvas);
  new MutationObserver(() => { readColors(); draw(); }).observe(document.documentElement, { attributeFilter: ['data-theme'] });
  readColors();
  draw();
}

// The copy button appears only where copying works
const copy = document.querySelector<HTMLButtonElement>('.landing .copy');
if (copy && navigator.clipboard) {
  copy.hidden = false;
  let timer = 0;
  copy.addEventListener('click', async () => {
    const shown = [...document.querySelectorAll<HTMLElement>('.landing pre')].find((p) => p.offsetParent !== null);
    try {
      await navigator.clipboard.writeText(shown?.dataset.copy ?? '');
    } catch {
      return;
    }
    copy.classList.add('copied');
    copy.setAttribute('aria-label', 'Copied');
    clearTimeout(timer);
    timer = window.setTimeout(() => {
      copy.classList.remove('copied');
      copy.setAttribute('aria-label', 'Copy command');
    }, 1500);
  });
}
