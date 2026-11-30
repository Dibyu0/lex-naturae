/**
 * TEMPLATE LAB — a minimal but complete example of the Lab contract.
 * Each real lab replaces its own copy of this file (src/labs/<id>/index.ts).
 */
import { Camera2D, drawWorldGrid } from '../../core/camera';
import { icons } from '../../core/icons';
import { fmt } from '../../core/math';
import type { Lab, LabHost, Plot } from '../../core/types';

export default function createLab(): Lab {
  let host: LabHost;
  let canvas: HTMLCanvasElement;
  let ctx: CanvasRenderingContext2D;
  let dpr = 1;
  const cam = new Camera2D({ flipY: true });
  let detachCam: () => void = () => {};
  let plot: Plot;
  let t = 0;
  let plotTimer = 0;
  // state
  let x = 0, y = 5, vx = 2, vy = 0;

  const onDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    const [wx, wy] = cam.toWorld(e.offsetX, e.offsetY);
    if (host.tool === 'place') { x = wx; y = wy; vx = 0; vy = 0; }
  };

  const lab: Lab = {
    params: [
      { type: 'range', key: 'g', label: 'Gravity g', min: 0, max: 30, step: 0.01, value: 9.81, unit: 'm/s²', group: 'Environment' },
      { type: 'range', key: 'e', label: 'Restitution e', min: 0, max: 1, step: 0.01, value: 0.8, group: 'Environment' },
      { type: 'toggle', key: 'trail', label: 'Show velocity vector', value: true, group: 'Display' },
    ],
    tools: [{ id: 'place', label: 'Place', icon: icons.hand, hint: 'Click to drop the ball. Wheel to zoom, right-drag to pan.' }],
    presets: [
      { id: 'drop', label: 'Drop', description: 'A ball falling from rest' },
      { id: 'throw', label: 'Throw', description: 'Projectile launched sideways' },
    ],
    equations: [{ name: 'Free fall', tex: 'y(t) = y_0 + v_0 t - \\tfrac12 g t^2', caption: 'Constant acceleration in a uniform field.' }],
    about: '<p>This laboratory is under construction.</p>',

    mount(h) {
      host = h;
      canvas = document.createElement('canvas');
      host.container.append(canvas);
      ctx = canvas.getContext('2d')!;
      detachCam = cam.attach(canvas);
      canvas.addEventListener('pointerdown', onDown);
      plot = host.createPlot({ title: 'Height vs time', type: 'line', series: [{ name: 'y', color: '#7cc4ff' }], yLabel: 'm' });
    },
    unmount() {
      detachCam();
      canvas.removeEventListener('pointerdown', onDown);
    },
    resize(w, h, d) {
      dpr = d;
      canvas.width = Math.round(w * d);
      canvas.height = Math.round(h * d);
      cam.setViewport(w, h);
      cam.fit(-10, -1, 10, 10);
    },
    update(dt) {
      const g = host.params.g as number;
      const e = host.params.e as number;
      const n = Math.ceil(dt / (1 / 240));
      const h = dt / n;
      for (let i = 0; i < n; i++) {
        vy -= g * h;
        x += vx * h;
        y += vy * h;
        if (y < 0.25) { y = 0.25; vy = -vy * e; }
        if (Math.abs(x) > 9.75) { x = Math.sign(x) * 9.75; vx = -vx * e; }
      }
      t += dt;
      plotTimer += dt;
      if (plotTimer > 0.05) { plotTimer = 0; plot.push(t, [y]); }
    },
    render() {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = '#05070b';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      drawWorldGrid(ctx, cam, dpr, { unit: 'm' });
      cam.apply(ctx, dpr);
      ctx.fillStyle = '#ff9f43';
      ctx.beginPath();
      ctx.arc(x, y, 0.25, 0, Math.PI * 2);
      ctx.fill();
      if (host.params.trail) {
        ctx.strokeStyle = '#7cc4ff';
        ctx.lineWidth = cam.px(2);
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + vx * 0.2, y + vy * 0.2);
        ctx.stroke();
      }
    },
    loadPreset(id) {
      t = 0;
      plot.clear();
      if (id === 'drop') { x = 0; y = 8; vx = 0; vy = 0; }
      else { x = -8; y = 2; vx = 6; vy = 8; }
    },
    reset() {
      lab.loadPreset('drop');
    },
    readouts() {
      const g = host.params.g as number;
      return [
        { label: 'Height', value: fmt(y), unit: 'm' },
        { label: 'Speed', value: fmt(Math.hypot(vx, vy)), unit: 'm/s' },
        { label: 'Energy / m', value: fmt(0.5 * (vx * vx + vy * vy) + g * y), unit: 'J/kg' },
      ];
    },
    clock: () => `t = ${t.toFixed(2)} s`,
  };
  return lab;
}
