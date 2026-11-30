import katex from 'katex';
import { svgIcon, icons } from './icons';
import { PlotView } from './plot';
import type { Lab, LabEntry, LabHost, ParamDef, ParamValue, Plot, PlotOptions, RangeParam } from './types';

function h<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, html?: string): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (html !== undefined) el.innerHTML = html;
  return el;
}

function tex(src: string, display = true): string {
  try {
    return katex.renderToString(src, { displayMode: display, throwOnError: false, strict: false, output: 'html' });
  } catch {
    return `<code>${src}</code>`;
  }
}

function fmtParam(p: RangeParam, v: number): string {
  let s: string;
  if (p.digits !== undefined) s = v.toFixed(p.digits);
  else {
    const a = Math.abs(v);
    if (a !== 0 && (a >= 1e5 || a < 1e-3)) s = v.toExponential(2);
    else if (p.step && p.step >= 1) s = v.toFixed(0);
    else s = (+v.toPrecision(3)).toString();
  }
  return s.replace('-', '−') + (p.unit ? `\u2009${p.unit}` : '');
}

const SPEEDS = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8];

interface ParamControl {
  def: ParamDef;
  row: HTMLElement;
  set(v: ParamValue): void;
}

export class App {
  private root: HTMLElement;
  private sidebar!: HTMLElement;
  private viewport!: HTMLElement;
  private stage!: HTMLElement;
  private inspector!: HTMLElement;
  private header!: HTMLElement;
  private palette!: HTMLElement;
  private hud!: HTMLElement;
  private statusEl!: HTMLElement;
  private clockEl!: HTMLElement;
  private fpsEl!: HTMLElement;
  private playBtn!: HTMLButtonElement;
  private speedLabel!: HTMLElement;
  private toastEl!: HTMLElement;
  private errorEl!: HTMLElement;
  private loadingEl!: HTMLElement;
  private tipEl!: HTMLElement;
  private sections: Record<string, HTMLElement> = {};

  private entry: LabEntry | null = null;
  private lab: Lab | null = null;
  private params: Record<string, ParamValue> = {};
  private controls = new Map<string, ParamControl>();
  private plots: PlotView[] = [];
  private tool = '';
  private paused = false;
  private speedIdx = 4;
  private statusOverride: string | null = null;
  private lastT = 0;
  private hudTimer = 0;
  private fpsAcc = 0;
  private fpsN = 0;
  private dpr = Math.min(window.devicePixelRatio || 1, 2);
  private ro: ResizeObserver;
  private openToken = 0;
  private currentPreset = '';
  private hudVisible = true;
  private failed = false;

  constructor(
    root: HTMLElement,
    private labs: LabEntry[],
  ) {
    this.root = root;
    this.build();
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(this.stage);
    window.addEventListener('keydown', (e) => this.onKey(e));
    window.addEventListener('hashchange', () => this.route());
    requestAnimationFrame((t) => this.frame(t));
    this.route();
  }

  // ───────────────────────────────────────────── layout
  private build() {
    this.root.innerHTML = '';
    this.root.className = 'app';

    // sidebar
    this.sidebar = h('nav', 'sidebar');
    const brand = h('div', 'brand');
    brand.innerHTML = `<div class="brand-mark">${svgIcon(icons.atom, 26)}</div><div><div class="brand-name">LEX NATURAE</div><div class="brand-sub">laboratory of fundamental laws</div></div>`;
    this.sidebar.append(brand);
    const list = h('div', 'lab-list');
    this.labs.forEach((l, i) => {
      const a = h('a', 'lab-link');
      a.href = '#' + l.id;
      a.dataset.id = l.id;
      a.style.setProperty('--lab-accent', l.accent);
      a.innerHTML = `<span class="lab-icon">${svgIcon(l.icon, 20)}</span><span class="lab-text"><span class="lab-title">${l.short}</span><span class="lab-sub">${l.subtitle}</span></span><kbd>${i + 1 <= 9 ? 'Alt+' + (i + 1) : ''}</kbd>`;
      list.append(a);
    });
    this.sidebar.append(list);
    const foot = h('div', 'sidebar-foot');
    foot.innerHTML = `<div class="keys"><span><kbd>Space</kbd> play / pause</span><span><kbd>.</kbd> step</span><span><kbd>R</kbd> reset</span><span><kbd>1–9</kbd> tools</span><span><kbd>H</kbd> hide panels</span><span><kbd>Wheel</kbd> zoom · <kbd>RMB</kbd> pan</span></div>`;
    this.sidebar.append(foot);

    // viewport
    this.viewport = h('main', 'viewport');
    this.stage = h('div', 'stage');
    this.header = h('header', 'vp-header');
    this.palette = h('div', 'palette');
    this.hud = h('div', 'hud');
    const transport = h('div', 'transport');
    const btn = (icon: string, title: string, fn: () => void) => {
      const b = h('button', 'tbtn', svgIcon(icon, 18));
      b.title = title;
      b.addEventListener('click', fn);
      return b;
    };
    const resetBtn = btn('<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/>', 'Reset (R)', () => this.reset());
    this.playBtn = btn('', 'Play / pause (Space)', () => this.setPaused(!this.paused));
    this.playBtn.classList.add('play');
    const stepBtn = btn('<path d="M6 5v14l9-7Z"/><path d="M18 5v14"/>', 'Step one frame (.)', () => this.stepOnce());
    const speed = h('div', 'speed');
    const slower = btn('<path d="M15 6l-6 6 6 6"/>', 'Slower ( [ )', () => this.setSpeed(this.speedIdx - 1));
    const faster = btn('<path d="M9 6l6 6-6 6"/>', 'Faster ( ] )', () => this.setSpeed(this.speedIdx + 1));
    this.speedLabel = h('span', 'speed-label', '1×');
    speed.append(slower, this.speedLabel, faster);
    this.clockEl = h('span', 'clock', '');
    this.fpsEl = h('span', 'fps', '');
    const hudBtn = btn(icons.eye, 'Toggle measurements HUD', () => {
      this.hudVisible = !this.hudVisible;
      this.hud.classList.toggle('hidden', !this.hudVisible);
    });
    const shotBtn = btn('<rect x="3" y="6" width="18" height="14" rx="2"/><circle cx="12" cy="13" r="3.5"/><path d="M8 6l1.5-2.5h5L16 6"/>', 'Save screenshot', () => this.screenshot());
    const fsBtn = btn('<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>', 'Fullscreen (F)', () => this.fullscreen());
    transport.append(resetBtn, this.playBtn, stepBtn, h('span', 'sep'), speed, h('span', 'sep'), this.clockEl, h('span', 'grow'), this.fpsEl, hudBtn, shotBtn, fsBtn);
    this.statusEl = h('div', 'status');
    this.toastEl = h('div', 'toast');
    this.errorEl = h('div', 'error hidden');
    this.loadingEl = h('div', 'loading hidden', '<div class="spinner"></div><span>Assembling apparatus…</span>');
    this.viewport.append(this.stage, this.header, this.palette, this.hud, this.statusEl, transport, this.toastEl, this.errorEl, this.loadingEl);

    // inspector
    this.inspector = h('aside', 'inspector');
    const mk = (id: string, title: string, collapsed = false) => {
      const sec = h('section', 'insp-sec' + (collapsed ? ' collapsed' : ''));
      const head = h('div', 'insp-head', `<span>${title}</span><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M6 9l6 6 6-6"/></svg>`);
      head.addEventListener('click', () => sec.classList.toggle('collapsed'));
      const body = h('div', 'insp-body');
      sec.append(head, body);
      this.inspector.append(sec);
      this.sections[id] = body;
      return body;
    };
    mk('presets', 'Experiments');
    mk('params', 'Parameters');
    mk('plots', 'Instruments');
    mk('theory', 'Governing laws');
    mk('about', 'About this lab', true);

    this.tipEl = h('div', 'floating-tip hidden');
    this.root.append(this.sidebar, this.viewport, this.inspector, this.tipEl);
    this.updatePlayBtn();
    this.buildIntro();
  }

  private buildIntro() {
    let seen = false;
    try {
      seen = localStorage.getItem('lex-naturae-intro') === '1';
    } catch {
      /* private mode */
    }
    if (seen || location.hash.length > 1 || location.search.includes('lab=')) return;
    const ov = h('div', 'intro');
    const cards = this.labs
      .map((l) => `<a class="intro-lab" href="#${l.id}" style="--lab-accent:${l.accent}"><span class="lab-icon">${svgIcon(l.icon, 22)}</span><span><b>${l.title}</b><small>${l.subtitle}</small></span></a>`)
      .join('');
    ov.innerHTML = `<div class="intro-card">
      <div class="intro-mark">${svgIcon(icons.atom, 44)}</div>
      <h2>LEX NATURAE</h2>
      <p class="intro-tag">A laboratory of the fundamental laws of nature</p>
      <p class="intro-text">Nine instruments, each solving the real governing equations numerically, in your browser, in real time.
      Pick an experiment, change the constants of nature, break things, and measure what happens.</p>
      <div class="intro-grid">${cards}</div>
      <button class="pbtn intro-go">Enter the laboratory</button>
      <p class="intro-keys"><kbd>Space</kbd> pause · <kbd>R</kbd> reset · <kbd>1–9</kbd> tools · <kbd>Wheel</kbd> zoom · <kbd>Right-drag</kbd> pan · <kbd>H</kbd> hide panels</p>
    </div>`;
    const close = () => {
      ov.classList.add('closing');
      setTimeout(() => ov.remove(), 300);
      try {
        localStorage.setItem('lex-naturae-intro', '1');
      } catch {
        /* ignore */
      }
    };
    ov.querySelector('.intro-go')!.addEventListener('click', close);
    ov.querySelectorAll('.intro-lab').forEach((a) => a.addEventListener('click', close));
    ov.addEventListener('click', (e) => {
      if (e.target === ov) close();
    });
    this.root.append(ov);
  }

  // ───────────────────────────────────────────── routing
  private route() {
    const id = location.hash.replace('#', '') || new URLSearchParams(location.search).get('lab') || this.labs[0].id;
    const entry = this.labs.find((l) => l.id === id) ?? this.labs[0];
    if (entry !== this.entry) void this.open(entry);
  }

  private async open(entry: LabEntry) {
    const token = ++this.openToken;
    this.teardown();
    this.entry = entry;
    document.documentElement.style.setProperty('--accent', entry.accent);
    document.title = `${entry.title} — Lex Naturae`;
    this.sidebar.querySelectorAll<HTMLElement>('.lab-link').forEach((a) => a.classList.toggle('active', a.dataset.id === entry.id));
    this.header.innerHTML = `<div class="vp-title"><span class="vp-icon">${svgIcon(entry.icon, 22)}</span><div><h1>${entry.title}</h1><p>${entry.subtitle}</p></div></div><div class="vp-law">${tex(entry.headline, false)}</div>`;
    this.loadingEl.classList.remove('hidden');
    let lab: Lab;
    try {
      const mod = await entry.load();
      if (token !== this.openToken) return;
      lab = mod.default();
    } catch (err) {
      this.loadingEl.classList.add('hidden');
      this.showError(err);
      return;
    }
    this.loadingEl.classList.add('hidden');
    this.lab = lab;
    this.failed = false;
    this.errorEl.classList.add('hidden');
    this.buildInspector(lab);
    this.buildPalette(lab);
    this.paused = false;
    this.updatePlayBtn();
    try {
      lab.mount(this.hostApi());
      const r = this.stage.getBoundingClientRect();
      lab.resize(Math.max(1, r.width), Math.max(1, r.height), this.dpr);
      if (lab.presets.length) {
        this.currentPreset = lab.presets[0].id;
        lab.loadPreset(this.currentPreset);
        this.markPreset();
      }
    } catch (err) {
      this.showError(err);
    }
    this.refreshHud();
  }

  private teardown() {
    if (this.lab) {
      try {
        this.lab.unmount();
      } catch (e) {
        console.error(e);
      }
    }
    this.lab = null;
    this.plots.forEach((p) => p.remove());
    this.plots = [];
    this.controls.clear();
    this.params = {};
    this.stage.innerHTML = '';
    this.statusOverride = null;
    this.hud.innerHTML = '';
    this.clockEl.textContent = '';
  }

  private hostApi(): LabHost {
    // eslint-disable-next-line @typescript-eslint/no-this-alias
    const app = this;
    return {
      container: this.stage,
      params: this.params,
      get tool() {
        return app.tool;
      },
      setTool: (id) => this.setTool(id),
      setParam: (k, v, silent) => this.setParam(k, v, silent),
      setParamVisible: (k, vis) => {
        const c = this.controls.get(k);
        if (c) c.row.classList.toggle('hidden', !vis);
      },
      createPlot: (opts: PlotOptions): Plot => {
        const p = new PlotView(opts);
        this.sections.plots.append(p.el);
        this.sections.plots.parentElement!.classList.remove('empty');
        this.plots.push(p);
        return p;
      },
      toast: (m) => this.toast(m),
      get paused() {
        return app.paused;
      },
      setPaused: (p) => this.setPaused(p),
      get timeScale() {
        return SPEEDS[app.speedIdx];
      },
      setStatus: (t) => {
        this.statusOverride = t;
        this.updateStatus();
      },
      get dpr() {
        return app.dpr;
      },
    };
  }

  // ───────────────────────────────────────────── inspector
  private buildInspector(lab: Lab) {
    const S = this.sections;
    // presets
    S.presets.innerHTML = '';
    const grid = h('div', 'preset-grid');
    for (const p of lab.presets) {
      const b = h('button', 'preset');
      b.dataset.id = p.id;
      b.innerHTML = `<span class="preset-label">${p.label}</span>${p.description ? `<span class="preset-desc">${p.description}</span>` : ''}`;
      b.addEventListener('click', () => {
        this.currentPreset = p.id;
        this.markPreset();
        this.failed = false;
        this.errorEl.classList.add('hidden');
        try {
          lab.loadPreset(p.id);
        } catch (e) {
          this.showError(e);
        }
        this.refreshHud();
      });
      grid.append(b);
    }
    S.presets.append(grid);
    S.presets.parentElement!.classList.toggle('hidden', lab.presets.length === 0);

    // params
    S.params.innerHTML = '';
    let group: string | undefined = '\u0000';
    let block: HTMLElement = S.params;
    for (const def of lab.params) {
      if ((def.group ?? '') !== group) {
        group = def.group ?? '';
        block = h('div', 'param-block');
        if (group) block.append(h('div', 'param-group', group));
        S.params.append(block);
      }
      if (def.type !== 'button') this.params[def.key] = def.value;
      const c = this.buildControl(def);
      if (def.hidden) c.row.classList.add('hidden');
      this.controls.set(def.key, c);
      block.append(c.row);
    }
    S.params.parentElement!.classList.toggle('hidden', lab.params.length === 0);

    // plots
    S.plots.innerHTML = '';
    S.plots.parentElement!.classList.add('empty');

    // theory
    S.theory.innerHTML = '';
    for (const eq of lab.equations) {
      const card = h('div', 'eq-card');
      card.innerHTML = `<div class="eq-name">${eq.name}</div><div class="eq-tex">${tex(eq.tex)}</div>${eq.caption ? `<div class="eq-cap">${eq.caption}</div>` : ''}`;
      S.theory.append(card);
    }
    S.about.innerHTML = lab.about;
  }

  private buildControl(def: ParamDef): ParamControl {
    const row = h('div', 'param param-' + def.type);
    if (def.help) row.title = def.help;
    const commit = (v: ParamValue) => {
      this.params[def.key] = v;
      try {
        this.lab?.onParam?.(def.key, v);
      } catch (e) {
        this.showError(e);
      }
    };
    switch (def.type) {
      case 'range': {
        const top = h('div', 'param-top');
        const label = h('label', '', def.label);
        const val = h('span', 'param-val');
        top.append(label, val);
        const input = h('input');
        input.type = 'range';
        const log = def.scale === 'log';
        const toSlider = (v: number) => (log ? (Math.log(v / def.min) / Math.log(def.max / def.min)) * 1000 : v);
        const fromSlider = (s: number) => {
          if (!log) return s;
          const v = def.min * Math.pow(def.max / def.min, s / 1000);
          return +v.toPrecision(3);
        };
        if (log) {
          input.min = '0';
          input.max = '1000';
          input.step = '1';
        } else {
          input.min = String(def.min);
          input.max = String(def.max);
          input.step = String(def.step ?? (def.max - def.min) / 200);
        }
        const paint = (v: number) => {
          val.textContent = fmtParam(def, v);
          const frac = (toSlider(v) - +input.min) / (+input.max - +input.min);
          input.style.setProperty('--fill', `${Math.max(0, Math.min(1, frac)) * 100}%`);
        };
        input.value = String(toSlider(def.value));
        paint(def.value);
        input.addEventListener('input', () => {
          const v = fromSlider(+input.value);
          paint(v);
          commit(v);
        });
        label.addEventListener('dblclick', () => {
          input.value = String(toSlider(def.value));
          paint(def.value);
          commit(def.value);
        });
        row.append(top, input);
        return {
          def,
          row,
          set: (v) => {
            input.value = String(toSlider(+v));
            paint(+v);
          },
        };
      }
      case 'toggle': {
        const label = h('label', 'toggle');
        const input = h('input');
        input.type = 'checkbox';
        input.checked = def.value;
        label.append(input, h('span', 'switch'), h('span', 'toggle-label', def.label));
        input.addEventListener('change', () => commit(input.checked));
        row.append(label);
        return { def, row, set: (v) => (input.checked = !!v) };
      }
      case 'select': {
        const label = h('label', '', def.label);
        const sel = h('select');
        for (const o of def.options) {
          const opt = h('option');
          opt.value = o.value;
          opt.textContent = o.label;
          sel.append(opt);
        }
        sel.value = def.value;
        sel.addEventListener('change', () => commit(sel.value));
        row.append(label, sel);
        return { def, row, set: (v) => (sel.value = String(v)) };
      }
      case 'button': {
        const b = h('button', 'pbtn', def.label);
        b.addEventListener('click', () => commit(true));
        row.append(b);
        return { def, row, set: () => {} };
      }
    }
  }

  private setParam(key: string, v: ParamValue, silent = false) {
    this.params[key] = v;
    this.controls.get(key)?.set(v);
    if (!silent) {
      try {
        this.lab?.onParam?.(key, v);
      } catch (e) {
        this.showError(e);
      }
    }
  }

  private markPreset() {
    this.sections.presets.querySelectorAll<HTMLElement>('.preset').forEach((b) => b.classList.toggle('active', b.dataset.id === this.currentPreset));
  }

  // ───────────────────────────────────────────── tools
  private buildPalette(lab: Lab) {
    this.palette.innerHTML = '';
    lab.tools.forEach((t, i) => {
      const b = h('button', 'tool', svgIcon(t.icon, 20));
      b.dataset.id = t.id;
      b.addEventListener('mouseenter', () => {
        const r = b.getBoundingClientRect();
        this.tipEl.innerHTML = `<b>${t.label}</b><kbd>${i + 1}</kbd><div style="margin-top:4px">${t.hint}</div>`;
        this.tipEl.style.left = r.right + 10 + 'px';
        this.tipEl.style.top = r.top + 'px';
        this.tipEl.classList.remove('hidden');
      });
      b.addEventListener('mouseleave', () => this.tipEl.classList.add('hidden'));
      b.addEventListener('click', () => this.setTool(t.id));
      this.palette.append(b);
    });
    this.palette.classList.toggle('hidden', lab.tools.length === 0);
    this.tool = lab.tools[0]?.id ?? '';
    this.markTool();
  }

  private setTool(id: string) {
    if (!this.lab) return;
    this.tool = id;
    this.markTool();
    try {
      this.lab.onTool?.(id);
    } catch (e) {
      this.showError(e);
    }
  }

  private markTool() {
    this.palette.querySelectorAll<HTMLElement>('.tool').forEach((b) => b.classList.toggle('active', b.dataset.id === this.tool));
    this.updateStatus();
  }

  private updateStatus() {
    const t = this.lab?.tools.find((x) => x.id === this.tool);
    const txt = this.statusOverride ?? (t ? `<b>${t.label}</b> — ${t.hint}` : '');
    this.statusEl.innerHTML = txt;
    this.statusEl.classList.toggle('hidden', !txt);
  }

  // ───────────────────────────────────────────── transport
  private setPaused(p: boolean) {
    this.paused = p;
    this.updatePlayBtn();
  }

  private updatePlayBtn() {
    this.playBtn.innerHTML = this.paused ? svgIcon('<path d="M7 4.5v15l12-7.5Z" fill="currentColor"/>', 18) : svgIcon('<rect x="6" y="4.5" width="4" height="15" rx="1" fill="currentColor"/><rect x="14" y="4.5" width="4" height="15" rx="1" fill="currentColor"/>', 18);
    this.playBtn.classList.toggle('paused', this.paused);
  }

  private setSpeed(i: number) {
    this.speedIdx = Math.max(0, Math.min(SPEEDS.length - 1, i));
    const s = SPEEDS[this.speedIdx];
    this.speedLabel.textContent = (s < 1 ? s.toString().replace(/^0/, '') : s) + '×';
  }

  private reset() {
    if (!this.lab) return;
    this.failed = false;
    this.errorEl.classList.add('hidden');
    try {
      this.lab.reset();
    } catch (e) {
      this.showError(e);
    }
    this.plots.forEach((p) => p.clear());
    this.refreshHud();
  }

  private stepOnce() {
    if (!this.lab) return;
    this.setPaused(true);
    try {
      this.lab.update((1 / 60) * SPEEDS[this.speedIdx]);
    } catch (e) {
      this.showError(e);
    }
    this.refreshHud();
  }

  private frame(t: number) {
    requestAnimationFrame((tt) => this.frame(tt));
    const dt = this.lastT ? Math.min((t - this.lastT) / 1000, 1 / 20) : 1 / 60;
    this.lastT = t;
    this.fpsAcc += dt;
    this.fpsN++;
    if (this.fpsAcc > 0.5) {
      this.fpsEl.textContent = `${Math.round(this.fpsN / this.fpsAcc)} fps`;
      this.fpsAcc = 0;
      this.fpsN = 0;
    }
    const lab = this.lab;
    if (!lab || this.failed) return;
    try {
      if (!this.paused) lab.update(dt * SPEEDS[this.speedIdx]);
      lab.render();
    } catch (e) {
      this.showError(e);
      return;
    }
    this.hudTimer += dt;
    if (this.hudTimer > 0.125) {
      this.hudTimer = 0;
      this.refreshHud();
    }
  }

  private refreshHud() {
    const lab = this.lab;
    if (!lab) return;
    let rs: ReturnType<Lab['readouts']> = [];
    try {
      rs = lab.readouts();
    } catch (e) {
      console.error(e);
    }
    // reuse nodes to avoid layout churn
    const kids = this.hud.children;
    while (kids.length > rs.length) kids[kids.length - 1].remove();
    rs.forEach((r, i) => {
      let el = kids[i] as HTMLElement | undefined;
      if (!el) {
        el = h('div', 'ro', '<span class="ro-l"></span><span class="ro-v"></span>');
        this.hud.append(el);
      }
      (el.firstChild as HTMLElement).textContent = r.label;
      const v = el.lastChild as HTMLElement;
      v.innerHTML = `${r.value}${r.unit ? `<small>${r.unit}</small>` : ''}`;
      v.style.color = r.color ?? '';
    });
    this.hud.classList.toggle('empty', rs.length === 0);
    if (lab.clock) {
      try {
        this.clockEl.textContent = lab.clock();
      } catch {
        /* ignore */
      }
    }
  }

  private resize() {
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    const r = this.stage.getBoundingClientRect();
    if (this.lab && r.width > 0 && r.height > 0) {
      try {
        this.lab.resize(r.width, r.height, this.dpr);
      } catch (e) {
        this.showError(e);
      }
    }
  }

  // ───────────────────────────────────────────── misc
  private onKey(e: KeyboardEvent) {
    const tgt = e.target as HTMLElement;
    if (tgt && (tgt.tagName === 'INPUT' || tgt.tagName === 'SELECT' || tgt.tagName === 'TEXTAREA')) {
      if (!(tgt instanceof HTMLInputElement && (tgt.type === 'range' || tgt.type === 'checkbox'))) return;
    }
    if (e.altKey && /^Digit[1-9]$/.test(e.code)) {
      const i = +e.code.slice(5) - 1;
      if (this.labs[i]) location.hash = this.labs[i].id;
      e.preventDefault();
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (this.lab?.onKey?.(e)) return;
    if (e.code === 'Space') {
      this.setPaused(!this.paused);
      e.preventDefault();
    } else if (e.key === '.') this.stepOnce();
    else if (e.key === 'r' || e.key === 'R') this.reset();
    else if (e.key === '[') this.setSpeed(this.speedIdx - 1);
    else if (e.key === ']') this.setSpeed(this.speedIdx + 1);
    else if (e.key === 'h' || e.key === 'H') this.root.classList.toggle('zen');
    else if (e.key === 'f' || e.key === 'F') this.fullscreen();
    else if (/^[1-9]$/.test(e.key)) {
      const t = this.lab?.tools[+e.key - 1];
      if (t) this.setTool(t.id);
    }
  }

  private toast(msg: string) {
    this.toastEl.textContent = msg;
    this.toastEl.classList.remove('show');
    void this.toastEl.offsetWidth;
    this.toastEl.classList.add('show');
  }

  private showError(err: unknown) {
    console.error(err);
    this.failed = true;
    const msg = err instanceof Error ? `${err.message}\n\n${err.stack ?? ''}` : String(err);
    this.errorEl.innerHTML = '';
    const title = h('div', 'error-title', 'The apparatus failed');
    const pre = h('pre');
    pre.textContent = msg;
    const retry = h('button', 'pbtn', 'Reset experiment');
    retry.addEventListener('click', () => this.reset());
    this.errorEl.append(title, pre, retry);
    this.errorEl.classList.remove('hidden');
  }

  private screenshot() {
    const canvases = Array.from(this.stage.querySelectorAll('canvas'));
    if (!canvases.length) return;
    const base = canvases[0];
    const out = document.createElement('canvas');
    out.width = base.width;
    out.height = base.height;
    const ctx = out.getContext('2d')!;
    ctx.fillStyle = '#05070b';
    ctx.fillRect(0, 0, out.width, out.height);
    for (const c of canvases) ctx.drawImage(c, 0, 0, out.width, out.height);
    const a = document.createElement('a');
    a.download = `lex-naturae-${this.entry?.id ?? 'lab'}-${Date.now()}.png`;
    a.href = out.toDataURL('image/png');
    a.click();
    this.toast('Screenshot saved');
  }

  private fullscreen() {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void this.viewport.requestFullscreen?.();
  }
}
