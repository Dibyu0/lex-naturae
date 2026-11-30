/**
 * LEX NATURAE — core plugin contract.
 *
 * Every laboratory ("lab") is a self-contained module that default-exports a
 * factory `() => Lab`. The host owns the page chrome (sidebar, inspector,
 * transport bar, tool palette, HUD, plots) and the animation loop; the lab
 * owns its canvas(es), its physics and its pointer interaction.
 */

export type ParamValue = number | boolean | string;

interface ParamBase {
  /** unique key within the lab */
  key: string;
  label: string;
  /** section header in the inspector; params with the same group are listed together */
  group?: string;
  /** tooltip text */
  help?: string;
  /** start hidden (toggle at runtime with host.setParamVisible) */
  hidden?: boolean;
}

export interface RangeParam extends ParamBase {
  type: 'range';
  min: number;
  max: number;
  step?: number;
  value: number;
  unit?: string;
  /** 'log' maps the slider logarithmically (min must be > 0) */
  scale?: 'linear' | 'log';
  /** digits shown in the value label (default: auto) */
  digits?: number;
}
export interface ToggleParam extends ParamBase {
  type: 'toggle';
  value: boolean;
}
export interface SelectParam extends ParamBase {
  type: 'select';
  value: string;
  options: { value: string; label: string }[];
}
/** A push-button; clicking calls lab.onParam(key, true). */
export interface ButtonParam extends ParamBase {
  type: 'button';
}
export type ParamDef = RangeParam | ToggleParam | SelectParam | ButtonParam;

export interface ToolDef {
  id: string;
  label: string;
  /** inner SVG markup for a 24x24 viewBox, stroke="currentColor" style (see core/icons.ts) */
  icon: string;
  /** one-line usage hint shown in the status bar when the tool is active */
  hint: string;
}

export interface PresetDef {
  id: string;
  label: string;
  description?: string;
}

export interface Readout {
  label: string;
  value: string;
  unit?: string;
  /** optional css color for the value */
  color?: string;
}

export interface EquationDef {
  /** e.g. "Newton's law of universal gravitation" */
  name: string;
  /** LaTeX, rendered with KaTeX in display mode */
  tex: string;
  /** short explanation (plain text or simple HTML) */
  caption?: string;
}

export interface PlotSeries {
  name: string;
  color: string;
  /** dashed line (e.g. theoretical curves) */
  dashed?: boolean;
  /** 'xy' plots only: draw as dots (scatter / Poincaré sections) instead of a polyline */
  points?: boolean;
}

export interface PlotOptions {
  title: string;
  /** 'line' = streaming time series (push), 'xy' = full data replace (setSeries), 'histogram' */
  type: 'line' | 'xy' | 'histogram';
  series?: PlotSeries[];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  /** for 'line': number of samples retained */
  maxPoints?: number;
  /** fixed y range; otherwise autoscale */
  yMin?: number;
  yMax?: number;
  /** fixed x range for 'xy'; otherwise autoscale */
  xMin?: number;
  xMax?: number;
  /** draw x/y with equal aspect (phase portraits) */
  equalAspect?: boolean;
}

export interface Plot {
  readonly el: HTMLElement;
  /** 'line': append a sample: x (usually time) and one y per series */
  push(x: number, ys: number[]): void;
  /** 'xy': replace data of series i */
  setSeries(i: number, xs: ArrayLike<number>, ys: ArrayLike<number>): void;
  /** 'histogram': bins over [min,max]; optional theoretical overlay curve f(x) in same units as bins */
  setHistogram(bins: ArrayLike<number>, min: number, max: number, overlay?: (x: number) => number): void;
  clear(): void;
  setTitle(title: string): void;
  remove(): void;
}

/** API the host exposes to a mounted lab. */
export interface LabHost {
  /** absolutely-positioned viewport element; append your canvas(es) here, filling it */
  readonly container: HTMLElement;
  /** live parameter values keyed by ParamDef.key (kept in sync with the UI) */
  readonly params: Record<string, ParamValue>;
  readonly tool: string;
  setTool(id: string): void;
  /** programmatically set a parameter; updates the UI. Fires lab.onParam unless silent */
  setParam(key: string, value: ParamValue, silent?: boolean): void;
  setParamVisible(key: string, visible: boolean): void;
  /** create a plot in the inspector's Instruments section (removed automatically on unmount) */
  createPlot(opts: PlotOptions): Plot;
  /** transient notification */
  toast(message: string): void;
  readonly paused: boolean;
  setPaused(paused: boolean): void;
  /** host time multiplier (already applied to dt passed to update) */
  readonly timeScale: number;
  /** override the status line text (pass null to restore the tool hint) */
  setStatus(text: string | null): void;
  /** device pixel ratio (clamped to 2) */
  readonly dpr: number;
}

export interface Lab {
  params: ParamDef[];
  tools: ToolDef[];
  presets: PresetDef[];
  equations: EquationDef[];
  /** HTML paragraph(s) explaining the lab and how to experiment */
  about: string;
  /** called once after the host has built the UI; host.params are populated with defaults */
  mount(host: LabHost): void;
  /** release listeners, GL contexts, workers… The host removes container children for you. */
  unmount(): void;
  /** CSS-pixel size of the viewport; set canvas.width = w*dpr etc. Called once right after mount. */
  resize(width: number, height: number, dpr: number): void;
  /** advance the simulation by dt seconds of *sim* time (already clamped and time-scaled). Do your own sub-stepping. */
  update(dt: number): void;
  /** draw the current state; called every animation frame, also while paused */
  render(): void;
  /** called when the user changes a parameter (or presses a button param) */
  onParam?(key: string, value: ParamValue): void;
  /** called when the active tool changes */
  onTool?(id: string): void;
  loadPreset(id: string): void;
  /** restart the current preset */
  reset(): void;
  /** polled ~8 Hz to fill the HUD */
  readouts(): Readout[];
  /** formatted simulation clock, e.g. "t = 3.21 s" */
  clock?(): string;
  /** keyboard shortcut hook; return true if handled */
  onKey?(e: KeyboardEvent): boolean;
}

export interface LabEntry {
  id: string;
  title: string;
  /** short sidebar label */
  short: string;
  subtitle: string;
  /** headline law shown in the viewport header (LaTeX) */
  headline: string;
  accent: string;
  icon: string;
  load: () => Promise<{ default: () => Lab }>;
}
