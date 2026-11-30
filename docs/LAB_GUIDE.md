# Lab author guide — LEX NATURAE

LEX NATURAE is a browser physics sandbox: Vite + **vanilla TypeScript** (strict, no framework), Canvas 2D and WebGL2. The host shell already exists. **Your job is to build one laboratory.** It must be scientifically faithful, look beautiful, run at 60 fps, and be fun to play with.

## Files you own

* `src/labs/<id>/index.ts` must `export default function createLab(): Lab`. Right now it is a placeholder copied from `src/labs/_template/index.ts`. Read that template first: it is a small but complete example of the whole contract.
* You may add as many files as you like under `src/labs/<id>/`, for example `engine.ts`, `render.ts`, `presets.ts`, shaders, or a Web Worker loaded with `new Worker(new URL('./sim.worker.ts', import.meta.url), { type: 'module' })`.
* **Do not edit anything outside your folder.** That includes `src/core/*`, `src/registry.ts`, styles and package.json. Other agents are working in parallel on the other labs. If you think the core needs a change, put it in your final report instead.
* Add no npm dependencies. Write the physics yourself.

## Read these first

* `src/core/types.ts` defines the full contract: `Lab`, `LabHost`, `ParamDef`, `ToolDef`, `PlotOptions`, `Readout` and `EquationDef`. Every field is documented there.
* `src/core/camera.ts` has `Camera2D`, a world↔screen transform with wheel zoom and right/middle-drag pan, plus `drawWorldGrid`.
* `src/core/math.ts` has `fmt`, `fixed`, `drift`, `rk4`, `rng`, `colormap` (LUTs), `hsl` and `CONST` (SI constants).
* `src/core/gl.ts` has the WebGL2 helpers: `Program`, `FBO`, `DoubleFBO`, `FullscreenQuad`, `glCaps`, `FULLSCREEN_VS` and GLSL colormaps (`GLSL.colormaps`).
* `src/core/icons.ts` is a library of 24×24 SVG icons for tools. You can also pass your own inner SVG markup in the same stroke style.
* `src/registry.ts` holds your lab's id, title, accent colour and headline equation. These are already set and read-only for you.
* `src/styles.css` defines the look: a dark scientific-instrument UI with a per-lab `--accent` colour.

## How the host behaves

* The host builds the UI from your `params`, `tools`, `presets`, `equations` and `about`. It calls `mount(host)`, then `resize(w, h, dpr)`, then `loadPreset(presets[0].id)`.
* Every animation frame it calls `update(dt)` (unless paused) and then `render()`.
  * `dt` is real elapsed time × the user's speed multiplier (0.05×–8×). It is clamped so that real time is at most 1/20 s.
  * **Do your own fixed-step sub-stepping inside `update`.** Use an accumulator and a fixed `h`, and cap the work per frame so the tab never freezes. Physical accuracy matters: prefer symplectic or RK4 integrators wherever energy should be conserved.
* `host.params[key]` always holds the live value. `onParam(key, value)` fires when the user changes a value. Button params fire `onParam(key, true)`.
* `host.tool` is the active tool id. The user switches tools with the palette or number keys 1–9, and `onTool(id)` fires.
* The host already uses these keys: **Space** (pause), **.** (step), **R** (reset → `lab.reset()`), **[ ]** (speed), **H**, **F** and **1–9**. Your `onKey` runs first; return true to consume a key.
* `readouts()` is polled at about 8 Hz and shown in the floating HUD at top-right. Show 4–9 meaningful live measurements, such as conserved quantities and their drift, temperatures or counts. Return already-formatted strings (use `fmt`).
* `clock()` returns the sim-time string shown in the transport bar.
* `host.createPlot(...)` adds a live chart to the inspector's *Instruments* section. Use 1–3 charts that teach something, for example energy over time, a histogram against the theoretical distribution, or a phase portrait. Throttle pushes to about 10–20 Hz.
* Exceptions thrown from your methods are caught, and an error panel is shown over the viewport. Do not let that happen.

## Canvas and interaction

* Create your canvas(es) in `mount` and append them to `host.container`. The CSS already makes `canvas` children fill it absolutely.
* In `resize`, set `canvas.width = round(w * dpr)` and `canvas.height = round(h * dpr)`.
* For WebGL, create the context with `{ antialias: true/false, preserveDrawingBuffer: true }`. The screenshot button reads the canvas pixels.
* You may layer a 2D overlay canvas over a WebGL canvas. Add the overlay last, and give it `pointer-events: none` if the GL canvas handles input.
* Use pointer events: `pointerdown/move/up` with `setPointerCapture`.
  * The **left button** applies the active tool.
  * **Right/middle drag pans and the wheel zooms.** `Camera2D.attach()` does this, where a zoomable world makes sense.
  * Remove every listener in `unmount`.
* Leave visual room for the host overlays:
  * the header at top-left and top-right, about 70 px tall
  * the tool palette at left-centre, about 60 px wide
  * the HUD at top-right below the header, about 200×200 px
  * the transport bar at bottom-centre, about 60 px tall
  * Frame your default camera so the action sits in the central area.
* The background should be near-black (`#05070b` family) so the lab blends with the shell. Draw with care:
  * glow (`globalCompositeOperation = 'lighter'`, radial gradients)
  * anti-aliased lines, trails, subtle grids
  * labels in `10–11px "JetBrains Mono"` or `Inter`
  * The lab's accent colour is in the registry; read it via `getComputedStyle(document.documentElement).getPropertyValue('--accent')`.
* While the user drags, show helpful overlays. Examples: velocity arrows with magnitude labels when slinging, field values under a probe cursor, distance labels for a ruler.

## Content requirements

* **Presets (6–10)** are curated experiments that each demonstrate a law or phenomenon and look spectacular. Each needs a short `description`. The first preset is the opening scene and must be impressive immediately.
* **Equations (4–8)** are the governing laws in LaTeX (KaTeX), each with a caption explaining it in plain words. These are shown under *Governing laws*.
* **`about`** is 2–4 `<p>`s, optionally with a `<ul>`. Cover what is simulated, which numerical method is used and why, what is approximated, and 3–4 concrete "try this" experiments.
* **Parameters** are grouped with `group`. Give units and sensible ranges, and use log scale for quantities that span decades. Changing a param should take effect live where physically meaningful; otherwise apply it on the next reset and say so in `help`.
* **Tools (4–9)** cover interaction such as drag, spawn, draw, erase, probe or measure. Each tool's `hint` tells the user exactly what the mouse does.

## Quality bar

* Units and correctness matter. Conserved quantities should be conserved, to within the integrator's error, when they physically should be. Show the drift in the HUD where relevant.
* Avoid allocation in hot loops: use typed arrays and preallocated scratch space. Aim for 60 fps on an integrated GPU. If a simulation is heavy, scale its resolution or particle count with a "quality" param.
* Stay robust:
  * no NaN explosions; clamp and soften singularities
  * handle resize at any time
  * handle zero-size viewports
  * never throw from `update` or `render`
  * cope with presets being loaded mid-drag
* TypeScript must pass `strict` and `noUnusedLocals`.

## How to verify (required)

1. **Typecheck:** run `npx tsc --noEmit` in `c:\Users\Administrator\Desktop\gemimi\lex-naturae`. Other labs are being written concurrently, so filter the output to lines containing `src/labs/<id>/` and fix all of yours. Ignore errors in other folders.
2. **Physics check:** where practical, run a headless check of the engine with Node 24, which can run `.ts` files directly via type stripping: `node path/to/check.ts`. For this to work, keep your engine free of DOM imports and use `import type` for types. Example checks: the energy drift of an orbit, or a period compared with theory. Put such scripts in `src/labs/<id>/` with names ending in `.check.ts`. The `.check.ts` suffix is fine as long as they typecheck; alternatively, place them in the artifact/scratch dir.
3. **Visual check:**
   * A Vite dev server with HMR is already running at **http://localhost:5176/**. Open your lab directly at `http://localhost:5176/#<id>`. Do not start another server on 5176.
   * Use the `browser` subagent (Model "flash") to take screenshots and read console errors.
   * Ask it to load your page, wait, screenshot, click through **every preset** and screenshot each, try each tool with a few drags, and report console errors and anything that looks broken or ugly.
   * Iterate until the result is genuinely impressive and error-free.

## Final report

Reply with:

* the files you created
* features, presets and tools
* the physics methods used
* the results of your physics check, with numbers
* any known limitations
* any core changes you recommend
