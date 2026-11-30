/**
 * Asynchronous GPU → CPU readback with pixel-pack buffers and fences, so that
 * probes and statistics never stall the pipeline. Falls back to a synchronous
 * readPixels if PBOs misbehave.
 */
import type { FBO } from '../../core/gl';

interface Pending {
  buf: WebGLBuffer;
  sync: WebGLSync;
  n: number;
  cb: (d: Float32Array) => void;
}

export class AsyncReadback {
  private pending: Pending[] = [];
  private pool: WebGLBuffer[] = [];
  private broken = false;

  constructor(private gl: WebGL2RenderingContext) {}

  get busy() {
    return this.pending.length;
  }

  read(fbo: FBO, w: number, h: number, cb: (d: Float32Array) => void) {
    const gl = this.gl;
    const n = w * h * 4;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fb);
    if (this.broken) {
      const d = new Float32Array(n);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, d);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      cb(d);
      return;
    }
    if (this.pending.length > 12) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return;
    }
    const buf = this.pool.pop() ?? gl.createBuffer()!;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buf);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, n * 4, gl.STREAM_READ);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!sync) {
      this.broken = true;
      this.pool.push(buf);
      return;
    }
    this.pending.push({ buf, sync, n, cb });
  }

  poll() {
    const gl = this.gl;
    while (this.pending.length) {
      const p = this.pending[0];
      const st = gl.getSyncParameter(p.sync, gl.SYNC_STATUS);
      if (st !== gl.SIGNALED) break;
      this.pending.shift();
      gl.deleteSync(p.sync);
      const d = new Float32Array(p.n);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, p.buf);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, d);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      this.pool.push(p.buf);
      try {
        p.cb(d);
      } catch (e) {
        console.error(e);
      }
    }
  }

  dispose() {
    const gl = this.gl;
    for (const p of this.pending) {
      gl.deleteSync(p.sync);
      gl.deleteBuffer(p.buf);
    }
    for (const b of this.pool) gl.deleteBuffer(b);
    this.pending = [];
    this.pool = [];
  }
}
