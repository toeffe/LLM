import createScalar from './wasm/ratna.mjs';
import createSIMD from './wasm/ratna-simd.mjs';
// A tiny module returning i8x16.splat(0); validation does not instantiate or execute it.
export const simdSupported = () => WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,8,1,6,0,65,0,253,15,11]));
export const CHUNK = 5120;
export const MAX_SECONDS = 30;

// One engine belongs to one Worker. Model bytes are borrowed by C until close().
export class RatnaEngine {
  static async create(bytes, options = {}) {
    const start = performance.now();
    const e = new RatnaEngine();
    const {variant = 'auto', ...moduleOptions} = options;
    const simd = variant === 'simd' || (variant === 'auto' && simdSupported());
    e.variant = simd ? 'simd' : 'scalar';
    e.m = await (simd ? createSIMD : createScalar)(moduleOptions);
    e.ctx = e.stream = e.weights = e.audio = e.slot = e.err = 0;
    try {
      e.slot = e.alloc(4); e.err = e.alloc(512);
      e.weights = e.alloc(bytes.byteLength);
      e.m.HEAPU8.set(new Uint8Array(bytes.buffer ?? bytes, bytes.byteOffset ?? 0, bytes.byteLength), e.weights);
      const st = e.m._ratna_create_from_memory(e.weights, bytes.byteLength, 0, e.slot, e.err, 512);
      if (st) throw new Error(`Model load (${st}): ${e.m.UTF8ToString(e.err)}`);
      e.ctx = e.ptr();
      if (e.m._ratna_sample_rate(e.ctx) !== 16000) throw new Error('Expected a 16 kHz model');
      e.check(e.m._ratna_stream_create(e.ctx, e.slot)); e.stream = e.ptr();
      e.audio = e.alloc(MAX_SECONDS * 16000 * 4);
      e.loadMs = performance.now() - start;
      e.kernel = e.m.UTF8ToString(e.m._ratna_kernel_name(e.ctx));
      e.begin();
      return e;
    } catch (error) { e.close(); throw error; }
  }
  alloc(n) { const p = this.m._malloc(n); if (!p) throw new Error(`Out of WASM memory (${n} bytes)`); return p; }
  ptr() { return this.m.HEAPU32[this.slot >>> 2]; }
  check(st, stream = false) {
    if (st) throw new Error(`ratna (${st}): ${this.m.UTF8ToString(stream ? this.m._ratna_stream_last_error(this.stream) : this.m._ratna_last_error(this.ctx))}`);
  }
  text(fn, owner, ...args) {
    this.check(fn(owner, ...args, this.slot), owner === this.stream);
    return this.m.UTF8ToString(this.ptr());
  }
  begin() {
    this.check(this.m._ratna_stream_reset(this.stream), true);
    this.n = this.streamMs = this.fullMs = 0; this.done = false;
  }
  accept(pcm) {
    if (this.done) throw new Error('Utterance already finished');
    if (!(pcm instanceof Float32Array) || pcm.length > CHUNK) throw new Error('Expected at most 5120 float32 samples');
    if (this.n + pcm.length > MAX_SECONDS * 16000) throw new Error('Recording limit is 30 seconds. Start a new recording.');
    const p = this.audio + this.n * 4;
    this.m.HEAPF32.set(pcm, p >>> 2); this.n += pcm.length;
    const t = performance.now();
    this.check(this.m._ratna_stream_accept(this.stream, p, pcm.length), true);
    const partial = this.text(this.m._ratna_stream_partial, this.stream);
    this.streamMs += performance.now() - t;
    return { partial, ...this.metrics() };
  }
  finish(onFinal = () => {}) {
    if (this.done) throw new Error('Utterance already finished');
    this.done = true;
    let t = performance.now();
    const final = this.text(this.m._ratna_stream_finalize, this.stream);
    this.streamMs += performance.now() - t;
    onFinal({ final, ...this.metrics() });
    if (this.n < 400) throw new Error('Audio too short. Record at least 25 ms.');
    t = performance.now();
    const secondPass = this.text(this.m._ratna_decode_full, this.ctx, this.audio, this.n);
    this.fullMs = performance.now() - t;
    return { final, secondPass, ...this.metrics() };
  }
  metrics() {
    const audioSeconds = this.n / 16000;
    return { audioSeconds, streamMs: this.streamMs, fullMs: this.fullMs,
      streamRTF: audioSeconds ? this.streamMs / (audioSeconds * 1000) : 0,
      fullRTF: audioSeconds ? this.fullMs / (audioSeconds * 1000) : 0,
      heapBytes: this.m.HEAPU8.byteLength };
  }
  close() {
    if (!this.m) return;
    if (this.stream) this.m._ratna_stream_destroy(this.stream);
    if (this.ctx) this.m._ratna_destroy(this.ctx);
    for (const key of ['weights','audio','slot','err']) if (this[key]) this.m._free(this[key]);
    this.ctx = this.stream = this.weights = this.audio = this.slot = this.err = 0;
  }
}
