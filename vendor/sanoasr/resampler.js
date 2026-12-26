// Streaming, zero-phase windowed-sinc FIR. 96 taps, 1024 fractional phases;
// cutoff = 0.90 * min(input Nyquist, output Nyquist). See README for latency/tests.
export class Resampler {
  constructor(inputRate, outputRate = 16000) {
    if (!Number.isFinite(inputRate) || inputRate < 8000 || inputRate > 192000) throw new Error('Unsupported audio sample rate');
    this.inputRate = inputRate; this.outputRate = outputRate; this.ratio = inputRate / outputRate;
    this.half = 48; this.phases = 1024; this.total = this.out = 0;
    this.ring = new Float32Array(8192); this.mask = this.ring.length - 1;
    this.table = new Float64Array(this.phases * this.half * 2);
    const cutoff = .90 * Math.min(1, outputRate / inputRate);
    for (let phase = 0; phase < this.phases; phase++) {
      let sum = 0;
      for (let tap = 0; tap < 96; tap++) {
        const d = tap - this.half + 1 - phase / this.phases;
        const x = Math.PI * cutoff * d;
        const w = .42 + .5 * Math.cos(Math.PI * d / this.half) + .08 * Math.cos(2 * Math.PI * d / this.half);
        const value = Math.abs(d) < this.half ? cutoff * (x === 0 ? 1 : Math.sin(x) / x) * w : 0;
        this.table[phase * 96 + tap] = value; sum += value;
      }
      for (let tap = 0; tap < 96; tap++) this.table[phase * 96 + tap] /= sum;
    }
  }
  push(input) {
    if (this.inputRate === this.outputRate) { this.total += input.length; this.out += input.length; return input.slice(); }
    const result = [];
    // Consume incrementally so callback size cannot overwrite required history.
    for (const sample of input) {
      this.ring[this.total++ & this.mask] = sample;
      this.produce(result, false);
    }
    return Float32Array.from(result);
  }
  produce(result, flush) {
    const limit = Math.round(this.total / this.ratio);
    while (this.out < limit) {
      const position = this.out * this.ratio;
      const center = Math.floor(position);
      if (!flush && center + this.half >= this.total) break;
      const phase = Math.min(this.phases - 1, Math.floor((position - center) * this.phases));
      let y = 0;
      for (let tap = 0; tap < 96; tap++) {
        const i = center + tap - this.half + 1;
        if (i >= 0 && i < this.total) y += this.ring[i & this.mask] * this.table[phase * 96 + tap];
      }
      result.push(y); this.out++;
    }
  }
  finish() { const tail = []; this.produce(tail, true); return Float32Array.from(tail); }
}
