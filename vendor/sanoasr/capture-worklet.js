import { Resampler } from './resampler.js';
class Capture extends AudioWorkletProcessor {
  constructor() {
    super(); this.resampler = new Resampler(sampleRate); this.chunk = new Float32Array(5120);
    this.used = 0; this.stopped = false;
    this.port.onmessage = ({data}) => {
      if (data === 'stop' && !this.stopped) {
        this.stopped = true; this.emit(this.resampler.finish());
        if (this.used) { const pcm = this.chunk.slice(0, this.used); this.port.postMessage({pcm}, [pcm.buffer]); }
        this.port.postMessage({stopped: true});
      }
    };
  }
  emit(samples) {
    for (const x of samples) {
      this.chunk[this.used++] = x;
      if (this.used === 5120) {
        this.port.postMessage({pcm: this.chunk}, [this.chunk.buffer]);
        this.chunk = new Float32Array(5120); this.used = 0;
      }
    }
  }
  process(inputs) {
    if (this.stopped) return false;
    const channels = inputs[0];
    if (!channels?.length) return true;
    const mono = new Float32Array(channels[0].length);
    for (const ch of channels) for (let i = 0; i < mono.length; i++) mono[i] += ch[i] / channels.length;
    this.emit(this.resampler.push(mono));
    return true;
  }
}
registerProcessor('sanoasr-capture', Capture);
