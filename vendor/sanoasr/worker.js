import { RatnaEngine } from './engine.js';
import { loadVerified } from './models.js';
let engine;
// A promise chain keeps load/begin/PCM/finalize ordered, including async fetches.
let queue = Promise.resolve();
self.onmessage = ({data}) => {
  queue = queue.then(async () => {
    const {id, type} = data;
    const emit = (event, payload) => self.postMessage({event, ...payload});
    try {
      let result;
      if (type === 'load') {
        engine?.close(); engine = null;
        const start = performance.now();
        const loaded = await loadVerified(data.model, data.manifestURL, message => emit('status', {message}));
        engine = await RatnaEngine.create(loaded.bytes);
        result = { loadMs: performance.now() - start, initMs: engine.loadMs,
          source: loaded.source, bytes: loaded.bytes.byteLength, kernel: engine.kernel };
      } else if (!engine) throw new Error('Load a model first');
      else if (type === 'begin') { engine.begin(); result = {}; }
      else if (type === 'audio') result = engine.accept(data.pcm);
      else if (type === 'finish') result = engine.finish(payload => emit('final', payload));
      else throw new Error(`Unknown request: ${type}`);
      self.postMessage({id, result});
    } catch (error) { self.postMessage({id, error: error.message}); }
  });
};
