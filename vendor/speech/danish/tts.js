// Danish Paradee backend: local G2P + INT8 ONNX. No remote acoustic inference.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs';
import { createDanishG2P } from './g2p.js';
import { encodeIds } from './vocab.js';
import { encodeWav } from '../tts.js';

const CACHE = 'paradee-da-1';
const ROOT = new URL('.', import.meta.url);
const FILES = {
  config: new URL('./models/config.json', ROOT),
  vocab: new URL('./models/danish_vocab.json', ROOT),
  lexicon: new URL('./models/lexicon.json', ROOT),
  g2pMeta: new URL('./models/danish_g2p.json', ROOT),
  encoder: new URL('./models/danish_g2p_encoder.onnx', ROOT),
  decoder: new URL('./models/danish_g2p_decoder.onnx', ROOT),
  acoustic: new URL('./models/paradee_da_int8.onnx', ROOT),
};

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = true;
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';

let state = null;
let cancelId = 0;

async function cached(url, onBytes) {
  const cache = await caches.open(CACHE);
  const href = String(url);
  const hit = await cache.match(href);
  if (hit) return { buffer: await hit.arrayBuffer(), fromCache: true };
  const response = await fetch(href);
  if (!response.ok) throw new Error(`Danish TTS download failed (${response.status}) for ${href}`);
  const total = Number(response.headers.get('Content-Length')) || 0;
  const reader = response.body && response.body.getReader();
  if (!reader) {
    const buffer = await response.arrayBuffer();
    await cache.put(href, new Response(buffer.slice(0)));
    return { buffer, fromCache: false };
  }
  const chunks = [];
  let received = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    if (onBytes) onBytes(received, total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  await cache.put(href, new Response(bytes.slice(0), {
    headers: { 'Content-Type': response.headers.get('Content-Type') || 'application/octet-stream' },
  }));
  return { buffer: bytes.buffer, fromCache: false };
}

function sentences(text) {
  return String(text || '').trim().split(/(?<=[.!?…])\s+|\n+/u).map(s => s.trim()).filter(Boolean);
}

function chunks(phonemes, maxPhonemes) {
  const out = [];
  let rest = phonemes.trim();
  while (rest.length > maxPhonemes) {
    let cut = rest.lastIndexOf(' ', maxPhonemes);
    if (cut <= 0) cut = maxPhonemes;
    out.push(rest.slice(0, cut));
    rest = rest.slice(cut).trimStart();
  }
  if (rest) out.push(rest);
  return out;
}

function concat(parts) {
  let total = 0;
  for (const part of parts) total += part.length;
  const joined = new Float32Array(total);
  let offset = 0;
  for (const part of parts) {
    joined.set(part, offset);
    offset += part.length;
  }
  return joined;
}

function stopError() {
  const error = new Error('Stopped.');
  error.cancelled = true;
  return error;
}

export async function initialize(onStatus) {
  if (state) return state;
  const report = (text, progress) => onStatus && onStatus({ text, progress });
  report('Loading Danish voice…');
  const [configBuf, vocabBuf, lexiconBuf, metaBuf, encBuf, decBuf, acousticBuf] = await Promise.all([
    cached(FILES.config),
    cached(FILES.vocab),
    cached(FILES.lexicon),
    cached(FILES.g2pMeta),
    cached(FILES.encoder),
    cached(FILES.decoder),
    cached(FILES.acoustic, (got, total) => {
      if (!total) return;
      report('Downloading the Danish speech model. It is saved in this browser, not as a file.', Math.round(got / total * 100));
    }),
  ]);
  const decode = buf => JSON.parse(new TextDecoder().decode(buf.buffer));
  const config = decode(configBuf);
  const vocab = decode(vocabBuf).vocab || decode(vocabBuf);
  const lexicon = decode(lexiconBuf);
  const meta = decode(metaBuf);
  const encoder = await ort.InferenceSession.create(encBuf.buffer, { executionProviders: ['wasm'] });
  const decoder = await ort.InferenceSession.create(decBuf.buffer, { executionProviders: ['wasm'] });
  const session = await ort.InferenceSession.create(acousticBuf.buffer, { executionProviders: ['wasm'] });
  const g2p = createDanishG2P({ lexicon, meta, encoder, decoder, vocab, ort });
  state = {
    config,
    vocab,
    g2p,
    session,
    sampleRate: config.sample_rate || 24000,
    maxPhonemes: config.max_phonemes || 510,
  };
  report('Danish voice ready');
  return state;
}

export async function speak(text, { speed = 1, signal } = {}) {
  const started = cancelId;
  const engine = await initialize();
  const stopped = () => (signal && signal.cancelled) || cancelId !== started;
  const rate = Math.max(0.5, Math.min(2, Number(speed) || 1));
  const pieces = [];
  for (const sentence of sentences(text)) {
    if (stopped()) throw stopError();
    const phonemes = await engine.g2p.phonemize(sentence);
    for (const piece of chunks(phonemes, engine.maxPhonemes)) {
      if (stopped()) throw stopError();
      const ids = encodeIds(piece, engine.vocab, engine.maxPhonemes);
      const out = await engine.session.run({
        input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, n => BigInt(n)), [1, ids.length]),
        speed: new ort.Tensor('float32', Float32Array.of(rate), [1]),
        voice: new ort.Tensor('int64', BigInt64Array.of(0n), [1]),
      });
      const waveform = out.waveform || out[engine.session.outputNames[0]];
      pieces.push(waveform.data);
    }
  }
  if (stopped()) throw stopError();
  if (!pieces.length) throw new Error('No Danish audio was generated.');
  return { blob: encodeWav(concat(pieces), engine.sampleRate) };
}

export function stop() {
  cancelId += 1;
}

export async function dispose() {
  stop();
  if (!state) return;
  try { await state.session.release(); } catch { /* session may already be gone */ }
  state = null;
}

export function isDanishVoice(voice) {
  return voice === 'da_mic';
}
