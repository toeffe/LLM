import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-node';
import { createDanishG2P } from '../../vendor/speech/danish/g2p.js';
import { normalize } from '../../vendor/speech/danish/normalizer.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const fixture = JSON.parse(readFileSync(join(root, 'data/frontend/python_ids.json'), 'utf8'));
const lexicon = JSON.parse(readFileSync(join(root, 'data/g2p/lexicon.json'), 'utf8'));
const meta = JSON.parse(readFileSync(join(root, 'models/danish-paradee/danish_g2p.json'), 'utf8'));
const vocab = JSON.parse(readFileSync(join(root, 'configs/danish_vocab.json'), 'utf8')).vocab;
const encoder = await ort.InferenceSession.create(join(root, 'models/danish-paradee/danish_g2p_encoder.onnx'));
const decoder = await ort.InferenceSession.create(join(root, 'models/danish-paradee/danish_g2p_decoder.onnx'));
const g2p = createDanishG2P({ lexicon, meta, encoder, decoder, vocab, ort });

let mismatch = 0;
for (const row of fixture.rows) {
  const normalized = normalize(row.text);
  const phonemes = await g2p.phonemize(row.text);
  const ids = await g2p.ids(row.text);
  const sameNorm = normalized === row.normalized;
  const samePs = phonemes === row.phonemes;
  const sameIds = ids.length === row.ids.length && ids.every((v, i) => v === row.ids[i]);
  if (!sameNorm || !samePs || !sameIds) {
    mismatch += 1;
    if (mismatch <= 8) {
      console.log(JSON.stringify({ text: row.text, pyNorm: row.normalized, jsNorm: normalized, pyPs: row.phonemes, jsPs: phonemes, sameIds }));
    }
  }
}
console.log(JSON.stringify({ compared: fixture.rows.length, mismatch }));
if (mismatch) process.exit(1);
