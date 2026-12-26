import { normalize } from './normalizer.js';
import { encodeIds, mapEspeak } from './vocab.js';

function argmax(row) {
  let best = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < row.length; i++) {
    if (row[i] > bestVal) {
      bestVal = row[i];
      best = i;
    }
  }
  return best;
}

function ownTensor(ort, tensor) {
  const data = tensor.data.slice();
  return new ort.Tensor(tensor.type, data, Array.from(tensor.dims));
}

export function createDanishG2P({ lexicon, meta, encoder, decoder, vocab, ort }) {
  const inVocab = meta.in_vocab;
  const invOut = Object.fromEntries(Object.entries(meta.out_vocab).map(([ch, id]) => [Number(id), ch]));
  const unk = meta.unk;
  const bos = meta.bos;
  const eos = meta.eos;

  async function wordIpa(word) {
    const key = word.toLowerCase();
    if (lexicon[key]) return lexicon[key];
    if (!encoder || !decoder) throw new Error(`No Danish G2P entry for ${word}`);
    const chars = [...key].slice(0, 40);
    const src = BigInt64Array.from(chars.map(ch => BigInt(inVocab[ch] ?? unk)));
    const srcLenValue = BigInt(chars.length);
    const srcLenTensor = () => new ort.Tensor('int64', BigInt64Array.of(srcLenValue), [1]);
    const encOut = await encoder.run({
      src: new ort.Tensor('int64', src, [1, chars.length]),
      src_len: srcLenTensor(),
    });
    let hidden = ownTensor(ort, encOut.hidden || encOut[encoder.outputNames[1]]);
    const enc = ownTensor(ort, encOut.enc || encOut[encoder.outputNames[0]]);
    let prev = BigInt(bos);
    const charsOut = [];
    for (let step = 0; step < 60; step++) {
      const decOut = await decoder.run({
        prev: new ort.Tensor('int64', BigInt64Array.of(prev), [1]),
        hidden: ownTensor(ort, hidden),
        enc: ownTensor(ort, enc),
        src_len: srcLenTensor(),
      });
      const logits = (decOut.logits || decOut[decoder.outputNames[0]]).data.slice();
      hidden = ownTensor(ort, decOut.hidden_out || decOut[decoder.outputNames[1]]);
      const idx = argmax(logits);
      if (idx === eos) break;
      if (idx !== 0 && idx !== bos) charsOut.push(invOut[idx] || '');
      prev = BigInt(idx);
    }
    return charsOut.join('');
  }

  async function phonemize(text) {
    const normalized = normalize(text);
    let pieces = '';
    let token = '';
    const flush = async () => {
      if (!token) return;
      pieces += await wordIpa(token);
      token = '';
    };
    for (const ch of normalized) {
      if (/[\p{L}\p{N}'-]/u.test(ch)) token += ch;
      else {
        await flush();
        pieces += ch;
      }
    }
    await flush();
    const mapped = mapEspeak(pieces);
    for (const ch of mapped) {
      if (vocab[ch] === undefined) {
        throw new Error(`Danish G2P produced unknown symbol ${JSON.stringify(ch)}`);
      }
    }
    return mapped;
  }

  return {
    phonemize,
    async ids(text) {
      return encodeIds(await phonemize(text), vocab);
    },
  };
}
