export const ESPEAK_MAP = { '?': 'ʔ', 'ε': 'ɛ', g: 'ɡ' };

export function mapEspeak(ipa) {
  const stripped = String(ipa || '').replace(/\([a-z]{2}\)/g, ' ');
  let out = '';
  for (const ch of stripped) out += ESPEAK_MAP[ch] ?? ch;
  return out.replace(/\s+/g, ' ').trim();
}

export function encodeIds(phonemes, vocab, maxPhonemes = 510) {
  const ids = [0];
  for (const ch of phonemes) {
    const id = vocab[ch];
    if (id === undefined) {
      throw new Error(`Unknown Danish phoneme ${JSON.stringify(ch)} U+${ch.codePointAt(0).toString(16).toUpperCase()}`);
    }
    ids.push(id);
    if (ids.length === maxPhonemes + 1) break;
  }
  ids.push(0);
  return ids;
}
