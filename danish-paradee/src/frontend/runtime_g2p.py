"""Browser-equivalent Danish G2P: lexicon first, then seq2seq ONNX model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from danish_normalizer import normalize
from danish_vocab import encode_ids, load_danish_vocab, map_espeak

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "danish-paradee"
LEXICON_PATH = ROOT / "data" / "g2p" / "lexicon.json"


class RuntimeG2P:
    def __init__(self) -> None:
        import onnxruntime as ort

        self.lexicon = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
        meta = json.loads((MODEL_DIR / "danish_g2p.json").read_text(encoding="utf-8"))
        self.in_vocab = {k: int(v) for k, v in meta["in_vocab"].items()}
        self.out_vocab = {k: int(v) for k, v in meta["out_vocab"].items()}
        self.inv_out = {int(v): k for k, v in self.out_vocab.items()}
        self.unk = int(meta["unk"])
        self.bos = int(meta["bos"])
        self.eos = int(meta["eos"])
        self.encoder = ort.InferenceSession(str(MODEL_DIR / "danish_g2p_encoder.onnx"), providers=["CPUExecutionProvider"])
        self.decoder = ort.InferenceSession(str(MODEL_DIR / "danish_g2p_decoder.onnx"), providers=["CPUExecutionProvider"])
        self.vocab = load_danish_vocab()["vocab"]

    def word_ipa(self, word: str) -> str:
        key = word.lower()
        if key in self.lexicon and self.lexicon[key]:
            return self.lexicon[key]
        src = np.array([[self.in_vocab.get(ch, self.unk) for ch in key[:40]]], dtype=np.int64)
        src_len = np.array([src.shape[1]], dtype=np.int64)
        enc, hidden = self.encoder.run(None, {"src": src, "src_len": src_len})
        prev = np.array([self.bos], dtype=np.int64)
        chars = []
        for _ in range(60):
            logits, hidden = self.decoder.run(
                None,
                {"prev": prev, "hidden": hidden, "enc": enc, "src_len": src_len},
            )
            idx = int(np.argmax(logits[0]))
            if idx == self.eos:
                break
            if idx not in (0, self.bos):
                chars.append(self.inv_out.get(idx, ""))
            prev = np.array([idx], dtype=np.int64)
        return "".join(chars)

    def phonemize(self, text: str) -> str:
        normalized = normalize(text)
        pieces = []
        token = []

        def flush():
            if token:
                pieces.append(self.word_ipa("".join(token)))
                token.clear()

        for ch in normalized:
            if ch.isalnum() or ch in "æøåÆØÅ-'":
                token.append(ch)
            else:
                flush()
                pieces.append(ch)
        flush()
        mapped = map_espeak("".join(pieces))
        unknown = sorted({c for c in mapped if c not in self.vocab})
        if unknown:
            shown = " ".join(f"{c!r}/U+{ord(c):04X}" for c in unknown)
            raise ValueError(f"runtime G2P unknown symbols: {shown} for {text!r} -> {mapped!r}")
        return mapped

    def ids(self, text: str) -> list[int]:
        return encode_ids(self.phonemize(text), self.vocab)
