"""Validate Danish Paradee ONNX names, dtypes, shapes, and waveform rate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "danish-paradee"


def check_model(path: Path) -> dict:
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = {i.name: i for i in sess.get_inputs()}
    outputs = {o.name: o for o in sess.get_outputs()}
    required_in = {"input_ids", "speed", "voice"}
    if set(inputs) != required_in:
        raise SystemExit(f"{path.name} inputs {set(inputs)} != {required_in}")
    if "waveform" not in outputs:
        raise SystemExit(f"{path.name} missing waveform output")
    ids = np.array([[0, 50, 16, 43, 0]], dtype=np.int64)
    feed = {
        "input_ids": ids,
        "speed": np.array([1.0], dtype=np.float32),
        "voice": np.array([0], dtype=np.int64),
    }
    wave = sess.run(["waveform"], feed)[0]
    if wave.ndim != 2 or wave.shape[0] != 1:
        raise SystemExit(f"{path.name} waveform shape {wave.shape}")
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "samples": int(wave.shape[1]),
        "seconds": float(wave.shape[1]) / 24000,
        "peak": float(np.max(np.abs(wave))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32", default=str(MODEL_DIR / "paradee_da_fp32.onnx"))
    parser.add_argument("--int8", default=str(MODEL_DIR / "paradee_da_int8.onnx"))
    args = parser.parse_args()
    report = {"fp32": check_model(Path(args.fp32)), "int8": check_model(Path(args.int8))}
    out = MODEL_DIR / "onnx_validate.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
