"""Dump Paradee teacher intermediates from the Danish Kokoro-compatible teacher."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "frontend"))
sys.path.insert(0, str(ROOT / "teacher"))
sys.path.insert(0, str(ROOT / "upstream" / "paradee" / "training" / "scripts"))

from architecture import _ensure_kokoro_package, load_teacher, phonemes_to_ids, voice_style  # noqa: E402

_ensure_kokoro_package()
from inference import DEFAULT_MODEL, DEFAULT_VOICE  # noqa: E402
from runtime_g2p import RuntimeG2P  # noqa: E402

SHARD = 200
OUT = ROOT / "data" / "distill"


@torch.no_grad()
def dump_one(model, voicepack: torch.Tensor, phonemes: str) -> dict:
    ids_list = phonemes_to_ids(phonemes)
    ids = torch.LongTensor([ids_list]).to(model.device)
    T = ids.shape[1]
    ref = voice_style(voicepack, len(phonemes)).to(model.device)
    lengths = torch.full((1,), T, device=model.device)
    mask = torch.zeros(1, T, dtype=torch.bool, device=model.device)
    bert_dur = model.bert(ids, attention_mask=(~mask).int())
    d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
    style = ref[:, 128:]
    d = model.predictor.text_encoder(d_en, style, lengths, mask)
    x, _ = model.predictor.lstm(d)
    dur = torch.sigmoid(model.predictor.duration_proj(x)).sum(-1)
    pred_dur = torch.round(dur).clamp(min=1).long().squeeze(0)
    idx = torch.repeat_interleave(torch.arange(T, device=model.device), pred_dur)
    aln = torch.zeros(T, idx.shape[0], device=model.device)
    aln[idx, torch.arange(idx.shape[0], device=model.device)] = 1
    aln = aln[None]
    en = d.transpose(-1, -2) @ aln
    F0, N = model.predictor.F0Ntrain(en, style)
    t_en = model.text_encoder(ids, lengths, mask)
    asr = t_en @ aln
    audio = model.decoder(asr, F0, N, ref[:, :128]).squeeze()
    cpu = lambda t: t.squeeze(0).cpu()
    return {
        "ids": cpu(ids),
        "dur": cpu(dur),
        "pred_dur": pred_dur.cpu(),
        "d": cpu(d).half(),
        "t_en": cpu(t_en).half(),
        "F0": cpu(F0),
        "N": cpu(N),
        "audio": (audio.cpu().clamp(-1, 1) * 32767).short(),
        "ps": phonemes,
    }


def regen_cpu(model, voicepack: torch.Tensor, rows: list[dict]) -> None:
    from student import alignment

    model_cpu = model.to("cpu").eval()
    pack = voicepack.cpu()
    with torch.no_grad():
        for i, row in enumerate(rows):
            torch.manual_seed(i)
            aln = alignment(row["pred_dur"])
            frames = aln.shape[1]
            asr = row["t_en"].float()[None] @ aln
            ref = voice_style(pack, len(row["ps"]))
            audio = model_cpu.decoder(
                asr,
                row["F0"][None, : 2 * frames],
                row["N"][None, : 2 * frames],
                ref[:, :128],
            ).squeeze()
            row["audio_gpu"] = row["audio"]
            row["audio"] = (audio.clamp(-1, 1) * 32767).short()
            row["audio_cpu"] = True


def collect_sentences(limit: int | None) -> list[dict]:
    items = []
    seen = set()
    eval_path = ROOT / "data" / "eval" / "danish_eval.json"
    if eval_path.exists():
        payload = json.loads(eval_path.read_text(encoding="utf-8"))
        for rec in payload["sentences"][:200]:
            ps = rec.get("phonemes")
            if not ps or len(ps) > 400:
                continue
            items.append({"text": rec["text"], "ps": ps, "split": "heldout"})
            seen.add(rec["text"])
            if limit and len(items) >= limit:
                return items
    g2p = RuntimeG2P()
    for split, filename in (("train", "train.jsonl"), ("val", "validation.jsonl"), ("test", "test.jsonl")):
        path = ROOT / "data" / "manifests" / filename
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["text"] in seen:
                continue
            try:
                ps = rec.get("phonemes") or g2p.phonemize(rec["text"])
            except Exception:
                continue
            if not ps or len(ps) > 400:
                continue
            items.append({"text": rec["text"], "ps": ps, "split": split})
            seen.add(rec["text"])
            if limit and len(items) >= limit:
                return items
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--voice", default=str(DEFAULT_VOICE))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--regen-cpu", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    sentences = collect_sentences(args.limit or None)
    model = load_teacher(args.model, device=args.device)
    voice = torch.load(args.voice, map_location="cpu", weights_only=True)
    t0 = time.time()
    for start in range(0, len(sentences), SHARD):
        shard_path = OUT / f"shard_{start // SHARD:04d}.pt"
        if shard_path.exists():
            print(f"skip {shard_path.name}", flush=True)
            continue
        rows = []
        for item in sentences[start : start + SHARD]:
            row = dump_one(model, voice, item["ps"])
            row["text"] = item["text"]
            row["split"] = item["split"]
            rows.append(row)
        if args.regen_cpu:
            regen_cpu(model, voice, rows)
            model = model.to(args.device)
        torch.save(rows, shard_path)
        print(f"{shard_path.name} {len(rows)} sents {time.time()-t0:.0f}s", flush=True)
    schema = {
        "required": ["ids", "dur", "pred_dur", "t_en", "F0", "N", "audio"],
        "shards": sorted(p.name for p in OUT.glob("shard_*.pt")),
        "count": len(sentences),
    }
    (OUT / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print("done", schema["count"])


if __name__ == "__main__":
    main()
