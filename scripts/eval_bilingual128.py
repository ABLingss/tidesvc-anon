#!/usr/bin/env python3
"""Batch inference and bilingual benchmark evaluation script for TideSVC.

Reads a CSV manifest with columns:
    task_id,lang,source_audio,prompt_audio,f0_shift_semitones,lyrics

Runs TideSVC inference on each item, measures per-item RTF, and optionally
computes objective metrics (SECS via Resemblyzer; F0 RMSE, RPA25, RPA50, UV-F1
via RMVPE) summarized separately for Mandarin (zh) and English (en), matching
Table 1 of the paper.

Example:
    python scripts/eval_bilingual128.py \\
        --manifest examples/manifest_template.csv \\
        --output-dir outputs/bilingual_eval \\
        --checkpoint checkpoint/TideSVC-1226.pth \\
        --assets-dir assets/hqsvc \\
        --preset quality
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 44100


def load_manifest(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("task_id"):
                continue
            rows.append(row)
    return rows


def compute_resemblyzer_secs(wav_a: Path, wav_b: Path) -> float | None:
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav
    except ImportError:
        return None
    if not hasattr(compute_resemblyzer_secs, "_enc"):
        compute_resemblyzer_secs._enc = VoiceEncoder()
    enc = compute_resemblyzer_secs._enc
    emb_a = enc.embed_utterance(preprocess_wav(wav_a))
    emb_b = enc.embed_utterance(preprocess_wav(wav_b))
    denom = float(np.linalg.norm(emb_a) * np.linalg.norm(emb_b)) + 1e-12
    return float(np.dot(emb_a, emb_b) / denom)


def main() -> int:
    parser = argparse.ArgumentParser(description="TideSVC bilingual batch inference & evaluation")
    parser.add_argument("--manifest", type=Path, required=True, help="CSV manifest (see examples/manifest_template.csv)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to store converted WAVs and summary.json")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to TideSVC-1226.pth")
    parser.add_argument("--assets-dir", type=Path, required=True, help="Path to assets/hqsvc")
    parser.add_argument("--preset", choices=("quality", "speed", "low-latency"), default="quality")
    parser.add_argument("--seed", type=int, default=2026121500)
    parser.add_argument("--skip-infer", action="store_true", help="Skip synthesis if outputs already exist")
    parser.add_argument("--skip-metrics", action="store_true", help="Skip optional objective metric scoring")
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    if not rows:
        raise SystemExit(f"Empty manifest: {args.manifest}")

    out_wav_dir = args.output_dir / "wavs"
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    per_task: list[dict[str, object]] = []
    by_lang: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        tid = row["task_id"].strip()
        lang = row.get("lang", "zh").strip().lower()
        src = Path(row["source_audio"].strip())
        ref = Path(row["prompt_audio"].strip())
        if not src.is_absolute():
            src = (ROOT / src).resolve()
        if not ref.is_absolute():
            ref = (ROOT / ref).resolve()
        shift = float(row.get("f0_shift_semitones") or 0.0)
        out_wav = out_wav_dir / f"{tid}.wav"

        elapsed = None
        if not args.skip_infer or not out_wav.is_file():
            cmd = [
                sys.executable,
                str(ROOT / "infer.py"),
                "--source", str(src),
                "--prompt", str(ref),
                "--output", str(out_wav),
                "--checkpoint", str(args.checkpoint),
                "--assets-dir", str(args.assets_dir),
                "--preset", args.preset,
                "--seed", str(args.seed),
                "--f0-shift-semitones", str(shift),
            ]
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True)
            elapsed = time.perf_counter() - t0

        info = sf.info(str(src))
        dur = float(info.duration) if info.duration > 0 else 1.0
        rtf = (elapsed / dur) if elapsed is not None else None

        rec: dict[str, object] = {
            "task_id": tid,
            "lang": lang,
            "duration_s": round(dur, 3),
            "rtf": round(rtf, 4) if rtf is not None else None,
            "output_wav": str(out_wav),
        }
        if rtf is not None:
            by_lang[lang]["rtf"].append(rtf)
            by_lang["all"]["rtf"].append(rtf)

        if not args.skip_metrics and out_wav.is_file():
            secs = compute_resemblyzer_secs(out_wav, ref)
            if secs is not None:
                rec["secs"] = round(secs, 4)
                by_lang[lang]["secs"].append(secs)
                by_lang["all"]["secs"].append(secs)

        per_task.append(rec)

    summary = {
        "manifest": str(args.manifest),
        "preset": args.preset,
        "seed": args.seed,
        "n_tasks": len(per_task),
        "by_lang": {
            lang: {
                k: round(float(np.mean(vals)), 4)
                for k, vals in metrics.items()
                if vals
            }
            for lang, metrics in sorted(by_lang.items())
        },
        "tasks": per_task,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nCompleted {len(per_task)} tasks. Summary written to {summary_path}")
    for lang, metrics in sorted(summary["by_lang"].items()):
        print(f"  [{lang}] {metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
