"""TideSVC pure inference entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import librosa
import numpy as np
import soundfile as sf

from tidesvc.engine.accel import AccelPCMStreamingEngineV2
from tidesvc.engine.stream_engine import FastPCMStreamingEngineV2
from tidesvc.engine.overlap_stream_engine import OverlapStreamingEngine


SAMPLE_RATE = 44100


def main() -> int:
    parser = argparse.ArgumentParser(description="TideSVC streaming inference")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument(
        "--preset",
        choices=("quality", "speed", "low-latency"),
        default="quality",
        help="quality (32f PyTorch), speed (32f accelerated, 0.035 RTF), or low-latency (12f overlap-smoothed, 185.8 ms buffering)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--f0-shift-semitones", type=float, default=0.0)
    parser.add_argument("--chunk-samples", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    for path in (args.source, args.prompt, args.checkpoint):
        if not path.is_file():
            parser.error(f"missing input file: {path}")
    if not args.assets_dir.is_dir():
        parser.error(f"missing assets directory: {args.assets_dir}")

    common = dict(
        root=args.assets_dir,
        recipe_path=ROOT / "config.json",
        checkpoint=args.checkpoint,
        device_name="cuda",
        threads=args.threads,
        base_seed=args.seed,
        emit_frames=16,
        history_frames=144,
        window_frames=160,
        ola_frames=0,
        lookahead_frames=8,
        f0_tail_mode="reflect",
        f0_slice_frames=260,
        f0_left_ctx=128,
        content_stretch=0.0,
        content_tail_mode="reflect",
        denoise_dtype="fp16",
        steps=10,
        pair_emit=True,
    )
    if args.preset == "quality":
        engine = FastPCMStreamingEngineV2(**common)
    elif args.preset == "speed":
        engine = AccelPCMStreamingEngineV2(
            **common, accel=True, low_latency=True
        )
    else:
        # 12-frame overlap-smoothed low-latency streaming (185.8 ms T_model, 0.66 GiB VRAM).
        low_lat = dict(
            emit_frames=12,
            history_frames=164,
            window_frames=176,
            lookahead_frames=4,
            pair_emit=False,
            ola_frames=0,
            overlap_frames=8,
            fade="linear",
            seam_mode="blend",
            rms_match=False,
            optimistic_gate=False,
            voc_left=32,
            denoise_dtype="fp16",
            steps=10,
            accel=True,
            low_latency=True,
        )
        engine = OverlapStreamingEngine(**{**common, **low_lat})

    try:
        audio, sample_rate = sf.read(str(args.source), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sample_rate != SAMPLE_RATE:
            audio = librosa.resample(
                audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE
            )
        audio = np.asarray(audio, dtype=np.float32)
        input_samples = int(audio.size)

        session = engine.start_session(args.prompt, int(args.seed))
        shift = float(args.f0_shift_semitones)
        factor = 2.0 ** (shift / 12.0) if shift else 1.0
        emitted: list[np.ndarray] = []

        for start in range(0, input_samples, args.chunk_samples):
            emitted.extend(
                session.push_pcm(
                    audio[start : start + args.chunk_samples], f0_factor=factor
                )
            )
        emitted.extend(session.flush(f0_factor=factor))

        wave = (
            np.concatenate(emitted).astype(np.float32)
            if emitted
            else np.zeros(0, dtype=np.float32)
        )
        if wave.size > input_samples:
            wave = wave[:input_samples].copy()
        elif wave.size < input_samples:
            wave = np.pad(wave, (0, input_samples - wave.size))

        args.output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(args.output), wave, SAMPLE_RATE, subtype="FLOAT", format="WAV")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
