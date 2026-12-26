# TideSVC

Official implementation of **TideSVC** (44.1 kHz bilingual Mandarin–English singing voice conversion).

Audio Demos: https://tidesvc-demo.pages.dev/

## Installation

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
```

## CLI Inference

```bash
python infer.py \
  --source examples/zh/source.wav \
  --prompt examples/zh/prompt.wav \
  --output output.wav \
  --checkpoint checkpoint/TideSVC-1226.pth \
  --assets-dir assets/hqsvc \
  --preset quality \
  --seed 2026121500 \
  --f0-shift-semitones 0
```

- Replace `examples/zh/` with `examples/en/` for the bundled English example.
- Both `--preset quality` (default) and `--preset speed` apply to offline file conversion and real-time streaming.

## Streaming Python API

```python
from pathlib import Path
from tidesvc.engine.accel import AccelPCMStreamingEngineV2
from tidesvc.engine.stream_engine import FastPCMStreamingEngineV2

common = dict(
    root=Path("assets/hqsvc"),
    recipe_path=Path("config.json"),
    checkpoint=Path("checkpoint/TideSVC-1226.pth"),
    device_name="cuda",
    base_seed=2026121500,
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
engine = FastPCMStreamingEngineV2(**common)
# For speed preset:
# engine = AccelPCMStreamingEngineV2(**common, accel=True, low_latency=True)

session = engine.start_session(Path("examples/zh/prompt.wav"), 2026121500)
factor = 2.0 ** (0.0 / 12.0)

for chunk in source_chunks:  # float32 mono, 44.1 kHz
    for out_block in session.push_pcm(chunk, f0_factor=factor):
        consume(out_block)

for out_block in session.flush(f0_factor=factor):
    consume(out_block)
engine.close()
```
