# TideSVC

Official implementation of **TideSVC** — a compact **60M-parameter** 44.1 kHz bilingual (Mandarin–English) singing voice conversion framework unifying offline synthesis (0.073 RTF) and bounded-context streaming (0.035 RTF / 0.68 GiB VRAM at 32f; 185.8 ms buffering / 194.3 ms warm latency / 0.66 GiB VRAM at 12f on RTX 4090) from a single checkpoint.

Audio Demos: https://tidesvc-demo.pages.dev/

## Installation

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
```

## CLI Inference & Presets

| Preset | Engine Class | Recommended Use Case | RTX 4090 Profile |
| :--- | :--- | :--- | :--- |
| `--preset quality` *(default)* | `FastPCMStreamingEngineV2` | Offline file conversion & highest-fidelity reference | 44.1 kHz, 176-frame window (`144` history + `32` paired emit, `8` lookahead) |
| `--preset speed` | `AccelPCMStreamingEngineV2` | Highest-throughput real-time streaming (32f default) | **0.035 RTF**, **371.5 ms** $T_{\mathrm{model}}$, **10.1 ms** $T_{\mathrm{compute}}$, **0.68 GiB VRAM** |
| `--preset low-latency` | `OverlapStreamingEngine` | Lowest-latency interactive streaming (12f overlap-smoothed) | **0.070 RTF**, **185.8 ms** $T_{\mathrm{model}}$, **8.5 ms** $T_{\mathrm{compute}}$ (**194.3 ms** warm), **0.66 GiB VRAM** |

```bash
python infer.py \
  --source examples/zh/source.wav \
  --prompt examples/zh/prompt.wav \
  --output output.wav \
  --checkpoint checkpoint/TideSVC-1226.pth \
  --assets-dir assets/hqsvc \
  --preset low-latency \
  --seed 2026121500 \
  --f0-shift-semitones 0
```

- Replace `examples/zh/` with `examples/en/` for the bundled English example.
- Choose `--preset quality` (standard PyTorch), `--preset speed` (32f CUDA-graph/FP16/Triton streaming with first-chunk gating), or `--preset low-latency` (12f overlap-smoothed streaming with right-context vocoder re-rendering and linear cross-fading).

## Streaming Python API (Recommended for Real-Time Deployment)

```python
from pathlib import Path
from tidesvc.engine.accel import AccelPCMStreamingEngineV2
from tidesvc.engine.overlap_stream_engine import OverlapStreamingEngine

# Option A: Low-latency 12-frame overlap-smoothed streaming (185.8 ms T_model, 194.3 ms warm, 0.66 GiB VRAM)
engine = OverlapStreamingEngine(
    root=Path("assets/hqsvc"),
    recipe_path=Path("config.json"),
    checkpoint=Path("checkpoint/TideSVC-1226.pth"),
    device_name="cuda",
    base_seed=2026121500,
    emit_frames=12,           # 12-frame emit step
    history_frames=164,       # 164 + 12 = 176-frame denoiser window
    window_frames=176,
    lookahead_frames=4,       # 4-frame frontend lookahead
    overlap_frames=8,         # 8-frame left overlap with unity-sum linear cross-fade
    fade="linear",
    seam_mode="blend",
    rms_match=False,
    optimistic_gate=False,
    voc_left=32,
    pair_emit=False,
    ola_frames=0,
    f0_tail_mode="reflect",
    f0_slice_frames=260,      # 2.6 s history-sliced RMVPE window
    f0_left_ctx=128,
    content_tail_mode="reflect",
    denoise_dtype="fp16",
    steps=10,                 # 10-step DPM-Solver++
    accel=True,
    low_latency=True,
)

# Option B: Highest-throughput 32-frame streaming (0.035 RTF, 371.5 ms T_model, 0.68 GiB VRAM)
# engine = AccelPCMStreamingEngineV2(
#     root=Path("assets/hqsvc"), recipe_path=Path("config.json"),
#     checkpoint=Path("checkpoint/TideSVC-1226.pth"), device_name="cuda",
#     base_seed=2026121500, emit_frames=16, history_frames=144, window_frames=160,
#     ola_frames=0, lookahead_frames=8, f0_tail_mode="reflect", f0_slice_frames=260,
#     f0_left_ctx=128, content_stretch=0.0, content_tail_mode="reflect",
#     denoise_dtype="fp16", steps=10, pair_emit=True, accel=True, low_latency=True,
# )

session = engine.start_session(Path("examples/zh/prompt.wav"), 2026121500)
factor = 2.0 ** (0.0 / 12.0)

for chunk in source_chunks:   # float32 mono, 44.1 kHz
    for out_block in session.push_pcm(chunk, f0_factor=factor):
        consume(out_block)

for out_block in session.flush(f0_factor=factor):
    consume(out_block)
engine.close()
```

## Batch Benchmark Evaluation

```bash
python scripts/eval_bilingual128.py \
  --manifest examples/manifest_template.csv \
  --output-dir outputs/bilingual_eval \
  --checkpoint checkpoint/TideSVC-1226.pth \
  --assets-dir assets/hqsvc \
  --preset quality
```

Replace `examples/manifest_template.csv` with a CSV pointing to your local copies of the public evaluation corpora (OpenSinger, M4Singer, PopBuTFy). Copyrighted source recordings are not redistributed in this repository.
