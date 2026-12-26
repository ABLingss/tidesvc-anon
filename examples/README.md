# Example audio

Two short evaluation-derived singing pairs are bundled for a quick CLI smoke test:

```text
examples/zh/source.wav   # Mandarin source singing clip
examples/zh/prompt.wav   # Mandarin target-singer reference
examples/en/source.wav   # English source singing clip
examples/en/prompt.wav   # English target-singer reference
```

Run the Mandarin pair:

```bash
python infer.py \
  --source examples/zh/source.wav \
  --prompt examples/zh/prompt.wav \
  --output output_zh.wav \
  --checkpoint checkpoint/TideSVC-1226.pth \
  --assets-dir assets/hqsvc \
  --preset quality \
  --seed 2026121500 \
  --f0-shift-semitones 0
```

Run the English pair with the streaming `speed` preset:

```bash
python infer.py \
  --source examples/en/source.wav \
  --prompt examples/en/prompt.wav \
  --output output_en.wav \
  --checkpoint checkpoint/TideSVC-1226.pth \
  --assets-dir assets/hqsvc \
  --preset speed \
  --seed 2026121500 \
  --f0-shift-semitones 0
```

These clips are short evaluation-derived examples and are provided only for
smoke-testing / demonstration; confirm their audio rights before any further
redistribution.
