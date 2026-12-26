# Third-party notices (pre-release audit)

TideSVC's inference package contains code derived from or adapted from the
following projects. Before publishing, confirm the exact upstream license and
attribution requirements for each component and for the distributed model
weights/assets.

| Component | Location in this repo | Known upstream/license status |
|---|---|---|
| Amphion / FACodec codec | `tidesvc/model/Amphion/`, `tidesvc/model/ddsp/` | `Amphion/LICENSE` in the research snapshot is MIT (Copyright 2023 Amphion) |
| DDSP-SVC | `tidesvc/model/...` (adapted) | `DDSP-SVC/LICENSE` in the research snapshot is MIT (Copyright 2023 yxlllc) |
| NISQA (evaluation only) | not included in inference repo | MIT in research snapshot (`NISQA/LICENSE`) |
| HQ-SVC | architecture baseline for TideSVC model code | **No LICENSE file found in the local HQ-SVC snapshot; confirm upstream terms before redistribution** |
| RMVPE | `tidesvc/model/rmvpe/` | **License not found in the local snapshot; confirm upstream terms** |
| NSF-HiFiGAN | `tidesvc/model/nsf_hifigan/` | **License not found in the local snapshot; confirm upstream terms** |
| Local attention / rotary | `tidesvc/model/local_attention/` | Check upstream license/attribution |

Runtime model assets (distributed separately on Hugging Face):

- `TideSVC-1226.pth` — TideSVC release checkpoint (owner-controlled).
- `assets/ns3_facodec_encoder_v2.bin`, `assets/ns3_facodec_decoder_v2.bin` —
  FACodec encoder/decoder weights.
- `assets/rmvpe/model.pt` — RMVPE F0 extractor.
- `assets/nsf_hifigan/model`, `assets/nsf_hifigan/config.json` —
  NSF-HiFiGAN vocoder.

If redistribution of any asset is not permitted, do not upload that asset to
the public model repo; instead document how users obtain it from the original
upstream source.
