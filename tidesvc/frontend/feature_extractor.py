from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np


class FeatureExtractor:
    """Audio feature extraction adapter for the frozen TideSVC inference stack."""

    def __init__(self, config: Mapping[str, Any], project_root: Path, device: str):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.config = config

        from tidesvc.model.Amphion.models.codec.ns3_codec import (
            FACodecDecoderV2,
            FACodecEncoderV2,
        )
        from tidesvc.model.vocoder import Vocoder

        settings = config["preprocessing"]
        self.encoder = FACodecEncoderV2(
            ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256
        )
        self.decoder = FACodecDecoderV2(
            in_channels=256,
            upsample_initial_channel=1024,
            ngf=32,
            up_ratios=[5, 5, 4, 2],
            vq_num_q_c=2,
            vq_num_q_p=1,
            vq_num_q_r=3,
            vq_dim=256,
            codebook_dim=8,
            codebook_size_prosody=10,
            codebook_size_content=10,
            codebook_size_residual=10,
            use_gr_x_timbre=True,
            use_gr_residual_f0=True,
            use_gr_residual_phone=True,
        )
        self.encoder.load_state_dict(
            torch.load(
                _path(project_root, settings["facodec_encoder_checkpoint"]),
                map_location="cpu",
            )
        )
        self.decoder.load_state_dict(
            torch.load(
                _path(project_root, settings["facodec_decoder_checkpoint"]),
                map_location="cpu",
            )
        )
        self.encoder.to(self.device).eval()
        self.decoder.to(self.device).eval()
        self.rmvpe = _load_rmvpe(
            _path(project_root, settings["rmvpe_checkpoint"]), torch
        )
        self.vocoder = Vocoder(
            "nsf-hifigan",
            str(_path(project_root, settings["vocoder_checkpoint"])),
            device=str(self.device),
        )

    def extract(self, row: Mapping[str, Any]) -> dict[str, np.ndarray]:
        import librosa

        settings = self.config["preprocessing"]
        sample_rate = int(settings["waveform_sample_rate"])
        encoder_rate = int(settings["encoder_sample_rate"])
        audio_44k, _ = librosa.load(str(row["audio_path"]), sr=sample_rate, mono=True)
        audio_16k, _ = librosa.load(str(row["audio_path"]), sr=encoder_rate, mono=True)
        audio_44k = _segment(audio_44k, sample_rate, row)
        audio_16k = _segment(audio_16k, encoder_rate, row)

        return self.extract_prepared(audio_44k, audio_16k)

    def extract_prepared(self, audio_44k: np.ndarray, audio_16k: np.ndarray,
                         check_quantizers: bool = True) -> dict[str, np.ndarray]:
        """Consume CPU-prepared model-rate arrays without decoding/resampling again."""
        torch = self.torch
        settings = self.config["preprocessing"]
        sample_rate = int(settings["waveform_sample_rate"])
        hop = int(settings["hop_size"])

        with torch.no_grad():
            waveform = torch.from_numpy(audio_44k).float().to(self.device)[None]
            mel = self.vocoder.extract(waveform, sample_rate).squeeze(0)
            codec_input = _repeat_pad(torch.from_numpy(audio_16k).float(), 200)
            codec_input = codec_input[None, None].to(self.device)
            encoded = self.encoder(codec_input)
            prosody = self.encoder.get_prosody_feature(codec_input)
            outs, _, _, groups, speaker = self.decoder(
                encoded, prosody, eval_vq=False, vq=True
            )
            if check_quantizers:
                reconstructed = torch.stack(groups).sum(dim=0)
                if not torch.allclose(outs, reconstructed, rtol=1e-5, atol=1e-6):
                    error = (outs - reconstructed).abs().max().item()
                    raise ValueError(f"FACodec outs != P+C+R (max error {error:.3g})")

        frames = int(mel.shape[0])
        full = _align_feature(outs.squeeze(0), frames)
        content = _align_feature(groups[1].squeeze(0), frames)
        f0_origin = self._f0(audio_44k, sample_rate, hop)
        voiced = f0_origin > 0
        f0 = f0_origin.copy()
        if np.any(voiced):
            f0[~voiced] = np.interp(np.flatnonzero(~voiced), np.flatnonzero(voiced), f0[voiced])
        elif os.environ.get("SVC_BENCHMARK_ALLOW_UNVOICED") != "1":
            raise ValueError("RMVPE found no voiced frame")
        volume = _volume(audio_44k, hop)
        return {
            "schema_version": np.asarray(1, dtype=np.int32),
            "sample_rate": np.asarray(sample_rate, dtype=np.int32),
            "hop_length": np.asarray(hop, dtype=np.int32),
            "mel": mel.detach().cpu().numpy().astype(np.float32),
            "f0": _align_1d(f0, frames).astype(np.float32),
            "voiced": _align_1d(voiced.astype(np.float32), frames) > 0.5,
            "volume": _align_1d(volume, frames).astype(np.float32),
            "facodec_outs": full.astype(np.float32),
            "facodec_content": content.astype(np.float32),
            "speaker": speaker.squeeze(0).detach().cpu().numpy().astype(np.float32),
        }

    def _f0(self, audio: np.ndarray, sample_rate: int, hop: int) -> np.ndarray:
        raw = self.rmvpe.infer_from_audio(
            audio, sample_rate, device=str(self.device), thred=0.03, use_viterbi=False
        )
        raw = np.asarray(raw)
        unvoiced = raw == 0
        work = raw.copy()
        if np.any(~unvoiced):
            work[unvoiced] = np.interp(
                np.flatnonzero(unvoiced), np.flatnonzero(~unvoiced), work[~unvoiced]
            )
        target = hop / sample_rate * np.arange(len(audio) // hop + 1)
        result = np.interp(target, 0.01 * np.arange(len(work)), work)
        result[np.interp(target, 0.01 * np.arange(len(raw)), unvoiced.astype(float)) > 0.5] = 0
        return result


def _path(root: Path, value: object) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _load_rmvpe(path: Path, torch: Any) -> Any:
    """Construct the released RMVPE with CPU-safe checkpoint loading."""

    from tidesvc.model.rmvpe import RMVPE
    from tidesvc.model.rmvpe.constants import MEL_FMAX, MEL_FMIN, N_MELS, SAMPLE_RATE, WINDOW_LENGTH
    from tidesvc.model.rmvpe.model import E2E0
    from tidesvc.model.rmvpe.spec import MelSpectrogram

    value = RMVPE.__new__(RMVPE)
    value.model = E2E0(4, 1, (2, 2))
    value.model.load_state_dict(torch.load(path, map_location="cpu")["model"], strict=False)
    value.model.eval()
    value.mel_extractor = MelSpectrogram(
        N_MELS, SAMPLE_RATE, WINDOW_LENGTH, 160, None, MEL_FMIN, MEL_FMAX
    )
    value.resample_kernel = {}
    return value


def _segment(audio: np.ndarray, sample_rate: int, row: Mapping[str, Any]) -> np.ndarray:
    start = round(float(row.get("segment_start_seconds") or 0.0) * sample_rate)
    end_value = row.get("segment_end_seconds")
    end = None if end_value is None else round(float(end_value) * sample_rate)
    return np.asarray(audio[start:end], dtype=np.float32)


def _repeat_pad(waveform: Any, multiple: int) -> Any:
    import torch.nn.functional as functional

    length = int(waveform.shape[0])
    target = ((length + multiple - 1) // multiple) * multiple
    return functional.interpolate(waveform[None, None], size=target, mode="nearest")[0, 0]


def _align_feature(feature: Any, frames: int) -> np.ndarray:
    import torch.nn.functional as functional

    value = functional.interpolate(feature[None], size=frames, mode="nearest")[0]
    return value.transpose(0, 1).detach().cpu().numpy()


def _align_1d(value: np.ndarray, frames: int) -> np.ndarray:
    if len(value) >= frames:
        return value[:frames]
    return np.pad(value, (0, frames - len(value)))


def _volume(audio: np.ndarray, hop: int) -> np.ndarray:
    squared = np.pad(audio**2, (hop // 2, (hop + 1) // 2), mode="reflect")
    return np.sqrt(
        [
            np.mean(squared[index * hop : (index + 1) * hop])
            for index in range(len(audio) // hop + 1)
        ]
    )
