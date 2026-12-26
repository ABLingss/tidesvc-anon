import torch
import torch.nn as nn
from torch.nn import Conv1d

from .diffusion import GaussianDiffusion, CFGDiffusion
from .wavenet import WaveNet, ControlWaveNet
from .ddsp.vocoder import CombSubFastFacV5A


class SpeakerClassifier(nn.Module):
    def __init__(self, input_dim=256, num_speakers=100):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_speakers)


class F0Predictor(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=512, output_dim=1):
        super().__init__()
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.mean_branch = nn.Linear(hidden_dim, output_dim)
        self.var_branch = nn.Linear(hidden_dim, output_dim)


class TideSVCModel(torch.nn.Module):
    def __init__(self, hop_size, args):
        super().__init__()
        self.hop_size = 512
        in_channels = 256
        num_mels = 128
        self.sampling_rate = 44100
        n_unit = 256
        pcmer_norm = False
        out_dims = 128
        n_layers = 20
        n_chans = 512
        n_hidden = 256

        self.guidance_scale = args.guidance_scale
        self.drop_rate = args.drop_rate
        self.use_pitch_aug = False
        self.use_tfm = args.use_tfm
        self.mode = args.mode
        self.use_mi_loss = args.use_mi_loss
        self.use_style_loss = args.use_style_loss
        self.conv_1 = Conv1d(in_channels, num_mels, 3, 1, padding=1)

        if self.guidance_scale is not None and self.guidance_scale >= 0:
            self.ddsp_model = CombSubFastFacV5A(
                self.sampling_rate, hop_size, n_unit, self.use_pitch_aug,
                self.use_tfm, pcmer_norm=pcmer_norm, mode=self.mode,
            )
            self.diff_model = CFGDiffusion(
                ControlWaveNet(out_dims, n_layers, n_chans, n_hidden),
                out_dims=out_dims, drop_rate=self.drop_rate,
            )
        else:
            self.ddsp_model = CombSubFastFacV5A(
                self.sampling_rate, hop_size, n_unit, self.use_pitch_aug,
                self.use_tfm, pcmer_norm=pcmer_norm, mode=self.mode,
            )
            self.diff_model = GaussianDiffusion(
                WaveNet(out_dims, n_layers, n_chans, n_hidden)
            )

        self.speaker_classifier = SpeakerClassifier(input_dim=256, num_speakers=100)
        self.ce = nn.CrossEntropyLoss()
        if "pred_f0" in self.mode:
            self.f0_predictor = F0Predictor(input_dim=256, hidden_dim=512, output_dim=1)
