"""Shared streaming feature block container."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StreamingFeatureBlock:
    content: np.ndarray
    f0: np.ndarray
    volume: np.ndarray
    source_speaker: np.ndarray
