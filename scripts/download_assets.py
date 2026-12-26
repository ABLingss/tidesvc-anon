#!/usr/bin/env python3
"""Download TideSVC checkpoint and runtime assets from a Hugging Face model repo.

Expected model-repo layout:
  TideSVC-1226.pth
  assets/hqsvc/ns3_facodec_encoder_v2.bin
  assets/hqsvc/ns3_facodec_decoder_v2.bin
  assets/hqsvc/rmvpe/model.pt
  assets/hqsvc/nsf_hifigan/model
  assets/hqsvc/nsf_hifigan/config.json

Local layout after download (--dest is the repository root):
  checkpoint/TideSVC-1226.pth
  assets/hqsvc/ns3_facodec_encoder_v2.bin
  assets/hqsvc/ns3_facodec_decoder_v2.bin
  assets/hqsvc/rmvpe/model.pt
  assets/hqsvc/nsf_hifigan/model
  assets/hqsvc/nsf_hifigan/config.json

Requires huggingface_hub. No inference-time speaker-encoder checkpoint is
needed: the 256-d speaker embedding is computed inside the bundled FACodec
decoder.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


FILES = [
    ("TideSVC-1226.pth", "checkpoint/TideSVC-1226.pth"),
    ("assets/hqsvc/ns3_facodec_encoder_v2.bin", "assets/hqsvc/ns3_facodec_encoder_v2.bin"),
    ("assets/hqsvc/ns3_facodec_decoder_v2.bin", "assets/hqsvc/ns3_facodec_decoder_v2.bin"),
    ("assets/hqsvc/rmvpe/model.pt", "assets/hqsvc/rmvpe/model.pt"),
    ("assets/hqsvc/nsf_hifigan/model", "assets/hqsvc/nsf_hifigan/model"),
    ("assets/hqsvc/nsf_hifigan/config.json", "assets/hqsvc/nsf_hifigan/config.json"),
]

EXPECTED_SHA256 = {
    "TideSVC-1226.pth": "2519aa83da99fee3503200906f1a0445a63f645856eab51fc5266861f43c5c5a",
    "assets/hqsvc/ns3_facodec_encoder_v2.bin": "26636b05867f02f8da3690efb8c36f82909f0a8801ccc4bfdc73cdecf5f9c470",
    "assets/hqsvc/ns3_facodec_decoder_v2.bin": "e6a38d81916affae40a72f5517f39ebadeec4fefea67b074f21d4ec3a0156e3a",
    "assets/hqsvc/rmvpe/model.pt": "1d49bd662038808878c9d7420e0f583f506fe69086cc384f0da88f0b3a4e1115",
    "assets/hqsvc/nsf_hifigan/model": "2c576b63b7ed952161b70fad34e0562ace502ce689195520d8a2a6c051de29d6",
    "assets/hqsvc/nsf_hifigan/config.json": "9707614b59c299766a91ea25b5ec62cfd813a45a902766c454f75b6868118684",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="Hugging Face model repo id")
    parser.add_argument("--dest", type=Path, default=Path("."))
    parser.add_argument("--revision", default="main")
    parser.add_argument("--skip-checksum", action="store_true")
    args = parser.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: pip install huggingface_hub") from exc

    args.dest.mkdir(parents=True, exist_ok=True)
    for remote, local in FILES:
        target = args.dest / local
        target.parent.mkdir(parents=True, exist_ok=True)
        cached = hf_hub_download(repo_id=args.repo_id, filename=remote, revision=args.revision)
        source = Path(cached)
        if target.resolve() != source.resolve():
            import shutil

            shutil.copyfile(source, target)
        if not args.skip_checksum and remote in EXPECTED_SHA256:
            actual = sha256(target)
            if actual != EXPECTED_SHA256[remote]:
                raise SystemExit(
                    f"SHA-256 mismatch for {target}: {actual} != {EXPECTED_SHA256[remote]}"
                )
        print(f"OK {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
