#!/usr/bin/env python3
"""Standalone runner exercising the exact ComfyUI MAGI2W4A8Loader + MAGI2W4A8Generate nodes."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

# Make parent directory importable as a package so relative imports in nodes.py work
_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
pkg = importlib.import_module(_HERE.name)
MAGI2W4A8Loader = pkg.NODE_CLASS_MAPPINGS["MAGI2W4A8Loader"]
MAGI2W4A8Generate = pkg.NODE_CLASS_MAPPINGS["MAGI2W4A8Generate"]


def save_mp4(images: torch.Tensor, audio: dict, fps: float, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = (images.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    wav = audio["waveform"][0].numpy().T  # [S, 2]
    sr = int(audio["sample_rate"])
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
        wav_path = wf.name
    try:
        sf.write(wav_path, wav, sr)
        t, h, w, _ = frames.shape
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "pipe:0",
            "-i", wav_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(out_path),
        ]
        subprocess.run(cmd, input=frames.tobytes(), check=True)
    finally:
        Path(wav_path).unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet", required=True)
    ap.add_argument("--magi2-dir", required=True)
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--image", default="")
    ap.add_argument("--resolution", default="540p")
    ap.add_argument("--aspect-ratio", default="16:9")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--fps", default="12.5")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--qwen-w4a8", default="")
    ap.add_argument("--ram-cache-gb", type=float, default=0.0)
    ap.add_argument("--vram-cache-gb", type=float, default=0.0)
    ap.add_argument("--experts-per-batch", type=int, default=64)
    ap.add_argument("--token-chunk", type=int, default=1024)
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--no-triton", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    prompt = Path(args.prompt_file).read_text().strip() if args.prompt_file else args.prompt
    magi2 = Path(args.magi2_dir)

    t0 = time.time()
    (pipe,) = MAGI2W4A8Loader().load(
        unet_name=args.unet,
        magi2_code_dir=str(magi2),
        config_path=str(magi2 / "configs" / "magi2.json"),
        text_encoder_dir=str(magi2 / "ckpt" / "text_encoder"),
        turbo_vae_dir=str(magi2 / "ckpt" / "turbo_vae"),
        video_vae_path=str(magi2 / "ckpt" / "vae" / "Wan2.2_VAE.pth"),
        audio_vae_dir=str(magi2 / "ckpt" / "ear_vae"),
        audio_stats_path=str(magi2 / "ckpt" / "base" / "audio_latent_stats.safetensors"),
        ram_cache_gb=args.ram_cache_gb,
        vram_cache_gb=args.vram_cache_gb,
        offload_text_encoder=True,
        unet_path_override=args.unet,
        qwen_w4a8_path=args.qwen_w4a8,
        experts_per_batch=args.experts_per_batch,
        token_chunk=args.token_chunk,
        prefetch=not args.no_prefetch,
        fast_grouped_mm=not args.no_triton,
    )
    images, audio = MAGI2W4A8Generate().generate(
        pipe=pipe,
        prompt=prompt,
        resolution=args.resolution,
        aspect_ratio=args.aspect_ratio,
        fps=args.fps,
        seconds=args.seconds,
        steps=args.steps,
        top_k=args.top_k,
        seed=args.seed,
        first_frame_path=args.image,
        custom_width=args.width,
        custom_height=args.height,
    )
    save_mp4(images, audio, float(args.fps), Path(args.output))
    peak = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"[DONE] Saved {args.output} | frames={tuple(images.shape)} | audio={tuple(audio['waveform'].shape)} | total={time.time() - t0:.1f}s | peak_vram={peak:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
