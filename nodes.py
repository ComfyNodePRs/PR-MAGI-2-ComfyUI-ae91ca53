"""ComfyUI nodes for running unified W4A8 MAGI-2 (.safetensors) via low-VRAM NVMe streaming."""

from __future__ import annotations

import gc
import os
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .qwen_w4a8 import W4A8JointTextEncoder
from .w4a8_ops import StreamingMagi2Wrapper, attention_with_sinks_sdpa

try:
    import folder_paths  # type: ignore
except ImportError:
    folder_paths = None

try:
    import comfy.model_management as mm  # type: ignore
    from comfy.utils import ProgressBar  # type: ignore
except ImportError:
    mm = None
    ProgressBar = None


def _sdpa_flash_attn_func(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softmax_scale=None, **kwargs) -> torch.Tensor:
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        scale=softmax_scale, enable_gqa=(q.shape[2] != k.shape[2]),
    )
    return out.transpose(1, 2)


def _mem_str(device: torch.device) -> str:
    import resource

    rss_gib = 0.0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_gib = int(line.split()[1]) / (1024**2)
                    break
    except Exception:
        pass
    peak_ram_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
    if device.type == "cuda":
        cur_vram = torch.cuda.memory_allocated(device) / (1024**3)
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3)
        return f"VRAM={cur_vram:.2f}/{peak_vram:.2f} GiB (cur/peak) | RAM={rss_gib:.2f}/{peak_ram_gib:.2f} GiB (rss/peak)"
    return f"RAM={rss_gib:.2f}/{peak_ram_gib:.2f} GiB (rss/peak)"


def _ensure_magi2_imports(magi2_code_dir: str) -> None:
    import importlib.machinery

    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    code_dir = str(Path(magi2_code_dir).expanduser().resolve())
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    # Shim flash_attn with exact SDPA + logsumexp sinks if flash_attn is not installed
    injected_stub = False
    if "flash_attn" not in sys.modules:
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            stub = types.ModuleType("flash_attn")
            stub.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None)
            stub.flash_attn_func = _sdpa_flash_attn_func
            sys.modules["flash_attn"] = stub
            injected_stub = True
    try:
        import inference.model.magi2 as magi2_mod  # type: ignore
        import inference.model.ear_vae as ear_vae_mod  # type: ignore
    finally:
        if injected_stub:
            sys.modules.pop("flash_attn", None)

    if getattr(magi2_mod, "_magi2_w4a8_sinks_patched", False):
        return
    if injected_stub or getattr(sys.modules.get("flash_attn"), "flash_attn_func", None) is None:
        magi2_mod.attention_with_sinks = attention_with_sinks_sdpa
        ear_vae_mod.flash_attn_func = _sdpa_flash_attn_func
    magi2_mod._magi2_w4a8_sinks_patched = True


def _resolve_unet_path(unet_name: str, unet_path_override: str) -> str:
    if unet_path_override and unet_path_override.strip():
        return str(Path(unet_path_override.strip()).expanduser().resolve())
    if folder_paths is not None:
        return folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
    return str(Path(unet_name).expanduser().resolve())


def _diffusion_model_choices() -> list[str]:
    if folder_paths is not None:
        try:
            files = folder_paths.get_filename_list("diffusion_models")
            if files:
                return files
        except Exception:
            pass
    return ["magi2_w4a8_int.safetensors"]


class MAGI2W4A8Loader:
    """Loads unified MAGI-2 W4A8 metadata and prepares low-VRAM NVMe streaming (zero full-model RAM load)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (_diffusion_model_choices(),),
                "magi2_code_dir": ("STRING", {"default": "/app/workspace/MAGI-2"}),
                "config_path": ("STRING", {"default": "/app/workspace/MAGI-2/configs/magi2.json"}),
                "text_encoder_dir": ("STRING", {"default": "/app/workspace/MAGI-2/ckpt/text_encoder"}),
                "turbo_vae_dir": ("STRING", {"default": "/app/workspace/MAGI-2/ckpt/turbo_vae"}),
                "video_vae_path": ("STRING", {"default": "/app/workspace/MAGI-2/ckpt/vae/Wan2.2_VAE.pth"}),
                "audio_vae_dir": ("STRING", {"default": "/app/workspace/MAGI-2/ckpt/ear_vae"}),
                "audio_stats_path": ("STRING", {"default": "/app/workspace/MAGI-2/ckpt/base/audio_latent_stats.safetensors"}),
                "ram_cache_gb": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 512.0, "step": 1.0}),
                "vram_cache_gb": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 512.0, "step": 1.0}),
                "offload_text_encoder": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "unet_path_override": ("STRING", {"default": ""}),
                "qwen_w4a8_path": ("STRING", {"default": ""}),
                "experts_per_batch": ("INT", {"default": 64, "min": 8, "max": 256, "step": 8}),
                "token_chunk": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 256}),
                "prefetch": ("BOOLEAN", {"default": True}),
                "fast_grouped_mm": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("MAGI2_PIPE",)
    RETURN_NAMES = ("pipe",)
    FUNCTION = "load"
    CATEGORY = "MAGI-2"

    def load(
        self,
        unet_name: str,
        magi2_code_dir: str,
        config_path: str,
        text_encoder_dir: str,
        turbo_vae_dir: str,
        video_vae_path: str,
        audio_vae_dir: str,
        audio_stats_path: str,
        ram_cache_gb: float = 0.0,
        vram_cache_gb: float = 0.0,
        offload_text_encoder: bool = True,
        unet_path_override: str = "",
        qwen_w4a8_path: str = "",
        experts_per_batch: int = 64,
        token_chunk: int = 1024,
        prefetch: bool = True,
        fast_grouped_mm: bool = True,
    ):
        _ensure_magi2_imports(magi2_code_dir)
        from inference.common.magi2_config import load_config  # type: ignore

        safetensors_path = _resolve_unet_path(unet_name, unet_path_override)
        sp = Path(safetensors_path)
        valid_single = sp.is_file()
        valid_sharded = sp.is_dir() and (sp / "model.safetensors.index.json").is_file()
        if not (valid_single or valid_sharded):
            raise FileNotFoundError(
                f"MAGI-2 W4A8 checkpoint not found (expected .safetensors file or sharded dir with model.safetensors.index.json): {safetensors_path}"
            )

        qwen_path = qwen_w4a8_path.strip() if qwen_w4a8_path else ""
        if qwen_path and not Path(qwen_path).expanduser().is_file():
            raise FileNotFoundError(f"Qwen3.5 W4A8 checkpoint not found: {qwen_path}")

        cfg = load_config(config_path)
        cfg.evaluation_config.txt_model_path = text_encoder_dir
        cfg.evaluation_config.turbo_vae_model_path = turbo_vae_dir
        cfg.evaluation_config.vae_model_path = video_vae_path
        cfg.evaluation_config.audio_vae_model_path = audio_vae_dir
        cfg.evaluation_config.audio_latent_stats_path = audio_stats_path
        cfg.evaluation_config.offload_text_encoder = bool(offload_text_encoder)

        pipe = {
            "safetensors_path": safetensors_path,
            "qwen_w4a8_path": str(Path(qwen_path).expanduser().resolve()) if qwen_path else "",
            "config": cfg,
            "ram_cache_gb": float(ram_cache_gb),
            "vram_cache_gb": float(vram_cache_gb),
            "experts_per_batch": int(experts_per_batch),
            "token_chunk": int(token_chunk),
            "prefetch": bool(prefetch),
            "fast_grouped_mm": bool(fast_grouped_mm),
            "magi2_code_dir": magi2_code_dir,
        }
        return (pipe,)


class MAGI2W4A8Generate:
    """Generates synchronized video + stereo 44.1 kHz audio using ComfyUI IMAGE and AUDIO outputs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipe": ("MAGI2_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": "A cinematic shot of waves crashing on a rocky shore at sunset."}),
                "resolution": (["352p", "540p", "720p"], {"default": "540p"}),
                "aspect_ratio": (["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"], {"default": "16:9"}),
                "fps": (["12.5", "25.0"], {"default": "12.5"}),
                "seconds": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 10.0, "step": 0.5}),
                "steps": ("INT", {"default": 16, "min": 1, "max": 32}),
                "top_k": ("INT", {"default": 8, "min": 1, "max": 8}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "first_frame_path": ("STRING", {"default": ""}),
                "custom_width": ("INT", {"default": 0, "min": 0, "max": 1920, "step": 16}),
                "custom_height": ("INT", {"default": 0, "min": 0, "max": 1920, "step": 16}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "generate"
    CATEGORY = "MAGI-2"

    @torch.no_grad()
    def generate(
        self,
        pipe: dict,
        prompt: str,
        resolution: str,
        aspect_ratio: str,
        fps: str,
        seconds: float,
        steps: int,
        top_k: int,
        seed: int,
        first_frame: torch.Tensor | None = None,
        first_frame_path: str = "",
        custom_width: int = 0,
        custom_height: int = 0,
    ):
        _ensure_magi2_imports(pipe["magi2_code_dir"])
        from inference.model.ear_vae import AudioVAE  # type: ignore
        from inference.model.magi2 import Magi2Transformer  # type: ignore
        from inference.model.text_encoder import JointTextEncoder  # type: ignore
        from inference.model.turbo_vaed import get_turbo_vaed  # type: ignore
        from inference.model.vae2_2 import get_vae2_2  # type: ignore
        from inference.pipeline.data_proxy import References, Sequence  # type: ignore
        from inference.pipeline.pipeline import SIZES, latent_lengths, resizecrop, sample_noise, tail_frames, denoise  # type: ignore

        device = mm.get_torch_device() if mm is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        cfg = pipe["config"]
        ec = cfg.evaluation_config
        fps_f = float(fps)
        _FAST_352P = {
            "16:9": (640, 352), "9:16": (352, 640), "4:3": (512, 384),
            "3:4": (384, 512), "1:1": (448, 448), "21:9": (768, 320),
        }
        if int(custom_width) > 0 and int(custom_height) > 0:
            width, height = int(custom_width), int(custom_height)
            if width % 16 != 0 or height % 16 != 0:
                raise ValueError(f"custom_width and custom_height must be multiples of 16, got {width}x{height}")
        elif resolution == "352p":
            width, height = _FAST_352P[aspect_ratio]
        else:
            width, height = SIZES[resolution][aspect_ratio]
        T, A = latent_lengths(float(seconds), fps_f, ec.vae_stride[0])
        print(f"[MAGI2-W4A8] {width}x{height} @ {fps_f:g} fps, {seconds:g}s ({T} vid / {A} aud latents), steps={steps}, top_k={top_k}, seed={seed}", flush=True)

        # 1. Encode prompt (+ optional first frame) and immediately offload/free encoder
        t0 = time.time()
        qwen_w4a8_path = pipe.get("qwen_w4a8_path", "")
        if qwen_w4a8_path:
            text_encoder = W4A8JointTextEncoder(
                qwen_w4a8_path=qwen_w4a8_path,
                tokenizer_dir=ec.txt_model_path,
                device=device,
                stream_layers=True,
            )
            try:
                text = text_encoder.encode(prompt, [])
                te_mem = _mem_str(device)
            finally:
                text_encoder.close()
                del text_encoder
        else:
            text_encoder = JointTextEncoder(ec.txt_model_path, device=device, offload=ec.offload_text_encoder)
            text = text_encoder.encode(prompt, [])
            te_mem = _mem_str(device)
            del text_encoder
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        te_tag = "W4A8" if qwen_w4a8_path else "BF16"
        print(f"[MAGI2-W4A8] Text encoded ({te_tag}): {tuple(text.shape)} in {time.time() - t0:.1f}s | {te_mem}", flush=True)

        first_lat = None
        pil_img = None
        if first_frame is not None:
            arr = (first_frame[0].detach().cpu().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
            pil_img = Image.fromarray(arr, mode="RGB")
        elif first_frame_path and first_frame_path.strip():
            pil_img = Image.open(first_frame_path.strip()).convert("RGB")

        if pil_img is not None:
            vae = get_vae2_2(ec.vae_model_path, device, weight_dtype=torch.float32)
            cropped = resizecrop(pil_img, height, width).resize((width, height), Image.Resampling.LANCZOS)
            img_t = torch.from_numpy(np.asarray(cropped, dtype=np.float32) / 255.0).permute(2, 0, 1)
            img_t = (2.0 * img_t - 1.0)[None, :, None].to(device, dtype=torch.float32)
            first_lat = vae.encode(img_t)[0].detach().cpu()
            del vae, img_t
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 2. Build meta transformer & attach zero-mmap W4A8 streaming wrapper
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.device("meta"):
            model = Magi2Transformer(cfg.arch_config)
        model.reset_buffers()
        wrapper = StreamingMagi2Wrapper(
            model,
            pipe["safetensors_path"],
            device=device,
            ram_cache_gb=pipe["ram_cache_gb"],
            vram_cache_gb=pipe.get("vram_cache_gb", 0.0),
            top_k_override=int(top_k),
            experts_per_batch=pipe.get("experts_per_batch", 64),
            token_chunk=pipe.get("token_chunk", 1024),
            prefetch=pipe.get("prefetch", True),
            fast_grouped_mm=pipe.get("fast_grouped_mm", True),
        )

        # Track progress per denoising step
        pbar = ProgressBar(int(steps)) if ProgressBar is not None else None
        step_counter = [0]
        step_t0 = [time.time()]
        orig_forward = model.forward

        def _timed_forward(*args, **kwargs):
            if mm is not None:
                mm.throw_exception_if_processing_interrupted()
            t_s = time.time()
            out = orig_forward(*args, **kwargs)
            step_counter[0] += 1
            print(f"[MAGI2-W4A8] Step {step_counter[0]:02d}/{steps:02d} in {time.time() - t_s:.1f}s | {_mem_str(device)}", flush=True)
            if pbar is not None:
                pbar.update(1)
            return out

        model.forward = _timed_forward

        grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
        seq = Sequence(
            ec.data_proxy_config,
            grid=grid,
            fps=fps_f,
            stride=ec.vae_stride[0],
            audio_len=A,
            text=text.to(device),
            refs=References(audios=[], images=[], videos=[], audio_parents=[]),
            device=device,
        )
        print(f"[MAGI2-W4A8] Denoising {seq.valid} tokens ...", flush=True)
        try:
            video_lat, audio_lat = denoise(
                model,
                seq,
                video=sample_noise((1, ec.z_dim, *grid), seed=int(seed), stream="base_video", device=device)[0],
                audio=sample_noise((1, A, 64), seed=int(seed), stream="base_audio", device=device)[0],
                first_frame=None if first_lat is None else first_lat.to(device),
                steps=int(steps),
                video_shift=ec.shift,
                audio_shift=ec.audio_shift,
            )
        finally:
            wrapper.close()
            del seq, model, wrapper
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print(f"[MAGI2-W4A8] Denoising finished in {(time.time() - step_t0[0]) / 60:.1f} min | {_mem_str(device)}. Decoding video + audio ...", flush=True)

        # 3. Decode video (TurboVAED) and audio (EAR_VAE)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        turbo = get_turbo_vaed(ec.turbo_vae_model_path, device, torch.bfloat16)
        vid = turbo.decode(video_lat[None].to(device, torch.bfloat16))[0]
        del turbo
        frames = vid.float().mul(0.5).add(0.5).clamp(0.0, 1.0).permute(1, 2, 3, 0).cpu()
        tail = tail_frames(fps_f)
        if tail > 0:
            frames = torch.cat([frames, frames[-1:].repeat(tail, 1, 1, 1)], dim=0)

        audio_vae = AudioVAE(ec.audio_vae_model_path, ec.audio_latent_stats_path, device=device)
        waveform = audio_vae.decode(audio_lat).float().cpu()  # [2, S]
        sr = int(audio_vae.sample_rate)
        vae_mem = _mem_str(device)
        del audio_vae
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[MAGI2-W4A8] Decode done | {vae_mem}", flush=True)

        audio_out = {"waveform": waveform.unsqueeze(0), "sample_rate": sr}  # ComfyUI AUDIO format
        return (frames, audio_out)


NODE_CLASS_MAPPINGS = {
    "MAGI2W4A8Loader": MAGI2W4A8Loader,
    "MAGI2W4A8Generate": MAGI2W4A8Generate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MAGI2W4A8Loader": "MAGI-2 W4A8 Loader (NVMe Stream)",
    "MAGI2W4A8Generate": "MAGI-2 W4A8 Generate (Video + Audio)",
}
