"""MAGI-2 as a ComfyUI ``MODEL``.

ComfyUI owns the sampling (KSampler, schedulers, EasyCache, Model Sparse Attention); the weights are still streamed from
disk by :class:`StreamingMagi2Wrapper`, which is opened for one sampling run and closed after it.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import torch

import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.model_management
import comfy.model_patcher
import comfy.nested_tensor
import comfy.utils
from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers

from .attention import backend, comfy_options, layout, spark_keep


class MagiLatent(comfy.latent_formats.LatentFormat):
    latent_channels = 64  # the larger stream (video 48, audio 64): EasyCache cuts both to this
    latent_dimensions = 3


class Payload(comfy.conds.CONDConstant):
    def can_concat(self, other):  # one sequence per forward
        return False


class MagiDiffusion(torch.nn.Module):
    """The network ComfyUI calls: [video [1, 48, T, H, W], audio [1, 64, A]] in, velocities out."""

    dtype = torch.float32

    def __init__(self, bundle: dict, *, top_k: int, cache_mode: str, attention: str, spark_keep_percent: float) -> None:
        super().__init__()
        self.bundle, self.top_k, self.cache_mode = bundle, top_k, cache_mode
        self.attention, self.spark_keep = attention, spark_keep_percent / 100
        self.net = self.stream = self.config = None
        self.sequences: dict = {}

    def open(self, steps: int) -> None:
        from .native.config import load_config
        from .native.transformer import Magi2Transformer
        from .pipeline import NATIVE_CONFIG, ensure_magi2_imports, open_streaming_wrapper

        self.close()
        ensure_magi2_imports(self.bundle["code_dir"])
        cfg = load_config(str(NATIVE_CONFIG))
        with torch.device("meta"):
            net = Magi2Transformer(cfg.arch_config)
        net.reset_buffers()
        self.config = cfg.evaluation_config
        self.stream = open_streaming_wrapper(net, self.bundle, comfy.model_management.get_torch_device(),
                                             top_k=self.top_k, cache_mode=self.cache_mode, total_steps=steps)
        # not a submodule: ComfyUI must not count, cast or move the streamed weights
        object.__setattr__(self, "net", net)

    def close(self) -> None:
        self.sequences.clear()
        if self.stream is not None:
            self.stream.close()
            self.stream = None
            object.__setattr__(self, "net", None)
            comfy.model_management.soft_empty_cache()

    def forward(self, x, timestep, context=None, transformer_options={}, magi2=None, **kwargs):
        # The sampler carries the audio on the video schedule, scaled by video_shift / audio_shift. The network and the
        # wrappers see the audio at its own noise level.
        scale = magi2["audio_scale"]
        sigma_v = max(float(timestep.flatten()[0]) / 1000, 1e-6)
        u = sigma_v / (magi2["video_shift"] - (magi2["video_shift"] - 1) * sigma_v)
        audio_shift = magi2["video_shift"] / scale
        sigma_a = audio_shift * u / (1 + (audio_shift - 1) * u)
        audio = x[1] * (sigma_a / sigma_v)
        video_v, audio_v = WrapperExecutor.new_class_executor(
            self._forward, self, get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute([x[0].clone(), audio.clone()], timestep, context, transformer_options,
                  magi2=magi2, sigmas=(sigma_v, sigma_a))
        clean = audio - sigma_a * audio_v
        return [video_v, (x[1] - scale * clean) / sigma_v]

    def _sequence(self, text, grid, audio_len, magi2, device):
        from .native.sequence import References, Sequence

        key = (id(magi2["refs"]), grid, audio_len, tuple(text.shape), float(text.float().sum()))
        if key not in self.sequences:
            refs = magi2["refs"] or {}
            move = lambda name: [t.to(device) for t in refs.get(name, [])]  # noqa: E731
            self.sequences[key] = Sequence(
                self.config.data_proxy_config, grid=grid, fps=magi2["fps"], stride=self.config.vae_stride[0],
                audio_len=audio_len, text=text, device=device,
                refs=References(audios=move("ref_audios"), images=move("ref_images"), videos=move("ref_videos"),
                                audio_parents=list(refs.get("audio_parents", []))))
        return self.sequences[key]

    def _forward(self, x, timestep, context=None, transformer_options={}, magi2=None, sigmas=None, **kwargs):
        if self.net is None:
            raise RuntimeError("MAGI-2 is not open: sample it with a ComfyUI sampler node.")
        started, (video, audio) = time.time(), x
        videos, audios = [], []
        for b in range(video.shape[0]):
            seq = self._sequence(context[b], tuple(video.shape[2:]), audio.shape[2], magi2, video.device)
            times = torch.full((video.shape[2],), sigmas[0], device=video.device)
            if magi2["hold_first"]:
                times[0] = 0
            refs = seq.valid - seq.V - seq.A - context.shape[1]
            tokens = [(backend, self.attention), (spark_keep, self.spark_keep), (layout, (seq.V, refs)),
                      (comfy_options, transformer_options)]
            tokens = [(var, var.set(value)) for var, value in tokens]
            try:
                v, a = seq.forward(self.net, video[b], times, audio[b].T, sigmas[1])
            finally:
                for var, token in tokens:
                    var.reset(token)
            videos.append(v)
            audios.append(a.T)
        print(f"[MAGI2] {seq.valid} tokens, sigma {sigmas[0]:.4f} in {time.time() - started:.1f}s", flush=True)
        return [torch.stack(videos).float(), torch.stack(audios).float()]


class Magi2(comfy.model_base.BaseModel):
    def __init__(self, diffusion: MagiDiffusion, video_shift: float, audio_shift: float) -> None:
        config = SimpleNamespace(
            unet_config={"disable_unet_model_creation": True}, latent_format=MagiLatent(), manual_cast_dtype=None,
            memory_usage_factor=1.0, optimizations={}, custom_operations=None,
            sampling_settings={"shift": video_shift, "audio_shift": audio_shift, "multiplier": 1000})
        super().__init__(config, comfy.model_base.ModelType.FLOW_AV)
        self.diffusion_model = diffusion
        # 10080 divides by every step count up to 10 and by 12, 14, 15, 16, 18, 20, 24, 28, 30, 32: "simple" then gives
        # the official schedule exactly, where 1000 entries round it
        self.model_sampling.set_parameters(shift=video_shift, audio_shift=audio_shift, timesteps=10080)

    def memory_required(self, input_shape, cond_shapes={}):
        # the streaming fills the card by its own settings: let ComfyUI unload everything else
        return comfy.model_management.get_total_memory(comfy.model_management.get_torch_device())

    def audio_scale(self):
        return float(getattr(self.model_sampling, "audio_scale", 1.0))

    def _scale_audio(self, latent, scale):
        if scale == 1.0 or self.latent_shapes is None or len(self.latent_shapes) < 2:
            return latent
        if getattr(latent, "is_nested", False):
            video, audio = latent.unbind()
            return comfy.nested_tensor.NestedTensor([video, audio * scale])
        video, audio = comfy.utils.unpack_latents(latent, self.latent_shapes)
        return comfy.utils.pack_latents([video, audio * scale])[0]

    def process_latent_in(self, latent):
        return self._scale_audio(latent, self.audio_scale())

    def process_latent_out(self, latent):
        return self._scale_audio(latent, 1 / self.audio_scale())

    def scale_latent_inpaint(self, sigma, noise, latent_image, **kwargs):
        return latent_image  # the held first frame is always clean

    def extra_conds(self, **kwargs):
        shapes, mask = kwargs["latent_shapes"], kwargs.get("denoise_mask")
        hold = False
        if mask is not None:
            video_mask = comfy.utils.unpack_latents(mask, shapes)[0]
            hold = bool((video_mask[:, :, 0] == 0).all())
        return {
            "c_crossattn": comfy.conds.CONDRegular(kwargs["cross_attn"]),
            "latent_shapes": comfy.conds.CONDConstant(shapes),
            "magi2": Payload({
                "fps": kwargs["magi2_fps"], "refs": kwargs.get("magi2_refs"), "hold_first": hold,
                "audio_scale": self.audio_scale(), "video_shift": float(self.model_sampling.shift)}),
        }


def _streamed_run(executor, noise, latent_image, sampler, sigmas, *args, **kwargs):
    diffusion = executor.class_obj.model_patcher.model.diffusion_model
    try:
        diffusion.open(max(1, len(sigmas) - 1))
        return executor(noise, latent_image, sampler, sigmas, *args, **kwargs)
    finally:
        diffusion.close()


def make_model(bundle: dict, *, video_shift: float, audio_shift: float, **options):
    """A ComfyUI ``MODEL`` for a MAGI2_MODEL bundle."""
    device = comfy.model_management.get_torch_device()
    patcher = comfy.model_patcher.ModelPatcher(
        Magi2(MagiDiffusion(bundle, **options), video_shift, audio_shift), load_device=device,
        offload_device=torch.device("cpu"))
    patcher.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "magi2_stream", _streamed_run)
    return patcher


def make_inputs(cond: dict, width: int, height: int, seconds: float, fps: float, first_frame=None, refs=None):
    """(CONDITIONING, LATENT) of one clip for ComfyUI's samplers."""
    from .native.config import load_config
    from .native.sampling import latent_lengths
    from .pipeline import NATIVE_CONFIG

    ec = load_config(str(NATIVE_CONFIG)).evaluation_config
    frames, audio_len = latent_lengths(seconds, fps, ec.vae_stride[0])
    video = torch.zeros(1, ec.z_dim, frames, height // ec.vae_stride[1], width // ec.vae_stride[2])
    audio = torch.zeros(1, 64, audio_len)
    latent = {"samples": comfy.nested_tensor.NestedTensor([video, audio]),
              "magi2": {"fps": fps, "width": width, "height": height}}
    if first_frame is not None:
        if first_frame.shape[-2:] != video.shape[-2:]:
            raise ValueError("Use the same width and height here and in Encode First Frame.")
        video[0, :, :1] = first_frame.to(video)
        mask = torch.ones(1, 1, *video.shape[2:])
        mask[:, :, 0] = 0
        latent["noise_mask"] = comfy.nested_tensor.NestedTensor([mask, torch.ones(1, 1, audio_len)])
    text = cond.get("text") if cond.get("text") is not None else cond["texts"][0]
    return [[text[None].float(), {"magi2_fps": fps, "magi2_refs": refs}]], latent


def to_samples(latent: dict, bundle: dict) -> dict:
    """MAGI2_SAMPLES for the decode nodes from a sampled ComfyUI latent."""
    from .pipeline import resolve_swap

    videos, audios = latent["samples"].unbind()
    videos = [v.float().cpu() for v in videos]
    audios = [a.T.float().cpu() for a in audios]
    return {"video_lat": videos[0], "audio_lat": audios[0], "video_lats": videos, "audio_lats": audios,
            "batch_size": len(videos), **latent["magi2"], "model_path": bundle["model_path"],
            "code_dir": bundle["code_dir"],
            "recommended_tile_size": resolve_swap(bundle["swap"], comfy.model_management.get_torch_device())[3]}
