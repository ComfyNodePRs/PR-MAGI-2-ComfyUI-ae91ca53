"""Nodes that hand MAGI-2 to ComfyUI's own samplers and model patches."""


class MAGI2NativeModel:
    CATEGORY = "MAGI-2/native"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "make"
    EXPERIMENTAL = True
    DESCRIPTION = "MAGI-2 as a ComfyUI MODEL for KSampler, Model Sparse Attention and EasyCache. The weights still stream from disk. Use CFG 1."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_MODEL",),
            "attention_backend": (["Default", "Flash H8", "SageAttention", "Sol Sparse", "Spark"], {
                "default": "Default",
                "tooltip": "Attention for everything a Model Sparse Attention node leaves dense."}),
            "cache_mode": (["Off (Exact)", "Fast (1.5x)", "Turbo (1.9x)"], {
                "default": "Off (Exact)", "tooltip": "Keep Off when you use EasyCache."}),
            "top_k": ("INT", {"default": 8, "min": 1, "max": 8}),
            "video_shift": ("FLOAT", {"default": 7.0, "min": 0.5, "max": 15.0, "step": 0.5}),
            "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.5, "max": 15.0, "step": 0.5}),
        }}

    def make(self, model, attention_backend, cache_mode, top_k, video_shift, audio_shift):
        from .backend.comfy_model import make_model

        return (make_model(model, video_shift=float(video_shift), audio_shift=float(audio_shift), top_k=int(top_k),
                           cache_mode=cache_mode, attention=attention_backend, spark_keep_percent=20.0),)


class MAGI2NativeInputs:
    CATEGORY = "MAGI-2/native"
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "make"
    EXPERIMENTAL = True
    DESCRIPTION = "Conditioning and empty video + audio latent for KSampler. The negative output only fills the socket: use CFG 1."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cond": ("MAGI2_COND",),
                "width": ("INT", {"default": 640, "min": 64, "max": 2048, "step": 16}),
                "height": ("INT", {"default": 352, "min": 64, "max": 2048, "step": 16}),
                "seconds": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 30.0, "step": 0.5,
                                      "tooltip": "0 makes a single image."}),
                "fps": ([12.5, 25.0], {"default": 12.5}),
            },
            "optional": {"first_frame": ("MAGI2_FIRST_FRAME",), "ref_latents": ("MAGI2_REF_LATENTS",)},
        }

    def make(self, cond, width, height, seconds, fps, first_frame=None, ref_latents=None):
        from .backend.comfy_model import make_inputs

        if float(seconds) == 0:
            seconds, fps = 0.04, 12.5
        positive, latent = make_inputs(cond, int(width), int(height), float(seconds), float(fps), first_frame, ref_latents)
        return positive, positive, latent


class MAGI2NativeToSamples:
    CATEGORY = "MAGI-2/native"
    RETURN_TYPES = ("MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "convert"
    EXPERIMENTAL = True
    DESCRIPTION = "Turn the KSampler latent into samples for the MAGI-2 Decode node."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",), "model": ("MAGI2_MODEL",)}}

    def convert(self, latent, model):
        from .backend.comfy_model import to_samples

        return (to_samples(latent, model),)


REGISTRY = [
    (MAGI2NativeModel, "MAGI-2 · Native Model (ComfyUI)"),
    (MAGI2NativeInputs, "MAGI-2 · Native Inputs (KSampler)"),
    (MAGI2NativeToSamples, "MAGI-2 · Native Latent to Samples"),
]
