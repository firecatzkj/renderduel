"""Load the downloaded Unsloth Qwen 2.1 Turbo FP8 files in Diffusers.

The DiT uses scaled FP8 weights and dynamic per-row FP8 activations. On
Ada GPUs, PyTorch's row-scaled GEMM is unavailable, so the equivalent
row/column scaling is applied to the FP32 result of an FP8 GEMM.
The text encoder follows its checkpoint's layerwise-casting contract:
FP8 storage with BF16 computation. No checkpoint is rewritten.
"""

import gc
import json
import time
from pathlib import Path

from runtime import model_directory

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn

DEFAULT_MODEL = model_directory("Qwen-Image-2.1-Turbo-FP8")


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class ScaledFP8Linear(nn.Module):
    """Unsloth/TorchAO per-row Float8Tensor checkpoint layout."""

    def __init__(self, original):
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.register_buffer(
            "_weight_qdata",
            torch.empty((self.out_features, self.in_features), device="meta", dtype=torch.float8_e4m3fn),
        )
        self.register_buffer(
            "_weight_scale", torch.empty((self.out_features, 1), device="meta", dtype=torch.float32)
        )
        self.register_parameter("bias", original.bias)
        self.register_buffer("_unit", torch.ones((), device="cuda", dtype=torch.float32), persistent=False)

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, self.in_features)
        if flat.shape[0] == 0:
            return x.new_empty(*shape[:-1], self.out_features)
        xf = flat.float()
        # Matches TorchAO's PerRow FP8 activation quantization lower bound.
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448.0
        q = (xf / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        rows = q.shape[0]
        padding = (-rows) % 16
        if padding:
            q = torch.cat([q, q.new_zeros((padding, q.shape[1]))], dim=0)
        result = torch._scaled_mm(
            q.contiguous(), self._weight_qdata.t(),
            scale_a=self._unit, scale_b=self._unit,
            out_dtype=torch.float32, use_fast_accum=True,
        )[:rows]
        result = result * scale * self._weight_scale.t()
        if self.bias is not None:
            result = result + self.bias.float()
        return result.to(x.dtype).reshape(*shape[:-1], self.out_features)


class StoredFP8Linear(nn.Linear):
    """FP8 weight storage, temporary BF16 weights for this layer's forward."""

    def forward(self, x):
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, self.weight.to(x.dtype), bias)


def stream_weights(model, filename):
    """Assign tensors directly to CUDA, avoiding a full BF16 CPU model/copy."""
    expected = set(model.state_dict())
    with safe_open(str(filename), framework="pt", device="cuda:0") as source:
        keys = set(source.keys())
        if keys != expected:
            raise ValueError(
                f"Checkpoint mismatch for {filename.name}: "
                f"missing={sorted(expected - keys)[:20]}, unexpected={sorted(keys - expected)[:20]}"
            )
        for i, key in enumerate(sorted(keys)):
            parent_name, _, name = key.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            tensor = source.get_tensor(key)
            if name in parent._parameters:
                parent._parameters[name] = nn.Parameter(tensor, requires_grad=False)
            elif name in parent._buffers:
                parent._buffers[name] = tensor
            else:
                raise ValueError(f"Unregistered checkpoint tensor: {key}")
            if (i + 1) % 100 == 0:
                log(f"{filename.name}: {i + 1}/{len(keys)} tensors")
    model.to(device="cuda")  # Preserve each tensor's original dtype.
    model.eval().requires_grad_(False)
    if any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
        raise ValueError("Model still contains uninitialized meta tensors")
    gc.collect()
    return model


def load_pipeline(model_dir=DEFAULT_MODEL, vae_decode="context"):
    from diffusers import (
        AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler,
        QwenImage21Pipeline, QwenImage21Transformer2DModel,
    )
    from qwen_vae import ContextTiledQwenVAE
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    root = Path(model_dir)
    if vae_decode not in {"context", "full", "legacy"}:
        raise ValueError("vae_decode must be context, full or legacy")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch build and NVIDIA GPU are required")
    torch.cuda.reset_peak_memory_stats()
    dit_file = root / "Qwen-Image-2.1-Turbo-FP8.safetensors"
    te_file = root / "Qwen-Image-2.1-text_encoder-FP8.safetensors"
    with safe_open(str(dit_file), framework="pt", device="cpu") as source:
        quantized_names = [k.removesuffix("._weight_qdata") for k in source.keys() if k.endswith("._weight_qdata")]

    log("Constructing Turbo transformer on meta device")
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with init_empty_weights():
            transformer_config = QwenImage21Transformer2DModel.load_config(str(root / "transformer"))
            transformer = QwenImage21Transformer2DModel.from_config(transformer_config)
        for name in quantized_names:
            original = transformer.get_submodule(name)
            if not isinstance(original, nn.Linear):
                raise TypeError(f"Expected linear at {name}, got {type(original)}")
            parent_name, _, attr = name.rpartition(".")
            setattr(transformer.get_submodule(parent_name), attr, ScaledFP8Linear(original))
        log(f"Loading {len(quantized_names)} scaled FP8 transformer layers")
        stream_weights(transformer, dit_file)

        log("Constructing text encoder on meta device")
        config = Qwen3VLConfig.from_pretrained(str(root / "text_encoder"), local_files_only=True)
        config._attn_implementation = "sdpa"
        with init_empty_weights():
            text_encoder = Qwen3VLForConditionalGeneration(config)
        with safe_open(str(te_file), framework="pt", device="cpu") as source:
            fp8_names = [k.removesuffix(".weight") for k in source.keys()
                         if k.endswith(".weight") and source.get_slice(k).get_dtype().startswith("F8")]
        count = 0
        for name in fp8_names:
            layer = text_encoder.get_submodule(name)
            if not isinstance(layer, nn.Linear):
                raise TypeError(f"Expected FP8 linear at {name}, got {type(layer)}")
            layer.__class__ = StoredFP8Linear
            count += 1
        log(f"Loading text encoder with {count} FP8-stored linear layers")
        stream_weights(text_encoder, te_file)
    finally:
        torch.set_default_dtype(previous_dtype)

    log("Loading VAE, processor and scheduler")
    vae_class = ContextTiledQwenVAE if vae_decode == "context" else AutoencoderKLQwenImage21
    vae = vae_class.from_pretrained(
        str(root / "vae"), dtype=torch.bfloat16, local_files_only=True,
        low_cpu_mem_usage=True,
    ).to("cuda")
    if vae_decode != "full":
        vae.enable_tiling()
    log(f"VAE decoding: {vae_decode}")
    processor = Qwen3VLProcessor.from_pretrained(str(root / "processor"), local_files_only=True)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(root / "scheduler"), local_files_only=True)
    model_index = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
    pipeline = QwenImage21Pipeline(
        transformer=transformer, text_encoder=text_encoder, vae=vae,
        processor=processor, scheduler=scheduler, sample_sigmas=model_index["sample_sigmas"],
    )
    log(f"Pipeline ready; CUDA allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    return pipeline
