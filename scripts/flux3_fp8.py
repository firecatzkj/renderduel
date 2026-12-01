"""Local FLUX 3 distilled: FP8r DiT, NF4 Qwen3-VL, FP32 VAE on RTX 4090."""
from pathlib import Path

from runtime import model_directory
from types import MethodType

import torch

MODEL_ROOT = model_directory("FLUX.3-Image-Klein-FP8")


def ada_fp8_forward(self, inputs):
    # PyTorch 2.9 on Ada rejects rowwise scales. Apply equivalent separable
    # scales after an FP32-accumulating FP8 GEMM; retain FP8 weights throughout.
    x = inputs.reshape(-1, self.in_features).float()
    scale = (x.abs().amax(dim=1, keepdim=True) / 448).clamp(min=1e-12)
    quant = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    rows = quant.shape[0]
    padding = (-rows) % 16
    if padding:
        quant = torch.cat([quant, quant.new_zeros((padding, quant.shape[1]))])
    unit = torch.ones((), device=inputs.device, dtype=torch.float32)
    output = torch._scaled_mm(quant.contiguous(), self.weight.T, unit, unit,
                              out_dtype=torch.float32, use_fast_accum=False)[:rows]
    output = (output * scale * self.weight_scale[None, :]).to(self.compute_dtype)
    if self.bias is not None:
        output = output + self.bias
    return output.reshape(*inputs.shape[:-1], self.out_features)


def load_pipeline(model_root=MODEL_ROOT):
    from diffusers import AutoencoderKLFlux2, BFLQuantizationConfig, Flux3Transformer2DModel
    from diffusers.modular_pipelines import Flux3DistilledAutoBlocks
    from diffusers.quantizers.bfl.utils import BFLFP8RLinear
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    root = Path(model_root)
    print("Loading FLUX 3 FP8r transformer", flush=True)
    transformer = Flux3Transformer2DModel.from_single_file(
        str(root / "variants/fp8r/model.safetensors"), config=str(root), subfolder="transformer",
        quantization_config=BFLQuantizationConfig(compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True,
    )
    transformer.to("cuda")
    count = 0
    for layer in transformer.modules():
        if isinstance(layer, BFLFP8RLinear):
            if layer.in_features % 16 or layer.out_features % 16:
                raise ValueError("Unexpected FP8 matrix dimensions")
            layer.forward = MethodType(ada_fp8_forward, layer)
            count += 1
    print(f"Ada FP8 adaptation installed on {count} linear layers", flush=True)
    print("Loading FLUX text encoder in NF4", flush=True)
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        str(root / "text_encoder"), dtype=torch.bfloat16, local_files_only=True,
        low_cpu_mem_usage=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                              bnb_4bit_compute_dtype=torch.bfloat16),
    )
    processor = AutoProcessor.from_pretrained(str(root / "text_encoder"), local_files_only=True)
    print("Loading FLUX VAE in FP32", flush=True)
    vae = AutoencoderKLFlux2.from_pretrained(str(root / "vae"), torch_dtype=torch.float32,
                                            local_files_only=True).to("cuda")
    blocks = Flux3DistilledAutoBlocks()
    blocks.sub_blocks.pop("prompt_upsampler")
    pipe = blocks.init_pipeline()
    pipe.update_components(transformer=transformer, text_encoder=encoder, tokenizer=processor, vae=vae)
    transformer.eval()
    encoder.eval()
    vae.eval()
    return pipe


def generate(pipe, prompt, width=1024, height=1024, seed=42):
    with torch.inference_mode():
        return pipe(prompt=prompt, width=width, height=height, num_inference_steps=16,
                    max_sequence_length=8192, generator=torch.Generator("cpu").manual_seed(seed),
                    output="images")[0]
