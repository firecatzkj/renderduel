"""Official MOSS SFT BF16 DiT + NF4 Qwen3.5 encoder + FP32 VAE."""
import importlib.util
import sys

from runtime import model_directory

import torch

MODEL_ROOT = model_directory("MOSS-Image-SFT")


def load_pipeline():
    from diffusers import AutoencoderKLFlux2
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5Model

    spec = importlib.util.spec_from_file_location("local_moss_pipeline", MODEL_ROOT / "pipeline_moss_image.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    print("Loading official MOSS transformer in BF16", flush=True)
    transformer = module.MOSSImageTransformer.from_pretrained(
        str(MODEL_ROOT / "transformer"), torch_dtype=torch.bfloat16,
        local_files_only=True, low_cpu_mem_usage=True, device_map={"": 0},
    ).eval()
    transformer.to("cuda")
    print("Loading Qwen3.5 text encoder in NF4 (vision tower stays BF16)", flush=True)
    encoder = Qwen3_5Model.from_pretrained(
        str(MODEL_ROOT / "text_encoder"), dtype=torch.bfloat16,
        local_files_only=True, low_cpu_mem_usage=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual"]),
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_ROOT / "tokenizer"), local_files_only=True)
    print("Loading MOSS small-decoder VAE in FP32", flush=True)
    vae = AutoencoderKLFlux2.from_pretrained(str(MODEL_ROOT / "vae"), torch_dtype=torch.float32,
                                            local_files_only=True).to("cuda").eval()
    scheduler = module.MOSSImageScheduler.from_pretrained(str(MODEL_ROOT / "scheduler"), local_files_only=True)
    pipe = module.MOSSImagePipeline(transformer=transformer, text_encoder=encoder,
        tokenizer=tokenizer, vae=vae, scheduler=scheduler)
    return pipe


def generate(pipe, prompt, width=1024, height=1024, seed=42):
    with torch.inference_mode():
        return pipe(prompt=prompt, width=width, height=height, num_inference_steps=50,
                    guidance_scale=3.0, uncond_skip_layers=[22], negative_prompt="",
                    max_sequence_length=4096, generator=torch.Generator("cpu").manual_seed(seed)).images[0]
