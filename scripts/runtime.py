"""Shared model locations, process memory sampling and Z-Image inference."""
import os
import threading
from pathlib import Path

import psutil
import torch


def model_directory(name):
    default = Path(__file__).resolve().parents[1] / "models"
    root = os.environ.get("RENDERDUEL_MODELS") or os.environ.get("RENDER_INDEX_MODELS") or default
    return Path(root).expanduser() / name


class RamMonitor:
    def __init__(self):
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def watch(self):
        process = psutil.Process(os.getpid())
        while not self.stop.is_set():
            self.peak = max(self.peak, process.memory_info().rss)
            self.stop.wait(0.1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()


def load_zimage():
    from diffusers import ZImagePipeline, ZImageTransformer2DModel, BitsAndBytesConfig
    from transformers import AutoModel, BitsAndBytesConfig as TextQuantizationConfig

    model_path = os.environ.get("ZIMAGE_MODEL_DIR") or str(model_directory("Z-Image-Turbo"))
    kwargs = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    print("Loading Z-Image text encoder in NF4", flush=True)
    text_encoder = AutoModel.from_pretrained(
        model_path, subfolder="text_encoder", quantization_config=TextQuantizationConfig(**kwargs),
        torch_dtype=torch.bfloat16, local_files_only=True, device_map={"": 0},
    )
    print("Loading Z-Image transformer in NF4", flush=True)
    transformer = ZImageTransformer2DModel.from_pretrained(
        model_path, subfolder="transformer", quantization_config=BitsAndBytesConfig(**kwargs),
        torch_dtype=torch.bfloat16, local_files_only=True, device_map={"": 0},
    )
    pipe = ZImagePipeline.from_pretrained(
        model_path, text_encoder=text_encoder, transformer=transformer,
        torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True,
    )
    pipe.vae.to("cuda")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


def call_pipeline(pipe, model, prompt, width, height, seed, max_sequence_length=265):
    kwargs = dict(prompt=prompt, width=width, height=height,
                  generator=torch.Generator("cpu").manual_seed(seed))
    if model == "qwen":
        kwargs.update(true_cfg_scale=1.0, use_kv_cache=True)
    else:
        kwargs.update(num_inference_steps=9, guidance_scale=0.0, max_sequence_length=max_sequence_length)
    with torch.inference_mode():
        return pipe(**kwargs).images[0]
