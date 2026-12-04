"""Generate the frozen English benchmark; verify all pilot records before the full run."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "prompts"
OUT = ROOT.parent / "outputs/first-release-v1.0-rc1"
MODELS = ("zimage", "qwen", "flux", "moss")
PILOT = ("comics-sequence-01", "anime-attributes-01", "games-inventory-01",
         "ecommerce-materials-01", "advertising-type-01")
CONFIG = {
    "zimage": ("DiT and text encoder NF4, BF16 compute and VAE", 9, 0.0),
    "qwen": ("DiT FP8, text encoder FP8 storage/BF16 compute, BF16 context-tiled VAE", 8, 1.0),
    "flux": ("FP8r DiT, NF4 text encoder, FP32 VAE", 16, None),
    "moss": ("BF16 DiT, NF4 text encoder, FP32 VAE", 50, 3.0),
}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def select_pack(name):
    global SOURCE, OUT, PILOT
    SOURCE = ROOT.parent / "prompts" / name
    OUT = ROOT.parent / "outputs" / name
    PILOT = tuple(read(SOURCE / "manifest.json")["pilot"])


def inputs():
    manifest = read(SOURCE / "manifest.json")
    frozen = OUT / "inputs"
    frozen.mkdir(parents=True, exist_ok=True)
    cases = []
    for name in ["manifest.json", *manifest["files"]]:
        src, dst = SOURCE / name, frozen / name
        if not dst.exists():
            shutil.copyfile(src, dst)
        if digest(src) != digest(dst):
            raise ValueError(f"Release input changed: {name}")
        if name != "manifest.json":
            category = read(dst)
            for group in category["subcategories"]:
                cases.extend(dict(c, category=category["category"], subcategory=group["id"],
                                  seed=manifest["seed"]) for c in group["cases"])
    ids = {c["id"] for c in cases}
    assert len(cases) == len(ids) == manifest["planned_cases"] and set(PILOT) <= ids
    return cases


def verify(c, model):
    path = OUT / model / (c["id"] + ".json")
    r = read(path)
    image = path.with_suffix(".png")
    assert r["status"] == "ok" and r["model"] == model
    assert all(r[k] == c[k] for k in c)
    assert r["effective_prompt"] == c["prompt"] and r["sha256"] == digest(image)
    assert r["seconds"] > 0 and r["peak_cuda_allocated_gib"] > 0
    with Image.open(image) as im:
        im.load()
        assert im.format == "PNG" and im.size == (c["width"], c["height"])
        assert max(ImageStat.Stat(im.convert("RGB")).stddev) > 1
    return r


def worker(model, phase):
    import torch
    from runtime import RamMonitor, call_pipeline, load_zimage
    import flux3_fp8, moss_nf4, qwen_fp8

    cases = inputs()
    folder = OUT / model
    folder.mkdir(exist_ok=True)
    pending = []
    for c in cases:
        if phase == "pilot" and c["id"] not in PILOT:
            continue
        if (folder / (c["id"] + ".json")).exists():
            verify(c, model)
        else:
            pending.append(c)
    if not pending:
        return
    loaders = dict(zimage=load_zimage, qwen=qwen_fp8.load_pipeline,
                   flux=flux3_fp8.load_pipeline, moss=moss_nf4.load_pipeline)
    load_start = time.perf_counter()
    pipe = loaders[model]()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    precision, steps, guidance = CONFIG[model]
    settings = dict(precision=precision, steps_setting=steps, guidance=guidance,
                    generator_device="cpu", gpu=torch.cuda.get_device_name(), batch_size=1,
                    load_seconds=load_seconds, prompt_expansion=False, phase=phase,
                    versions={k:importlib.metadata.version(k) for k in
                              ("torch", "diffusers", "transformers", "bitsandbytes", "accelerate")})

    def generate(prompt, width, height, seed):
        if model == "flux":
            return flux3_fp8.generate(pipe, prompt, width, height, seed)
        if model == "moss":
            return moss_nf4.generate(pipe, prompt, width, height, seed)
        return call_pipeline(pipe, model, prompt, width, height, seed)

    generate("A red ceramic cup on a wooden table.", 512, 512, 42)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    for c in pending:
        path = folder / (c["id"] + ".png")
        prompt = c["prompt"]
        print("START", model, c["id"], flush=True)
        torch.cuda.reset_peak_memory_stats()
        try:
            with RamMonitor() as ram:
                start = time.perf_counter()
                im = generate(prompt, c["width"], c["height"], c["seed"])
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
            assert im.size == (c["width"], c["height"])
            tmp = path.with_suffix(".png.tmp")
            im.save(tmp, format="PNG")
            tmp.replace(path)
            del im
            r = dict(c, model=model, effective_prompt=prompt, settings=settings, status="ok",
                     image=path.relative_to(OUT).as_posix(), sha256=digest(path), seconds=seconds,
                     generated_at=datetime.now(timezone.utc).isoformat(),
                     peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                     peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                     peak_process_rss_gib=ram.peak/2**30)
            save(path.with_suffix(".json"), r)
            verify(c, model)
            print("DONE", model, c["id"], round(seconds,2), flush=True)
        except Exception:
            with (OUT / "failures.jsonl").open("a",encoding="utf8") as f:
                f.write(json.dumps(dict(model=model, case=c["id"], phase=phase,
                                        error=traceback.format_exc()))+"\n")
            raise


def run(phases=("pilot","full"), pack=None):
    cases = inputs()
    for phase in phases:
        selected = [c for c in cases if phase == "full" or c["id"] in PILOT]
        for model in MODELS:
            print(phase, model, flush=True)
            with (OUT / f"{phase}-{model}.log").open("a", encoding="utf8") as log:
                subprocess.run([sys.executable, "-u", __file__, "--model", model, "--phase", phase,
                                *(["--pack", pack] if pack else [])],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        records = [verify(c,m) for c in selected for m in MODELS]
        save(OUT / (phase+"-verified.json"), dict(count=len(records),
             outputs=[dict(case=r["id"],model=r["model"],image=r["image"],sha256=r["sha256"])
                      for r in records]))
        print("VERIFIED", phase, len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--pack", choices=["comics-camera-continuity"])
    parser.add_argument("--phase", choices=("pilot","full"))
    args = parser.parse_args()
    if args.pack:
        select_pack(args.pack)
    os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_PROGRESS_BARS="1",PYTHONUTF8="1")
    if args.model:
        worker(args.model, args.phase or "pilot")
    else:
        run((args.phase,) if args.phase else ("pilot","full"), args.pack)
