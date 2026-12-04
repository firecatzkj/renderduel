# RenderDuel

Compare four local text-to-image setups on 75 creative briefs. Every model received the same English text, pixel dimensions and seed for each brief. The first release contains 300 original PNGs generated on one RTX 4090 with 24 GB of VRAM and 32 GB of system memory.

Browse the [live benchmark](https://renderduel.com/) to compare outputs and inspect the original prompts.

## View the results

Download the [repository ZIP](https://github.com/firecatzkj/renderduel/archive/refs/heads/main.zip), extract it and open **`results/index.html`** in a browser. All four outputs appear side by side with their generation times and peak allocated GPU memory. Click any image to inspect the full-resolution PNG. The report works offline.

To download with Git:

```sh
git clone https://github.com/firecatzkj/renderduel.git
cd renderduel
```

## Choose a brief

| Prompt collection | What it tests |
| --- | --- |
| [Manga & Comics](prompts/comics.json) | Panel order, speech attribution, continuity, action and ink |
| [Anime Character Art](prompts/anime.json) | Character attributes, hand contact, design sheets, expression and lighting |
| [Game Art](prompts/games.json) | Inventory icons, ability symbols, tiles, navigable environments and prop states |
| [E-commerce](prompts/ecommerce.json) | Catalog framing, material fidelity, packaging text, bundles and features |
| [Advertising](prompts/advertising.json) | Copy space, typography, visual metaphors, comparisons and crop-safe layouts |

Each collection contains 15 briefs. Each brief specifies a case ID, exact prompt, image dimensions and two observable checks. The [release manifest](prompts/manifest.json) records the shared seed of 42, sampling protocol and inspection rules.

## Reproduce the run

The tested environment used Windows, Python 3.13.11 and PyTorch 2.9.1 with CUDA 12.8. In an activated Python environment, install the CUDA wheels and the [runner dependencies](requirements.txt).

```sh
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Put the model files under `models/` at the repository root. For models already on disk, set `RENDERDUEL_MODELS` to their shared parent directory. Existing setups using `RENDER_INDEX_MODELS` continue to work. You can also point `ZIMAGE_MODEL_DIR` directly to a separate Z-Image checkpoint. The runner uses local files. Obtain any required gated access through the model publisher.

| Directory under `models/` | Checkpoint and required components | Tested settings |
| --- | --- | --- |
| `Z-Image-Turbo` | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), standard Diffusers pipeline with its text encoder, tokenizer, transformer, scheduler and VAE | NF4 transformer and encoder, BF16 compute, 9-step setting |
| `Qwen-Image-2.1-Turbo-FP8` | [Turbo FP8](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-FP8/tree/3162aea250af0c50101b75f454aa54ed49832292): `Qwen-Image-2.1-Turbo-FP8.safetensors`, model index, processor, scheduler, transformer and text encoder configs, and VAE. Add `Qwen-Image-2.1-text_encoder-FP8.safetensors` from the [shared encoder repository](https://huggingface.co/unsloth/Qwen-Image-2.1-FP8/tree/bb21a8ba7f0371c19ad1f72c82a5e8fc10f39939) to the same directory. | Scaled FP8 transformer, FP8-stored encoder, context-tiled BF16 VAE, saved 8-step schedule |
| `FLUX.3-Image-Klein-FP8` | [black-forest-labs/flux-3-image-klein](https://huggingface.co/black-forest-labs/flux-3-image-klein/tree/09561231f44e41381c461caf53d5452005a60ac9): `variants/fp8r/model.safetensors`, transformer config, text encoder with processor, and VAE | FP8r transformer, NF4 text encoder, FP32 VAE, 16 steps, prompt expansion disabled |
| `MOSS-Image-SFT` | [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/tree/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9): the publisher's `pipeline_moss_image.py`, transformer, text encoder, tokenizer, scheduler and VAE | BF16 transformer, NF4 text encoder, FP32 VAE, 50 steps |

Run a five-brief pilot for one model, or run all four models in sequence. The complete run validates the 20 pilot outputs before proceeding to all 300.

```sh
python scripts/run_first_release.py --model zimage --phase pilot
python scripts/run_first_release.py
python scripts/review_first_release.py full
```

The runner writes to `outputs/first-release-v1.0-rc1/`. Restarting the same command verifies completed image hashes and resumes missing cases. Each JSON result records the exact prompt, settings, package versions, elapsed seconds, peak memory and PNG SHA-256. The last command builds an offline report beside the regenerated images. The published report stays in `results/`.

### Reading the measurements

The **[comic camera continuity pack](prompts/comics-camera-continuity/)** adds five wordless two-panel briefs, each with two visible checks. [Open the offline comparison](results/comics-camera-continuity/index.html) after extracting the repository. To regenerate this pack using the same model paths as the first release, run:

```sh
python scripts/run_first_release.py --pack comics-camera-continuity --phase pilot
python scripts/run_first_release.py --pack comics-camera-continuity --phase full
python scripts/review_first_release.py full --pack comics-camera-continuity
```

Each model gets a warm-up before timing. Image generation time excludes checkpoint loading and PNG encoding. Peak GPU memory comes from PyTorch's allocated-memory counter. Peak process RAM is sampled at 100 ms intervals. Each brief has one output per setup. A shared seed makes the setup repeatable on the tested stack, but different model architectures can produce different compositions from that seed.
