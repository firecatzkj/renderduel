"""Context-padded VAE tiles for the local Qwen Image 2.1 image pipeline."""

import torch
from diffusers import AutoencoderKLQwenImage21
from diffusers.models.autoencoders.vae import DecoderOutput


class ContextTiledQwenVAE(AutoencoderKLQwenImage21):
    """Discard artificial tile boundaries instead of blending them into the image.

    The upstream 256px tiles with 64px overlap visibly leak boundary colors.
    Each 256px output region here is decoded with up to 256px of real context
    on every side. Only its center is kept. At actual image edges the VAE's
    normal padding is retained. The largest tile is 768px, bounding activation
    memory while preserving substantially more context than the old decoder.

    This is an approximate image-only decode, not guaranteed bit-identical to
    full-image decoding. Video tensors fall back to the full decoder.
    """

    context_core_pixels = 256
    context_halo_pixels = 256

    def tiled_decode(self, z: torch.Tensor, return_dict: bool = True):
        previous_tiling = self.use_tiling
        self.use_tiling = False  # _decode must not recursively tile the context.
        try:
            if z.shape[2] != 1:
                return self._decode(z, return_dict=return_dict)
            if self.config.patch_size is not None:
                raise ValueError("Context tiling requires the Qwen 2.1 unpatched VAE")
            factor = self.spatial_compression_ratio
            core = self.context_core_pixels // factor
            halo = self.context_halo_pixels // factor
            height, width = z.shape[-2:]
            output = None
            for y in range(0, height, core):
                for x in range(0, width, core):
                    end_y, end_x = min(y + core, height), min(x + core, width)
                    top, left = max(0, y - halo), max(0, x - halo)
                    bottom, right = min(height, end_y + halo), min(width, end_x + halo)
                    tile = self._decode(z[..., top:bottom, left:right], return_dict=False)[0]
                    if output is None:
                        output = tile.new_empty((*tile.shape[:-2], height * factor, width * factor))
                    output[..., y * factor:end_y * factor, x * factor:end_x * factor] = tile[
                        ..., (y - top) * factor:(end_y - top) * factor,
                        (x - left) * factor:(end_x - left) * factor,
                    ]
                    del tile
            if not return_dict:
                return (output,)
            return DecoderOutput(sample=output)
        finally:
            self.use_tiling = previous_tiling
            self.clear_cache()
