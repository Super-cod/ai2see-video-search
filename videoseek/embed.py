"""CLIP embedder.

Image and text vectors land in the same 512-d space, L2-normalised, so the dot
product between them is a cosine similarity in [-1, 1].

Frame preprocessing: CLIP's processor resizes the shortest side to 224 and then
centre-crops.  On 16:9 footage that crop throws away about 22% from each side,
which is exactly where a bus crosses the foreground of a wide parking-lot shot.
We therefore squash the full frame to 224x224 (aspect distortion and detail
loss) to retain the entire field of view.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

DEFAULT_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

# Prompt ensembling: three phrasings averaged per query.  CLIP's text encoder is
# sensitive to phrasing, and the assessment queries are written as descriptions
# of a moment ("show a large white bus ...") rather than captions.
PROMPT_TEMPLATES = (
    "a photo of {}",
    "a frame from a surveillance video showing {}",
    "{}",
)


def _features(out):
    """transformers returns either a tensor or a model output; take the projected embedding."""
    if hasattr(out, "pooler_output"):
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


class ClipEmbedder:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None,
                 cache_dir: str | None = None, batch_size: int = 8):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.revision = DEFAULT_REVISION if model_id == DEFAULT_MODEL else None
        source = {"cache_dir": cache_dir, "revision": self.revision}
        self.model = CLIPModel.from_pretrained(model_id, **source).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id, use_fast=False, **source)
        self.batch_size = batch_size
        self.dim = int(self.model.config.projection_dim)
        self.image_size = int(self.model.config.vision_config.image_size)

    def _square(self, path: str) -> Image.Image:
        """Full frame squashed to the model's square input: no crop."""
        img = Image.open(path).convert("RGB")
        return img.resize((self.image_size, self.image_size), Image.BICUBIC)

    # ---------------------------------------------------------------- images
    def embed_image_paths(self, paths, progress=None) -> np.ndarray:
        return self._embed(paths, self._square, progress)

    def embed_crops(self, images) -> np.ndarray:
        """Use the same square preprocessing on in-memory RGB crops."""
        size = (self.image_size, self.image_size)
        return self._embed(images, lambda img: img.resize(size, Image.BICUBIC))

    def _embed(self, paths, prepare, progress=None):
        import torch
        chunks = []
        for start in range(0, len(paths), self.batch_size):
            batch_paths = paths[start:start + self.batch_size]
            images = [prepare(p) for p in batch_paths]
            inputs = self.processor(images=images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                feats = _features(self.model.get_image_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            chunks.append(feats.float().cpu().numpy())
            if progress:
                progress(min(start + len(batch_paths), len(paths)), len(paths))
        if not chunks:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    # ------------------------------------------------------------------ text
    def embed_text(self, text: str) -> np.ndarray:
        """One query -> one 512-d vector, averaged over the prompt templates."""
        import torch
        prompts = [t.format(text) for t in PROMPT_TEMPLATES]
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = _features(self.model.get_text_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True)
        vec = feats.mean(dim=0)
        vec = vec / vec.norm()
        return vec.float().cpu().numpy()

    def embed_texts(self, texts) -> np.ndarray:
        return np.stack([self.embed_text(t) for t in texts]) if len(texts) else np.zeros((0, self.dim), np.float32)
