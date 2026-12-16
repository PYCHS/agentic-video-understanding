"""Frozen CLIP image encoder for the fixed coarse-to-fine baseline (no text, no tuning)."""
import re
from time import perf_counter


class ClipEncoder:
    MODEL_ID = "openai/clip-vit-base-patch32"

    def __init__(self, model, processor, device: str, torch_module):
        if not re.fullmatch(r"cuda:\d+|mps|cpu", device):
            raise ValueError("device must be explicit: cuda:N, mps or cpu")
        self.model = model.eval()
        self.processor = processor
        self.device = device
        self._torch = torch_module

    @classmethod
    def load(cls, revision: str, device: str, *, local_files_only=True):
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("pin CLIP to a full commit hash")
        import torch
        from transformers import CLIPModel, CLIPProcessor
        processor = CLIPProcessor.from_pretrained(
            cls.MODEL_ID, revision=revision, local_files_only=local_files_only)
        model = CLIPModel.from_pretrained(
            cls.MODEL_ID, revision=revision, local_files_only=local_files_only,
            dtype=torch.float32).to(device)
        return cls(model, processor, device, torch)

    def _sync(self):
        if self.device.startswith("cuda"):
            self._torch.cuda.synchronize(self.device)
        elif self.device == "mps":
            self._torch.mps.synchronize()

    def __call__(self, images):
        """Return one projected image embedding (list of floats) per input image.

        Embeddings are not normalised here; the selector normalises them. Work is
        finished (device synchronised) before returning so callers can time it.
        """
        images = list(images)
        if not images:
            raise ValueError("need at least one image")
        torch = self._torch
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.inference_mode():
            features = self.model.get_image_features(pixel_values=pixel_values)
        if not hasattr(features, "detach"):  # some versions wrap the tensor in an output object
            features = getattr(features, "pooler_output", features)
        self._sync()
        rows = features.detach().float().cpu().tolist()
        if len(rows) != len(images):
            raise ValueError("encoder returned a different number of embeddings")
        return [list(map(float, row)) for row in rows]
