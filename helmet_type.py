"""Separate bicycle helmet recognition from motorcycle helmet fit inference."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


class BicycleHelmetScreen:
    def __init__(self, directory: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = ort.InferenceSession(
            str(directory / "helmet-type.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.prompts = np.load(directory / "helmet-type-prompts.npy", allow_pickle=False)
        self.mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        self.std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    def view_scores(self, image: Image.Image) -> np.ndarray:
        size = (224, 224)
        views = [
            ImageOps.fit(image, size, Image.Resampling.BICUBIC),
            ImageOps.pad(image, size, Image.Resampling.BICUBIC, color=(123, 116, 104)),
        ]
        pixels = np.stack([np.asarray(view, dtype=np.float32) / 255 for view in views])
        pixels = ((pixels - self.mean) / self.std).transpose(0, 3, 1, 2)
        embedding = self.model.run(["image_embeds"], {"pixel_values": pixels})[0]
        embedding /= np.linalg.norm(embedding, axis=1, keepdims=True)
        return embedding @ self.prompts.T

    def matches(self, image: Image.Image) -> bool:
        scores = self.view_scores(image)
        # Prompt order is bicycle, motorcycle, bare head, unworn helmet.
        # Require both views to favor bicycle with a similarity margin.
        margins = scores[:, 0] - scores[:, 1:].max(axis=1)
        return bool(np.all(margins >= 0.02))


    def favors_bare_head(self, image: Image.Image) -> bool:
        scores = self.view_scores(image)
        margins = scores[:, 2] - scores[:, [0, 1, 3]].max(axis=1)
        return bool(np.all(margins >= 0.007))


