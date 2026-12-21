"""Encodage images / texte avec CLIP (OpenCLIP), en zéro-shot."""
import numpy as np
import torch
import open_clip
from PIL import Image

DEFAULT_MODEL = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"


class ClipEncoder:
    def __init__(self, model_name=DEFAULT_MODEL, pretrained=DEFAULT_PRETRAINED, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=None if pretrained in (None, "", "none") else pretrained,
            device=self.device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model_name, self.pretrained = model_name, pretrained

    @torch.no_grad()
    def encode_images(self, images_rgb, batch_size=32) -> np.ndarray:
        feats = []
        for i in range(0, len(images_rgb), batch_size):
            batch = torch.stack([self.preprocess(Image.fromarray(im))
                                 for im in images_rgb[i:i + batch_size]]).to(self.device)
            f = self.model.encode_image(batch)
            feats.append(torch.nn.functional.normalize(f, dim=-1).float().cpu())
        return torch.cat(feats).numpy().astype("float32")

    @torch.no_grad()
    def encode_text(self, texts) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        tokens = self.tokenizer(texts).to(self.device)
        f = self.model.encode_text(tokens)
        return torch.nn.functional.normalize(f, dim=-1).float().cpu().numpy().astype("float32")
