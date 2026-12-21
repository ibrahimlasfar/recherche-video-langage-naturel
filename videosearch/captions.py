"""Légendes automatiques (BLIP) et recherche hybride texte + image.

Chaque plan reçoit une légende générée par BLIP (« a man riding a bike on a street »).
Une requête est alors comparée :
  - aux images avec CLIP (score visuel) ;
  - aux légendes avec un encodeur de phrases (score textuel, all-MiniLM-L6-v2).
Les deux scores sont standardisés puis mélangés : score = (1 - beta) * visuel + beta * textuel.
"""
from functools import lru_cache

import numpy as np
import torch

CAPTION_MODEL = "Salesforce/blip-image-captioning-base"
# La branche principale n'a qu'un ancien pytorch_model.bin ; conversion safetensors officielle
# du bot Hugging Face proposée en PR (le format safetensors ne peut pas exécuter de code).
CAPTION_REVISION = "refs/pr/23"
SENTENCE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _blip():
    from transformers import BlipForConditionalGeneration, BlipProcessor
    proc = BlipProcessor.from_pretrained(CAPTION_MODEL)
    model = BlipForConditionalGeneration.from_pretrained(
        CAPTION_MODEL, revision=CAPTION_REVISION, use_safetensors=True).eval()
    return proc, model


@torch.no_grad()
def caption_images(images_rgb, batch_size=16, max_new_tokens=25, num_beams=1):
    from PIL import Image
    proc, model = _blip()
    out = []
    for i in range(0, len(images_rgb), batch_size):
        batch = [Image.fromarray(im) for im in images_rgb[i:i + batch_size]]
        inputs = proc(images=batch, return_tensors="pt")
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=num_beams)
        out += [c.strip() for c in proc.batch_decode(gen, skip_special_tokens=True)]
    return out


@lru_cache(maxsize=1)
def _sbert():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(SENTENCE_MODEL, device="cpu")


def encode_sentences(texts) -> np.ndarray:
    return _sbert().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True).astype("float32")


def zscore(x: np.ndarray, axis=-1) -> np.ndarray:
    return (x - x.mean(axis, keepdims=True)) / (x.std(axis, keepdims=True) + 1e-6)


def fuse(visual: np.ndarray, textual: np.ndarray, beta: float) -> np.ndarray:
    return (1 - beta) * zscore(visual) + beta * zscore(textual)
