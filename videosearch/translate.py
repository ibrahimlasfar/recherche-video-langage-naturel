"""Traduction des requêtes avec MarianMT (Helsinki-NLP/opus-mt-*), hors ligne une fois téléchargé.

CLIP est entraîné surtout sur des légendes en anglais : on traduit donc une requête
française en anglais avant de l'encoder.
"""
from functools import lru_cache

import torch


# opus-mt-en-fr n'a pas de poids .safetensors sur sa branche principale (seulement un ancien
# pytorch_model.bin que torch >= 2.6 refuse de charger) : on prend la conversion safetensors
# proposée dans une PR du dépôt. Le format safetensors ne peut pas exécuter de code.
REVISIONS = {"en-fr": "refs/pr/9"}


@lru_cache(maxsize=4)
def _load(src: str, tgt: str):
    from transformers import MarianMTModel, MarianTokenizer
    name = f"Helsinki-NLP/opus-mt-{src}-{tgt}"
    rev = REVISIONS.get(f"{src}-{tgt}")
    model = MarianMTModel.from_pretrained(name, revision=rev, use_safetensors=True).eval()
    return MarianTokenizer.from_pretrained(name), model


@torch.no_grad()
def translate(texts, src="fr", tgt="en", batch_size=32):
    single = isinstance(texts, str)
    texts = [texts] if single else list(texts)
    tok, model = _load(src, tgt)
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True)
        gen = model.generate(**batch, num_beams=4, max_new_tokens=64)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out[0] if single else out
