"""Moteurs d'exécution OCR — chacun isolé derrière la même interface.

- PdfTextEngine : extraction de la couche texte native (pypdfium2), gratuit.
- RapidOcrEngine : OCR CPU local (ONNX, PP-OCRv6 multi), charge paresseusement.
- GatewayEngine : modèles gateway existants (OpenAI-compatible /chat/completions).

Aucun modèle GPU ici : la contrainte du routeur (2026-12-17).
"""
from __future__ import annotations

import base64
import json
from gateway_config import load_gateway as _gateway_config
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

from policy import Engine


@dataclass
class EngineResult:
    text: str
    engine: str
    seconds: float
    confidence: float | None   # 0-1 si le moteur le fournit, sinon None
    error: str | None = None
    meta: dict | None = None


# ---------------------------------------------------------------- pdf-text

def extract_pdf_text(path: str | Path) -> tuple[str, int]:
    """Extraction texte native. Retourne (texte, nb caractères)."""
    pdf = pdfium.PdfDocument(str(path))
    pages = []
    for i in range(len(pdf)):
        pages.append(pdf[i].get_textpage().get_text_range())
    text = "\n\n".join(pages)
    return text, len(text)


# ---------------------------------------------------------------- rapidocr

class RapidOcrEngine:
    """OCR CPU. Le modèle ONNX est chargé une seule fois (paresseux)."""

    def __init__(self) -> None:
        self._eng = None

    def _ensure(self):
        if self._eng is None:
            from rapidocr import RapidOCR
            self._eng = RapidOCR()
        return self._eng

    def run(self, image_path: str | Path) -> EngineResult:
        t0 = time.perf_counter()
        try:
            res = self._ensure()(str(image_path))
            dt = time.perf_counter() - t0
            txts = [str(t) for t in (res.txts if res.txts is not None else []) if str(t).strip()]
            scores = [float(s) for s in res.scores] if res.scores is not None else []
            text = "\n".join(txts)
            conf = sum(scores) / len(scores) if scores else None
            return EngineResult(text=text, engine=Engine.RAPIDOCR.value,
                                seconds=round(dt, 2), confidence=conf,
                                meta={"boxes": len(txts)})
        except Exception as e:  # noqa: BLE001
            return EngineResult(text="", engine=Engine.RAPIDOCR.value,
                                seconds=round(time.perf_counter() - t0, 2),
                                confidence=None, error=f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------- gateway

OCR_PROMPT = ("Transcris intégralement le texte visible dans cette image. "
              "Réponds uniquement par la transcription, sans commentaire.")


def color_fraction(path: Path) -> float:
    from PIL import Image
    with Image.open(path) as image:
        sample = image.resize((100, 100)).convert('HSV')
    pixels = sample.tobytes()
    return sum(s > 80 and v > 100 for s, v in zip(pixels[1::3], pixels[2::3])) / 10000


class GatewayEngine:
    """Appel OpenAI-compatible vers la gateway (ai-vision / ai-thinking)."""

    def run(self, model: str, image_path: str | Path, mime: str = "image/png",
            kind: str = "unknown") -> EngineResult:
        t0 = time.perf_counter()
        try:
            base, key = _gateway_config()
            img_b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
            prompt = OCR_PROMPT + {
                'checkbox': ' Pour chaque case visible, une ligne par option : [x] si marquée, [ ] si vide, [?] si illisible, suivi du libellé français exact sur la même ligne. Conserve les accents. Ne déduis aucun choix du contexte.',
                'form': ' Respecte les lignes et colonnes, les noms propres et les champs manuscrits. Ne complète rien par supposition.',
                'whiteboard': ' Lis chaque note manuscrite et chaque post-it, une note par ligne, colonne par colonne.'
            }.get(kind, '')
            body = {
                "model": model,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": f"data:{mime};base64,{img_b64}"}}]}],
                "temperature": 0,
                "max_tokens": 8192,
            }
            req = urllib.request.Request(
                f"{base}/chat/completions", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"})
            req.add_unredirected_header("Authorization", f"Bearer {key}")
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            dt = time.perf_counter() - t0
            content = d["choices"][0]["message"].get("content") or ""
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            usage = d.get("usage", {}) or {}
            return EngineResult(text=content, engine=model, seconds=round(dt, 1),
                                confidence=None,
                                meta={"completion_tokens": usage.get("completion_tokens"),
                                      "prompt_tokens": usage.get("prompt_tokens")})
        except Exception as e:  # noqa: BLE001
            return EngineResult(text="", engine=model,
                                seconds=round(time.perf_counter() - t0, 1),
                                confidence=None, error=f"{type(e).__name__}: {e}")
