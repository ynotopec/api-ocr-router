"""API routeur OCR — oriente chaque document vers le moteur optimal.

Contraintes (2026-12-17) : pas de déploiement de modèle GPU, pas de docling.
Moteurs : extraction couche texte PDF (gratuit), RapidOCR (CPU local),
gateway api-llm-custom (ai-vision / ai-thinking, déjà déployés).

Cascade efficiente :
1. PDF avec couche texte -> extraction directe (zéro OCR).
2. Hint explicite de l'appelant -> routage direct (signal gratuit le plus fiable).
3. Sinon -> sonde RapidOCR CPU ; si confiance faible (< SEUIL_ESCALADE)
   ou type fragile -> escalade gateway (qualité d'abord).

Standard : OpenAPI auto (Swagger /docs), multipart ou JSON base64,
réponse JSON avec provenance du routage (moteur, type, raison, confiance).

Lancer : .venv/bin/uvicorn app:app --host 0.0.0.0 --port 8951
"""
from __future__ import annotations

import base64
import hashlib
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

import engines
import policy
from policy import Decision, DocFeatures, DocType, Engine

app = FastAPI(
    title="OCR Router",
    version="1.0.0",
    description=("Route OCR sans GPU : extraction PDF native, RapidOCR CPU, "
                 "gateway API. DécisionTraçable dans chaque réponse."),
)

SEUIL_ESCALADE = 0.75          # confiance RapidOCR moyenne sous laquelle on escalade
MAX_PDF_PAGES = 20             # garde-fou PDF scanné
_rapidocr = engines.RapidOcrEngine()
_gateway = engines.GatewayEngine()
_cache: dict[str, dict] = {}   # md5 -> réponse (déduplation, même esprit que le dataset)


def _sniff_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def _mime(name: str, data: bytes) -> str:
    n = name.lower()
    if n.endswith((".png",)) or data[:4] == b"\x89PNG":
        return "image/png"
    if n.endswith((".jpg", ".jpeg")) or data[:2] == b"\xff\xd8":
        return "image/jpeg"
    if n.endswith(".webp") or data[:4] == b"RIFF":
        return "image/webp"
    return "application/octet-stream"


def _run_engine(dec: Decision, tmp: Path, mime: str, quality: str) -> engines.EngineResult:
    """Exécute le moteur choisi, avec escalade si la sonde CPU est peu fiable."""
    if dec.engine == Engine.PDF_TEXT:
        text, nchars = engines.extract_pdf_text(tmp)
        return engines.EngineResult(text=text, engine=Engine.PDF_TEXT.value,
                                    seconds=0.0, confidence=1.0,
                                    meta={"chars": nchars})
    if dec.engine == Engine.RAPIDOCR:
        res = _rapidocr.run(tmp)
        if (res.error is None and res.confidence is not None
                and res.confidence < SEUIL_ESCALADE):
            # escalade : la sonde CPU n'est pas fiable sur ce document
            model = (Engine.GATEWAY_THINKING if quality == "best"
                     else Engine.GATEWAY_VISION)
            r2 = _gateway.run(model.value, tmp, mime)
            if r2.error is None:
                r2.meta = {**(r2.meta or {}), "escaladed_from": "rapidocr",
                           "sonde_confidence": round(res.confidence, 3)}
                return r2
        return res
    # gateway direct (hint manuscrit/cases/tableau blanc/formulaire)
    model = dec.engine.value
    if quality == "fast" and model == Engine.GATEWAY_THINKING.value:
        model = Engine.GATEWAY_VISION.value
    return _gateway.run(model, tmp, mime)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "engines": [e.value for e in Engine],
            "seuil_escalade": SEUIL_ESCALADE}


@app.get("/policy")
def get_policy() -> dict:
    """Table de routage transparente (forces mesurées, coûts, hints)."""
    return {"strengths": {e.value: s for e, s in policy.STRENGTHS.items()},
            "cost": {e.value: c for e, c in policy.COST.items()},
            "hint_route": {t.value: e.value for t, e in policy.HINT_ROUTE.items()},
            "fragile_for_rapidocr": [t.value for t in policy.FRAGILE_FOR_RAPIDOCR],
            "seuil_escalade": SEUIL_ESCALADE}


@app.post("/ocr")
async def ocr(file: UploadFile = File(...),
              hint: str | None = Form(None),
              quality: str = Form("balanced")) -> JSONResponse:
    """OCR d'un document (image ou PDF). Retourne texte + provenance du routage."""
    if quality not in ("fast", "balanced", "best"):
        raise HTTPException(422, "quality doit être fast | balanced | best")
    # validation avant tout : le hint est un paramètre de routage, pas un détail
    hint_type = None
    if hint:
        try:
            hint_type = DocType(hint.strip())
        except ValueError:
            raise HTTPException(422, f"hint inconnu: {hint} "
                                     f"(attendu: {[t.value for t in DocType]})")

    data = await file.read()
    if not data:
        raise HTTPException(422, "fichier vide")
    # clé de cache = contenu + routage : même fichier, hints différents peuvent
    # router différemment -> deux entrées distinctes
    digest = hashlib.md5(data).hexdigest()
    cache_key = (digest, hint, quality)
    if cache_key in _cache:
        cached = dict(_cache[cache_key])
        cached["cached"] = True
        return JSONResponse(cached)

    # Blocant : threadpool pour que la boucle d'événements (donc /health et
    # les probes) reste réactive pendant un OCR long (sinon liveness tue le
    # pod au milieu d'un appel gateway de 30-60 s).
    resp = await run_in_threadpool(_process, data, file.filename or "",
                                   hint, hint_type, quality, digest, cache_key)
    return JSONResponse(resp)


def _process(data: bytes, filename: str, hint: str | None, hint_type,
             quality: str, digest: str, cache_key: tuple) -> dict:
    """Exécution lourde du routage + OCR. Lève HTTPException comme avant."""
    t0 = time.perf_counter()
    is_pdf = _sniff_pdf(data)
    with tempfile.NamedTemporaryFile(delete=False,
                                     suffix=".pdf" if is_pdf else ".png") as tf:
        tf.write(data)
        tmp = Path(tf.name)
    try:
        if is_pdf:
            text, nchars = engines.extract_pdf_text(tmp)
            feats = DocFeatures(is_pdf=True, pdf_has_text_layer=nchars > 50,
                                pdf_text_chars=nchars, hint=hint_type, quality=quality)
        else:
            feats = DocFeatures(is_pdf=False, hint=hint_type, quality=quality)
        dec = policy.decide(feats)

        if dec.engine == Engine.PDF_TEXT:
            result = _run_engine(dec, tmp, _mime(filename, data), quality)
        elif is_pdf:
            # PDF scanné : rendu des pages -> sonde RapidOCR page par page
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(str(tmp))
            pages = min(len(pdf), MAX_PDF_PAGES)
            texts, confs = [], []
            for i in range(pages):
                pil = pdf[i].render(scale=200 / 72).to_pil()
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as pf:
                    pil.save(pf.name)
                    r = _rapidocr.run(pf.name)
                    Path(pf.name).unlink(missing_ok=True)
                if r.error:
                    raise HTTPException(502, f"RapidOCR page {i + 1}: {r.error}")
                texts.append(r.text)
                if r.confidence is not None:
                    confs.append(r.confidence)
            text = "\n\n".join(texts)
            conf = sum(confs) / len(confs) if confs else None
            result = engines.EngineResult(text=text, engine=Engine.RAPIDOCR.value,
                                          seconds=0.0, confidence=conf,
                                          meta={"pages": pages})
            if conf is not None and conf < SEUIL_ESCALADE:
                model = Engine.GATEWAY_THINKING if quality == "best" else Engine.GATEWAY_VISION
                # escalade sur la première page representative (garde-fou coût)
                pil = pdf[0].render(scale=200 / 72).to_pil()
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as pf:
                    pil.save(pf.name)
                    r2 = _gateway.run(model.value, pf.name, "image/png")
                    Path(pf.name).unlink(missing_ok=True)
                if r2.error is None:
                    result = r2
                    result.meta = {**(r2.meta or {}), "escaladed_from": "rapidocr",
                                   "sonde_confidence": round(conf, 3), "pages": pages}
        else:
            result = _run_engine(dec, tmp, _mime(filename, data), quality)

        if result.error:
            raise HTTPException(502, f"moteur {result.engine}: {result.error}")
        resp = {"text": result.text, "engine": result.engine,
                "doc_type": dec.doc_type.value, "routing_confidence": dec.confidence,
                "ocr_confidence": result.confidence, "reason": dec.reason,
                "seconds": result.seconds, "total_seconds": round(time.perf_counter() - t0, 2),
                "meta": result.meta, "cached": False, "md5": digest}
        _cache[cache_key] = resp
        return resp
    finally:
        tmp.unlink(missing_ok=True)