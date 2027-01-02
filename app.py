"""API routeur OCR — oriente chaque document vers le moteur optimal.

Contraintes (2026-12-17) : pas de déploiement de modèle GPU, pas de docling.
Moteurs : extraction couche texte PDF (gratuit), RapidOCR (CPU local),
gateway api-llm-custom (ai-vision / ai-thinking, déjà déployés).

Cascade efficiente :
1. Hint explicite si fourni.
2. Sinon, PDF avec plus de 50 caractères -> extraction directe.
3. Sinon -> sonde RapidOCR CPU ; si confiance faible (< SEUIL_ESCALADE)
   ou type fragile -> escalade gateway (qualité d'abord).

Standard : OpenAPI auto (Swagger /docs), multipart,
réponse JSON avec provenance du routage (moteur, type, raison, confiance).

Lancer : .venv/bin/uvicorn app:app --host 0.0.0.0 --port 8951
"""
from __future__ import annotations

import hashlib
import tempfile
import threading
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
    version="1.2.0",
    description=("Route OCR sans GPU : extraction PDF native, RapidOCR CPU, "
                 "gateway API. Décision traçable dans chaque réponse."),
)

SEUIL_ESCALADE = policy.SEUIL_ESCALADE          # confiance RapidOCR moyenne sous laquelle on escalade
MAX_PDF_PAGES = 20             # garde-fou PDF scanné
MAX_UPLOAD_MB = 25             # garde-fou mémoire/DoS (aligné ingress proxy-body-size)
MAX_CACHE_ENTRIES = 128        # cache borné : éviction FIFO des entrées les plus anciennes
_rapidocr = engines.RapidOcrEngine()
_gateway = engines.GatewayEngine()
_cache: dict[tuple, dict] = {}   # (md5, hint, qualité) -> réponse (déduplation)
_cache_lock = threading.Lock()   # insère+évince sous verrou court (jamais pendant l'OCR)


def _cache_put(key: tuple, value: dict) -> None:
    """Écrit le cache en bornant sa taille (FIFO, ordre d'insertion).

    Insérer et éviter est une opération composée : sous threadpool, deux
    workers simultanés peuvent sinon produire KeyError/StopIteration. Le
    verrou ne couvre que le dict, jamais l'OCR.
    """
    with _cache_lock:
        _cache[key] = value
        while len(_cache) > MAX_CACHE_ENTRIES:
            try:
                oldest = next(iter(_cache))
            except StopIteration:
                break
            _cache.pop(oldest, None)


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


def _image(dec: Decision, tmp: Path, mime: str, quality: str):
    if not dec.probe:
        return dec, _gateway.run(dec.engine.value, tmp, mime, dec.doc_type.value)
    cpu = _rapidocr.run(tmp)
    if cpu.error:
        return dec, cpu
    color = engines.color_fraction(tmp) if dec.doc_type in (DocType.UNKNOWN, DocType.SCANNED_PDF) else 0
    final = policy.refine(dec, cpu.text, cpu.confidence, color, quality)
    cpu.meta = {**(cpu.meta or {}), 'sonde_confidence': cpu.confidence,
                'probe_seconds': cpu.seconds}
    if final.engine == Engine.RAPIDOCR:
        return final, cpu
    remote = _gateway.run(final.engine.value, tmp, mime, final.doc_type.value)
    if remote.error or not remote.text.strip():
        cpu.meta['failed_escalation'] = final.engine.value
        if not cpu.text.strip():
            cpu.error = 'Aucun moteur ne fournit de texte'
        return Decision(Engine.RAPIDOCR, final.doc_type, 0.3,
                        final.reason + ' ; échec gateway, repli CPU'), cpu
    remote.meta = {**cpu.meta, **(remote.meta or {}), 'escaladed_from': 'rapidocr'}
    return final, remote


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

    # Lecture bornée : seul limite+1 octet est chargé en RAM. Un corps
    # volumineux reste spoolé sur disque (Starlette) et est jeté sans être
    # entièrement lu — l'annotation ingress proxy-body-size n'est pas
    # appliquée par le contrôleur de ce cluster (mesuré 2027-01-01).
    data = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if not data:
        raise HTTPException(422, "fichier vide")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"fichier > {MAX_UPLOAD_MB} Mo refusé")
    # clé de cache = contenu + routage : même fichier, hints différents peuvent
    # router différemment -> deux entrées distinctes
    digest = hashlib.md5(data).hexdigest()
    cache_key = (digest, hint, quality)
    # Lecture ATOMIQUE en une seule opération : « test d'appartenance puis
    # accès par clé » n'est pas atomique — une éviction concurrente entre les
    # deux lèverait KeyError (500). .get() sous GIL est indivisible.
    cached = _cache.get(cache_key)
    if cached is not None:
        payload = dict(cached)
        payload["cached"] = True
        return JSONResponse(payload)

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
        if not is_pdf and hint_type == DocType.NATIVE_PDF:
            raise HTTPException(422, "native-pdf exige un PDF")
        if is_pdf:
            text, nchars = engines.extract_pdf_text(tmp)
            if hint_type == DocType.NATIVE_PDF and not text.strip():
                raise HTTPException(422, 'PDF sans couche texte')
            feats = DocFeatures(is_pdf=True, pdf_has_text_layer=nchars > 50,
                                pdf_text_chars=nchars, hint=hint_type, quality=quality)
        else:
            feats = DocFeatures(is_pdf=False, hint=hint_type, quality=quality)
        dec = policy.decide(feats)

        if dec.engine == Engine.PDF_TEXT:
            result = engines.EngineResult(text, Engine.PDF_TEXT.value, 0.0, 1.0, meta={"chars": nchars})
        elif is_pdf:
            # Une seule requête distante au maximum. Ne jamais jeter les pages CPU.
            import pypdfium2 as pdfium
            with pdfium.PdfDocument(str(tmp)) as pdf, tempfile.TemporaryDirectory() as folder:
                pages = min(len(pdf), MAX_PDF_PAGES)
                if not pages:
                    raise HTTPException(422, 'PDF sans pages')
                results = []
                image = Path(folder) / 'page.png'
                for i in range(pages):
                    pdf[i].render(scale=200 / 72).to_pil().save(image)
                    if i == 0:
                        dec, page = _image(dec, image, 'image/png', quality)
                    else:
                        page = _rapidocr.run(image)
                    if page.error or (i == 0 and not page.text.strip() and page.engine != Engine.RAPIDOCR.value):
                        raise HTTPException(502, f'OCR page {i + 1} indisponible')
                    results.append(page)
                result = results[0]
                result.text = '\n\n'.join(p.text for p in results)
                result.seconds = round(sum(p.seconds for p in results), 2)
                result.meta = {**(result.meta or {}), 'pages': pages,
                               'truncated': pages < len(pdf),
                               'page_engines': [p.engine for p in results]}
                if pages > 1:
                    result.confidence = None
                    dec.reason += ' (page 1 ; suivantes sur CPU)'
        else:
            dec, result = _image(dec, tmp, _mime(filename, data), quality)

        if not result.text.strip() and not result.error:
            raise HTTPException(502, 'Sortie OCR vide')
        if result.error:
            raise HTTPException(502, f"moteur {result.engine} indisponible")
        resp = {"text": result.text, "engine": result.engine,
                "doc_type": dec.doc_type.value, "routing_confidence": dec.confidence,
                "ocr_confidence": result.confidence, "reason": dec.reason,
                "seconds": result.seconds, "total_seconds": round(time.perf_counter() - t0, 2),
                "meta": result.meta, "cached": False, "md5": digest}
        if not (result.meta or {}).get('failed_escalation'):
            _cache_put(cache_key, resp)
        return resp
    finally:
        tmp.unlink(missing_ok=True)
