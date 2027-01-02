"""Tests du routeur OCR — policy (pur) + intégration API sur le dataset figé.

Lancer : .venv/bin/python -m pytest test_router.py -q
Les tests d'intégration démarrent uvicorn sur un port libre et envoient de
vrais documents du dataset « OCR-TO SEND ».
"""
from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

import policy
from policy import DocFeatures, DocType, Engine
from app import app

DATASET = Path.home() / "work" / "api-ocr" / "eval" / "dataset"
PDF_TEXT = DATASET / "layout_analysis" / "250613_PGTA11-A87_Part1_organisation_sans_annuaire_v3.pdf"


# ------------------------------------------------------------- policy (pur)

def test_pdf_avec_couche_texte_routage_direct():
    d = policy.decide(DocFeatures(is_pdf=True, pdf_has_text_layer=True, pdf_text_chars=322))
    assert d.engine == Engine.PDF_TEXT
    assert d.doc_type == DocType.NATIVE_PDF
    assert d.confidence >= 0.99


def test_pdf_scanne_sonde_cpu():
    d = policy.decide(DocFeatures(is_pdf=True, pdf_has_text_layer=False, pdf_text_chars=0))
    assert d.engine == Engine.RAPIDOCR
    assert d.probe is True  # révisable à l'exécution


def test_hint_manuscrit_vers_gateway():
    d = policy.decide(DocFeatures(is_pdf=False, hint=DocType.HANDWRITING))
    assert d.engine == Engine.GATEWAY_THINKING


def test_hint_cases_vers_gateway():
    d = policy.decide(DocFeatures(is_pdf=False, hint=DocType.CHECKBOX))
    assert d.engine == Engine.GATEWAY_THINKING


def test_hint_tableau_vers_cpu():
    d = policy.decide(DocFeatures(is_pdf=False, hint=DocType.TABLE))
    assert d.engine == Engine.RAPIDOCR  # 100 % mesuré, gratuit


def test_image_non_typée_sonde_cpu():
    d = policy.decide(DocFeatures(is_pdf=False))
    assert d.engine == Engine.RAPIDOCR
    assert d.probe is True


def test_qualité_fast_manuscrit_rebate_vision():
    assert policy.best_engine_for(DocType.HANDWRITING, "fast") == Engine.GATEWAY_VISION
    assert policy.best_engine_for(DocType.HANDWRITING, "best") == Engine.GATEWAY_THINKING


def test_aucun_moteur_gpu_dans_le_panel():
    gpu = {"lightonocr", "glm-ocr", "unlimited-ocr", "docling"}
    assert not {e.value for e in Engine} & gpu


def test_decide_est_pur_et_deterministe():
    f = DocFeatures(is_pdf=False, hint=DocType.FORM)
    assert policy.decide(f) == policy.decide(f)


# ------------------------------------------------------------- intégration API

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--port", str(port)],
        cwd=Path(__file__).parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        import urllib.request
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        else:
            pytest.fail("serveur non démarré en 30s")
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_health(server):
    import urllib.request, json
    with urllib.request.urlopen(f"{server}/health") as r:
        d = json.load(r)
    assert d["status"] == "ok"
    assert "rapidocr" in d["engines"]


def test_policy_endpoint(server):
    import urllib.request, json
    with urllib.request.urlopen(f"{server}/policy") as r:
        d = json.load(r)
    assert d["hint_route"]["handwriting"] == "ai-thinking"
    assert d["seuil_escalade"] == 0.75


@pytest.mark.skipif(not PDF_TEXT.is_file(), reason='PDF privé absent')
def test_ocr_pdf_couche_texte(server):
    """PDF natif : extraction directe, aucun OCR, très rapide."""
    import urllib.request, uuid
    boundary = uuid.uuid4().hex
    data = PDF_TEXT.read_bytes()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"doc.pdf\"\r\nContent-Type: application/pdf\r\n\r\n").encode() + data \
           + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{server}/ocr", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    import json
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.load(r)
    assert d["engine"] == "pdf-text"
    assert d["doc_type"] == "native-pdf"
    assert len(d["text"]) > 100
    assert d["total_seconds"] < 5


@pytest.mark.skipif(not (DATASET / 'layout_analysis/requete/1.png').is_file(), reason='Image privée absente')
def test_ocr_image_imprimee_sonde_rapidocr(server):
    """Image imprimée simple : RapidOCR CPU, pas d'escalade."""
    import urllib.request, uuid, json
    img = DATASET / "layout_analysis" / "requete" / "1.png"
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"req.png\"\r\nContent-Type: image/png\r\n\r\n").encode() + img.read_bytes() \
           + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{server}/ocr", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    assert d["engine"] == "rapidocr"
    assert len(d["text"]) > 50
    # rejeu identique -> cache (déduplication md5)
    req2 = urllib.request.Request(f"{server}/ocr", data=body,
                                  headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req2, timeout=30) as r:
        d2 = json.load(r)
    assert d2["cached"] is True
    assert d2["text"] == d["text"]


def test_hint_invalide_rejete(server):
    import urllib.request, uuid
    boundary = uuid.uuid4().hex
    img = b'validation before OCR'
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"req.png\"\r\nContent-Type: image/png\r\n\r\n").encode() + img \
           + (f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"hint\"\r\n\r\nzaizon\r\n"
              f"--{boundary}--\r\n").encode()
    req = urllib.request.Request(f"{server}/ocr", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        urllib.request.urlopen(req, timeout=30)
        pytest.fail("hint invalide devrait renvoyer 422")
    except urllib.error.HTTPError as e:
        assert e.code == 422


@pytest.mark.parametrize('text,conf,color,expected', [
    ('[ ] Oui\n[x] Non', .99, 0, Engine.GATEWAY_THINKING),
    ('Nom Prénom Adresse Téléphone', .98, 0, Engine.GATEWAY_VISION),
    ('note\n' * 20, .84, .2, Engine.GATEWAY_VISION),
    ('note\n' * 20, .84, 0, Engine.RAPIDOCR),
    ('La Poste est fermée', .89, 0, Engine.RAPIDOCR),
    ('Adresse de notre président', .97, .3, Engine.RAPIDOCR),
    ('Montant 123', .75, 0, Engine.RAPIDOCR),
    ('Montant 123', .74, 0, Engine.GATEWAY_VISION),
    ('', None, 0, Engine.GATEWAY_VISION),
])
def test_refine(text, conf, color, expected):
    initial = policy.decide(DocFeatures())
    assert policy.refine(initial, text, conf, color, 'balanced').engine == expected


def test_hint_priority():
    initial = policy.decide(DocFeatures(hint=DocType.TABLE))
    assert policy.refine(initial, '[x] A [ ] B', .99, 0, 'balanced').engine == Engine.RAPIDOCR
    assert policy.decide(DocFeatures(hint=DocType.CHECKBOX, quality='fast')).engine == Engine.GATEWAY_VISION


def test_fallback_retry(monkeypatch, tmp_path):
    import app as api
    from engines import EngineResult
    from PIL import Image
    path = tmp_path / 'blank.png'
    Image.new('RGB', (32, 32)).save(path)
    monkeypatch.setattr(api._rapidocr, 'run', lambda *_: EngineResult('[x] A [ ] B', 'rapidocr', 1, .99))
    monkeypatch.setattr(api._gateway, 'run', lambda *_: EngineResult('', 'ai-thinking', 1, None))
    cache = {}
    monkeypatch.setattr(api, '_cache', cache)
    d = api._process(path.read_bytes(), path.name, None, None, 'balanced', 'test', ('test',))
    assert d['engine'] == 'rapidocr' and d['meta']['failed_escalation'] == 'ai-thinking'
    assert not cache


def test_scan_preserves_pages(monkeypatch, tmp_path):
    import app as api
    from engines import EngineResult
    from PIL import Image
    path = tmp_path / 'scan.pdf'
    img = Image.new('RGB', (64, 64), 'white')
    img.save(path, save_all=True, append_images=[img])
    monkeypatch.setattr(api._rapidocr, 'run', lambda *_: EngineResult('CPU', 'rapidocr', 1, .4))
    monkeypatch.setattr(api._gateway, 'run', lambda *_: EngineResult('vision', 'ai-vision', 2, None))
    monkeypatch.setattr(api, '_cache', {})
    d = api._process(path.read_bytes(), path.name, None, None, 'balanced', 'scan', ('scan',))
    assert d['text'] == 'vision\n\nCPU'
    assert d['meta']['page_engines'] == ['ai-vision', 'rapidocr']


def test_upload_au_dessus_de_la_limite_rejete(monkeypatch):
    """Garde-fou DoS : au-delà de MAX_UPLOAD_MB, 413 avant tout OCR."""
    import app as api
    from fastapi.testclient import TestClient
    monkeypatch.setattr(api, 'MAX_UPLOAD_MB', 0)
    r = TestClient(api.app).post('/ocr', files={'file': ('x.png', b'depasse-la-limite')})
    assert r.status_code == 413


def test_cache_borne_eviction_fifo(monkeypatch):
    """Le cache mémoire est borné : les entrées les plus anciennes sortent."""
    import app as api
    monkeypatch.setattr(api, 'MAX_CACHE_ENTRIES', 2)
    cache = {}
    monkeypatch.setattr(api, '_cache', cache)
    for i in range(5):
        api._cache_put((f'k{i}',), {'i': i})
    assert len(cache) == 2
    assert list(cache) == [('k3',), ('k4',)]


def test_limite_upload_exacte_acceptee(monkeypatch):
    """Borne : exactement MAX_UPLOAD_MB est accepté, +1 octet -> 413."""
    import app as api
    from fastapi.testclient import TestClient
    monkeypatch.setattr(api, 'MAX_UPLOAD_MB', 1)
    monkeypatch.setattr(api, '_process', lambda *a, **k: {'text': 'x', 'engine': 'mock'})
    client = TestClient(api.app)
    r = client.post('/ocr', files={'file': ('x.png', b'a' * (1024 * 1024))})
    assert r.status_code == 200
    r = client.post('/ocr', files={'file': ('x.png', b'a' * (1024 * 1024 + 1))})
    assert r.status_code == 413


def test_cache_sous_concurrence(monkeypatch):
    """Insersions/évicitions concurrentes + lectures façon endpoint : aucune
    exception (KeyError/StopIteration) et taille bornée en permanence."""
    import threading
    import app as api
    monkeypatch.setattr(api, 'MAX_CACHE_ENTRIES', 50)
    cache = {}
    monkeypatch.setattr(api, '_cache', cache)
    errors = []

    def writer(start):
        try:
            for i in range(start, start + 300):
                api._cache_put((f'k{i}',), {'i': i})
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def reader():
        try:
            for i in range(300):
                hit = cache.get((f'k{i % 400}',))
                if hit is not None:
                    _ = dict(hit)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = ([threading.Thread(target=writer, args=(n * 300,)) for n in range(4)]
               + [threading.Thread(target=reader) for _ in range(2)])
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(cache) <= 50
