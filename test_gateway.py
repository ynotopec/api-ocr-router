import subprocess
import pytest
from fastapi.testclient import TestClient
import app
import gateway_config as cfg
from engines import EngineResult


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.delenv('OCR_GATEWAY_API_KEY', raising=False)
    monkeypatch.delenv('OCR_GATEWAY_BASE_URL', raising=False)
    folder = tmp_path / '.hermes'
    folder.mkdir()
    (folder / 'config.yaml').write_text('other: {api_key: wrong}\nmodel: {api_key: sample, base_url: https://example.org/v1/}\n')


def test_select_model(isolated):
    assert cfg.load_gateway() == ('https://example.org/v1', 'sample')


def test_partial_env_is_rejected(isolated, monkeypatch):
    monkeypatch.setenv('OCR_GATEWAY_BASE_URL', 'https://example.net')
    with pytest.raises(RuntimeError):
        cfg.load_gateway()


def test_provision(isolated, monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, 'run', lambda args, **kw: calls.append((args, kw)))
    with pytest.raises(RuntimeError):
        cfg.provision()
    assert not calls
    monkeypatch.setenv('OCR_GATEWAY_BASE_URL', 'https://api-llm-custom.ailab.infocepo.com/v1')
    monkeypatch.setenv('OCR_GATEWAY_API_KEY', 'sample')
    cfg.provision()
    args, kw = calls[0]
    assert 'sample' not in str(args) and '--from-file=api-key=/dev/stdin' in args
    assert kw == {'check': True, 'input': b'sample'}


def test_error_is_private(monkeypatch):
    monkeypatch.setattr(app._gateway, 'run', lambda *_: EngineResult('', 'ai-vision', 0, None, error='private detail'))
    response = TestClient(app.app).post('/ocr', data={'hint':'form'}, files={'file':('x.png', b'example')})
    assert response.status_code == 502 and 'private detail' not in response.text
