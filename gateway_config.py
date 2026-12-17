"""Select a single credential/endpoint pair. Never log configuration values."""
import os
from pathlib import Path
from urllib.parse import urlsplit


def load_gateway():
    url = os.getenv('OCR_GATEWAY_BASE_URL')
    auth = os.getenv('OCR_GATEWAY_API_KEY')
    if url is None and auth is None:
        import yaml
        try:
            model = yaml.safe_load((Path.home() / '.hermes/config.yaml').read_text())['model']
            url, auth = model['base_url'], model['api_key']
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            raise RuntimeError('Configuration gateway indisponible') from None
    if not isinstance(url, str) or not isinstance(auth, str) or not auth or any(c.isspace() for c in auth):
        raise RuntimeError('Configuration gateway incomplète')
    parsed = urlsplit(url)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment:
        raise RuntimeError('URL HTTPS de gateway requise')
    return url.rstrip('/'), auth


def provision():
    import subprocess
    import yaml
    manifest = yaml.safe_load(Path('k8s/02-deployment.yaml').read_text())
    env = manifest['spec']['template']['spec']['containers'][0]['env']
    endpoint, credential = load_gateway()
    if endpoint != next(e['value'] for e in env if e['name'] == 'OCR_GATEWAY_BASE_URL'):
        raise RuntimeError('Destination de la gateway incohérente')
    subprocess.run(['kubectl', '-n', 'demo1', 'create', 'secret', 'generic',
                    'ocr-router-gateway', '--from-file=api-key=/dev/stdin'],
                   input=credential.encode(), check=True)


if __name__ == '__main__':
    provision()
