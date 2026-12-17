"""Local multipart replay. Keep private captures outside the repositories."""
import json
import sys
import tempfile
from pathlib import Path
from fastapi.testclient import TestClient
from app import app

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'ocr-router-eval'))
import run_eval as run
import score_router as score


def main():
    out = Path(tempfile.mkdtemp(prefix='routes-'))
    print(out, flush=True)
    run.OUT = out / 'results/captures'
    score.EVALDIR = out
    score.OUT = out / 'results'
    run.BASE = 'local-testclient'
    with TestClient(app) as client:
        def post(path):
            response = client.post('/ocr', files={'file': ('input.bin', path.read_bytes())})
            response.raise_for_status()
            result = response.json()
            assert result['text'] and not result['cached']
            return result
        run.post_ocr = post
        run.main()
    score.main()
    name = sys.argv[1] if len(sys.argv)>1 else 'run1'
    scores = json.loads((score.OUT / f'scores_{name}.json').read_text())
    for key in ('board','form','checked_box','table','requete','pdf'):
        print(key, {k:v for k,v in scores[key].items() if isinstance(v,(int,float))})
    check(scores)


def check(scores):
    routing = scores['routing']
    cost = routing['total_cost_units'] + routing['escalades'] * score.COST['rapidocr']
    print(f'Coût sondes incluses : {cost:.2f} unités')
    baseline = json.loads((Path(run.__file__).parent / 'results/scores_run1.json').read_text())
    assert routing['routing_hits'] == len(run.DOCS)
    for category, metric in [('table', 'refs_recall'), ('table', 'amounts_recall'),
                             ('requete', 'mean_f1'), ('pdf', 'f1')]:
        assert scores[category][metric] >= baseline[category][metric], (category, metric)
    assert scores['checked_box']['accuracy'] > baseline['checked_box']['accuracy']
    assert scores['board']['coverage'] > baseline['board']['coverage']


if __name__ == '__main__':
    main()