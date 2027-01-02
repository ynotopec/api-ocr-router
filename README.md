# OCR Router — API de routage OCR sans GPU

Le routeur choisit un moteur par heuristiques, sans garantie d’optimalité.
**Au 1er janvier 2027** : `main` décrit la v1.2 ; [l’API déployée](https://ocr-router.ailab.infocepo.com/docs) suit `main`. Le [comparateur](https://ocr-router-eval.ailab.infocepo.com/#routes) sépare les deux essais locaux v1.1 des deux essais v1.0 sur ingress. Le corpus a servi à ajuster les règles. L’accord avec le moteur attendu n’est pas un score OCR.

**Contraintes (2026-12-17)** : aucun déploiement de modèle nécessitant un GPU
(LightOnOCR, GLM-OCR, Unlimited-OCR-2 exclus du runtime) ; pas de docling
dans l'API (le dashboard `ocr-decision` le conserve comme référence de mesure).

## Cascade de routage (`policy.py`)

1. `hint` prioritaire, même pour un PDF. `native-pdf` exige un PDF avec du texte ;
   `handwriting` et `checkbox` visent `ai-thinking`, `form` et `whiteboard` visent
   `ai-vision`. `printed-image`, `table`, `scanned-pdf` et `unknown` lancent une sonde CPU.
2. Sans hint, `pdf-text` extrait directement le texte si le PDF dépasse 50 caractères extraits.
3. Sinon, sonde RapidOCR CPU. Texte vide, confiance absente ou inférieure à 0,75 :
   `ai-vision` (`ai-thinking` en mode `best`) sauf règle de contenu prioritaire.

`GET /policy` donne des références du panel, en fractions : F1 imprimé et PDF rendu,
rappel des références de tableau et des membres, couverture des post-it, exactitude
des cases (`checkbox` générique, `checkbox_targeted` ciblé). Ces valeurs ne sont
pas les résultats de la cascade. Les coûts sont relatifs, par appel, sonde comprise
lorsqu’elle précède une escalade.

**v1.1 — seconde décision `policy.refine`** avant le seuil : marqueurs de
cases ou motifs de retour postal bruités → `ai-thinking` ; groupes de champs
ou fonctions, annotations courtes bruitées sur fond coloré → `ai-vision`.
Le mode fast remplace thinking par vision. Les signaux sont heuristiques,
non calibrés, notamment pour le français administratif. Ni chemin, ni hash,
ni GT ne participent au choix. Pas de détecteur universel de manuscrit.
La confiance OCR ne mesure pas la couverture. La gateway reçoit une consigne
par type. Après une escalade, `meta.sonde_confidence` et `meta.probe_seconds`
tracent le passage CPU. Échec ou sortie vide : repli CPU non mis en cache,
`meta.failed_escalation` indique la cible. Un hint direct ne lance pas de sonde
avant un appel gateway. Les scans PDF gardent leurs pages suivantes sur CPU
(`meta.page_engines`, limite 20 pages, `meta.truncated`).

Déduplication par md5 : rejeu identique → réponse cachée (cache en mémoire,
clé = contenu + hint + qualité).

## API (OpenAPI auto : `/docs`)

- `POST /ocr` — multipart : `file` (image ou PDF), optionnels `hint`, `quality`
  (`fast|balanced|best`). Réponse : `text`, `engine`, `doc_type`,
  `routing_confidence`, `ocr_confidence`, `reason`, `seconds`, `total_seconds`, `md5`, `meta`, `cached`.
- `GET /health`, `GET /policy` (table de routage transparente).

Exemple :

```bash
curl -F "file=@scan.pdf" http://127.0.0.1:8951/ocr
curl -F "file=@lettre.jpg" -F "hint=handwriting" http://127.0.0.1:8951/ocr
```

## Lancer

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python fastapi uvicorn python-multipart \
    pypdfium2 rapidocr onnxruntime httpx pytest PyYAML
.venv/bin/python -m pytest -q
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8951
```

Deux tests sont ignorés sans le corpus privé `~/work/api-ocr/eval/dataset`.
Gateway : définir les deux variables décrites dans [SECRETS.md](SECRETS.md)
ou utiliser la section `model` de Hermes. Les documents peuvent être transmis
à la gateway ; le nom de fichier n’anonymise pas le contenu. L’API n’intègre
pas d’authentification. Contrôler l’accès en amont et éviter les documents
sensibles sur un ingress public. Le cache conserve le texte en mémoire.

## Déploiement K8s (microk8s, ns `demo1`)

`https://ocr-router.ailab.infocepo.com` — pattern cluster : image publique
`python:3.12-slim` (aarch64), dépendances épinglées installées par un
initContainer pip (`--target /packages`), code applicatif via ConfigMap
ancrée sur le sha256 des sources, ingress `public` + TLS cert-manager.

```bash
bash deploy.sh   # idempotent : secret + ConfigMap versionnée + apply + rollout status
```

- Secret gateway `ocr-router-gateway` : créé une fois (Python 3 + PyYAML sur le poste de déploiement) (voir `SECRETS.md`).
- Vérification : `curl https://ocr-router.ailab.infocepo.com/health` ; parité
  code repo ↔ pod : `sha256sum` de `app.py engines.py policy.py gateway_config.py` vs `kubectl exec ... /srv/app`.
- Redéploie quand le code change (nouveau sha → nouvelle ConfigMap + rollout).

## Exemples historiques avec et sans hint, hors comparaison automatique (2026-12-17, documents réels du dataset)

| Cas | Routage | Temps | Résultat |
|---|---|---|---|
| PDF natif (couche texte) | `pdf-text` | 0.3 s | 42 031 caractères extraits |
| Image imprimée | `rapidocr` (conf 0.98, pas d'escalade) | 6.3 s | 2 019 caractères |
| Tableau (hint) | `rapidocr` (conf 0.96) | 9.3 s | 1 817 caractères |
| Formulaire (hint) | `ai-vision` | 11.4 s | 839 caractères |
| Cases à cocher (hint) | `ai-thinking` | 15.0 s | 1 253 caractères |
| Manuscrit (hint) | `ai-thinking` | 32.7 s | 2 406 caractères |

## Fichiers

- `policy.py` — politique de routage (forces mesurées, coûts, hints) — pur.
- `engines.py` — adapters moteur (PDF text, RapidOCR, gateway).
- `app.py` — API FastAPI (cascade, escalade, cache md5 borné, limite upload).
- `test_router.py`, `test_gateway.py` — tests (policy pur + intégration API sur dataset réel).
- `verify_routes.py` — rejeu multipart local hors production, sans cache ni hint.
- `LICENSE` — MIT.

## Limites connues

- Forces manuscrites des moteurs gateway **extrapolées** (aucun moteur
  manuscrit mesuré hors GPU dans le benchmark) — le hint `handwriting` envoie
  vers `ai-thinking`.
- RapidOCR ne rend pas les états de cases à cocher (0 % mesuré) : d'où le
  routage direct gateway pour ce type.
- PDF scannés : sonde page par page, escalade sur la première page seulement
  (garde-fou coût) — un PDF scanné long peut donc garder des pages CPU.
- Cache en mémoire (process) : pas de persistance au redémarrage ; borné à
  128 entrées (`MAX_CACHE_ENTRIES`, éviction FIFO), upload borné à 25 Mo
  (`MAX_UPLOAD_MB`, refus HTTP 413, lecture bornée côté RAM).
- API publique sans authentification : garde-fous **applicatifs effectifs**
  (25 Mo → HTTP 413, lecture bornée en RAM). Annotations ingress configurées
  (proxy-body-size 25m, limit-rpm 30/IP) mais proxy-body-size est mesurée
  **ignorée** par le contrôleur nginx de ce cluster et limit-rpm non confirmé
  sous charge — configuré ≠ garanti. Éviter les documents sensibles.

## Licence

MIT — voir [LICENSE](LICENSE).

## Rejeu local hors production

`.venv/bin/python verify_routes.py branch` : API multipart en processus, fichiers anonymisés par nom uniquement, vraie gateway (coût), sans cache ni hint. Nécessite les répertoires voisins `ocr-router-eval` et `api-ocr`. Les captures contiennent des données personnelles et restent dans le répertoire temporaire privé affiché. Comparaison au run1 historique, pas à un échantillon indépendant.
